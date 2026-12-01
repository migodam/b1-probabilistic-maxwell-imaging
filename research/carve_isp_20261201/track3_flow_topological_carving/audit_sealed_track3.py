"""Independent original-frequency replay of sealed Track 3 arrays."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import linalg
from scipy.signal import fftconvolve

from audit_edit_dictionary import material_prior, relative
from inputs_track3 import FRESH_IDS, InputContext, LARGE_IDS, PART1_IDS, load_online, tap


@lru_cache(maxsize=2)
def _loaded_case(key, context, side, mode):
    return load_online(key, context, side=side, mode=mode)[-1]


def original_apply(case, current):
    rows, cols = case.shape
    i, j = np.ogrid[1 - rows:rows, 1 - cols:cols]
    kernel = case._kernel0[i % case._kernel0.shape[0], j % case._kernel0.shape[1]]
    batch = np.asarray(current).reshape(rows, cols, -1)
    full = fftconvolve(kernel[..., None], batch, axes=(0, 1))
    return full[rows - 1:2 * rows - 1, cols - 1:2 * cols - 1].reshape(current.shape)


def state_replay(case, material, current, prediction):
    material = np.asarray(material).reshape(case.n)
    assert np.isfinite(material).all() and not np.iscomplexobj(material)
    np.testing.assert_array_less(case.lower - 1e-12, material)
    np.testing.assert_array_less(material, case.upper + 1e-12)
    if "public_roi_mask" in case.metadata:
        np.testing.assert_array_equal(material[~case.metadata["public_roi_mask"]], 0.)
    mask = case.mask
    recomputed = np.where(mask, case.S @ current, 0)
    port_diff = relative(prediction, recomputed)
    assert port_diff < 3e-12
    np.testing.assert_array_equal(prediction[~mask], 0.)
    rhs = material[:, None] * case.B
    residual = current - material[:, None] * original_apply(case, current) - rhs
    residual_columns = np.linalg.norm(residual, axis=0) / np.maximum(1e-30, np.linalg.norm(rhs, axis=0))
    worst_residual = float(residual_columns.max())
    assert worst_residual < 1.001e-7
    misfit = float(np.linalg.norm(recomputed - case.Y) / np.sqrt(max(case.y2, 1e-60)))
    objective = .5 * misfit ** 2 + material_prior(case, material)
    return dict(objective=objective, misfit=misfit, state_relres=worst_residual, port_relative_diff=port_diff,
                source_state_relres=residual_columns.tolist())


def _cutoff(rows, budget):
    winner = None
    incumbents = []
    previous_time = 0.
    for row in rows:
        t = row["completed_cpu_s"]
        assert t + 1e-10 >= previous_time and t + 1e-10 >= row["started_cpu_s"]
        previous_time = t
        if row["status"] != "qualified":
            assert not row.get("incumbent", False)
            continue
        assert t <= budget + 1e-10
        assert np.isfinite(row["loss"]) and row["state_relres"] <= 1e-7
        if winner is None or row["loss"] < winner["loss"] - 1e-13:
            assert row.get("incumbent", True)
            winner = row
            incumbents.append(row["index"])
        else:
            assert not row.get("incumbent", False)
    return winner, incumbents


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def selection_replay(case, rows, winner, history_ids, history_ports, receipt):
    eligible = [row for row in rows if row["status"] == "qualified"]
    remaining = [row for row in eligible if row["index"] != winner["index"]]
    size = max(case.y2, 1e-60)
    compensation = receipt["stages"].get("compensation", {}).get("loss")
    fractions = (.5, .75, .9, .95)
    prefixes = {}
    for fraction in fractions:
        deadline = receipt["budget_s"] * fraction
        paid = [row for row in rows if row["completed_cpu_s"] <= deadline]
        before, _ = _cutoff(paid, deadline)
        prefixes[str(fraction)] = None if before is None else before["index"]

    nominal_radius = None if case.delta is None else float(case.delta)
    robust_floor = None
    robust_incumbents = None
    if nominal_radius is not None and np.isfinite(nominal_radius) and remaining:
        incumbent_ports = {index: val for index, val in zip(history_ids, history_ports, strict=True)}
        chosen = incumbent_ports[winner["index"]]
        bounds, observed = [], []
        for row in remaining:
            gap = row["loss"] - winner["loss"]
            if row["index"] in incumbent_ports:
                distance = float(np.linalg.norm(incumbent_ports[row["index"]] - chosen))
                lower = gap - nominal_radius * distance / size
                observed.append(lower)
            else:
                # Triangle inequality uses only the archived residual norms.
                distance = np.sqrt(size) * (row["misfit"] + winner["misfit"])
                lower = gap - nominal_radius * distance / size
            bounds.append(lower)
        robust_floor = float(min(bounds))
        robust_incumbents = float(min(observed)) if observed else None
    return dict(
        qualified_after_deadline=sum(row["status"] == "after_deadline" for row in rows),
        eligible=len(eligible),
        selected_CPU_s=winner["completed_cpu_s"],
        compensation_loss=compensation,
        phi_improvement_from_compensation=None if compensation is None else compensation-winner["loss"],
        runner_up_phi_gap=min((row["loss"] - winner["loss"] for row in remaining), default=None),
        budget_fraction_selected_indices=prefixes,
        nominal_noise_radius=nominal_radius,
        uncertainty_min_phi_gap_entire_pool_lower_bound=robust_floor,
        uncertainty_min_phi_gap_archived_incumbents=robust_incumbents,
    )


def audit_guarded_reads(run, context):
    """Check actual open events emitted from the launched worker processes."""
    if not run.get("guarded_python_io"):
        return {"status": "MONITOR_UNAVAILABLE"}
    root = context.fresh_online.resolve()
    known = {}
    problems = []
    bundle_manifests = {}
    archive_operator_cache_hits = []
    opened_in_run = {
        Path(path)
        for group in run["result"].values()
        for path, role in group["physical_io"]
        if role == "read"
    }
    for key, group in run["result"].items():
        accesses = group["physical_io"]
        if group["io_denied"]:
            problems.append(dict(id=key, failure="denied_open", calls=group["io_denied"]))
        if key in LARGE_IDS:
            expected = {(context.large_online / f"{key}.npz").resolve()}
        else:
            if key in FRESH_IDS:
                bundle = root
            elif key in PART1_IDS:
                bundle = context.part1_online.resolve()
            elif key in tap.AUSTRIA_IDS or key == "r13_fresh_0021":
                bundle = context.tap_stage1.resolve()
            else:
                bundle = context.tap_supplement.resolve()
            if bundle not in bundle_manifests:
                bundle_manifests[bundle] = json.loads((bundle / "manifest.json").read_text())
            meta = bundle_manifests[bundle]["observations"][key]
            operator = (bundle / "operators" / f"{meta['operator_id']}.npz").resolve()
            observation = (bundle / "observations" / f"{meta.get('stored_as', key)}.npz").resolve()
            expected = {operator, observation}
        actual = {Path(path) for path, role in accesses if role == "read"}
        if actual != expected:
            cache_hit = (key not in FRESH_IDS and key not in LARGE_IDS
                         and actual == {observation} and operator in opened_in_run)
            if cache_hit:
                archive_operator_cache_hits.append(key)
            else:
                problems.append(dict(id=key, failure="online_reads_differ",
                                     observed=sorted(map(str, actual)), expected=sorted(map(str, expected))))
                continue
        if key not in FRESH_IDS:
            continue
        path_keys = {operator: tap.ONLINE_OPERATOR_KEYS, observation: tap.ONLINE_OBSERVATION_KEYS}
        public = {}
        for path, allowed_keys in path_keys.items():
            with np.load(path, allow_pickle=False) as raw:
                keys = set(raw.files)
                if keys != set(allowed_keys):
                    problems.append(dict(id=key, failure="online_archive_field_difference",
                                         path=str(path), recorded=sorted(keys), expected=sorted(allowed_keys)))
                public[path.parent.name] = sorted(keys)
        known[key] = public
    planned = sorted(set(FRESH_IDS) & set(run["object_ids"]))
    completed = sorted(known)
    if "finished" in run and completed != planned:
        problems.append(dict(failure="guarded_fresh_coverage", recorded=completed, expected=planned))
    if run["group_errors"]:
        problems.append(dict(failure="worker_errors", recorded=run["group_errors"]))
    status = ("FAIL" if problems else "PASS" if "finished" in run else "IN_PROGRESS")
    return dict(status=status, worker_groups=len(run["result"]),
                planned_fresh=planned, completed_fresh=completed,
                visible_archive_fields=known, archive_operator_cache_hits=archive_operator_cache_hits,
                problems=problems)


def audit_pair(receipt_path, context, side=None, mode=None):
    wall, cpu = perf_counter(), process_time()
    receipt = json.loads(receipt_path.read_text())
    key, arm = receipt["id"], receipt["method"]
    argument_fields = ("id", "method", "budget_s", "mode", "side_override", "carving", "control")
    arguments = {field: receipt[field] for field in argument_fields}
    digest = hashlib.sha256(json.dumps(arguments, sort_keys=True).encode()).hexdigest()
    assert digest == receipt["arguments_digest"]
    array_path = receipt_path.with_suffix(".npz")
    inspected = dict(id=key, method=arm, case_status=receipt["status"], budget_s=receipt["budget_s"],
                     recorded_CPU_s=receipt["cpu_s"], recorded_wall_s=receipt["wall_s"],
                     receipt_sha256=_hash(receipt_path), truth_reads=0)
    rows, budget = receipt["rows"], receipt["budget_s"]
    assert [row["index"] for row in rows] == list(range(len(rows)))
    winner, incumbents = _cutoff(rows, budget)
    selected = receipt["selected_index"]
    assert selected == (None if winner is None else winner["index"])
    for row in (*rows, *receipt["solves"]):
        assert row["completed_cpu_s"] <= receipt["cpu_s"] + 1e-9
    for band in receipt["stages"].get("frequencies", []):
        assert band["k0"] in receipt["frequency_k0"][:-1]
        _cutoff(band["rows"], budget)
        for row in (*band["rows"], *band["solves"]):
            assert row["completed_cpu_s"] <= receipt["cpu_s"] + 1e-9
    count = receipt["counts"]
    for name, value in count.items():
        assert isinstance(value, (int, float)) and np.isfinite(value) and value >= 0, name
        if not name.endswith("_seconds"):
            assert isinstance(value, int), name

    if winner is None:
        return dict(inspected, verification="NO_QUALIFIED_ENDPOINT", rows=len(rows),
                    verification_cpu_s=process_time() - cpu, verification_wall_s=perf_counter() - wall)
    with np.load(array_path, allow_pickle=False) as arrays:
        material = arrays["material"]
        current = arrays["current"]
        prediction = arrays["prediction"]
        actual_incumbents = arrays["incumbent_indices"]
        material_history = arrays["material_history"]
        prediction_history = arrays["prediction_history"]
    inferred_side = np.shape(material)[0] if np.ndim(material) == 2 else int(round(np.sqrt(material.size)))
    case = _loaded_case(key, context, (side or inferred_side) if key in LARGE_IDS else None, mode)
    np.testing.assert_array_equal(actual_incumbents, incumbents)
    np.testing.assert_array_equal(material_history[-1].reshape(-1), material.reshape(-1))
    np.testing.assert_array_equal(prediction_history[-1], prediction)
    values = state_replay(case, material, current, prediction)
    np.testing.assert_allclose(values["objective"], winner["loss"], rtol=3e-12, atol=3e-13)
    np.testing.assert_allclose(values["misfit"], winner["misfit"], rtol=3e-12, atol=3e-13)
    for index, saved_material, saved_ports in zip(actual_incumbents, material_history, prediction_history, strict=True):
        if saved_ports.shape != case.Y.shape:
            raise ValueError("An incumbent has another acquisition shape and needs its band-specific receipt")
        np.testing.assert_array_equal(saved_ports[~case.mask], 0.)
        misfit = np.linalg.norm(saved_ports - case.Y) / np.sqrt(max(case.y2, 1e-60))
        score = .5 * misfit ** 2 + material_prior(case, saved_material)
        np.testing.assert_allclose(score, rows[index]["loss"], rtol=3e-12, atol=3e-13)
    return dict(inspected, verification="PASS", array_sha256=_hash(array_path), rows=len(rows),
                qualifying_candidates=sum(row["status"] == "qualified" for row in rows),
                incumbent_indices=incumbents, selected_index=selected, **values,
                selection=selection_replay(case, rows, winner, incumbents, prediction_history, receipt),
                verification_cpu_s=process_time() - cpu, verification_wall_s=perf_counter() - wall)


def _replay_holdout(case, material, holdout, solve_budget):
    started = process_time()
    support = np.flatnonzero(material)
    rhs = material[:, None] * holdout.B
    if len(support) <= 2450:
        current = np.zeros_like(rhs)
        if len(support):
            rows, cols = np.unravel_index(support, case.shape)
            lag_i = (rows[:, None] - rows) % case._kernel0.shape[0]
            lag_j = (cols[:, None] - cols) % case._kernel0.shape[1]
            block = case._kernel0[lag_i, lag_j]
            matrix = np.eye(len(support)) - material[support, None] * block
            current[support] = linalg.solve(matrix, rhs[support])
        backend = "independent_active_dense_solve"
    else:
        from carve_physics import ExactTM

        projected_case = replace(case, B=holdout.B, S=holdout.S, Y=holdout.Y, mask=holdout.mask)
        scout = ExactTM(projected_case, solve_budget)
        qualified = scout.try_material(material, "separate_holdout_replay")
        if qualified is None:
            return dict(split=holdout.split, status="ORIGINAL_SOLVE_UNQUALIFIED", solver_rows=scout.solves,
                        CPU_s=process_time() - started)
        current = qualified.current
        backend = "inherited_fft_krylov_with_independent_residual"
    residual = current - material[:, None] * original_apply(case, current) - rhs
    normalized = np.linalg.norm(residual, axis=0) / np.maximum(1e-30, np.linalg.norm(rhs, axis=0))
    worst = float(normalized.max())
    assert worst < 1.001e-7
    prediction = np.where(holdout.mask, holdout.S @ current, 0)
    noisy_error = relative(prediction, holdout.Y)
    clean_error = None if holdout.clean is None else relative(prediction, holdout.clean)
    return dict(split=holdout.split, status="PASS", backend=backend, channels=int(holdout.mask.sum()),
                max_original_relative_residual=worst, noisy_relative_field_error=noisy_error,
                clean_relative_field_error=clean_error, CPU_s=process_time() - started)


def _heldout_after_public_seal(args, context):
    release = json.loads(args.public_seal.read_text())
    if release["status"] not in {"PASS", "PASS_WITH_MISSING_ENDPOINTS"} or not args.frozen.is_file():
        raise ValueError("Offline audit requires a completed public audit and the method freeze")
    if _hash(args.run / "RUN.json") != release["run_manifest_sha256"]:
        raise ValueError("Run manifest changed after the public audit")
    manifest = json.loads((args.run / "RUN.json").read_text())
    run_side = manifest["side"]
    if manifest["phase"] == "main" and release.get("official_seal_sha256") != _hash(args.run / "ONLINE_SEAL.json"):
        raise ValueError("The formal online seal changed after the independent audit")
    rows = [row for row in release["records"] if
            (not args.case_ids or row["id"] in args.case_ids)
            and (not args.arms or row["method"] in args.arms)]
    if not rows:
        raise ValueError("No sealed public records match the offline request")
    # Verify the chosen batch's exact published bytes before importing the offline reader.
    artifacts = []
    for row in rows:
        receipt_path = args.run / f"{row['id']}__{row['method']}.json"
        pred_path = receipt_path.with_suffix(".npz")
        if row["verification"] == "NO_QUALIFIED_ENDPOINT":
            continue
        if (row["verification"] != "PASS" or _hash(receipt_path) != row["receipt_sha256"]
                or _hash(pred_path) != row["array_sha256"]):
            raise ValueError(f"Public seal changed for {row['id']} / {row['method']}")
        artifacts.append((row, pred_path))

    from offline_track3 import ScoringContext, load_offline

    score_context = ScoringContext(online=context, fresh_offline=args.fresh_offline)
    loaded = {}
    scores = []
    for row, pred_path in artifacts:
        key = row["id"]
        with np.load(pred_path, allow_pickle=False) as arrays:
            material = arrays["material"].reshape(-1)
        case = _loaded_case(key, context, int(round(np.sqrt(material.size))) if key in LARGE_IDS else None,
                            args.mode)
        stamp = (key, case.shape)
        if stamp not in loaded:
            reference_side = (args.side or run_side) if key in LARGE_IDS else None
            loaded[stamp] = load_offline(key, score_context, side=reference_side)
        official = loaded[stamp]
        if key in FRESH_IDS:
            for holdout in official.holdouts:
                assert not np.intersect1d(case.source_ids, holdout.source_ids).size
                assert not np.intersect1d(case.receiver_ids, holdout.receiver_ids).size
        l2 = None if official.material is None else relative(material, official.material.reshape(-1))
        scores.append(dict(id=key, method=row["method"], material_l2=l2,
                           holdouts=[_replay_holdout(case, material, holdout, args.heldout_solve_s)
                                     for holdout in official.holdouts]))
    no_scores = not scores
    return dict(status="NO_QUALIFIED_ENDPOINTS" if no_scores else "PASS",
                method_freeze_sha256=_hash(args.frozen),
                public_qualification_sha256=_hash(args.public_seal), scores=scores,
                offline_objects_read=[key for key, _ in loaded])


def compare_official_scores(replayed, official):
    with official.open(newline="", encoding="utf-8") as stream:
        prior = {(row["id"], row["method"]): row for row in csv.DictReader(stream)}
    deviations = {"material": [], "noisy": [], "clean": []}
    maximum_residual = 0.
    missing_splits = 0
    missing_official = []
    for result in replayed["scores"]:
        original = prior[result["id"], result["method"]]

        def compare(metric, field, value):
            recorded = original.get(field)
            if recorded is None or not recorded.strip():
                missing_official.append(dict(id=result["id"], method=result["method"], field=field))
            else:
                deviations[metric].append(abs(value - float(recorded)))

        if result["material_l2"] is not None:
            compare("material", "material_nrmse", result["material_l2"])
        for split in result["holdouts"]:
            if split["status"] != "PASS":
                missing_splits += 1
                continue
            kind = split["split"]
            compare("noisy", f"hold_{kind}", split["noisy_relative_field_error"])
            if split["clean_relative_field_error"] is not None:
                compare("clean", f"clean_{kind}", split["clean_relative_field_error"])
            maximum_residual = max(maximum_residual, split["max_original_relative_residual"])
    maxima = {metric: max(values, default=None) for metric, values in deviations.items()}
    above_tolerance = any(value is not None and value >= 1e-8 for value in maxima.values())
    status = "FAIL" if above_tolerance else "INCOMPLETE" if missing_splits or missing_official else "PASS"
    return dict(status=status, official_score_sha256=_hash(official),
                scores_checked={metric: len(values) for metric, values in deviations.items()},
                max_absolute_difference=maxima, max_holdout_state_residual=maximum_residual,
                unqualified_splits=missing_splits, missing_official_fields=missing_official)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--id", action="append", dest="case_ids")
    parser.add_argument("--arm", action="append", dest="arms")
    parser.add_argument("--mode", default="single")
    parser.add_argument("--side", type=int)
    parser.add_argument("--fresh-online", type=Path, default=InputContext().fresh_online)
    parser.add_argument("--fresh-offline", type=Path, default=InputContext().fresh_online.parent / "offline")
    parser.add_argument("--public-seal", type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--heldout-solve-s", type=float, default=60.)
    parser.add_argument("--official-scores", type=Path,
                        help="After the public seal, compare independent metrics with this main CSV")
    args = parser.parse_args()
    context = InputContext(fresh_online=args.fresh_online, mode=args.mode)
    if args.public_seal is not None:
        if args.frozen is None:
            parser.error("--public-seal requires --frozen")
        output = _heldout_after_public_seal(args, context)
        if args.official_scores is not None:
            output["official_comparison"] = compare_official_scores(output, args.official_scores)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        return int(output.get("official_comparison", {}).get("status") == "FAIL")
    run_path = args.run / "RUN.json"
    run = json.loads(run_path.read_text())
    if "finished" not in run:
        raise ValueError("The public batch is still in progress")
    manifest_sha256 = _hash(run_path)
    official_path = args.run / "ONLINE_SEAL.json"
    official = json.loads(official_path.read_text()) if official_path.is_file() else None
    if run["phase"] == "main" and official is None:
        raise ValueError("The formal batch has no fixed per-artifact seal")
    if official is not None and official["manifest_sha256"] != manifest_sha256:
        raise ValueError("The current run manifest does not match the online seal")
    records = []
    for file in sorted(args.run.glob("*.json")):
        incoming = json.loads(file.read_text())
        if not {"id", "method", "rows", "solves"}.issubset(incoming):
            continue
        if args.case_ids and incoming["id"] not in args.case_ids:
            continue
        if args.arms and incoming["method"] not in args.arms:
            continue
        try:
            result = audit_pair(file, context, args.side, args.mode)
            if official is not None:
                entries = official["artifact_sha256"]
                if entries[file.name] != result["receipt_sha256"]:
                    raise ValueError("The current receipt does not match the online seal")
                array_name = file.with_suffix(".npz").name
                if "array_sha256" in result and entries[array_name] != result["array_sha256"]:
                    raise ValueError("The current prediction does not match the online seal")
        except (AssertionError, KeyError, OSError, ValueError) as error:
            result = dict(id=incoming["id"], method=incoming["method"], verification="FAIL", detail=str(error))
        records.append(result)
        print(result["id"], result["method"], result["verification"], flush=True)
    if not records:
        raise ValueError("No matching sealed receipts")
    selected_ids = [key for key in run["object_ids"] if not args.case_ids or key in args.case_ids]
    selected_arms = [arm for arm in run["methods"] if not args.arms or arm in args.arms]
    expected = {(key, arm) for key in selected_ids for arm in selected_arms}
    observed = {(record["id"], record["method"]) for record in records}
    missing = sorted(expected - observed)
    statuses = [record["verification"] for record in records]
    guarded = audit_guarded_reads(run, context)
    output = dict(status="FAIL" if "FAIL" in statuses or guarded["status"] == "FAIL" else "PASS_WITH_MISSING_ENDPOINTS" if
                  missing or "NO_QUALIFIED_ENDPOINT" in statuses else "PASS",
                  missing=missing, run_manifest_sha256=manifest_sha256,
                  official_seal_sha256=None if official is None else _hash(official_path),
                  records=records, process_io=guarded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    return int(output["status"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
