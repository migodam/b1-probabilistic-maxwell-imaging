"""Score sealed Track 3 predictions using offline truth and independent ports."""
from __future__ import annotations

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from model import Acquisition, DiskPhysics
from run_track3 import ARMS, choose_initials, load_contract, save_json, save_npz

ROOT = Path(__file__).resolve().parent
DOMAINS = ("synthetic", "measured")
SELECTIONS = ("selected", "terminal", "equal_cpu", "equal_wall")
PREFIX_CLOCKS = ("cpu", "wall")
CONTRASTS = tuple(combinations(ARMS, 2))
METRICS = (
    "material_l2", "half_iou", "foreground_l2", "air_leakage", "train_residual",
    "holdout_residual", "holdout_rx_residual", "holdout_tx_residual", "recovered",
)
KEYS = ("domain", "case", "object_id", "family", "geometry", "source_count", "initial")
HOLDOUT = (
    "holdout_residual", "holdout_rx_residual", "holdout_tx_residual", "holdout_noisy_residual",
    "heldout_channels", "heldout_rx_channels", "heldout_tx_channels", "holdout_state_error",
)
COSTS = (
    "cpu_s", "wall_s", "initialization_wall_s", "initialization_excluding_rec_setup_wall_s",
    "audit_wall_s", "span_wall_s", "rec_setup_cpu_s", "rec_setup_wall_s",
    "rec_projection_calls", "rec_projection_cpu_s", "rec_projection_wall_s",
    *(f"rec_{cost}_mf{mf}" for cost in ("calls", "cpu_s", "wall_s") for mf in (3, 5, 10)),
    "physical_LU", "physical_RHS", "green_transforms", "material_readouts",
    "material_evaluations", "material_inner_steps",
)
SCORE_COLUMNS = (*KEYS, "arm", "selection", "status", "checkpoint", "steps", "mf",
                 "audited", "offline_terminal_audit", "audited_at_cpu_s", "audited_at_wall_s",
                 "common_cpu_limit_s", "common_wall_limit_s", "physical_objective", "physical_state_error",
                 "aux_reciprocity", "aux_constitutive_relative_l2",
                 "material_l2", "half_iou", "foreground_l2", "inside_l2", "air_leakage",
                 "material_peak", "recovered", "train_residual", *HOLDOUT, *COSTS)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs_for_domain(runs, domain):
    directory = runs / domain
    return {
        p.relative_to(runs).as_posix(): p
        for pattern in ("*.npz", "*.failure.json") for p in directory.glob(pattern)
    }


def check_seal(runs, domains, seal):
    if seal is None or not seal.is_file():
        raise ValueError("Official offline scoring requires --seal with a frozen run-file hash manifest.")
    document = json.loads(seal.read_text())
    declared = document.get("files")
    if not isinstance(declared, dict) or not document.get("sealed_utc"):
        raise ValueError("Seal must contain sealed_utc and files mapping run-relative paths to SHA-256.")
    for domain in domains:
        actual = inputs_for_domain(runs, domain)
        expected = {name: expected_hash for name, expected_hash in declared.items()
                    if name.split("/", 1)[0] == domain}
        if actual.keys() != expected.keys():
            raise ValueError(f"Run inventory differs from seal for {domain}: "
                             f"added={sorted(actual.keys()-expected.keys())}, "
                             f"missing={sorted(expected.keys()-actual.keys())}")
        for name, path in actual.items():
            if digest(path) != expected[name]:
                raise ValueError(f"Prediction changed after sealing: {name}")
    for name, expected_hash in document.get("solver_sources", {}).items():
        source = (ROOT / name).resolve()
        if not source.is_relative_to(ROOT) or digest(source) != expected_hash:
            raise ValueError(f"Solver or experiment contract changed after sealing: {name}")
    return {"sealed_utc": document["sealed_utc"], "seal_sha256": digest(seal)}


def norms_ratio(error, target):
    return float(np.linalg.norm(error) / max(np.linalg.norm(target), 1e-300))


def material_scores(m, truth, contract):
    scores = {"material_peak": float(np.max(m))}
    if truth is None:
        return scores
    peak = float(np.max(truth))
    if peak <= 0:
        raise ValueError("Synthetic truth must contain a positive material contrast.")
    d = m - truth
    reference = truth >= 0.5 * peak
    recovered = m >= 0.5 * peak
    foreground = truth > 0.1 * peak
    material_l2 = norms_ratio(d, truth)
    half_iou = float(np.count_nonzero(reference & recovered) / np.count_nonzero(reference | recovered))
    scores.update(
        material_l2=material_l2, half_iou=half_iou,
        foreground_l2=norms_ratio(d[foreground], truth[foreground]),
        inside_l2=norms_ratio(d[truth > 0], truth),
        air_leakage=norms_ratio(m[truth == 0], truth),
        recovered=int(material_l2 <= contract["synthetic_recovery_max_relative_l2"]
                      and half_iou >= contract["synthetic_recovery_min_iou"]),
    )
    return scores


def heldout_predictions(physics, material, E, S):
    J = physics.current(material, E)
    defect = norms_ratio(J - material[:, None] * (E + physics.apply(J)), J)
    prediction = S @ J
    if defect > 1e-8 or not np.isfinite(prediction).all():
        raise FloatingPointError(f"Offline held-out physical state failed: {defect:.4g}")
    return prediction, defect


def mask_residual(prediction, Y, mask):
    return norms_ratio(prediction[mask] - Y[mask], Y[mask]) if mask.any() else None


def holdout_scores(prediction, defect, offline, domain):
    Y, mask = offline["Y"], offline["mask"]
    scores = dict(holdout_residual=mask_residual(prediction, Y, mask),
                  heldout_channels=int(mask.sum()), holdout_state_error=defect)
    if domain == "synthetic":
        if "Y_noisy" in offline:
            scores["holdout_noisy_residual"] = mask_residual(prediction, offline["Y_noisy"], mask)
    else:
        for split in ("rx", "tx"):
            split_mask = offline[f"mask_{split}"]
            scores[f"holdout_{split}_residual"] = mask_residual(prediction, Y, split_mask)
            scores[f"heldout_{split}_channels"] = int(split_mask.sum())
    return scores


def acquisition_files(domain, case):
    directory = ROOT / "data" / domain
    return directory / "train" / f"{case}.npz", directory / "eval" / f"{case}.npz"


def read_run(path, domain, case, initial, arm, grid_size):
    with np.load(path, allow_pickle=False) as file:
        r = json.loads(str(file["receipt"]))
        trace, terminal, chosen = (file[key] for key in ("materials", "material_final", "material"))
    identity = (r.get("domain"), r.get("case"), r["initial"], r["arm"])
    if identity != (domain, case, initial, arm):
        raise ValueError(f"Unexpected receipt identity {identity} in {path}")
    docs = r["traces"]
    if (trace.shape != (len(docs), grid_size) or len(docs) == 0 or terminal.shape != (grid_size,)
            or not np.isfinite(trace).all() or not np.isfinite(terminal).all()):
        raise ValueError(f"Invalid sealed material trajectory: {path}")
    if r["winner"] != min(range(len(docs)), key=lambda i: docs[i]["physical_objective"]):
        raise ValueError(f"Sealed selected checkpoint violates original audit rule in {path}")
    if not np.array_equal(chosen, trace[r["winner"]]):
        raise ValueError(f"Sealed selected material does not match its paid checkpoint in {path}")
    for clock in PREFIX_CLOCKS:
        times = np.array([v[f"audited_at_{clock}_s"] for v in docs])
        if not np.isfinite(times).all() or np.any(np.diff(times) < 0) or times[-1] > r[f"{clock}_s"]:
            raise ValueError(f"Sealed {clock} times are outside the original run bounds in {path}")
    return r, trace, terminal


def costs_for(receipt):
    rec = receipt["reciprocity"] or {}
    rec_wall = rec.get("setup_wall_s", 0.0)
    result = {
        "cpu_s": receipt["cpu_s"], "wall_s": receipt["wall_s"],
        "initialization_wall_s": receipt["initialization_wall_s"],
        "initialization_excluding_rec_setup_wall_s": receipt["initialization_wall_s"] - rec_wall,
        "audit_wall_s": receipt["audit_wall_s"], "span_wall_s": receipt["span_wall_s"],
        "rec_setup_cpu_s": rec.get("setup_cpu_s", 0.0), "rec_setup_wall_s": rec_wall,
    }
    for field, key in (("calls", "calls_by_mf"), ("wall_s", "wall_s_by_mf"), ("cpu_s", "cpu_s_by_mf")):
        by_stage = rec.get(key, {})
        total_name = f"rec_projection_{field}"
        result[total_name] = sum(by_stage.values())
        for mf in (3, 5, 10):
            result[f"rec_{field}_mf{mf}"] = by_stage.get(str(mf), 0)
    for k in ("physical_LU", "physical_RHS", "green_transforms", "material_readouts",
              "material_evaluations", "material_inner_steps"):
        result[k] = receipt["counts"].get(k, 0)
    return result


def audit_columns(trace, index):
    return {
        "checkpoint": index, "audited": True, "offline_terminal_audit": False,
        "steps": trace["step"], "mf": trace["mf"],
        "train_residual": trace["physical_training_relative_l2"],
        **{key: trace[key] for key in (
            "physical_objective", "physical_state_error", "aux_reciprocity",
            "aux_constitutive_relative_l2", "audited_at_cpu_s", "audited_at_wall_s",
        )},
    }


def score_run(receipt, trace_materials, terminal, limits, common, physics, training, offline,
              contract, out):
    traces = receipt["traces"]
    truth = offline.get("truth")
    costs = costs_for(receipt)
    run_attributes = {**common, "arm": receipt["arm"], "status": receipt["status"],
                      **limits, **costs}
    trajectory = [
        {**run_attributes, **audit_columns(trace, i), **material_scores(material, truth, contract),
         "selection": "checkpoint", "is_selected": int(i == receipt["winner"])}
        for i, (trace, material) in enumerate(zip(traces, trace_materials, strict=True))
    ]
    winner = receipt["winner"]
    last = len(traces) - 1
    same_terminal = traces[last]["step"] == receipt["steps"] and np.array_equal(trace_materials[last], terminal)
    selected = [("selected", winner), ("terminal", last if same_terminal else None)]
    for clock in PREFIX_CLOCKS:
        limit = limits[f"common_{clock}_limit_s"]
        if limit is not None:
            allowed = [i for i, trace in enumerate(traces) if trace[f"audited_at_{clock}_s"] <= limit]
            earliest_best = min(allowed, key=lambda i: traces[i]["physical_objective"])
            selected.append((f"equal_{clock}", earliest_best))
    E, S = offline["E"], offline["S"]
    scored = {}
    rows = []
    for selection, index in selected:
        if index not in scored:
            material = trace_materials[index] if index is not None else terminal
            if index is None:
                objective, resid, defect, _ = physics.physical_audit(material, training)
                row = {
                    **run_attributes, **material_scores(material, truth, contract),
                    "steps": receipt["steps"], "mf": receipt["stages"][-1]["mf"], "audited": False,
                    "offline_terminal_audit": True, "train_residual": resid,
                    "physical_objective": objective, "physical_state_error": defect,
                }
            else:
                row = trajectory[index]
            prediction, defect = heldout_predictions(physics, material, E, S)
            scored[index] = row | holdout_scores(prediction, defect, offline, common["domain"])
            if index == winner and common["domain"] == "measured":
                name = f"{common['case']}__{common['initial']}__{receipt['arm']}"
                path = out / "measured_selected" / f"{name}.npz"
                save_npz(path, Y_pred=prediction, material=material, case=np.array(common["case"]),
                         arm=np.array(receipt["arm"]), checkpoint=np.array(winner),
                         **{k: offline[k] for k in ("mask", "mask_rx", "mask_tx", "source_ids", "receiver_ids")})
        rows.append(scored[index] | {"selection": selection})
    return rows, trajectory


def checked_eval(path, domain):
    keys = ("E", "S", "Y", "mask")
    with np.load(path, allow_pickle=False) as f:
        if domain == "synthetic":
            keys += ("truth",) + tuple(k for k in ("train_clean", "Y_noisy") if k in f.files)
        else:
            keys += ("mask_rx", "mask_tx", "source_ids", "receiver_ids")
        d = {key: f[key] for key in keys}
    if (d["Y"].shape != (d["S"].shape[0], d["E"].shape[1])
            or d["mask"].shape != d["Y"].shape or d["mask"].dtype != bool):
        raise ValueError(f"Leave-out observation dimensions or mask are invalid in {path}")
    if domain == "measured":
        if (np.any(d["mask_rx"] & d["mask_tx"])
                or not np.array_equal(d["mask"], d["mask_rx"] | d["mask_tx"])):
            raise ValueError(f"Malformed real-port split in {path}")
    return d


def compute_floor(physics, training, offline):
    truth = offline["truth"]
    pred_train, train_defect = heldout_predictions(physics, truth, training.B, training.S)
    pred_eval, eval_defect = heldout_predictions(physics, truth, offline["E"], offline["S"])
    return {
        "coarse_truth_train_clean_residual": mask_residual(pred_train, offline["train_clean"], training.mask),
        "coarse_truth_train_observed_residual": mask_residual(pred_train, training.Y, training.mask),
        "coarse_truth_holdout_clean_residual": mask_residual(pred_eval, offline["Y"], offline["mask"]),
        "coarse_truth_train_state_error": train_defect, "coarse_truth_holdout_state_error": eval_defect,
    }


def common_prefix(receipts, clock):
    if len(receipts) != len(ARMS):
        return None
    limit = min(r[f"{clock}_s"] for r in receipts)
    if any(r["traces"][0][f"audited_at_{clock}_s"] > limit for r in receipts):
        return None
    return limit


def score_case(job):
    domain, case, initials, run_dir, out, contract, families, floor_enabled = job
    started, cpu_started = perf_counter(), process_time()
    train_path, eval_path = acquisition_files(domain, case)
    training = Acquisition.training(train_path)
    with np.load(train_path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
    object_id = meta["object_id"]
    common = dict(domain=domain, case=case, object_id=object_id, family=families.get(object_id, object_id),
                  geometry=meta["geometry"], source_count=training.B.shape[1], eps=meta.get("eps"))
    offline = None
    physics = None
    rows, trajectory, status = [], [], []
    if domain == "measured":
        (out / "measured_selected").mkdir(parents=True, exist_ok=True)
    for initial in initials:
        attributes = common | {"initial": initial}
        valid = []
        for arm in ARMS:
            stem = f"{case}__{initial}__{arm}"
            run = run_dir / domain / f"{stem}.npz"
            failure = run_dir / domain / f"{stem}.failure.json"
            state = attributes | {"arm": arm, "retained_failure": int(failure.exists())}
            if run.is_file():
                receipt, materials, terminal = read_run(run, domain, case, initial, arm, training.B.shape[0])
                last_audit = receipt["traces"][-1]
                state.update(status=receipt["status"], steps=receipt["steps"],
                             last_paid_step=last_audit["step"],
                             last_paid_cpu_s=last_audit["audited_at_cpu_s"],
                             last_paid_wall_s=last_audit["audited_at_wall_s"], **costs_for(receipt))
                valid.append((receipt, materials, terminal))
            elif failure.is_file():
                fail = json.loads(failure.read_text())
                state.update(status="FAILED", wall_s=fail.get("wall_s"), cpu_s=fail.get("cpu_s"),
                             failure_receipt=str(failure.relative_to(run_dir)),
                             failure_summary=fail.get("traceback", "").strip().split("\n")[-1])
            else:
                state["status"] = "NOT_RUN"
            status.append(state)
        if not valid:
            continue
        if offline is None:
            offline = checked_eval(eval_path, domain)
            physics = DiskPhysics(training.shape, training.kdx, contract)
        receipts = [v[0] for v in valid]
        limits = {f"common_{clock}_limit_s": common_prefix(receipts, clock) for clock in PREFIX_CLOCKS}
        for receipt, materials, terminal in valid:
            selected_rows, checkpoint_rows = score_run(receipt, materials, terminal, limits, attributes,
                                                        physics, training, offline, contract, out)
            rows.extend(selected_rows)
            trajectory.extend(checkpoint_rows)
    floor = (common | compute_floor(physics, training, offline)
             if floor_enabled and domain == "synthetic" and physics is not None else None)
    scoring_cost = {"domain": domain, "case": case, "scorer_wall_s": perf_counter() - started,
                    "scorer_cpu_s": process_time() - cpu_started}
    return rows, trajectory, status, floor, scoring_cost


def pair_rows(rows):
    cells = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in (*KEYS, "selection"))
        cells[key][row["arm"]] = row
    result = []
    for key, arms in cells.items():
        for a, b in CONTRASTS:
            if not {a, b} <= arms.keys():
                continue
            x, y = arms[a], arms[b]
            row = dict(zip((*KEYS, "selection"), key, strict=True))
            row.update(arm_a=a, arm_b=b, contrast=f"{b}-{a}", eps=y["eps"],
                       pair_has_all_arms=int(len(arms) == len(ARMS)),
                       reference_status=x["status"], candidate_status=y["status"],
                       reference_steps=x["steps"], candidate_steps=y["steps"],
                       common_cpu_limit_s=x["common_cpu_limit_s"], common_wall_limit_s=x["common_wall_limit_s"])
            for metric in (*METRICS, *COSTS):
                if x.get(metric) is not None and y.get(metric) is not None:
                    row[f"delta_{metric}"] = y[metric] - x[metric]
            row["cpu_s_ratio"] = y["cpu_s"] / x["cpu_s"]
            row["wall_s_ratio"] = y["wall_s"] / x["wall_s"]
            result.append(row)
    return result


def aggregate_pairs(pairs):
    groups = defaultdict(list)
    for row in pairs:
        domain, initial = row["domain"], row["initial"]
        subset = "zero_initial" if initial == "zero" else "nonzero_initial"
        stratum = (domain, row["selection"], row["contrast"], subset)
        descriptors = [("all", "", ""), ("geometry", row["geometry"], "")]
        if domain == "synthetic":
            descriptors += [("source_count", "", row["source_count"]),
                            ("geometry_source_count", row["geometry"], row["source_count"])]
        for descriptor in descriptors:
            groups[stratum + descriptor].append(row)
    estimate, leave_out = [], []
    for stratum, rows in sorted(groups.items()):
        labels = dict(zip(("domain", "selection", "contrast", "subset",
                           "grouping", "geometry", "source_count"), stratum, strict=True))
        for metric in (*(f"delta_{m}" for m in METRICS), "cpu_s_ratio", "wall_s_ratio",
                       "delta_rec_projection_cpu_s", "delta_rec_setup_cpu_s"):
            eligible = [(r["family"], r[metric]) for r in rows if r.get(metric) is not None]
            if not eligible:
                continue
            family_values = defaultdict(list)
            for family, value in eligible:
                family_values[family].append(value)
            family_order = sorted(family_values)
            family_means = np.asarray([np.mean(family_values[f]) for f in family_order])
            n = len(family_order)
            avg = float(np.mean(family_means))
            numbers = {"pair_count": len(eligible), "families": n, "effect_mean": avg,
                       "effect_median_family": float(np.median(family_means))}
            if n > 1:
                rng = np.random.default_rng(20261129071)
                samples = rng.choice(family_means, (4000, n), replace=True).mean(axis=1)
                lo, hi = (float(q) for q in np.quantile(samples, (0.025, 0.975)))
                loo = (family_means.sum() - family_means) / (n - 1)
                numbers.update(bootstrap_95_low=lo, bootstrap_95_high=hi,
                               leave_one_out_min=float(loo.min()), leave_one_out_max=float(loo.max()))
                for family, value in zip(family_order, loo, strict=True):
                    leave_out.append(labels | {"metric": metric, "excluded_family": family,
                                               "family_count_remaining": n - 1, "effect_mean": float(value)})
            estimate.append(labels | {"metric": metric} | numbers)
    return estimate, leave_out


def basin_summary(rows, status, contract):
    planned = defaultdict(set)
    for s in status:
        if s["domain"] == "synthetic":
            planned[s["case"]].add(s["initial"])
    by_cell = defaultdict(dict)
    for row in rows:
        if planned[row["case"]] == set(contract["basin_initials"]):
            by_cell[(row["case"], row["selection"], row["arm"])][row["initial"]] = row
    cell_rows = []
    for case in sorted(k for k, v in planned.items() if v == set(contract["basin_initials"])):
        attr = next(s for s in status if s["domain"] == "synthetic" and s["case"] == case)
        for selection in SELECTIONS:
            arm_summaries = {}
            for arm in ARMS:
                found = by_cell.get((case, selection, arm), {})
                details = {k: attr[k] for k in KEYS if k != "initial"}
                details.update(eps=attr["eps"], selection=selection, arm=arm, expected_initial_count=5,
                               scored_initial_count=len(found),
                               recovery_count=sum(s["recovered"] for s in found.values()),
                               all_five_scored=int(len(found) == 5),
                               all_five_recovered=int(len(found) == 5 and all(s["recovered"] for s in found.values())))
                for name in contract["basin_initials"]:
                    hit = found.get(name)
                    details[f"{name}_recovered"] = hit["recovered"] if hit else None
                    details[f"{name}_material_l2"] = hit["material_l2"] if hit else None
                for metric in ("material_l2", "half_iou", "foreground_l2", "air_leakage", "holdout_residual"):
                    values = [s[metric] for s in found.values()]
                    if values:
                        details[f"min_{metric}"] = min(values)
                        details[f"max_{metric}"] = max(values)
                arm_summaries[arm] = details
            ref = arm_summaries["B1"]
            for details in arm_summaries.values():
                if details["all_five_scored"] and ref["all_five_scored"]:
                    details["delta_recovery_count_vs_B1"] = details["recovery_count"] - ref["recovery_count"]
                    for metric in ("material_l2", "half_iou", "foreground_l2", "air_leakage", "holdout_residual"):
                        for extent in ("min", "max"):
                            key = f"{extent}_{metric}"
                            details[f"delta_{key}_vs_B1"] = details[key] - ref[key]
                cell_rows.append(details)
    return cell_rows


def timing_summary(status):
    groups = defaultdict(list)
    for row in status:
        source = row["source_count"] if row["domain"] == "synthetic" else ""
        groups[(row["domain"], source, row["arm"])].append(row)
    results = []
    for (domain, source, arm), rows in sorted(groups.items()):
        valid = [row for row in rows if row["status"] not in ("FAILED", "NOT_RUN")]
        summary = dict(domain=domain, source_count=source, arm=arm, planned_runs=len(rows),
                       scored_runs=len(valid), **{f"n_{s}": sum(r["status"] == s for r in rows)
                                                  for s in ("wall_budget", "fixed_update_budget", "FAILED", "NOT_RUN")})
        for metric in COSTS:
            values = [r[metric] for r in valid if r.get(metric) is not None]
            if values:
                summary[f"median_{metric}"] = float(np.median(values))
                summary[f"max_{metric}"] = float(np.max(values))
        results.append(summary)
    return results


def write_rows(path, rows, columns):
    fields = list(dict.fromkeys([*columns, *(k for row in rows for k in row)]))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def jobs_for_domain(domain, runs, out, contract, families, preview, floor):
    observed = {}
    if preview:
        for file in inputs_for_domain(runs, domain):
            stem = Path(file).name.removesuffix(".failure.json").removesuffix(".npz")
            case, initial, _ = stem.rsplit("__", 2)
            observed.setdefault(case, set()).add(initial)
    else:
        for path in sorted((ROOT / "data" / domain / "train").glob("*.npz")):
            observed[path.stem] = choose_initials(domain, path.stem, "all", contract)
        for file in inputs_for_domain(runs, domain):
            stem = Path(file).name.removesuffix(".failure.json").removesuffix(".npz")
            case, initial, arm = stem.rsplit("__", 2)
            if initial not in observed.get(case, []) or arm not in ARMS:
                raise ValueError(f"Sealed output does not belong to the frozen design: {file}")
    return [(domain, case, sorted(initials), runs, out, contract, families, floor)
            for case, initials in sorted(observed.items())]


def synthetic_families():
    # Family and grouping information is read only after checking the run seal.
    path = ROOT / "data" / "synthetic" / "verification.json"
    check = json.loads(path.read_text())
    receipt = path.parent / "attempts" / check["generation_receipt"]
    rows = json.loads(receipt.read_text())["materials"]
    return {"austria": "Austria", **{r["material_id"]: r["family"] for r in rows if r["material_group"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=(*DOMAINS, "all"), default="all")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "scores")
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--preview", action="store_true", help="Explicit smoke-only offline scoring")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--only", default="", help="Restrict to frozen observation IDs containing this string")
    parser.add_argument("--synthetic-floor", action="store_true",
                        help="Also forward score the downsampled truth as reference, external to all arms")
    args = parser.parse_args()
    started = perf_counter()
    runs, out = args.runs.resolve(), args.out.resolve()
    domains = DOMAINS if args.domain == "all" else (args.domain,)
    if out == runs or out.is_relative_to(runs):
        parser.error("Score directory must be outside the sealed run directory")
    if args.preview:
        if not runs.name.startswith("smoke") or not out.name.startswith("smoke") or args.seal:
            parser.error("--preview requires smoke-labeled --runs and --out and no --seal")
        seal_info = {"preview": True}
    else:
        seal_info = check_seal(runs, domains, args.seal)
    contract = load_contract()
    families = synthetic_families() if "synthetic" in domains else {}
    jobs = [job for domain in domains for job in jobs_for_domain(
        domain, runs, out, contract, families, args.preview, args.synthetic_floor)]
    if args.only:
        jobs = [job for job in jobs if args.only in job[1]]
    if not jobs:
        parser.error("No selected acquisitions")
    out.mkdir(parents=True, exist_ok=True)

    rows, checkpoints, status, floors, costs = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for selected, trajectory, states, floor, cost in pool.map(score_case, jobs, chunksize=1):
            rows.extend(selected)
            checkpoints.extend(trajectory)
            status.extend(states)
            costs.append(cost)
            if floor:
                floors.append(floor)
    pairs = pair_rows(rows)
    aggregate, leave_out = aggregate_pairs(pairs)
    basin = basin_summary(rows, status, contract)
    timing = timing_summary(status)
    for name, records, columns in (
        ("scores", rows, SCORE_COLUMNS),
        ("checkpoints", checkpoints, (*SCORE_COLUMNS, "is_selected")),
        ("pairs", pairs, (*KEYS, "selection", "contrast", "arm_a", "arm_b")),
        ("aggregate", aggregate, ("domain", "selection", "contrast", "subset", "grouping", "metric")),
        ("leave_one_out", leave_out, ("domain", "selection", "contrast", "subset", "grouping", "metric")),
        ("basin", basin, ("case", "object_id", "family", "geometry", "source_count", "selection", "arm")),
        ("status", status, (*KEYS, "arm", "status", "steps", *COSTS)),
        ("timing", timing, ("domain", "source_count", "arm", "planned_runs", "scored_runs")),
        ("scoring_costs", costs, ("domain", "case", "scorer_wall_s", "scorer_cpu_s")),
    ):
        write_rows(out / f"{name}.csv", records, columns)
    if args.synthetic_floor:
        write_rows(out / "coarse_truth_reference.csv", floors, KEYS)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(), **seal_info,
        "domains": list(domains), "reported_checkpoints": len(checkpoints),
        "score_rows_by_selection": dict(Counter(r["selection"] for r in rows)),
        "run_status": {d: dict(Counter(r["status"] for r in status if r["domain"] == d)) for d in domains},
        "planned_run_count": len(status), "sealed_prediction_count": sum(r["selection"] == "selected" for r in rows),
        "scored_acquisition_counts": {
            d: len({r["case"] for r in rows if r["domain"] == d}) for d in domains},
        "offline_terminal_audits": sum(bool(r["offline_terminal_audit"]) for r in rows),
        "pair_counts_by_selection": dict(Counter(p["selection"] for p in pairs)),
        **{f"acquisition_initial_cells_missing_four_way_equal_{clock}": len({
            (s["domain"], s["case"], s["initial"]) for s in status}) - sum(
                q == 4 for q in Counter((r["domain"], r["case"], r["initial"])
                                        for r in rows if r["selection"] == f"equal_{clock}").values())
           for clock in PREFIX_CLOCKS},
        "workers": args.workers, "threads_per_worker": 1, "scorer_wall_s": perf_counter() - started,
        "total_case_scoring_cpu_s": sum(c["scorer_cpu_s"] for c in costs),
        "notes": {
            "selected": "Original sealed arm winner. Earliest audit with minimum training physical objective.",
            "terminal": "Sealed final material. After-budget audits of unaudited terminal states are diagnostic only.",
            "equal_cpu": "Primary runtime comparison. Minimum objective among original completed audits at or below shortest total CPU time across all four arms. If an arm has no eligible audit, this cell is absent from the four-way prefix.",
            "equal_wall": "Sensitivity to elapsed wall time and shared host load. Same paid-audit rule on the wall clock.",
            "holdout_residual": "Complex Frobenius error over actual held-out mask divided by target norm on the same mask. Measured source and receiver splits separately normalized. Synthetic primary evaluation uses the clean fine-grid field.",
            "material_l2": "Contrast L2 error divided by truth contrast L2. Foreground uses true contrast > 10% peak and its own truth norm. Air leakage is predicted contrast L2 on true-zero pixels divided by full truth norm.",
            "half_iou": "Both truth and estimate use >= half the truth peak, following the existing SRAP scorer.",
            "pair_effect": "Candidate minus reference. Runtime ratios are candidate/reference on complete runs.",
            "cluster_inference": "Average paired effects within family, then average family means. Percentile bootstrap resamples independent families, 4000 draws, PCG64 seed 20261129071. Leave-one-family-out is omitted with a single family.",
            "cost": "Original solve CPU and wall include setup. Initialization excluding reciprocal projector setup is reported separately; projection cost by phase and source count excludes projector setup. Offline scoring uses a separate ledger.",
            "measured_selected": "Local standalone predicted complex arrays and scoring masks only. Measured target fields stay in the source acquisition packages.",
        },
    }
    save_json(out / "score_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
