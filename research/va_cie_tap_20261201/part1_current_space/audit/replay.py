"""Replay paid original-frequency candidates from saved currents and public train-only arrays."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
from time import perf_counter, process_time

# Set before importing NumPy/SciPy; distribute different observations across processes.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy import fft

ROOT = Path(__file__).resolve().parents[1]
FOUR = ("hard_cie", "vl_hard_cie", "soft_cie", "vl_soft_cie")
EIGHT = FOUR + ("nie_common", "nie_native", "som", "csi")


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, row):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def load_input(inputs, entry):
    base = inputs / entry["bundle"]
    meta = read_json(base / "manifest.json")["observations"][entry["id"]]
    oid = meta.get("stored_as", entry["id"])
    with np.load(base / "observations" / f"{oid}.npz") as src:
        B, mask, y = src["B"].astype(np.complex128), src["mask"].astype(bool), src["Y"]
    with np.load(base / "operators" / (meta["operator_id"] + ".npz")) as op:
        S, lag = op["S"].astype(np.complex128), op["kernel0"].astype(np.complex128)
        shape = tuple(int(a) for a in op["shape"])
    assert mask.sum() == entry["channels"] and mask.shape == y.shape
    assert np.prod(shape) == B.shape[0] == S.shape[1]
    assert all(p >= 2 * n - 1 for p, n in zip(lag.shape, shape))
    return (B, S, mask, np.where(mask, y, 0).astype(np.complex128), shape,
            fft.fft2(lag), (meta["lower"], meta["upper"]))


def prior(materials, shape):
    grid = materials.reshape((len(materials), *shape))
    edges = np.concatenate([np.diff(grid, axis=d).reshape(len(grid), -1) for d in (1, 2)], axis=1) / 19.5
    squared = edges**2
    return 1e-4 * np.mean(squared + np.sqrt(squared + .01**2) - .01, axis=1)


def norms(a, axis):
    return np.sqrt(np.sum(a.real**2 + a.imag**2, axis=axis))


def replay_block(currents, material, case):
    B, S, mask, Y, shape, spectrum, _ = case
    k, n, sources = currents.shape
    batch = np.ascontiguousarray(currents.transpose(0, 2, 1)).reshape(k, sources, *shape)
    freq = fft.fft2(batch, s=spectrum.shape, axes=(-2, -1), workers=1)
    field = fft.ifft2(freq * spectrum, axes=(-2, -1), workers=1)[..., :shape[0], :shape[1]]
    scattered = field.reshape(k, sources, n).transpose(0, 2, 1)
    rhs = material[..., None] * B
    residual = currents - material[..., None] * scattered - rhs
    absolute, rhs_norms = norms(residual, 1), norms(rhs, 1)
    relative = absolute / np.where(rhs_norms > 0, rhs_norms, 1)
    # Independent GEMM of all currents in this block. Reinstate each source's actual train mask.
    matrix = np.ascontiguousarray(currents.transpose(1, 0, 2)).reshape(n, k * sources)
    port = (S @ matrix).reshape(S.shape[0], k, sources).transpose(1, 0, 2)
    port = np.where(mask, port, 0)
    y_norm = float(norms(Y, (0, 1))) or 1.
    train = norms(port - Y, (1, 2)) / y_norm
    physical_phi = .5 * train**2 + prior(material, shape)
    return absolute, relative, rhs_norms, port, train, physical_phi, y_norm


def first_min(phi, eligible):
    idx = np.flatnonzero(eligible & np.isfinite(phi))
    return int(idx[np.argmin(phi[idx])]) if len(idx) else None


def max_finite(arr):
    vals = np.asarray(arr)
    vals = vals[np.isfinite(vals)]
    return float(np.max(vals)) if len(vals) else None


def make_audit(entry, arm, config, case, receipt, four_cut, eight_cut):
    key = entry["id"]
    base = config.run_dir
    stem = f"{key}__{arm}"
    with np.load(base / "predictions" / f"{stem}.npz") as archive:
        arrays = {k: archive[k] for k in (
            "candidate_chi", "candidate_step", "candidate_stage", "candidate_wall_s",
            "candidate_state_source_absolute", "candidate_state_source_relative",
            "candidate_training_prediction", "candidate_qualified", "candidate_within_wall_budget", "material")}
    states = np.load(base / "states" / f"{stem}.npy", mmap_mode="r")
    m = np.asarray(arrays["candidate_chi"], np.float64)
    n_candidates, cells = m.shape
    B, _, _, _, _, spectrum, box = case
    n_sources = B.shape[1]
    assert states.shape == (n_candidates, cells, n_sources) and np.iscomplexobj(states)
    rows = receipt["audits"]
    steps = arrays["candidate_step"]
    online = np.array([a["online_wall_s"] for a in rows])
    qualified = arrays["candidate_qualified"]
    available = arrays["candidate_within_wall_budget"]
    reported_phi = np.array([np.nan if a["phi"] is None else a["phi"] for a in rows])
    reported_fit = np.array([np.nan if a["train_res"] is None else a["train_res"] for a in rows])
    checks = Counter()
    def require(name, passes):
        checks[name] += int(np.count_nonzero(~np.asarray(passes, dtype=bool)))
    require("receipt_identity", receipt["observation_id"] == key and receipt["arm"] == arm and receipt["status"] == "SEALED")
    require("row_order", np.arange(n_candidates) == [a["candidate_index"] for a in rows])
    require("steps_ascend", np.diff(steps) > 0)
    require("steps_match", steps == [a["step"] for a in rows])
    require("stage_match", arrays["candidate_stage"] == [a["stage"] for a in rows])
    require("qualified_match", qualified == [a["qualified"] for a in rows])
    require("available_match", available == [a["within_wall_budget"] for a in rows])
    require("time_monotone", np.diff(online) >= 0)
    initial = receipt["input_wall_s"] + (receipt["dose"]["wall_s"] if receipt["dose"] is not None else 0.)
    require("candidate_timestamps", np.isclose(online, initial + arrays["candidate_wall_s"], rtol=1e-12, atol=1e-9))
    require("audit_ends", np.isclose(arrays["candidate_wall_s"], [a["audit_started_wall_s"] + a["audit_wall_s"] for a in rows], rtol=1e-12, atol=1e-9))
    require("no_post_finish_candidate", online <= receipt["online_wall_s"] + 1e-9)
    require("end_to_end", abs(receipt["online_wall_s"] - initial - receipt["wall_s"]) <= 1e-9)
    require("receipt_sources", arrays["candidate_state_source_relative"].shape == (n_candidates, n_sources))
    require("finite_material", np.isfinite(m).all(axis=1))
    # A float32 box endpoint (e.g. .02) rounds before it is stored.
    typed_box = np.asarray(box, dtype=arrays["candidate_chi"].dtype).astype(np.float64)
    require("material_box", (m.min(axis=1) >= typed_box[0]) & (m.max(axis=1) <= typed_box[1]))
    precision = np.array([a["audit_precision"] for a in rows])
    assert set(precision) <= {"fp32", "fp64", "fp64_retry"}
    require("state_retained_native_precision",
            states.dtype.itemsize >= (8 if np.all(precision == "fp32") else 16))
    low_precision = precision == "fp32"
    rtol = np.where(low_precision, 5e-6, 1e-8)
    stored_source = arrays["candidate_state_source_relative"]
    # Include absolute (zero RHS) residuals; compute physical eligibility using original exact gate.
    state_absolute = np.empty((n_candidates, n_sources))
    state_relative, rhs_norms = np.empty_like(state_absolute), np.empty_like(state_absolute)
    fit, phi, port_shift = (np.empty(n_candidates) for _ in range(3))
    block = max(1, min(n_candidates, (32 * 1024**2) // (64 * spectrum.size * n_sources)))
    for start in range(0, n_candidates, block):
        portion = slice(start, min(start + block, n_candidates))
        J = np.asarray(states[portion], np.complex128)
        a, r, rhs, p, f, obj, yn = replay_block(J, m[portion], case)
        state_absolute[portion], state_relative[portion], rhs_norms[portion] = a, r, rhs
        fit[portion], phi[portion] = f, obj
        port_shift[portion] = norms(p - arrays["candidate_training_prediction"][portion], (1, 2)) / yn
    strict_ok_by_source = np.isfinite(state_absolute) & (state_absolute <= rhs_norms * rtol[:, None])
    strict_ok = strict_ok_by_source.all(axis=1) & np.isfinite(phi)
    saved_abs = arrays["candidate_state_source_absolute"]
    # Tolerance on reported precision gate uses the original RHS precision, not a relaxed residual cutoff.
    saved_gate = np.where(rhs_norms > 0, stored_source <= rtol[:, None], saved_abs == 0)
    require("logged_source_gate", np.all(saved_gate, axis=1)[qualified])
    logged_max = np.array([a["max_state_relres"] if a["max_state_relres"] is not None else np.inf for a in rows])
    require("receipt_max_source_norm", logged_max[qualified] == np.max(stored_source, axis=1)[qualified])
    require("replay_gate", strict_ok == qualified)
    # Verification tolerances apply to cross-library *agreement*, never to original per-source qualification.
    # Report actual deviations even when comparison passes. Objective scale uses a normalized data loss.
    diagnostic_tol = np.where(low_precision, 2e-5, 1e-11)
    require("port_agreement", (port_shift <= diagnostic_tol)[qualified])
    require("normalized_residual_agreement", (np.abs(fit - reported_fit) <= diagnostic_tol * np.maximum(1., fit))[qualified])
    require("objective_agreement", (np.abs(phi - reported_phi) <= diagnostic_tol * np.maximum(1., np.abs(phi)))[qualified])
    selections = {}
    policies = {"full": None}
    if arm in FOUR:
        policies["four_wall"] = four_cut
    if eight_cut is not None:
        policies["eight_wall"] = eight_cut
    for policy, cutoff in policies.items():
        before = available & (np.ones_like(available) if cutoff is None else online <= cutoff)
        native = first_min(reported_phi, before & qualified)
        replay = first_min(phi, before & qualified)
        strict = first_min(phi, before & strict_ok)
        gap = abs(float(phi[native] - phi[replay])) if native is not None and replay is not None else None
        near = (native != replay and gap is not None and
                gap <= max(diagnostic_tol[native], diagnostic_tol[replay]) * max(1., abs(phi[replay])))
        completed = np.flatnonzero(before)
        selections[policy] = dict(
            cutoff_s=cutoff, completed=len(completed), last_completed_step=int(steps[completed[-1]]) if len(completed) else None,
            qualified=int(np.count_nonzero(before & qualified)),
            logged_winner=native, logged_step=None if native is None else int(steps[native]),
            independent_winner_same_admission=replay, independent_winner_strict_gate=strict,
            independent_step_strict_gate=None if strict is None else int(steps[strict]), gap_replayed_phi=gap,
            different_within_cross_precision_tolerance=bool(near))
        if policy == "full":
            require("strict_first_min_in_receipt", native == receipt["best_index"])
            require("receipt_best_step", native is not None and int(steps[native]) == receipt["best_step"])
            require("sealed_material_is_winner", native is not None and np.array_equal(arrays["material"], arrays["candidate_chi"][native]))
            require("sealed_best_phi", native is not None and reported_phi[native] == receipt["phi"])
            require("sealed_train_res", native is not None and reported_fit[native] == receipt["train_res"])
    best = np.inf
    for i, row in enumerate(rows):
        incumbent = bool(qualified[i] and available[i] and reported_phi[i] < best)
        require("strict_incumbent_history", incumbent == row["incumbent"])
        if incumbent:
            best = reported_phi[i]
    summary = dict(
        arm=arm, candidates=n_candidates, sources=n_sources, candidate_sources=int(n_candidates * n_sources),
        precision_counts=dict(Counter(precision.tolist())), paid_wall_s=receipt["online_wall_s"],
        residual_gate_differences=int(np.count_nonzero(strict_ok != qualified)),
        qualified_with_source_over_gate=int(np.count_nonzero(qualified[:, None] & ~strict_ok_by_source)),
        maximum_independent_state_relative=max_finite(state_relative[qualified]),
        maximum_difference_source_relative=max_finite(abs(state_relative - stored_source)),
        maximum_difference_source_absolute=max_finite(abs(state_absolute - saved_abs)),
        maximum_normalized_port_difference=max_finite(port_shift[qualified]),
        maximum_absolute_phi_difference=max_finite(abs(phi[qualified] - reported_phi[qualified])),
        maximum_absolute_fit_difference=max_finite(abs(fit[qualified] - reported_fit[qualified])),
        failed_checks={k: v for k, v in checks.items() if v}, selections=selections)
    evidence = dict(
        step=steps, online_wall_s=online, state_source_absolute=state_absolute, state_source_relative=state_relative,
        rhs_norm=rhs_norms, strict_source_pass=strict_ok_by_source, stored_source_rel_delta=state_relative - stored_source,
        stored_source_abs_delta=state_absolute - saved_abs, training_res=fit, phi=phi, port_shift=port_shift,
        logged_phi=reported_phi, qualified=qualified, rtol=rtol, strict_qualified=strict_ok)
    return summary, evidence


def review(entry, config, arms):
    start, cpu = perf_counter(), process_time()
    key = entry["id"]
    receipts = {a:read_json(config.run_dir / "predictions" / f"{key}__{a}.json") for a in arms}
    four_cut = min(receipts[a]["online_wall_s"] for a in FOUR)
    eight_cut = min(r["online_wall_s"] for r in receipts.values()) if len(arms) == 8 else None
    case = load_input(config.inputs, entry)
    array_file = config.out / "objects" / f"{key}.npz"
    details, arrays = [], {}
    for arm, receipt in receipts.items():
        summary, evidence = make_audit(entry, arm, config, case, receipt, four_cut, eight_cut)
        arrays.update({f"{arm}__{name}": data for name, data in evidence.items()})
        details.append(summary)
    np.savez_compressed(array_file, **arrays)
    result = dict(observation_id=key, group=entry["group"], object_id=entry["object_id"], cases=details,
                  audit_wall_s=perf_counter()-start, audit_cpu_s=process_time()-cpu)
    save_json(array_file.with_suffix(".json"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, default=ROOT / "ROSTER.json")
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=("development", "production"), default="production")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    (args.out / "objects").mkdir(parents=True, exist_ok=True)
    roster = [o for o in read_json(args.roster)["observations"] if (o["group"] == "development") == (args.suite == "development")]
    if args.ids:
        chosen = set(args.ids)
        roster = [o for o in roster if o["id"] in chosen]
        if len(roster) != len(chosen):
            parser.error("Unknown observation in chosen suite")
    if not roster:
        parser.error("Empty roster")
    arms = FOUR if args.suite == "development" else EIGHT
    run_one = partial(review, config=args, arms=arms)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_one, roster))
    cases = [c for obs in records for c in obs["cases"]]
    failed, precision = Counter(), Counter()
    for c in cases:
        failed.update(c["failed_checks"])
        precision.update(c["precision_counts"])
    summary = dict(
        suite=args.suite, observations=len(records), subset=bool(args.ids), runs=len(cases), precision_counts=dict(precision),
        candidates=sum(c["candidates"] for c in cases), candidate_sources=sum(c["candidate_sources"] for c in cases),
        integrity_checks_failed=dict(failed), wall_s=perf_counter()-start,
        worker_cpu_s=sum(o["audit_cpu_s"] for o in records), workers=args.workers, recomputed_minima={},
        cross_library_tolerances=dict(fp32=2e-5, fp64=1e-11), source_relative_thresholds=dict(fp32=5e-6, fp64=1e-8))
    for k in ("maximum_independent_state_relative", "maximum_difference_source_relative",
              "maximum_difference_source_absolute", "maximum_normalized_port_difference",
              "maximum_absolute_fit_difference", "maximum_absolute_phi_difference"):
        summary[k] = max((c[k] for c in cases if c[k] is not None), default=None)
    for policy in ("full", "four_wall", "eight_wall"):
        results = [c["selections"][policy] for c in cases if policy in c["selections"]]
        if results:
            summary["recomputed_minima"][policy] = dict(
                runs=len(results), no_paid_candidate=sum(s["logged_winner"] is None for s in results),
                same_admission_disagreement=sum(s["logged_winner"] != s["independent_winner_same_admission"] for s in results),
                strict_gate_disagreement=sum(s["logged_winner"] != s["independent_winner_strict_gate"] for s in results),
                within_precision_disagreement=sum(s["different_within_cross_precision_tolerance"] for s in results))
    gross_rank_change = any(
        v["same_admission_disagreement"] > v["within_precision_disagreement"]
        for v in summary["recomputed_minima"].values())
    summary["substantive_same_admission_ranking_change"] = gross_rank_change
    save_json(args.out / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))
    return 1 if (failed or gross_rank_change) else 0


if __name__ == "__main__":
    raise SystemExit(main())
