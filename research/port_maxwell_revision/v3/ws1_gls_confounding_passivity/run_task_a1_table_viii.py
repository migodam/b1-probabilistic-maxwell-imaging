"""Task A.1 (P0-1): Fixed GLS, Covariance-Propagated Fixed GLS, and GLS+Fisher
on ALL 8 sealed Table VIII strong-nonlinearity conditions across ALL 4 backends,
comparing head-to-head against existing Immediate Joint, 7-state plug-in, and Oracle."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ws1_common import (
    P04_DIR, WS1_DIR, SOLVERS, atomic_npz, dump_json, make_coarse,
    read_npz, run_single_arm, score_arm, w2,
)

OUT_DIR = WS1_DIR / "reconstructions_t8"
NEW_METHODS = ("F2_fixed_gls", "F2_fixed_gls_covprop", "F2_gls_fisher")
BUDGET_180_METHODS = ("F2_fixed_gls", "F2_fixed_gls_covprop", "F2_gls_fisher", "Oracle")
PARENT_INDICES = (0, 1, 2, 3, 4)

_FIT = None
_ORACLE = None
_THREADS = None


def _init_worker():
    global _FIT, _ORACLE, _THREADS
    _THREADS = threadpool_limits(limits=1)
    _FIT = read_npz(P04_DIR / "data/fit_observations.npz")
    _ORACLE = read_npz(P04_DIR / "data/oracle_frontend.npz")
    w2.validate_observations(_FIT, 0)


def _worker(job):
    scenario, method, solver, iter_limit, wall_limit, tag = job
    npz_path = OUT_DIR / f"{tag}.npz"
    json_path = OUT_DIR / f"{tag}.json"
    if npz_path.is_file() and json_path.is_file():
        return tag, "cached", 0.0
    row, arrays = run_single_arm(
        _FIT, scenario, method, solver,
        wall_limit=wall_limit, iter_limit=iter_limit,
        oracle_data=_ORACLE if method == "Oracle" else None,
        checkpoint_iter=120 if iter_limit == 180 and solver == SOLVERS[0] else None,
    )
    row["tag"] = tag
    atomic_npz(npz_path, arrays)
    dump_json(json_path, row)
    return tag, f"{row['status']}/{row['stop_reason']}", row["wall_seconds"]


def summarize_table(rows, method_order, solver_order):
    summary = []
    for method in method_order:
        for solver in solver_order:
            sub = [r for r in rows if r["method"] == method and r["solver"] == solver]
            if not sub:
                continue
            parents = [r for r in sub if r["scenario_index"] in PARENT_INDICES]
            summary.append({
                "method": method,
                "solver": solver,
                "n_all8": len(sub),
                "n_parents5": len(parents),
                "parents5_mean_rel_l2": float(np.mean([r["material_l2_relative"] for r in parents])),
                "parents5_mean_iou": float(np.mean([r["support_iou"] for r in parents])),
                "parents5_mean_holdout_clean": float(np.mean([r["holdout_raw_increment_relative_clean"] for r in parents])),
                "parents5_mean_common_phys": float(np.mean([r["holdout_common_physics_raw_increment_relative_clean"] for r in parents])),
                "parents5_gate_pass": int(sum(bool(r["scientific_gate_success"]) for r in parents)),
                "all8_mean_rel_l2": float(np.mean([r["material_l2_relative"] for r in sub])),
                "all8_mean_iou": float(np.mean([r["support_iou"] for r in sub])),
                "all8_mean_holdout_clean": float(np.mean([r["holdout_raw_increment_relative_clean"] for r in sub])),
                "all8_median_holdout_clean": float(np.median([r["holdout_raw_increment_relative_clean"] for r in sub])),
                "all8_max_holdout_clean": float(np.max([r["holdout_raw_increment_relative_clean"] for r in sub])),
                "all8_gate_pass": int(sum(bool(r["scientific_gate_success"]) for r in sub)),
                "mean_wall_seconds": float(np.mean([r["wall_seconds"] for r in sub])),
            })
    return summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fit = read_npz(P04_DIR / "data/fit_observations.npz")
    held = read_npz(P04_DIR / "data/frequency_holdout.npz")
    offline = read_npz(P04_DIR / "data/offline_truth_and_circuit.npz")
    scenarios = [str(s) for s in fit["scenario_ids"]]

    # 1. Build 96 jobs for exact Table VIII contract (120 iter / 90s)
    jobs_120 = []
    for s_idx, s_name in enumerate(scenarios):
        for method in NEW_METHODS:
            for solver in SOLVERS:
                tag = f"{s_name}__{method}__{solver[:2]}__i120"
                jobs_120.append((s_idx, method, solver, 120, 90.0, tag))

    # 2. Build 32 jobs for DBIM-GN 180-iter / 90s check
    jobs_180 = []
    for s_idx, s_name in enumerate(scenarios):
        for method in BUDGET_180_METHODS:
            tag = f"{s_name}__{method}__S1__i180"
            jobs_180.append((s_idx, method, SOLVERS[0], 180, 90.0, tag))

    all_jobs = jobs_120 + jobs_180
    t0 = perf_counter()
    print(f"Launching {len(all_jobs)} Table VIII jobs ({len(jobs_120)} at 120-iter + {len(jobs_180)} DBIM at 180-iter)...", flush=True)
    with ProcessPoolExecutor(max_workers=5, initializer=_init_worker) as pool:
        futs = [pool.submit(_worker, j) for j in all_jobs]
        for k, fut in enumerate(as_completed(futs), start=1):
            tag, st, sec = fut.result()
            print(f"[{k:3d}/{len(all_jobs)}] {tag:52s} {st:25s} {sec:5.1f}s", flush=True)
    print(f"Online runs finished in {perf_counter()-t0:.1f}s. Scoring...", flush=True)

    # Score all new runs
    hold_models = {False: make_coarse(float(held["frequency_hz"]))}
    rows_120_new = []
    rows_180 = []
    with threadpool_limits(limits=1):
        for job in all_jobs:
            s_idx, method, solver, iter_limit, wall_limit, tag = job
            row = json.loads((OUT_DIR / f"{tag}.json").read_text())
            arrays = read_npz(OUT_DIR / f"{tag}.npz")
            score_arm(row, arrays, fit, held, offline, hold_models)
            row["arrays"] = str((OUT_DIR / f"{tag}.npz").relative_to(WS1_DIR))
            atomic_npz(OUT_DIR / f"{tag}.npz", arrays)
            dump_json(OUT_DIR / f"{tag}.json", row)
            if iter_limit == 120:
                rows_120_new.append(row)
            else:
                rows_180.append(row)

    # Load existing sealed Table VIII native rows (96 arms: F1_7state, F2_immediate_joint, Oracle)
    existing_all = json.loads((P04_DIR / "inverse_results.json").read_text())
    existing_native = [r for r in existing_all if r.get("initialization") == "native"]
    front_map = {
        "F1_TwoStage_7State": "F1_7state",
        "F2_Native_5Plus1_RawJoint": "F2_immediate_joint",
        "F3_Oracle_ExactPort": "Oracle",
    }
    rows_120_existing = []
    for r in existing_native:
        rc = dict(r)
        rc["method"] = front_map[r["front_end"]]
        rc["source"] = "sealed_p04_table_viii"
        rows_120_existing.append(rc)
    for r in rows_120_new:
        r["source"] = "ws1_new_120iter"

    combined_120 = rows_120_existing + rows_120_new
    method_order = (
        "F2_fixed_gls", "F2_fixed_gls_covprop", "F2_gls_fisher",
        "F2_immediate_joint", "F1_7state", "Oracle",
    )
    summary_120 = summarize_table(combined_120, method_order, SOLVERS)
    summary_180 = summarize_table(rows_180, BUDGET_180_METHODS, (SOLVERS[0],))

    # Write CSV
    csv_cols = [
        "scenario_index", "scenario_id", "material_id", "method", "front_end", "solver",
        "iteration_limit", "source", "status", "stop_reason", "outer_iterations",
        "selected_iteration", "wall_seconds", "cpu_seconds",
        "material_l2_relative", "material_real_l2_relative", "material_imag_l2_over_total_truth",
        "target_interior_l2_relative", "background_ghost_l2_over_total_truth",
        "support_iou", "raw_train_common_5plus1_nll", "raw_train_target_residual_relative",
        "raw_train_background5_residual_relative",
        "holdout_raw_increment_relative_clean", "holdout_raw_increment_relative_noisy",
        "holdout_port_delta_u_relative_clean",
        "holdout_common_physics_raw_increment_relative_clean",
        "scientific_gate_success",
    ]
    with (WS1_DIR / "ws1_table_viii_fixed_gls.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        writer.writeheader()
        for r in sorted(combined_120, key=lambda x: (x["scenario_index"], method_order.index(x["method"]), SOLVERS.index(x["solver"]))):
            writer.writerow(r)

    dump_json(WS1_DIR / "ws1_table_viii_results.json", {
        "budget_table_viii": {"iteration_limit": 120, "wall_limit_seconds": 90.0},
        "budget_sensitivity_dbim": {"iteration_limit": 180, "wall_limit_seconds": 90.0},
        "summary_120": summary_120,
        "summary_180_dbim": summary_180,
        "rows_120": combined_120,
        "rows_180_dbim": rows_180,
    })

    print("\n=== TABLE VIII HEAD-TO-HEAD SUMMARY (120 iter / 90s exact contract) ===")
    print(f"{'Method':22s} {'Solver':12s} | {'5P L2':>6s} {'5P IoU':>6s} {'5P Hold':>8s} {'5P Pass':>7s} | {'8C L2':>6s} {'8C Hold':>8s} {'8C MaxH':>8s} {'8C Pass':>7s}")
    for s in summary_120:
        print(f"{s['method']:22s} {s['solver']:12s} | {s['parents5_mean_rel_l2']:6.3f} {s['parents5_mean_iou']:6.3f} "
              f"{100*s['parents5_mean_holdout_clean']:7.1f}% {s['parents5_gate_pass']:4d}/5  | "
              f"{s['all8_mean_rel_l2']:6.3f} {100*s['all8_mean_holdout_clean']:7.1f}% "
              f"{100*s['all8_max_holdout_clean']:7.1f}% {s['all8_gate_pass']:4d}/8")

    print("\n=== DBIM-GN 180-ITER / 90s SENSITIVITY CHECK ===")
    for s in summary_180:
        print(f"{s['method']:22s} {s['solver']:12s} | {s['parents5_mean_rel_l2']:6.3f} {s['parents5_mean_iou']:6.3f} "
              f"{100*s['parents5_mean_holdout_clean']:7.1f}% {s['parents5_gate_pass']:4d}/5  | "
              f"{s['all8_mean_rel_l2']:6.3f} {100*s['all8_mean_holdout_clean']:7.1f}% "
              f"{100*s['all8_max_holdout_clean']:7.1f}% {s['all8_gate_pass']:4d}/8")


if __name__ == "__main__":
    main()
