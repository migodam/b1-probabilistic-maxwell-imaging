"""Score paid Maxwell candidates after a complete inversion cohort is sealed."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path
import time

from solver import PhysicalAudit, Ports, norm2, total_transforms
from inputs_model import HERE, R13, load, load_heldout, load_truth
from run_study import tasks_for

import numpy as np

GATE = {"relative_L2_max": .5, "interior_L2_max": .5, "IoU_min": .7}
VIEWS = ("nominal", "equal_CPU", "equal_wall", "equal_FFT")
PREFIX = {"equal_CPU": "CPU_s", "equal_wall": "wall_s", "equal_FFT": "FFT_2D"}


def write_table(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class Metrics:
    def __init__(self, truth, host=0.):
        self.truth = np.asarray(truth, float)
        self.host = host
        self.peak = self.truth.max()
        self.norm = np.linalg.norm(self.truth)
        self.target = self.truth > self.peak / 2
        self.air = self.truth <= 1e-12 * self.peak
        self.background = np.isclose(self.truth, host, rtol=0, atol=1e-12)
        self.target_norm = np.linalg.norm(self.truth[self.target])
        self.native = self.truth > 1

    def trajectory(self, materials):
        m = np.asarray(materials, float)
        error = m - self.truth
        mask = m > self.peak / 2
        return np.column_stack((
            np.linalg.norm(error, axis=1) / self.norm,
            np.linalg.norm(error[:, self.target], axis=1) / self.target_norm,
            np.count_nonzero(mask & self.target, axis=1) / np.maximum(
                1, np.count_nonzero(mask | self.target, axis=1)),
        ))

    def score(self, material):
        m = np.asarray(material, float)
        L2, inside, iou = self.trajectory(m[None])[0]
        error = m - self.truth
        s = m > 1
        return {
            "relative_L2": L2, "interior_L2": inside, "IoU": iou,
            "true_air_leakage": np.linalg.norm(m[self.air]) / self.norm if self.air.any() else None,
            "host_background_error": np.linalg.norm(error[self.background]) / self.norm if self.background.any() else None,
            "native_NRMSE_max_minus_host": np.sqrt(np.mean(error ** 2)) / (self.peak - self.host),
            "native_IoU_gt1": np.count_nonzero(s & self.native) / max(1, np.count_nonzero(s | self.native)),
            "peak": float(m.max()), "success": int(L2 <= GATE["relative_L2_max"]
                          and inside <= GATE["interior_L2_max"] and iou >= GATE["IoU_min"]),
        }


@lru_cache(maxsize=24)
def training_case(case_id):
    return load(case_id)


@lru_cache(maxsize=16)
def label_metrics(case_id):
    case = training_case(case_id)
    target = load_truth(case_id)
    if target is None:
        return None
    # R13 uses host=.1 and archived amplitude=max truth minus host.
    return Metrics(target, host=float(case.m_init[0]) if case_id in R13 else 0.)


@lru_cache(maxsize=6)
def test_case(case_id):
    return load_heldout(case_id)


def heldout(case_id, m):
    cpu0, wall0 = time.process_time(), time.perf_counter()
    case = test_case(case_id)
    cost = Counter()
    ports = Ports(case, cost)
    solver = PhysicalAudit(case, case.green(counts=cost), cost)
    J, eq = solver.state(m)
    pred = ports.apply(J)
    relative = np.sqrt(norm2(pred - case.Y) / case.y2)
    return pred, {
        "heldout_relative_complex_L2": float(relative), "heldout_channels": np.count_nonzero(case.mask),
        "heldout_forward_solver_residual": float(eq), "heldout_LU": cost["LU"],
        "heldout_FFT_2D": total_transforms(cost), "heldout_CPU_s": time.process_time() - cpu0,
        "heldout_wall_s": time.perf_counter() - wall0,
    }


def candidates_before(trace, key=None, cutoff=None):
    indices = [i for i, r in enumerate(trace) if key is None or r[key] <= cutoff]
    if not indices:
        return None
    return min(indices, key=lambda i: (trace[i]["physical_objective"], i))


def score_suite(suite, directory, output, tasks=None, case_reader=training_case, metrics_reader=label_metrics):
    tasks = list(tasks_for(suite) if tasks is None else tasks)
    receipts = {}
    for job in tasks:
        path = directory / f"{job.stem}.npz"
        if path.is_file() and path.with_suffix(".json").is_file():
            receipts[job] = json.loads(path.with_suffix(".json").read_text())
    missing = [job.stem for job in tasks if job not in receipts]
    if missing:
        raise RuntimeError(f"{suite}: {len(missing)} missing trajectories among {len(tasks)}. First five: {missing[:5]}")
    for job, rec in receipts.items():
        if (rec["case"], rec["arm"], rec["initial"], rec["iterations_per_stage"]) != (
                job.case, job.arm, job.initial, job.steps):
            raise ValueError(f"Receipt mismatch for {job.stem}")
    # Candidate eligibility is defined before opening any offline targets or held-out channels.
    shared = {}
    for job, rec in receipts.items():
        group = (job.case, job.initial, job.steps)
        last = rec["trace"][-1]
        for key in PREFIX.values():
            shared.setdefault(group, {})[key] = min(last[key], shared.get(group, {}).get(key, last[key]))
    rows, trace_rows, costs = [], [], []
    paths = {}
    checked_initials = {}
    for job, rec in receipts.items():
        path = directory / f"{job.stem}.npz"
        case = case_reader(job.case)
        metric = metrics_reader(job.case)
        trace = rec["trace"]
        if candidates_before(trace) != rec["best_checkpoint"]:
            raise ValueError(f"Unpaid or wrong candidate selected: {job.stem}")
        group = (job.case, job.initial, job.steps)
        chosen = {"nominal": rec["best_checkpoint"]}
        for view, key in PREFIX.items():
            chosen[view] = candidates_before(trace, key, shared[group][key])
        chosen["terminal"] = len(trace) - 1 if rec["updates"] == trace[-1]["step"] else None
        with np.load(path, allow_pickle=False) as data:
            mats = data["materials"]
            pred = data["train_predictions"]
            if mats.shape != (len(trace), case.n) or pred.shape != (len(trace), case.nr, case.ns):
                raise ValueError(f"Checkpoint array shape mismatch: {job.stem}")
            if not np.all(np.isfinite(mats)) or np.min(mats) < case.lower or np.max(mats) > case.upper:
                raise ValueError(f"Illegal material box for {job.stem}")
            shared_initial = checked_initials.setdefault((job.case, job.initial), mats[0].copy())
            if not np.array_equal(mats[0], shared_initial):
                raise ValueError(f"Different paired material initialization: {job.stem}")
            if case.mask is not None and np.any(pred[:, ~case.mask] != 0):
                raise ValueError(f"Output populated an unobserved receiver: {job.stem}")
            physical = np.linalg.norm((pred - case.Y).reshape(len(trace), -1), axis=1) / np.sqrt(case.y2)
            errors = np.abs(physical - np.asarray([r["physical_relative_error"] for r in trace]))
            prior = np.array([case.reg.evaluate(m)[0] for m in mats])
            objective = .5 * physical ** 2 + prior
            obj_error = np.max(abs(objective - np.asarray([r["physical_objective"] for r in trace])))
            if np.max(errors) > 1e-10 or obj_error > 1e-10:
                raise ValueError(f"Training predictions fail independent score: {job.stem}")
            if rec["status"] == "completed" and rec["updates"] != 3 * job.steps:
                raise ValueError(f"Run was marked complete early: {job.stem}")
            if (job.arm in ("f0", "f1", "f1_pc", "d1", "d2") and rec["status"] == "completed"
                    and (trace[-1]["beta_real"] != .5 or trace[-1]["beta_imag"] or trace[-1]["alpha"])):
                raise ValueError(f"Unphysical terminal homotopy parameter: {job.stem}")
            step_trace = data["series"]
            if "material_path_float32" in data.files and suite in ("long", "long500", "archive"):
                panel = data["material_path_float32"]
                paths[job.stem + "__material_metrics"] = np.vstack([
                    metric.trajectory(panel[lo:lo+256]) for lo in range(0, len(panel), 256)])
                paths[job.stem + "__steps"] = step_trace
            base = {"case": job.case, "material_id": case.metadata.get("material_id"), "arm": job.arm,
                    "initial": job.initial, "steps_per_stage": job.steps, "status": rec["status"],
                    "updates_completed": rec["updates"]}
            costs.append({**base, "paid_CPU_s": rec["CPU_s"], "paid_wall_s": rec["wall_s"],
                          "paid_FFT_2D": rec["FFT_2D"], "paid_LU": rec["LU"],
                          "max_train_prediction_replay_error": float(np.max(errors)),
                          "max_train_objective_replay_error": float(obj_error),
                          "max_current_block_delta": float(np.max(step_trace[:, 8], initial=0)),
                          "max_material_block_delta": float(np.nanmax(step_trace[:, 9], initial=0)),
                          **rec["counts"]})
            holdout_cache = {}
            for view, i in chosen.items():
                if i is None:
                    rows.append({**base, "view": view, "available": 0})
                    continue
                row = {**base, "view": view, "available": 1, **trace[i]}
                if view in PREFIX:
                    row["common_cap"] = shared[group][PREFIX[view]]
                if metric is not None:
                    row.update(metric.score(mats[i]))
                else:
                    row["peak"] = float(mats[i].max())
                    if view in ("nominal", "terminal", "equal_CPU"):
                        if i not in holdout_cache:
                            holdout_cache[i] = heldout(job.case, mats[i])
                        row.update(holdout_cache[i][1])
                rows.append(row)
            if metric is None:
                bundle = {f"checkpoint_{i}": arr for i, (arr, fields) in holdout_cache.items()}
                if bundle:
                    export = output / "heldout_predictions"
                    export.mkdir(exist_ok=True)
                    np.savez_compressed(export / f"{job.stem}.npz", **bundle)
            if suite in ("long", "long500", "archive"):
                incumbent = 0
                for i, record in enumerate(trace):
                    if record["physical_objective"] < trace[incumbent]["physical_objective"]:
                        incumbent = i
                    trace_rows.append({**base, **record, **metric.score(mats[i]),
                                       "incumbent_step": trace[incumbent]["step"],
                                       **{f"incumbent_{k}": v for k, v in metric.score(mats[incumbent]).items()}})
    write_table(output / f"{suite}_scores.csv", rows)
    write_table(output / f"{suite}_costs.csv", costs)
    if trace_rows:
        write_table(output / f"{suite}_checkpoints.csv", trace_rows)
    if paths:
        np.savez_compressed(output / f"{suite}_trajectories.npz", **paths)
    if suite == "basin":
        summarize_basin(rows, output)
    return rows, costs


def summarize_basin(rows, output):
    results = []
    grouping = {}
    for row in rows:
        if row["view"] not in VIEWS:
            continue
        grouping.setdefault((row["case"], row["arm"], row["view"]), []).append(row)
    for (case, arm, view), group in grouping.items():
        valid = [r for r in group if r["status"] == "completed" and r["available"]]
        accepted = {r["initial"] for r in valid if r["success"]}
        results.append({
            "case": case, "material_id": group[0]["material_id"], "arm": arm, "view": view,
            "successes": len(accepted), "tested": len(group), "completed_and_eligible": len(valid),
            "fraction": len(accepted) / len(group),
            "passing_initials": ",".join(str(s) for s in sorted(accepted)),
            "median_relative_L2": np.median([r["relative_L2"] for r in valid]) if valid else None,
            "median_interior_L2": np.median([r["interior_L2"] for r in valid]) if valid else None,
            "median_IoU": np.median([r["IoU"] for r in valid]) if valid else None,
        })
    write_table(output / "basin_success_rates.csv", results)
    for opponent in ("f1", "soft", "nfft"):
        paired = []
        for view in VIEWS:
            group = [(r["case"], r["initial"], r) for r in rows if r["arm"] == "d1" and r["view"] == view]
            other = {(r["case"], r["initial"]): r for r in rows if r["arm"] == opponent and r["view"] == view}
            for case, initial, row in group:
                control = other[(case, initial)]
                if row["available"] and control["available"]:
                    paired.append({"case": case, "initial": initial, "view": view,
                                   "d1_success": row["success"], "control_success": control["success"],
                                   "relative_L2_difference": row["relative_L2"] - control["relative_L2"],
                                   "interior_L2_difference": row["interior_L2"] - control["interior_L2"],
                                   "IoU_difference": row["IoU"] - control["IoU"]})
        write_table(output / f"basin_d1_paired_vs_{opponent}.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("long", "long500", "basin", "measured", "all"))
    parser.add_argument("--input", type=Path, default=HERE / "results/runs")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    suites = ("long", "basin", "measured") if args.suite == "all" else (args.suite,)
    for suite in suites:
        cpu0, wall0 = time.process_time(), time.perf_counter()
        rows, costs = score_suite(suite, args.input, args.output)
        receipt = {"suite": suite, "prediction_files": len(costs), "scored_rows": len(rows),
                   "gate": GATE if suite in ("basin", "long", "long500") else None,
                   "scoring_CPU_s": time.process_time() - cpu0, "scoring_wall_s": time.perf_counter() - wall0}
        (args.output / f"{suite}_scoring_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
