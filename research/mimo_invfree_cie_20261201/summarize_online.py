"""Audit and summarize online prediction receipts without scoring/truth access."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def ranges(data):
    values = [float(i) for i in data if i is not None]
    if not values:
        return None
    lo, median, hi = np.quantile(values, (0, 0.5, 1))
    return {"min": float(lo), "median": float(median), "max": float(hi)}


def sweep(directory):
    schedule = json.loads((directory / "schedule.json").read_text())
    arms = defaultdict(list)
    issues = []
    late_nonadmitted = []
    observations = set()
    for path in sorted(directory.glob("*/*.npz")):
        observations.add(path.parent.name)
        with np.load(path, allow_pickle=False) as payload:
            receipt = json.loads(payload["receipt"].item())
            if receipt["observation_id"] != path.parent.name or receipt["arm"] != path.stem:
                issues.append(f"{path}: identity mismatch")
            for candidate in receipt["trajectory"]:
                if candidate["wall_seconds"] >= schedule["wall_budget_seconds"]:
                    late_nonadmitted.append(dict(
                        observation_id=receipt["observation_id"], arm=receipt["arm"],
                        wall_seconds=candidate["wall_seconds"], iteration=candidate["iteration"],
                        repair_recorded="timing_admission_repair" in receipt,
                    ))
            for prefix, key, budget in (("", "selected", schedule["wall_budget_seconds"]),
                                        ("half_", "selected_half", schedule["wall_budget_seconds"] / 2)):
                selected = receipt[key]
                state = {prefix + k for k in ("chi", "d", "b_pred", "K_pred", "H_pred")}
                present = state.intersection(payload.files)
                if selected is None:
                    if present:
                        issues.append(f"{path}: arrays without the matching receipt for {key}")
                    continue
                if present != state:
                    issues.append(f"{path}: missing arrays for {key}: {state - present}")
                if selected["wall_seconds"] >= budget:
                    issues.append(f"{path}: preserved candidate after cutoff for {key}")
                if selected["current_residual"] > 1.61e-7:
                    issues.append(f"{path}: excessive current residual in retained {key}")
                if selected["reciprocity"] > 1e-6 or selected["port_equilibrium"] > 1e-8:
                    issues.append(f"{path}: failed port audit in retained {key}")
        arms[receipt["arm"]].append(receipt)

    summaries = {}
    for arm, jobs in sorted(arms.items()):
        selected = [job["selected"] for job in jobs if job["selected"] is not None]
        pairs = [(job["selected"]["raw_loss"], job["selected_half"]["raw_loss"])
                 for job in jobs if job["selected"] is not None and job["selected_half"] is not None]
        count = Counter()
        physics = Counter()
        for job in jobs:
            count.update(job["method_counts"])
            physics.update(job["physics_counts"])
        summaries[arm] = dict(
            runs=len(jobs), selected=len(selected),
            selected_half=sum(job["selected_half"] is not None for job in jobs),
            raw_fit_better_than_half=sum(full < half for full, half in pairs),
            raw_fit_tied_with_half=sum(full == half for full, half in pairs),
            raw_fit_worse_than_half=sum(full > half for full, half in pairs),
            total_solver_cpu_seconds=sum(job["cpu_seconds"] for job in jobs),
            total_arm_wall_seconds=sum(job["wall_seconds"] for job in jobs),
            wall_seconds=ranges(job["wall_seconds"] for job in jobs),
            cpu_seconds=ranges(job["cpu_seconds"] for job in jobs),
            optimizer_iterations=ranges(job["optimizer_iterations"] for job in jobs),
            native_stage_count=ranges(
                len(job["native_stage_receipts"]) for job in jobs if "native_stage_receipts" in job),
            selected_projected_gradient=ranges(s["projected_gradient_inf"] for s in selected),
            selected_profile_projected_gradient=ranges(
                s["profile_projected_gradient"] for s in selected),
            selected_raw_relative_fit=ranges(s["raw_relative_fit"] for s in selected),
            selected_reduced_noise_energy=ranges(s["reduced_noise_energy"] for s in selected),
            selected_current_residual=ranges(s["current_residual"] for s in selected),
            selected_port_equilibrium=ranges(s["port_equilibrium"] for s in selected),
            selected_reciprocity=ranges(s["reciprocity"] for s in selected),
            measured_Kobs_condition=ranges(job.get("Kobs_condition_if_explicit") for job in jobs),
            statuses=dict(Counter(job["status"] for job in jobs)),
            stop_reasons=dict(Counter(job["stop_reason"] for job in jobs)),
            method_counts=dict(count),
            physics_counts=dict(physics),
        )
    return dict(
        schedule=schedule, observed_array_files=sum(len(v) for v in arms.values()),
        observation_folders=len(observations), arms=summaries, issues=issues,
        historical_late_candidates_excluded_from_selected_arrays=late_nonadmitted,
        complete=all(len(arms[a]) == schedule["total_observations"] for a in schedule["arms"])
        and not issues,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = {path.name: sweep(path) for path in args.directories}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for name, report in output.items():
        print(name, report["observed_array_files"], "/", report["schedule"]["total_arm_jobs"],
              "complete" if report["complete"] else "in progress or invalid",
              f'({len(report["issues"])} audit issues)')


if __name__ == "__main__":
    main()
