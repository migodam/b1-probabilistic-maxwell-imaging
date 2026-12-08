"""Run the preregistered R1–R3 and controlled vector inversion contrasts."""

import argparse
import json
from pathlib import Path
from itertools import product

from backend_fit import METHODS as BACKENDS, fit_case
from backend_models import source_modules
from reference_inventory import OUT, TE_CASES, VECTOR_CASES
from rf_observation import METHODS as RF_ARMS, REGIMES
from threadpoolctl import threadpool_limits


JOINT = ("immediate_joint", "fisher_joint")
ALL_CASES = TE_CASES + VECTOR_CASES
# Alternate modes to avoid conflating time in the queue with field dimension.
MOTHERS = tuple(case for pair in zip(TE_CASES, VECTOR_CASES, strict=True) for case in pair)


def contrast_jobs(cases):
    for k, case in enumerate(cases):
        methods = BACKENDS[k % len(BACKENDS):] + BACKENDS[:k % len(BACKENDS)]
        for front, method in product(("native_five", "known_rf_matched"), methods):
            yield case, "R2", front, "full", method
        deletion = "drop_long" if case.startswith("TEWB") else "drop_cross"
        for model in ("point", "drop_feedback", deletion):
            yield case, "R2", "native_five", model, "dbim"


def calibration_jobs(cases):
    fronts = RF_ARMS + JOINT
    for k, case in enumerate(cases):
        shift = k % len(fronts)
        for regime, front in product(REGIMES, fronts[shift:] + fronts[:shift]):
            yield case, regime, front, "full", "dbim"


def job_groups(cases):
    important = {"oracle", "native_five", "stale_solt", "per_port_refresh", "shared_m_seven", "deep_adaptive"}
    cal = list(calibration_jobs(cases))
    core = [item for item in cal if item[2] in important]
    extended = [item for item in cal if item[2] not in important]
    return {"physics_and_backends": list(contrast_jobs(cases)), "calibration_core": core,
            "calibration_extensions": extended}


def latest_status(path):
    if not path.is_file():
        return "queued"
    return json.loads(path.read_text()).get("status", "unknown")


def save_plan(plan_path, jobs, args):
    details = {"wall_budget_s":args.seconds, "max_trials":args.iterations,
               "fit_grid_2d":args.te_grid, "fit_grid_3d":args.pec_grid,
               "cases":list(MOTHERS), "columns":["mother", "regime", "front", "model", "method"],
               "jobs":[list(item) for item in dict.fromkeys(jobs)]}
    if plan_path.exists():
        if details != json.loads(plan_path.read_text()):
            raise ValueError(f"Frozen settings differ from {plan_path}")
    else:
        plan_path.write_text(json.dumps(details, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", choices=ALL_CASES, default=MOTHERS)
    p.add_argument("--phases", nargs="+", choices=tuple(job_groups(())), default=tuple(job_groups(())))
    p.add_argument("--seconds", type=float, default=20.)
    p.add_argument("--iterations", type=int, default=120)
    p.add_argument("--te-grid", type=int, default=64)
    p.add_argument("--pec-grid", type=int, default=14)
    p.add_argument("--rf-dir", type=Path, default=OUT/"rf")
    p.add_argument("--out", type=Path, default=OUT/"predictions")
    p.add_argument("--inventory", action="store_true")
    args = p.parse_args()
    if args.seconds <= 0 or args.iterations <= 0:
        p.error("Use positive common wall and trial limits")
    final_groups = job_groups(MOTHERS)
    chosen_groups = job_groups(args.cases)
    args.out.mkdir(parents=True, exist_ok=True)
    save_plan(args.out/"design.json", (job for group in final_groups.values() for job in group), args)
    jobs = [job for phase in args.phases for job in chosen_groups[phase]]
    jobs = list(dict.fromkeys(jobs))
    if args.inventory:
        from collections import Counter

        print(dict(Counter(latest_status(args.out/("__".join(job)+".json")) for job in jobs)))
        return
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot

    reserve_mac_memory_slot("Paper 1 二维 TE／三维矢量反演")
    with threadpool_limits(limits=1):
        for case, regime, front, model, method in jobs:
            summary = args.rf_dir/"audits"/f"{case}__{regime}.json"
            if not summary.is_file():
                raise FileNotFoundError(f"Finish the matched RF acquisition before fitting {case} {regime}")
            row = fit_case(case, regime, front, method, args.seconds, args.iterations, args.out,
                           args.te_grid, args.pec_grid, model=model, rf_directory=args.rf_dir)
            print(case, regime, front, model, method, row["stop"],
                  row.get("training_rms_sigma"), round(row["wall_s"], 2), flush=True)


if __name__ == "__main__":
    main()
