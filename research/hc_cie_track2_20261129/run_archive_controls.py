"""Supplementary zero-start replay of two Austria views and archived high-contrast rings."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path

from solver import run_case
from inputs_model import HERE, ROOT, TOP_RUNS, _new_case, _top_data
from run_study import Task

import numpy as np

CASES = ("austria_eps5p5_400MHz", "austria_eps4_400MHz_sparse8tx", "new_double_rings")
METHODS = ("native", "nfft", "soft", "f1", "d1", "d2")


def public_case(case_id):
    if case_id not in CASES:
        raise ValueError(f"Not a supplementary TOP case: {case_id}")
    path = TOP_RUNS / "public" / (case_id + ".npz")
    with np.load(path, allow_pickle=False) as raw:
        metadata = _top_data(raw)
        metadata.update(archive=str(path), observation_id=case_id, cohort_id="killtest_2d",
                        material_id={CASES[0]: "Austria/eps5p5", CASES[1]: "Austria/eps4",
                                     CASES[2]: "killtest_2d/new_double_rings"}[case_id])
        return _new_case(case_id, raw["E"], raw["S"], raw["Y"], None, raw["centers"],
                         (metadata["side"],) * 2, raw["k"].item(), raw["radius"].item(),
                         raw["delta"].item(), metadata)


def _archive_module():
    source = ROOT / "research/top_venue_killtest_20261120/run_killtest.py"
    spec = importlib.util.spec_from_file_location("track2_archive_top", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def truth(case_id):
    case = public_case(case_id)
    with np.load(case.metadata["archive"], allow_pickle=False) as raw:
        record = json.loads(raw["case_json"].item())
    return _archive_module().coarse_truth(record, case.centers)


def stage_control(case):
    return (5, 8, 10), (8., 2., .5), 15


def execute(job, out):
    return run_case(job.case, job.arm, job.initial, job.steps, out, job.keep_path,
                    case_reader=public_case, stage_reader=stage_control)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("run", "score"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", type=Path, default=HERE / "results")
    args = p.parse_args()
    output = args.output
    runs = output / "archive_runs"
    runs.mkdir(parents=True, exist_ok=True)
    jobs = [Task(case, arm, "zero", 500, case == "new_double_rings")
            for case in CASES for arm in METHODS]
    if args.step == "run":
        waiting = [job for job in jobs if not (runs / (job.stem + ".json")).is_file()]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(execute, job, runs) for job in waiting]
            for future in as_completed(futures):
                print(json.dumps(future.result(), ensure_ascii=False), flush=True)
    else:
        from score_study import Metrics, score_suite
        from make_figures import gallery, joint_state_plot
        score_suite("archive", runs, output, jobs, public_case, lambda case_id: Metrics(truth(case_id)))
        gallery("archive", CASES, METHODS, output, HERE / "figures", runs, public_case, truth)
        joint_state_plot(HERE / "figures",
                         [(case_id, 500, output / "runs", ("soft", "f1", "f1_pc", "d1", "d2"))
                          for case_id in ("la180_austria_rot0_eps3p5",)] +
                         [("new_double_rings", 500, runs, ("soft", "f1", "d1", "d2"))])


if __name__ == "__main__":
    main()
