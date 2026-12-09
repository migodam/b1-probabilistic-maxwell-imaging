"""Refine sub-2-fF and small-drift boundaries on the original paired objects."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import imaging_fit
import imaging_model
import imaging_score
from imaging_model import EVIDENCE, WORK

DEFAULT_WORK = WORK.parent / "imaging_bracket"
DEFAULT_OUTPUT = EVIDENCE / "imaging_bracket"


def bracket_cases():
    yield "zero", "zero", 0., 0., "none"
    for cap in (.05, .1, .2, .5, 1.):
        yield f"cap_{int(100*cap):03d}c", "cap", cap, 0., "none"
    for mode in ("pure", "parent"):
        for pct in (.025, .05):
            yield f"{mode}_{int(1000*pct):03d}m", mode, 0., pct, mode


def schedule(legal):
    for ni in range(len(legal["noise_id"])):
        for ci, (_, family, *_) in enumerate(bracket_cases()):
            modes = ("coupon", "nominal") if family == "zero" else (
                ("coupon",) if family == "cap" else ("nominal",)
            )
            for mode in modes:
                for index in range(len(legal["ids"])):
                    yield ni, ci, index, mode


def prepare(work, output):
    with patch.object(imaging_model, "cases", bracket_cases):
        if not (work / "imaging_legal.npz").is_file():
            imaging_model.acquire(work, output)
    source = imaging_fit.get_arrays(WORK / "imaging_legal.npz")
    local = imaging_fit.get_arrays(work / "imaging_legal.npz")
    for label in ("ids", "noise_id", "active", "gamma", "z_offset", "u_bg", "standards"):
        np.testing.assert_array_equal(source[label], local[label], err_msg=label)
    for label in ("blank", "target"):
        np.testing.assert_array_equal(source[label][:, 0], local[label][:, 0], err_msg=label)
    return local


def worker_init(work):
    imaging_fit.cases = bracket_cases
    imaging_fit.initialize(work, corrected=False)


def run(work, output, workers):
    began = perf_counter()
    data = prepare(work, output)
    (work / "fit").mkdir(exist_ok=True)
    jobs = list(schedule(data))
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init, initargs=(work,)) as pool:
        for j, (job, seconds, stop) in enumerate(pool.map(imaging_fit.fit_one, jobs), 1):
            if j % 12 == 0 or j == len(jobs):
                print(f"{j}/{len(jobs)} {job}, {seconds:.3f}s, {stop}", flush=True)
    with patch.object(imaging_score, "schedule", schedule), patch.object(imaging_score, "cases", bracket_cases):
        _, groups = imaging_score.score(work, output, partial=False)
    imaging_model.write_json(output / "imaging_scoring_receipt.json", {
        "planned_fits": len(jobs), "scored": len(jobs), "complete_conditions": len(groups),
        "seconds_including_fits_and_scoring": perf_counter() - began,
        "fit_checkpoint_directory": ".artifacts/" + imaging_model.HERE.name + "/imaging_bracket/fit",
        "scope": "same six previously exposed objects and two noise amplitudes; chosen after 2 fF failure",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.work, args.output, args.workers)
