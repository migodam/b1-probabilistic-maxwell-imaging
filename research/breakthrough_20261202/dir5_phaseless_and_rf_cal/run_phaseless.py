"""Run or resume independent blind phaseless inversions on a local CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import platform
from time import perf_counter, process_time


for variable in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy

from phaseless_solver import ARMS, solve


def existing(prediction_file, receipt_file, input_file, parameters, archive):
    if prediction_file.is_file() and receipt_file.is_file():
        previous = json.loads(receipt_file.read_text())
        if previous["input_file"] == str(input_file) and previous["parameters"] == parameters:
            if previous["selection"]["cpu_seconds"] > previous["cpu_budget"]:
                archive.mkdir(parents=True, exist_ok=True)
                prediction_file.replace(archive / prediction_file.name)
                receipt_file.replace(archive / receipt_file.name)
                return None
            return previous
        raise ValueError(f"Existing result has different parameters or input: {receipt_file}")
    return None


def run_job(input_file, root, arm, parameters):
    input_file = Path(input_file).resolve()
    output = root / input_file.stem / arm
    output.parent.mkdir(parents=True, exist_ok=True)
    prediction_file = output.with_suffix(".npz")
    receipt_file = output.with_suffix(".json")
    archive = root.parent / "late_attempts" / root.name / output.parent.name
    previous = existing(prediction_file, receipt_file, input_file, parameters, archive)
    if previous is not None:
        return input_file.stem, arm, "resumed", previous["cpu_seconds"], previous["iterations"]
    envelope_wall, envelope_cpu = perf_counter(), process_time()
    with np.load(input_file, allow_pickle=False) as public:
        actual = "coherent" if arm == "coherent_dbim" else None
        if actual is None and any(key.endswith("_coherent") for key in public.files):
            raise ValueError("A non-coherent arm requires a phase-free input package")
        prediction, info = solve(public, arm, **parameters)
    staged_prediction = output.with_suffix(".partial.npz")
    np.savez_compressed(staged_prediction, **prediction)
    staged_prediction.replace(prediction_file)
    info.update(input_file=str(input_file), parameters=parameters,
                hardware={"platform": platform.platform(), "machine": platform.machine(),
                          "numpy": np.__version__, "scipy": scipy.__version__,
                          "blas_threads_cap": 1, "fft_workers": 1},
                runner_cpu_seconds=process_time() - envelope_cpu,
                runner_wall_seconds=perf_counter() - envelope_wall)
    staged_receipt = output.with_suffix(".partial.json")
    staged_receipt.write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    staged_receipt.replace(receipt_file)
    return input_file.stem, arm, info["stop"], info["cpu_seconds"], info["iterations"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cpu-budget", type=float, default=12)
    parser.add_argument("--joint-steps", type=int, default=100)
    parser.add_argument("--dbim-steps", type=int, default=18)
    parser.add_argument("--gn-steps", type=int, default=5)
    parser.add_argument("--audit-every", type=int, default=5)
    parser.add_argument("--bound", type=float, default=20)
    parser.add_argument("--prior-strength", type=float, default=1e-4)
    arguments = parser.parse_args()
    if min(arguments.workers, arguments.cpu_budget, arguments.joint_steps, arguments.dbim_steps,
           arguments.gn_steps, arguments.audit_every, arguments.bound) <= 0:
        parser.error("All budgets and material bounds must be positive")
    if arguments.prior_strength < 0:
        parser.error("The regularizer weight cannot be negative")
    parameters = {key: getattr(arguments, key) for key in (
        "cpu_budget", "joint_steps", "dbim_steps", "gn_steps", "audit_every", "bound",
        "prior_strength")}
    unique = {file.stem for file in arguments.inputs}
    if len(unique) != len(arguments.inputs) or len(set(arguments.arms)) != len(arguments.arms):
        parser.error("Input stems and arms must be unique within an invocation")
    print(json.dumps({"observations": len(unique), "workers": arguments.workers,
                      "arms": arguments.arms, "parameters": parameters}), flush=True)
    failed = 0
    with ProcessPoolExecutor(max_workers=arguments.workers) as processes:
        jobs = {processes.submit(run_job, file, arguments.out, arm, parameters): (file.stem, arm)
                for file in arguments.inputs for arm in arguments.arms}
        for job in as_completed(jobs):
            try:
                print(*job.result(), flush=True)
            except Exception as error:
                failed += 1
                print("ERROR", *jobs[job], type(error).__name__, str(error), flush=True)
    print(f"completed={len(jobs)-failed} failed={failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
