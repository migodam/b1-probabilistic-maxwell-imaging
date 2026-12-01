"""Run frozen host-decoupling arms on explicit public training-port packs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter, process_time

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from online import METHODS, TrainingProblem, load_reading, run_online
from baselines import METHODS as CLASSICS
from run import run_one as run_classic


def receipt(path, output, method, steps):
    start_wall, start_cpu = perf_counter(), process_time()
    with threadpool_limits(limits=1):
        if method in CLASSICS:
            return run_classic((path, output, method, steps))
        reading = load_reading(path)
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        problem = TrainingProblem((reading,))
        setup_wall = perf_counter() - start_wall
        setup_cpu = process_time() - start_cpu
        result = run_online(problem, method, steps)
        report = result.pop("info")
        report.update(observation_id=path.stem, input_sha256=digest,
                      model_setup_wall_s=setup_wall, model_setup_cpu_s=setup_cpu,
                      paid_total_cpu_s=process_time() - start_cpu,
                      paid_total_wall_s=perf_counter() - start_wall,
                      platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                      threadpools=threadpool_info())
        result["run_metadata"] = json.dumps(report, allow_nan=False)
        if not (np.isfinite(result["chi"]).all() and np.isfinite(result["white_residual"]).all()):
            raise ArithmeticError(f"Non-finite physical trajectory in {output.stem}")
        stage = output.with_suffix(".partial.npz")
        np.savez_compressed(stage, **result)
        stage.replace(output)
    return output.stem, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, *CLASSICS), default=METHODS)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    stems = [path.stem for path in args.public]
    if len(stems) != len(set(stems)):
        parser.error("Input paths must have unique file stems")
    if args.steps < 1 or args.workers < 1:
        parser.error("Expected positive step and worker counts")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for path in args.public:
        if not path.is_file():
            parser.error(f"Could not read public pack {path}")
        for method in args.methods:
            output = args.output / f"{path.stem}__{method}.npz"
            if args.force or not output.exists():
                jobs.append((path, output, method, args.steps))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(receipt, *job): job[1].stem for job in jobs}
        failures = []
        for future in as_completed(pending):
            try:
                label, info = future.result()
                print(f"{label:52s} {info['steps']:3d} steps {info['cpu_seconds']:8.2f} CPU s", flush=True)
            except Exception as exc:
                failures.append((pending[future], repr(exc)))
                print(f"FAILED {failures[-1]}", flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} failed runs: {failures}")


if __name__ == "__main__":
    main()
