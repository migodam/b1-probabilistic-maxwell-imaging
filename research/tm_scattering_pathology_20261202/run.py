"""Online entry point. It loads geometry and the noisy complex ports only."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import platform
from time import perf_counter, process_time

import numpy as np
import scipy

from baselines import METHODS, run_method
from physics import load_model
from specimens import CASES, VIEWS


def run_one(job):
    setup_wall_start, setup_cpu_start = perf_counter(), process_time()
    path, output, method, steps = job
    model = load_model(path)
    with np.load(path, allow_pickle=False) as public:
        measured = public["Y"]
    setup = dict(model_setup_wall_s=perf_counter() - setup_wall_start,
                 model_setup_cpu_s=process_time() - setup_cpu_start)
    result = run_method(model, measured, method, steps)
    online = result.pop("info")
    online.update(setup, coarse_factorizations=model.state_factorizations, coarse_rhs=model.state_rhs,
                  platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__)
    arrays = dict(run_metadata=json.dumps(online, allow_nan=False), **result.pop("profile", {}))
    for step, columns in result.pop("checkpoints").items():
        arrays.update({f"cp_{step}_{name}": value for name, value in columns.items() if value is not None})
    arrays.update(result)
    if not np.isfinite(arrays["chi"]).all() or not np.isfinite(arrays["native_objective"]).all():
        raise ArithmeticError(f"Non-finite material or native objective in {output.stem}")
    staging = output.with_suffix(".partial.npz")
    np.savez_compressed(staging, **arrays)
    staging.replace(output)
    return output.stem, online


def selected_values(value, choices):
    requested = tuple(value.split(",")) if value else tuple(choices)
    if set(requested) - set(choices):
        raise ValueError(f"Expected a comma-separated subset of {choices}, got {value!r}")
    return requested


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--cases")
    parser.add_argument("--apertures")
    parser.add_argument("--methods")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output_dir = args.root / "runs"
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for case in selected_values(args.cases, CASES):
        for aperture in selected_values(args.apertures, VIEWS):
            public = args.root / "data" / "public" / f"{case}__{aperture}.npz"
            for method in selected_values(args.methods, METHODS):
                output = output_dir / f"{public.stem}__{method}.npz"
                if args.force or not output.is_file():
                    jobs.append((public, output, method, args.steps))

    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(run_one, job): job[1].stem for job in jobs}
        for completed in as_completed(pending):
            try:
                run, info = completed.result()
                print(f"{run:46s} {info['steps']:3d} {info['cpu_seconds']:8.2f} CPU s", flush=True)
            except Exception as error:
                failures.append((pending[completed], repr(error)))
                print(f"FAILED {failures[-1]}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} runs failed: {failures}")


if __name__ == "__main__":
    main()
