"""Paired one-machine runs with a saved schedule and resumable receipts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import platform
import time
import traceback

from run_inversion import PRIMARY, METHODS, solve_to, write_json
from inputs import HERE, NOISE_LEVELS, cases, public_path
from compute_cores import affinity


def run_pair(observation, methods, config, seconds, output, mask):
    if mask is not None:
        affinity(mask)
    failed = []
    for method in methods:
        destination = output / (observation.stem + "_" + method)
        receipt = destination.with_suffix(".json")
        arrays = destination.with_suffix(".npz")
        if receipt.is_file() and arrays.is_file():
            saved = json.loads(receipt.read_text())
            if saved["cap_wall_s"] != seconds or saved["method"] != method:
                raise ValueError(f"Receipt does not match the paired schedule in {destination}")
            continue
        try:
            row = solve_to(observation, method, config, seconds, destination)
            print(json.dumps({k: row[k] for k in ("observation", "method", "wall_s", "cpu_s", "updates",
                             "stop", "eligible_candidates", "physical_train_res", "phi")}), flush=True)
        except Exception:
            trace = traceback.format_exc()
            error_path = output / f"{destination.name}_failure_{time.time_ns()}.txt"
            error_path.write_text(trace)
            failed.append(destination.name)
            print(json.dumps(dict(failed=destination.name, trace=trace)), flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("pilot4", "pilot6", "confirmation", "half"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=PRIMARY, choices=METHODS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--core-mask", type=lambda s: int(s, 0))
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--noise", type=float, nargs="+", default=NOISE_LEVELS, choices=NOISE_LEVELS)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    data = config.get("data", "data")
    roster = cases(HERE / data)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.phase in ("confirmation", "half") and config.get("status") != "FROZEN":
        raise ValueError("Confirmation requires the recorded frozen development decision")
    if args.phase in ("confirmation", "half") and (
        tuple(args.methods) != PRIMARY or tuple(args.noise) != NOISE_LEVELS or args.seconds is not None
    ):
        raise ValueError("Confirmation uses all prespecified methods, noise levels and clocks")
    methods = list(args.methods)
    schedule = []
    for object_id, meta in roster.items():
        electrical = int(meta["electrical"])
        is_dev = meta["role"] == "pilot"
        if ((args.phase == "pilot4" and not (is_dev and electrical == 4))
            or (args.phase == "pilot6" and not (is_dev and electrical == 6))
            or (args.phase in ("confirmation", "half") and is_dev)):
            continue
        for noise in args.noise:
            path = public_path(object_id, noise, HERE / data)
            if not path.is_file():
                raise FileNotFoundError(path)
            shift = len(schedule) % len(methods)
            schedule.append(dict(observation=path.relative_to(HERE).as_posix(), methods=methods[shift:] + methods[:shift],
                                 seconds=args.seconds or config["wall_budget_sec"][str(electrical)]))
    if not schedule:
        raise ValueError("The phase selected no available observations")
    mask = affinity(args.core_mask)
    manifest = dict(phase=args.phase, config=config, workers=args.workers, host=platform.node(),
                    core_mask=mask, runs=schedule)
    book = output / "RUN_SCHEDULE.json"
    if book.exists() and json.loads(book.read_text()) != manifest:
        raise RuntimeError("Choose the same frozen settings and schedule for a replay")
    if not book.exists():
        write_json(book, manifest)
    started = time.perf_counter()
    print(json.dumps(dict(event="started", jobs=len(schedule) * len(methods), phase=args.phase,
                          workers=args.workers, host=manifest["host"])), flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_pair, HERE / r["observation"], r["methods"], config, r["seconds"],
                            output, args.core_mask)
                for r in schedule]
        for task in as_completed(jobs):
            failures.extend(task.result())
    print(json.dumps(dict(event="finished", failed=failures, elapsed_wall_s=time.perf_counter() - started)),
          flush=True)
    if not failures:
        write_json(output / "BATCH_COMPLETE.json", dict(jobs=len(schedule) * len(methods), failed=failures,
                                                       batch_wall_s=time.perf_counter() - started))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
