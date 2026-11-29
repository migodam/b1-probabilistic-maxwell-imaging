"""Schedule and resume one frozen inversion per case, arm, start and budget."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import traceback

from solver import ARMS, INITIALS, run_case
from inputs_model import AUSTRIA, CLEAN, HERE, LEGACY, MEASURED, R13

BASIN_ARMS = ("native", "nfft", "soft", "f1", "f1_pc", "d1", "d2")
MEASURED_ARMS = ("native", "nfft", "soft", "f1", "d1", "d2")
BASIN_CASES = (LEGACY,) + AUSTRIA + R13
LONG_STEPS = (500, 1500, 3000)


@dataclass(frozen=True)
class Task:
    case: str
    arm: str
    initial: str
    steps: int
    keep_path: bool

    @property
    def stem(self):
        return f"{self.case}__{self.arm}__{self.initial}__{self.steps}"


def long_tasks():
    for steps in LONG_STEPS:
        for case in (LEGACY, CLEAN):
            for arm in ARMS:
                yield Task(case, arm, "zero", steps, True)


def basin_tasks():
    for initial_index, initial in enumerate(INITIALS):
        for case_index, case in enumerate(BASIN_CASES):
            rotation = (case_index + initial_index) % len(BASIN_ARMS)
            for arm in BASIN_ARMS[rotation:] + BASIN_ARMS[:rotation]:
                yield Task(case, arm, initial, 500, case == LEGACY and initial == "zero")


def measured_tasks():
    for index, case in enumerate(MEASURED):
        rotation = index % len(MEASURED_ARMS)
        for arm in MEASURED_ARMS[rotation:] + MEASURED_ARMS[:rotation]:
            yield Task(case, arm, "zero", 500, False)


def tasks_for(suite):
    short = [j for j in long_tasks() if j.steps == 500]
    long = [j for j in long_tasks() if j.steps != 500]
    measured = list(measured_tasks())
    basin = list(basin_tasks())
    options = {
        "long": short + long,
        "long500": short,
        "long_extended": long,
        "measured": measured,
        "basin": basin,
    }
    if suite in options:
        return options[suite]
    # Run the evidence families concurrently, starting by completing the long-study 500 cases.
    combined = short.copy()
    combined.extend(measured[:6])
    combined.extend(long[::2])
    combined.extend(basin[:len(BASIN_ARMS) * len(BASIN_CASES)])
    combined.extend(measured[6:])
    combined.extend(long[1::2])
    combined.extend(basin[len(BASIN_ARMS) * len(BASIN_CASES):])
    return list(dict.fromkeys(combined))


def read_receipt(directory, task):
    path = directory / (task.stem + ".json")
    if path.is_file() and path.with_suffix(".npz").is_file():
        return json.loads(path.read_text())
    return None


def execute(task, output):
    start = time.process_time()
    wall = time.perf_counter()
    try:
        return run_case(task.case, task.arm, task.initial, task.steps, output, task.keep_path)
    except Exception:
        return {"status": "failed_with_exception", "error": traceback.format_exc(),
                "CPU_s": time.process_time() - start, "wall_s": time.perf_counter() - wall}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("all", "long", "long500", "long_extended", "basin", "measured"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=HERE / "results/runs")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cases", help="Comma-separated exact IDs")
    parser.add_argument("--arms", help="Comma-separated arm names")
    parser.add_argument("--start", help="Run only the named start")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    requested = [j for j in tasks_for(args.suite)
                 if (not args.cases or j.case in args.cases.split(","))
                 and (not args.arms or j.arm in args.arms.split(","))
                 and (not args.start or j.initial == args.start)]
    selected = []
    for task in requested:
        rec = read_receipt(output, task)
        if rec is None or (args.retry_failed and rec.get("status") != "completed"):
            selected.append(task)
    if args.limit is not None:
        selected = selected[:args.limit]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    ledger = output.parent / f"queue_{args.suite}_{stamp}_{time.time_ns() % 1000000:06d}.jsonl"
    hashed = ("run_study.py", "solver.py", "material_step.py", "inputs_model.py", "FROZEN_ZH.md")
    with ledger.open("x", buffering=1) as stream:
        def log(record):
            msg = json.dumps(record, ensure_ascii=False, allow_nan=False)
            print(msg, file=stream, flush=True)
            print(msg, flush=True)

        log({"event": "started", "suite": args.suite, "requested": len(requested),
             "queued": len(selected), "workers": args.workers,
             "code_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in hashed}})
        failed = 0
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(execute, task, output): task for task in selected}
            for finished, future in enumerate(as_completed(futures), 1):
                task = futures[future]
                result = future.result()
                is_failed = result["status"] != "completed"
                failed += is_failed
                log({"event": "result", "task": task.stem, "finished": finished, **result})
        log({"event": "finished", "attempts": len(selected), "failed": failed,
             "session_wall_s": time.perf_counter() - t0})
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
