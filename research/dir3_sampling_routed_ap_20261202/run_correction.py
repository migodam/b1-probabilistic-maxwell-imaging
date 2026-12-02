"""Apply the same separately paid original-frequency DBIM correction to sealed maps."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import random
from time import perf_counter, process_time

from run_campaign import (ARMS, DATA, HERE, SCHEMA, atomic_arrays, atomic_record, case_id_of, cases_from_manifest,
                          guarded_worker, is_measured, load_online, nonempty_training, observation, serializable)

import numpy as np


def zero_correction(primary, captured, why):
    """Reuse the previously paid, sealed immutable start as the outcome of a timed-out correction."""
    result = primary["result"]
    m = captured[result["selected_m"]["array"]]
    y = captured[result["selected_data"]["array"]]
    sse = result["training_relative_sse"]
    return {"raw_m": m, "selected_m": m, "raw_data": y, "raw_native_data": y, "selected_data": y,
            "training_relative_sse": sse, "history": [], "stop": why, "elapsed_cpu": 0., "elapsed_wall": 0.,
            "counts": {}, "updates": 0, "selected_step": 0, "candidate_m": m[None, :], "candidate_data": y[None],
            "candidate_steps": np.array([0]), "candidate_cpu": np.array([0.]), "candidate_wall": np.array([0.]),
            "candidate_rel_sse": np.array([sse]), "initializer": {"status": "common_corrector"}}


def run_case(case_id, arms, budget, data, source, output, seed):
    from engine import run_common_corrector

    public = load_online(case_id, data)
    folder = output / case_id
    folder.mkdir(parents=True, exist_ok=True)
    order = list(arms)
    random.Random(f"{seed}:{case_id}").shuffle(order)
    count = 0
    for arm in order:
        previous_path, new_path = source / case_id / f"{arm}.json", folder / f"{arm}.json"
        if new_path.is_file() and new_path.with_suffix(".npz").is_file():
            record = json.loads(new_path.read_text())
            if record["budget_s"] != budget:
                raise ValueError("Previous output has a different paid correction budget")
            continue
        if not previous_path.exists():
            continue
        previous = json.loads(previous_path.read_text())
        if previous["status"] != "sealed":
            continue
        with np.load(previous_path.with_suffix(".npz"), allow_pickle=False) as file:
            prior_arrays = {key: file[key] for key in (previous["result"]["selected_m"]["array"],
                                                       previous["result"]["selected_data"]["array"])}
        start = prior_arrays[previous["result"]["selected_m"]["array"]]
        begin, cpu = perf_counter(), process_time()
        row_ids, col_ids, *_ = nonempty_training(public)
        reason = None
        try:
            _, _, obs = observation(public)
            result = run_common_corrector(obs, start, budget_seconds=budget, steps=3, started_at=begin)
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
            result = zero_correction(previous, prior_arrays, "paid_start_reused")
        record = {"schema": SCHEMA, "observation_id": case_id, "arm": arm, "budget_s": budget, "status": "sealed",
                  "correction": True, "start_reused_reason": reason,
                  "actual_cpu_s": process_time() - cpu, "actual_wall_s": perf_counter() - begin,
                  "previous_sse": previous["result"]["training_relative_sse"]}
        arrays = {"training_row_indices": row_ids, "training_col_indices": col_ids}
        record["result"] = serializable(result, arrays, "result")
        if record["result"]["training_relative_sse"] > record["previous_sse"] + 1e-7:
            result = zero_correction(previous, prior_arrays, "no_numerical_improvement")
            arrays = {"training_row_indices": row_ids, "training_col_indices": col_ids}
            record["result"] = serializable(result, arrays, "result")
        atomic_arrays(new_path.with_suffix(".npz"), arrays)
        atomic_record(new_path, record)
        count += 1
    return case_id, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.json")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--sealed", type=Path, default=HERE / "results/main")
    parser.add_argument("--out", type=Path, default=HERE / "results/corrected")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--synthetic-seconds", type=float, default=2.)
    parser.add_argument("--measured-seconds", type=float, default=4.)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--ids", nargs="*")
    args = parser.parse_args()
    allowed = set(args.ids or [])
    cases = [row for row in cases_from_manifest(args.manifest) if not allowed or case_id_of(row) in allowed]
    if not cases:
        raise ValueError("No registered correction cases")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=guarded_worker, initargs=(args.data,)) as pool:
        tasks = [pool.submit(run_case, case_id_of(row), args.arms.split(","),
                             args.measured_seconds if is_measured(row) else args.synthetic_seconds,
                             args.data, args.sealed, args.out, 1202026) for row in cases]
        for index, future in enumerate(as_completed(tasks), start=1):
            case, count = future.result()
            print(f"{index}/{len(cases)} {case} {count} new corrected receipts, wall={perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
