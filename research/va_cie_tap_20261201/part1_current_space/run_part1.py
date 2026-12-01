"""Run the eight registered solvers, using training-only input bundles."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import random
from time import perf_counter, process_time
import traceback

from part1_io import HERE, read_json, save_npy, save_npz, write_json
from campaign_inputs import load_case
import torch
from engine.shared import Budget
from engine import va_cie
from baselines import classical
from dose import dose

FACTORIAL = ("hard_cie", "vl_hard_cie", "soft_cie", "vl_soft_cie")
ARMS = va_cie.ARMS + classical.ARMS


def paths(out, key, arm):
    stem = out/"predictions"/f"{key}__{arm}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def timing(row, input_wall, input_cpu, dose_info):
    dose_wall = 0. if dose_info is None else dose_info["wall_s"]
    dose_cpu = 0. if dose_info is None else dose_info["cpu_s"]
    overhead = input_wall+dose_wall
    row.update(input_wall_s=input_wall, input_CPU_s=input_cpu, dose=dose_info,
               upstream_wall_s=overhead, online_wall_s=overhead+row["wall_s"],
               online_CPU_s=input_cpu+dose_cpu+row["CPU_s"])
    for candidate in row["audits"]:
        candidate["online_wall_s"] = overhead+candidate["elapsed_wall_s"]


def sealed(pred, receipt):
    if not (pred.is_file() and receipt.is_file()):
        return False
    row = read_json(receipt)
    state = row.get("state_file")
    return row.get("status")=="SEALED" and (not state or (pred.parents[1]/state).is_file())


def run_one(case, obs, arm, budget, args, input_wall, input_cpu):
    pred_path, receipt_path = paths(args.out, obs["id"], arm)
    if sealed(pred_path, receipt_path):
        return "reused"
    start, cpu = perf_counter(), process_time()
    try:
        dt = torch.complex64 if args.dtype=="complex64" else torch.complex128
        load = dose(case) if arm in va_cie.VL_ARMS else None
        if arm in va_cie.ARMS:
            pred, row, data = va_cie.run_timed(case, arm,
                alpha0=0. if load is None else load["alpha0"],
                device=args.device, dtype=dt, budget=budget)
        else:
            pred, row, data = classical.run_timed(case, arm, device=args.device, dtype=dt, budget=budget)
        timing(row, input_wall, input_cpu, load)
        before_save = perf_counter()
        physical = data.pop("candidate_physical_current", None)
        if physical is not None:
            state_file = Path("states")/pred_path.with_suffix(".npy").name
            save_npy(args.out/state_file, physical)
            row["state_file"] = state_file.as_posix()
        save_npz(pred_path, material=pred, **data)
        row.update(serialization_wall_s=perf_counter()-before_save,
            actual_job_wall_s=perf_counter()-start, actual_job_CPU_s=process_time()-cpu,
            status="SEALED", group=obs["group"], backend_precision=args.dtype,
            requested_device=args.device, graph_requested=args.graph, observation_id=obs["id"])
        write_json(receipt_path, row)
        print(f"{obs['id']} {arm}: {row['updates']} steps, best {row['best_step']}; "
              f"{row['online_wall_s']:.2f}s, fit {row['train_res']:.6f}", flush=True)
        return "sealed"
    except Exception as exc:
        write_json(args.out/"failures"/receipt_path.name,
                   dict(observation=obs, method=arm, error=str(exc),
                        traceback=traceback.format_exc(), wall_s=perf_counter()-start,
                        CPU_s=process_time()-cpu))
        print(f"Failed {obs['id']} {arm}: {exc}", flush=True)
        if args.fail_fast:
            raise
        return "failed"


def main():
    wall, cpu = perf_counter(), process_time()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("development","production","diagnostic"))
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--dtype", choices=("complex64","complex128"), default="complex64")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--dense-audit", action="store_true")
    p.add_argument("--inputs", type=Path, default=HERE/"inputs")
    p.add_argument("--roster", type=Path, default=HERE/"ROSTER.json")
    p.add_argument("--contract", type=Path, default=HERE/"FROZEN_CONTRACT.json")
    p.add_argument("--ids", nargs="+")
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--fail-fast", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.device=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested and is unavailable")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read_json(args.roster)["observations"]
    schedule = dict(per_stage=300, audit_stride=50, use_graph=args.graph,
                    dense_original_audit=args.dense_audit)
    if args.suite=="production":
        freeze = read_json(args.contract)
        if freeze["state"]!="FROZEN_AFTER_DEVELOPMENT" or schedule != freeze["schedule"]:
            raise ValueError("Production requires the frozen development contract and schedule")
        rows = [r for r in rows if r["group"]!="development"]
        if Counter(r["group"] for r in rows) != freeze["production_group_counts"] or args.ids:
            raise ValueError("Production requires the complete registered observation set")
        random.Random(261201).shuffle(rows)
    if args.suite=="development":
        rows = [r for r in rows if r["group"]=="development"]
    if args.ids:
        rows = [r for r in rows if r["id"] in args.ids]
        if {r["id"] for r in rows} != set(args.ids):
            raise ValueError("A requested observation is missing")
    if not rows:
        raise ValueError("There are no registered observations in this suite")
    choices = ARMS if args.suite=="production" else FACTORIAL
    arms = tuple(args.arms or choices)
    if args.suite=="production" and arms != ARMS:
        raise ValueError("Production requires all eight comparison arms")
    budget = Budget(**schedule, save_auxiliary_state=args.suite=="diagnostic",
                    save_physical_state=args.suite in ("production","diagnostic"))
    receipt_start = dict(suite=args.suite, arms=arms, ids=[r["id"] for r in rows],
        schedule=schedule, device=args.device, torch_version=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if args.device=="cuda" else None,
        default_dtype=args.dtype, threads=args.threads, worker_count=1)
    write_json(args.out/"RUN_START.json", receipt_start)
    tally = Counter()
    ingestion = []
    for index, obs in enumerate(rows):
        if all(sealed(*paths(args.out, obs["id"], arm)) for arm in arms):
            tally["reused"] += len(arms)
            continue
        begin, c0 = perf_counter(), process_time()
        case = load_case(obs["id"], bundle=args.inputs/obs["bundle"])
        duration, cpu_duration = perf_counter()-begin, process_time()-c0
        if int(case.mask.sum()) != obs["channels"]:
            raise ValueError(f"Training mask changed for {obs['id']}")
        ingestion.append(dict(id=obs["id"], load_wall_s=duration, load_CPU_s=cpu_duration))
        shift = index % len(arms)
        for arm in arms[shift:]+arms[:shift]:
            tally[run_one(case, obs, arm, budget, args, duration, cpu_duration)] += 1
    missing = [(obs["id"], arm) for obs, arm in product(rows, arms)
               if not sealed(*paths(args.out, obs["id"], arm))]
    details = dict(receipt_start, tallies=dict(tally), missing=missing, ingestion=ingestion,
        elapsed_wall_s=perf_counter()-wall, elapsed_CPU_s=process_time()-cpu,
        status="SEALED" if not missing else "INCOMPLETE")
    write_json(args.out/"RUN_RECEIPT.json", details)
    print(f"{len(rows)} observations x {len(arms)} arms: {dict(tally)}, missing {len(missing)}",
          flush=True)
    return 1 if missing else 0


if __name__=="__main__":
    raise SystemExit(main())
