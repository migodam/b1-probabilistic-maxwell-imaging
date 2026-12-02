"""Opt-in Gate-1 same-Mac CPU runner. Reads training views only."""
from __future__ import annotations

import argparse
import json
import random
import sys
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from inputs import HERE, load_bands
from features import build_grid, Transform
from exact import Ports
from run import Monitor, dbim_tv, inherited_cie
from engine import _PhysicalFailure, _Timer, _WallLimit
from continuation import continue_dbim_tv, transformed_stage


ARMS = ("dbim_tv", "soft_cie", "hard_cie", "rytov_unwrapped", "phase_flow")
AUXILIARY_ARMS = ("rytov_principal",)


def run_arm(case, arm, directory):
    start, cpu = perf_counter(), process_time()
    budget = case["wall_cap_s"]
    timer = _Timer(budget, start)
    bands = list(load_bands(case))
    ports = [Ports(a) for a, *_ in bands]
    if any(p.shape != ports[0].shape or not np.array_equal(p.upper, ports[0].upper) for p in ports):
        raise ValueError("All bands must share the same physical material grid and box")
    monitor = Monitor(ports, timer)
    error = phase_stop = None
    try:
        monitor.audit(monitor.last_raw, 0, "shared_air")
        if arm == "dbim_tv":
            stop = dbim_tv(ports, timer, monitor)
        elif arm in ("hard_cie", "soft_cie"):
            stop = inherited_cie(ports, timer, monitor, arm)
        else:
            grid = build_grid(case, bands)
            timer.log(event="feature_input_ready", angular_edges=len(grid.edges.angular),
                      frequency_edges=len(grid.edges.frequency), tau=.05, log_envelope_weight=.08)
            transform = Transform(grid, arm)
            initial, phase_stop = transformed_stage(ports, timer, monitor, transform, phase_anneal=arm == "phase_flow")
            stop = phase_stop
            if arm == "phase_flow":
                timer.log(event="original_continuation_start", transformed_stop=phase_stop,
                          initial_nonzero=int(np.count_nonzero(initial)))
                stop = continue_dbim_tv(ports, timer, monitor, initial)
    except _WallLimit:
        stop = "wall_budget"
    except (_PhysicalFailure, ArithmeticError, np.linalg.LinAlgError) as issue:
        error, stop = str(issue), "numerical_stop"
    elapsed, elapsed_cpu = timer.wall(), process_time()-cpu
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / arm
    paid = monitor.paid
    selected = min(range(len(paid)), key=lambda i: paid[i][2]) if paid else None
    chosen = paid[selected] if selected is not None else None
    with path.with_suffix(".npz.tmp").open("wb") as f:
        arrays = dict(raw_m=monitor.last_raw, selected_m=chosen[3] if chosen else monitor.last_raw,
                      paid_m=np.array([x[3] for x in paid]), paid_wall=np.array([x[0] for x in paid]),
                      paid_step=np.array([x[1] for x in paid]), paid_fit=np.array([x[2] for x in paid]))
        if hasattr(monitor, "transformed_last"):
            arrays["transformed_last_m"] = monitor.transformed_last
        np.savez_compressed(f, **arrays)
    path.with_suffix(".npz.tmp").replace(path.with_suffix(".npz"))
    cost = dict(id=case["id"], arm=arm, status="qualified" if paid else "no_paid_candidate",
                stop=stop, error=error, elapsed_wall_s=elapsed, elapsed_cpu_s=elapsed_cpu,
                budget_s=budget, paid_fit_metric="mean_band_normalized_sse", transformed_stop=phase_stop,
                input_qualification=case.get("phaseflow_qualification", case["qualification"]), counts=dict(timer.counts),
                paid_candidates=len(paid), selected_index=selected,
                selected_fit=chosen[2] if chosen else None, selected_wall_s=chosen[0] if chosen else None,
                history=timer.history)
    path.with_suffix(".json.tmp").write_text(json.dumps(cost, indent=2)+"\n")
    path.with_suffix(".json.tmp").replace(path.with_suffix(".json"))
    print(case["id"], arm, stop, len(paid), f"{chosen[2]:.6f}" if paid else "-",
          f"{elapsed:.3f}s", error or "", flush=True)


def deny_scoring_reads(event, params):
    if event != "open" or not isinstance(params[0], (str, bytes)):
        return
    path = str(params[0])
    if any(token in path for token in ("/offline/", "/scoring/", "/upper_material/", "/sealed/",
                                       "/inputs/warm/", "/verification/", "delegated/a2_literature/data/",
                                       "/input_audit.json", "/runs_pre_fix_receiver_graph/")):
        raise PermissionError("Online execution attempted to open an offline source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Start the confirmed wall-clock work")
    parser.add_argument("--include-diagnostics", action="store_true")
    parser.add_argument("--case", action="append")
    parser.add_argument("--groups", nargs="+", choices=("basin","weak","fresnel","multiring"))
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS+AUXILIARY_ARMS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    registered = json.loads((HERE/"online_registry.json").read_text())["cases"]
    jobs = []
    for case in registered:
        if (args.case and case["id"] not in args.case) or (args.groups and case["group"] not in args.groups):
            continue
        status = case["phaseflow_qualification"]
        if status == "awaiting_upper" or (status != "qualified" and not args.include_diagnostics):
            print(case["id"], status, "skipped", flush=True)
            continue
        jobs.append(case)
    print(f"{len(jobs)} cases, {len(jobs)*len(args.arms)} proposed arms", flush=True)
    if not args.execute:
        for case in jobs:
            print(case["id"], case["bands"], case["wall_cap_s"], flush=True)
        return
    sys.addaudithook(deny_scoring_reads)
    with threadpool_limits(limits=1, user_api="blas"):
        for case in jobs:
            directory = HERE / "runs" / case["id"]
            arms = list(args.arms)
            random.Random("20261203-"+case["id"]).shuffle(arms)
            for arm in arms:
                if args.overwrite or not (directory/(arm+".json")).is_file():
                    run_arm(case, arm, directory)


if __name__ == "__main__":
    main()
