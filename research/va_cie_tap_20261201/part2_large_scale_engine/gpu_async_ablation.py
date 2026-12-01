"""Measure independent 8λ jobs on bounded CUDA streams with the same physical work."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
from threading import Event, local
from time import perf_counter, process_time

import numpy as np
import torch

from benchmark_engine import DevicePeak, _host, _result, load_fixture, setup_engine
from gpu_batch_ablation import one_step, orders, reset_cache
from gpu_guard import GPUAvailability
from large_data import _atomic_json, _atomic_npz
from large_helmholtz import BackendUnavailable
from multiband_data import load_online


INVERSE_CASES = tuple(f"part2_main_{index:04d}__8l" for index in (20, 21, 22, 23))
MODES = {"serial": (1, False), "parallel_2": (2, False),
         "staggered_2": (2, True), "staggered_4": (4, True)}


@torch.no_grad()
def fixed_wave(fixture, device, backend, cap, stream_local, first_solve):
    settings = dict(diagonal_shift=True, crop_support=True, basis_budget_bytes=cap*2**20,
                    stream_local=stream_local)
    solver = setup_engine(fixture, "helmholtz9_support", device, backend, settings)
    try:
        options = dict(rtol=1e-8, restart=48, maxiter=192, check_every=4,
                       deadline=perf_counter()+120)
        first_solve()
        fwd = solver.solve_forward(fixture.b, **options)
        adj = solver.solve(fixture.adjoint, adjoint=True, **options)
        row = dict(qualified=fwd.converged and adj.converged, setup=solver.setup_ledger,
                   observation=fixture.observation, input=fixture.prep,
                   forward=_result(fwd), adjoint=_result(adj))
        arrays = {key: result.solution.detach().cpu().numpy().copy()
                  for key, result in (("forward", fwd), ("adjoint", adj))}
        return row, arrays
    finally:
        solver.close()


def prepare_inverse(online, warm, case):
    path = warm/case/"128sq"/"dense"/"dbim.npz"
    with np.load(path, allow_pickle=False) as archive:
        initial = archive["f6_material"].copy()
    return initial, load_online(online, case, 128, frequencies=(8,)).high


def inverse_step(online, prepared, device, backend, cap, stream_local, first_solve):
    initial, band = prepared
    row, arrays = one_step(online, initial, device, backend, cap, prepared_band=band,
                           on_first_solve=first_solve, stream_local=stream_local,
                           manage_device=False, limit=180)
    row["qualified"] = row["accepted_step"]
    return row, arrays


def measure(prepare, work, jobs, device, mode):
    workers, staggered = MODES[mode]
    reset_cache(device)
    monitor = DevicePeak(device, sample_seconds=.2, utilization=True)
    lane = local()
    gates = [Event() for _ in range(workers+1)]
    gates[0].set()
    start, cpu = perf_counter(), process_time()
    asynchronous = workers > 1 and device.type == "cuda"

    def execute(entry):
        index, job = entry
        gated = staggered and index < workers
        started = perf_counter()
        prepared_at, submitted, first_wave = None, None, None

        def first_solve():
            nonlocal first_wave
            first_wave = perf_counter()
            if gated:
                gates[index+1].set()

        stream = None
        try:
            prepared = prepare(job)
            prepared_at = perf_counter()
            if gated:
                gates[index].wait()
            submitted = perf_counter()
            if asynchronous and not hasattr(lane, "stream"):
                lane.stream = torch.cuda.Stream(device=device)
            stream = getattr(lane, "stream", None)
            context = torch.cuda.stream(stream) if stream is not None else nullcontext()
            with context:
                row, arrays = work(prepared, asynchronous, first_solve)
        except (BackendUnavailable, torch.OutOfMemoryError) as error:
            row, arrays = dict(qualified=False, failure=str(error)), {}
        finally:
            if gated:
                gates[index+1].set()
        row.update(job=str(job), started_seconds=started-start, finished_seconds=perf_counter()-start,
                   prepared_seconds=None if prepared_at is None else prepared_at-start,
                   submitted_seconds=None if submitted is None else submitted-start,
                   first_solve_seconds=None if first_wave is None else first_wave-start,
                   stream=None if stream is None else int(stream.cuda_stream))
        return row, arrays

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(execute, enumerate(jobs)))
        elapsed, cpu_elapsed = perf_counter()-start, process_time()-cpu
    finally:
        memory = monitor.finish() or {}
        utilization = memory.pop("utilization", [])
    rows = [row for row, _ in results]
    arrays = {f"{row['job']}_{name}": value for row, values in results for name, value in values.items()}
    edges = [(row[field], change) for row in rows if row["submitted_seconds"] is not None
             for field, change in (("submitted_seconds", 1), ("finished_seconds", -1))]
    active, peak = 0, 0
    for _, change in sorted(edges):
        active += change
        peak = max(peak, active)
    average = sum(row["finished_seconds"]-row["submitted_seconds"] for row in rows
                  if row["submitted_seconds"] is not None)/elapsed
    record = dict(mode=mode, workers=workers, staggered=staggered, wall_seconds=elapsed, process_cpu_seconds=cpu_elapsed,
                  active_jobs_peak=peak, active_jobs_average=average,
                  telemetry=dict(memory=memory or None, utilization=utilization),
                  work=rows, qualified=sum(row["qualified"] for row in rows))
    return record, arrays


def run(args):
    device = torch.device(args.device)
    backend = "cudss" if device.type == "cuda" else "scipy"
    if args.kind == "fixed":
        jobs = tuple(args.indices)

        def prepare(job):
            return load_fixture(args.data, "main", job, 8, 128, None)

        def work(prepared, stream_local, first_solve):
            return fixed_wave(prepared, device, backend, args.basis_mib, stream_local, first_solve)
    else:
        jobs = INVERSE_CASES

        def prepare(job):
            return prepare_inverse(args.online, args.warm, job)

        def work(prepared, stream_local, first_solve):
            return inverse_step(args.online, prepared, device, backend, args.basis_mib, stream_local, first_solve)

    contract = dict(kind=args.kind, side=128, jobs=list(jobs), modes=args.modes,
                    repeats=args.repeats, device=args.device, basis_mib=args.basis_mib,
                    exclusive=args.exclusive)
    report = dict(contract=contract, hardware=_host(device), trials=[], excluded=[])
    if args.out.is_file():
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        if saved["contract"] != contract or saved["hardware"] != report["hardware"]:
            raise ValueError("Existing asynchronous benchmark uses a different contract")
        report = saved
    monitor = GPUAvailability(args.exclusive and device.type == "cuda")
    accounts = {(r["repeat"], r["mode"]) for r in report["trials"]}
    try:
        if device.type == "cuda":
            monitor.ready()
            warmup, _ = work(prepare(jobs[0]), False, lambda: None)
            print("ASYNC_WARMUP", args.kind, warmup["qualified"], flush=True)
        for rep, order in orders(tuple(args.modes), args.repeats, 0):
            for mode in order:
                if (rep, mode) in accounts:
                    continue
                while True:
                    marker = monitor.ready()
                    row, arrays = measure(prepare, work, jobs, device, mode)
                    overlap = monitor.uncertainty(marker)
                    if not overlap:
                        break
                    report["excluded"].append(dict(row, repeat=rep, competing_gpu_clients=overlap))
                    _atomic_json(args.out, report)
                array_file = f"{mode}_rep{rep}.npz"
                _atomic_npz(args.out.parent/array_file, **arrays)
                report["trials"].append(dict(row, repeat=rep, arrays=array_file))
                _atomic_json(args.out, report)
                busy = [r["gpu_percent"] for r in row["telemetry"]["utilization"]]
                print("ASYNC", args.kind, "repeat", rep, mode, "active",
                      row["active_jobs_peak"], "seconds", round(row["wall_seconds"], 3),
                      "qualified", row["qualified"], "gpu_median", median(busy) if busy else None, flush=True)
    finally:
        monitor.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("fixed", "dbim"), required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--online", type=Path)
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--basis-mib", type=int, default=1024)
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3], choices=range(12))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--exclusive", action="store_true")
    args = parser.parse_args()
    if (args.kind == "fixed" and args.data is None or args.kind == "dbim" and not (args.online and args.warm)
            or args.repeats < 1 or args.basis_mib < 1 or len(args.modes) != len(set(args.modes))
            or len(args.indices) != len(set(args.indices))):
        parser.error("Specify the inputs, distinct workers and jobs, and a positive repeat count.")
    torch.set_num_threads(1)
    run(args)
