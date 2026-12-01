"""Compare CUDA source batch caps at fixed work and original-wave accuracy."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from benchmark_engine import DevicePeak, VIEWS, _host, load_fixture, setup_engine, solve_pair
from gpu_guard import GPUAvailability
from inverse_physics import BandModel, gauss_newton_step
from large_data import _atomic_json, _atomic_npz, coords
from large_helmholtz import BackendUnavailable
from multiband_data import load_online


def reset_cache(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def orders(caps, repeats, offset):
    for rep in range(repeats):
        start = (offset+rep) % len(caps)
        yield rep, caps[start:]+caps[:start]


@torch.no_grad()
def fixed_pairs(fixture, device, backend, caps, repeats):
    settings = dict(diagonal_shift=True, crop_support=True, basis_budget_bytes=caps[0]*2**20)
    common = dict(observation=fixture.observation, common_input=fixture.prep)
    reset_cache(device)
    try:
        solver = setup_engine(fixture, "helmholtz9_support", device, backend, settings)
    except (BackendUnavailable, torch.OutOfMemoryError) as error:
        return dict(common, setup=getattr(error, "ledger", None), setup_failure=str(error),
                    trials=[dict(repeat=rep, basis_mib=cap, failure=str(error))
                            for rep, order in orders(caps, repeats, fixture.observation["index"]) for cap in order])
    results = []
    try:
        options = dict(rtol=1e-8, restart=48, maxiter=192, check_every=4)
        warm = solve_pair(solver, fixture.b[:, :4], fixture.adjoint[:, :4], options, 100)
        for rep, order in orders(caps, repeats, fixture.observation["index"]):
            for cap in order:
                solver.basis_budget_bytes = cap*2**20
                reset_cache(device)
                memory = DevicePeak(device, sample_seconds=.2, utilization=True)
                row = dict(basis_mib=cap, repeat=rep)
                try:
                    row["pair"] = solve_pair(solver, fixture.b, fixture.adjoint, options, 100)
                except (BackendUnavailable, torch.OutOfMemoryError) as error:
                    row["failure"] = str(error)
                finally:
                    row["device_peak"] = memory.finish()
                results.append(row)
    finally:
        solver.close()
    return dict(common, setup=solver.setup_ledger, warmup_four_sources=warm, trials=results)


@torch.no_grad()
def one_step(data, initial, device, backend, cap, *, prepared_band=None, on_first_solve=None,
             stream_local=False, manage_device=True, limit=120):
    if manage_device:
        reset_cache(device)
    peak = DevicePeak(device, sample_seconds=.2, utilization=True) if manage_device else None
    start, cpu = perf_counter(), process_time()
    side, picked = 128, None
    model = None
    result = dict(basis_mib=cap)
    arrays = {}
    try:
        band = (load_online(data, "part2_dev_8l", side, frequencies=(8,)).high
                if prepared_band is None else prepared_band)
        settings = dict(upper=20., restart=48, maxiter=192, max_contrast_change=1.25,
                        basis_budget_bytes=cap*2**20, backend=backend, stream_local=stream_local)
        model = BandModel(band, (side, side), (coords(side)**2).sum(1) <= .25, device, settings, start,
                          on_first_solve=on_first_solve)
        result["input_and_operator_seconds"] = perf_counter()-start
        deadline = start+limit
        entry = model.audit(torch.as_tensor(initial, device=device), deadline, stage="same_6lambda_material")
        picked = None if entry is None else gauss_newton_step(model, entry, deadline, iterations=2, stage="one_dbim_step")
        result["accepted_step"] = picked is not None
        if picked is not None:
            result.update(initial_training=entry.row["train_residual"], final_training=picked.row["train_residual"],
                          final_phi=picked.row["phi"])
            arrays = dict(material=picked.material.detach().cpu().numpy().copy(),
                          ports=picked.prediction.detach().cpu().numpy().copy())
    except (BackendUnavailable, torch.OutOfMemoryError) as error:
        result.update(accepted_step=False, failure=str(error))
    finally:
        if model is not None:
            if model.best is not None:
                model.best.close()
            result["events"] = model.receipts
            result["operator_counts"] = dict(model.counts)
        if device.type == "cuda":
            if stream_local:
                torch.cuda.current_stream(device).synchronize()
            else:
                torch.cuda.synchronize(device)
        result.update(wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu,
                      device_peak=peak.finish() if peak is not None else None)
    return result, arrays


def guarded(monitor, fn, report, label, out):
    while True:
        snapshot = monitor.ready()
        value = fn()
        interference = monitor.uncertainty(snapshot)
        if not interference:
            return value
        report["excluded"].append(dict(label=label, competing_gpu_clients=interference, record=value[0] if isinstance(value, tuple) else value))
        _atomic_json(out, report)
        print("CONTENDED", label, flush=True)


def run(args):
    device = torch.device(args.device)
    backend = "cudss" if device.type == "cuda" else "scipy"
    views = [tuple(map(int, value.split(":"))) for value in args.views]
    caps = tuple(args.budgets)
    monitor = GPUAvailability(args.exclusive and device.type == "cuda")
    contract = dict(views=args.views, indices=args.indices, basis_mib=args.budgets, repeats=args.repeats,
                    device=args.device, backend=backend, exclusive=args.exclusive,
                    onestep_input=str(args.warm) if args.warm else None)
    report = dict(contract=contract, hardware=_host(device), fixed={}, one_dbim_step=[], excluded=[])
    if args.out.is_file():
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        if saved["contract"] != contract or saved["hardware"] != report["hardware"]:
            raise ValueError("Saved source-batch results use a different contract")
        report = saved
    for scale, side in views:
        for index in args.indices:
            ident = f"{scale}:{side}:{index}"
            if ident in report["fixed"]:
                continue
            fixture = load_fixture(args.data, "main", index, scale, side, None)
            report["fixed"][ident] = guarded(monitor, lambda: fixed_pairs(fixture, device, backend, caps, args.repeats),
                                             report, ident, args.out)
            _atomic_json(args.out, report)
            print("SOURCE_BATCH", ident,
                  [(r["basis_mib"], r["pair"]["forward"]["cost"]["rhs_chunk"],
                    round(r["pair"]["wall_seconds"], 4), r["pair"]["qualified"])
                   for r in report["fixed"][ident]["trials"] if "pair" in r], flush=True)
    if args.warm:
        with np.load(args.warm, allow_pickle=False) as archive:
            material = archive["f6_material"].copy()
        completed = {(r["basis_mib"], r["repeat"]) for r in report["one_dbim_step"]}
        for rep, order in orders(caps, args.repeats, 0):
            for cap in order:
                if (cap, rep) in completed:
                    continue
                row, arrays = guarded(monitor, lambda: one_step(args.online, material, device, backend, cap),
                                      report, f"dbim_{cap}_{rep}", args.out)
                if arrays:
                    _atomic_npz(args.out.parent/f"dbim_{cap}_{rep}.npz", **arrays)
                report["one_dbim_step"].append(dict(row, repeat=rep))
                _atomic_json(args.out, report)
                print("DBIM_STEP", cap, rep, row["wall_seconds"], row.get("final_training"), flush=True)
    monitor.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--online", type=Path)
    p.add_argument("--warm", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--views", nargs="+", default=["8:128", "10:192"], choices=[f"{f}:{n}" for f,n in VIEWS])
    p.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2, 3], choices=range(12))
    p.add_argument("--budgets", type=int, nargs="+", default=[384, 768, 1024])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--exclusive", action="store_true")
    args = p.parse_args()
    if bool(args.online) != bool(args.warm) or args.repeats < 1 or min(args.budgets) < 1:
        p.error("Provide both --online and --warm for the DBIM step and positive batch and repetition limits")
    for values in (args.views, args.indices, args.budgets):
        if len(values) != len(set(values)):
            p.error("Views, objects, and memory caps cannot be repeated")
    torch.set_num_threads(1)
    run(args)
