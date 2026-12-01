"""Pair short and long GMRES restarts on fixed pressure materials, reusing one factor."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from benchmark_engine import DevicePeak, PEAKS, VIEWS, _host, load_fixture, setup_engine, solve_pair
from gpu_guard import GPUAvailability
from large_data import _atomic_json
from large_helmholtz import BackendUnavailable


@torch.no_grad()
def compare(fixture, device, backend, columns, restarts, cap, pair_limit):
    settings = dict(diagonal_shift=True, basis_budget_bytes=384*2**20, crop_support=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    peak = DevicePeak(device)
    solver = None
    results = []
    try:
        solver = setup_engine(fixture, "helmholtz9_support", device, backend, settings)
        rows = fixture.observation["support_cells"]
        side = fixture.observation["side"]
        largest = max(restarts)
        per_rhs = 16*(largest+1)*(rows+largest)
        full_grid_allowance = 16*(4*solver.green.pad[0]*solver.green.pad[1]+14*side**2)
        chunk = max(1, min(len(columns), settings["basis_budget_bytes"]//(per_rhs+full_grid_allowance)))
        for restart in restarts:
            options = dict(rtol=1e-8, restart=restart, maxiter=cap, check_every=4, rhs_chunk=chunk)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            pair_peak = DevicePeak(device)
            row = dict(observation=fixture.observation, options=options, columns=columns)
            try:
                pair = solve_pair(solver, fixture.b[:, columns], fixture.adjoint[:, columns], options, pair_limit)
                actual_chunk = min(pair[k]["cost"]["rhs_chunk"] for k in ("forward", "adjoint"))
                nominal = 16*actual_chunk*(restart+1)*(rows+restart)
                row.update(nominal_basis_and_hessenberg_bytes=nominal, pair=pair,
                           cold_charge_wall_seconds=(fixture.prep["wall_seconds"]+
                                                     solver.setup_ledger["wall_seconds"]+pair["wall_seconds"]))
            except (BackendUnavailable, torch.OutOfMemoryError) as error:
                row["failure"] = str(error)
            finally:
                row["device_peak"] = pair_peak.finish()
            results.append(row)
    except (BackendUnavailable, torch.OutOfMemoryError) as error:
        results = [dict(observation=fixture.observation, options=dict(restart=r, maxiter=cap),
                        columns=columns, failure=str(error)) for r in restarts]
    finally:
        if solver is not None:
            solver.close()
        memory = peak.finish()
    for row in results:
        row["setup"] = None if solver is None else solver.setup_ledger
        row["matched_run_device_peak"] = memory
    return results


def run(root, output, *, views, indices, columns, restarts, cap, peak, pair_limit, device, backend, exclusive):
    contract = dict(views=views, indices=indices, columns=columns, restarts=restarts, cap=cap, peak=peak,
                    pair_limit_seconds=pair_limit, device=str(device), backend=backend, exclusive=exclusive)
    contract = json.loads(json.dumps(contract))
    hardware = _host(device)
    report = dict(experiment="fixed_iteration_restart_diagnosis", contract=contract,
                  hardware=hardware, conditions=[], excluded=[])
    if output.is_file():
        report = json.loads(output.read_text(encoding="utf-8"))
        if report.get("contract") != contract or report.get("hardware") != hardware:
            raise ValueError(f"Saved pressure comparison uses a different contract: {output}")
    complete = {(r["observation"]["scale"], r["observation"]["side"], r["observation"]["index"])
                for r in report["conditions"]}
    monitor = GPUAvailability(exclusive)
    for scale, side in views:
        for index in indices:
            if (scale, side, index) in complete:
                continue
            fixture = load_fixture(root, "contrast", index, scale, side, peak)
            selected = tuple(range(fixture.b.shape[1])) if columns is None else columns
            if len(set(selected)) != len(selected) or min(selected) < 0 or max(selected) >= fixture.b.shape[1]:
                raise ValueError(f"Invalid source columns for {fixture.observation['id']}")
            order = restarts if index % 2 == 0 else tuple(reversed(restarts))
            while True:
                snapshot = monitor.ready()
                start = perf_counter()
                rows = compare(fixture, device, backend, selected, order, cap, pair_limit)
                interference = monitor.uncertainty(snapshot)
                if not interference:
                    break
                report["excluded"].append(dict(rows=rows, competing_gpu_clients=interference,
                                               wall_seconds=perf_counter()-start))
                _atomic_json(output, report)
            report["conditions"].extend(rows)
            _atomic_json(output, report)
            for row in rows:
                restart = row["options"]["restart"]
                if "failure" in row:
                    print(scale, side, index, restart, row["failure"], flush=True)
                    continue
                pair = row["pair"]
                print(scale, side, index, restart,
                      [(pair[k]["qualified_rhs"], pair[k]["max_relative_residual"], max(pair[k]["iterations"]))
                       for k in ("forward", "adjoint")], round(pair["wall_seconds"], 3), flush=True)
    monitor.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--views", nargs="+", default=("6:96",), choices=[f"{f}:{n}" for f, n in VIEWS])
    p.add_argument("--indices", type=int, nargs="+", default=(0, 1, 2), choices=(0, 1, 2, 3))
    p.add_argument("--peak", type=int, choices=PEAKS, default=16)
    sources = p.add_mutually_exclusive_group()
    sources.add_argument("--columns", type=int, nargs="+", default=(0, 16, 32))
    sources.add_argument("--all-sources", action="store_true")
    p.add_argument("--restarts", type=int, nargs="+", default=(48, 192))
    p.add_argument("--maxiter", type=int, default=192)
    p.add_argument("--pair-limit-seconds", type=float, default=100)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--exclusive", action="store_true")
    args = p.parse_args()
    if any(not 0 < n <= args.maxiter for n in args.restarts) or args.pair_limit_seconds <= 0:
        p.error("Iteration and time limits must be positive, and restart cannot exceed the iteration cap.")
    torch.set_num_threads(1)
    run(args.data, args.out, views=tuple(tuple(map(int, f.split(":"))) for f in args.views),
        indices=tuple(args.indices), columns=None if args.all_sources else tuple(args.columns),
        restarts=tuple(args.restarts), cap=args.maxiter, peak=args.peak, pair_limit=args.pair_limit_seconds,
        device=torch.device(args.device), backend="cudss" if args.device == "cuda" else "scipy",
        exclusive=args.exclusive and args.device == "cuda")
