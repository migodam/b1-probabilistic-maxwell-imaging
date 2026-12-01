"""Run paired original scalar-TM forward and adjoint benchmarks on one device."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
from time import perf_counter, process_time
import traceback

import numpy as np
import torch

from large_data import (DOMAIN_SIZE, SCALES, _atomic_json, _indices, _uniform_ids, angles, band_plan,
                        case_name, coords, load_offline, load_online, make_kernel, make_material,
                        pixel_average, receiver_matrix, source_matrix)
from large_helmholtz import BackendUnavailable, FullWaveSolver


ADJOINT_ENTROPY = 2026113002
METHODS = ("helmholtz9", "helmholtz5", "periodic_gmres", "fft_bicgstab", "dense_lu")
SUPPORT_CONTROL = "helmholtz9_support"


def _host(device):
    result = dict(host=platform.node(), platform=platform.platform(), torch=str(torch.__version__),
                  torch_cuda=torch.version.cuda, device=str(device), threads=torch.get_num_threads())
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        result.update(gpu=properties.name, gpu_total_bytes=properties.total_memory)
    else:
        result["processor"] = platform.processor()
    return result


def original_inputs(index, scale, side, cohort, data, source_count):
    start, cpu_start = perf_counter(), process_time()
    name = case_name(index, scale, cohort=cohort)
    electrical = SCALES[scale]["electrical"][-1]
    grid = coords(side)
    if data is not None:
        public = load_online(data, name, side, "compliant", include_low=False)
        private = load_offline(data, name, side)
        material, provenance = private.material, private.provenance
        b, s, tx, rx = public.high.B, public.high.S, public.high.tx_index, public.high.rx_index
        material_origin = "released fine-acquisition archive, pixel-averaged coarse material"
    else:
        fine_side = SCALES[scale]["fine"]
        fine, _, provenance = make_material(index, fine_side, cohort=cohort)
        material = pixel_average(fine, fine_side, side)
        tx, rx = band_plan(scale, electrical)["layouts"]["compliant"]
        b = source_matrix(grid, electrical, angles(tx))
        s = receiver_matrix(grid, side, electrical, angles(rx))
        material_origin = "same frozen generator and fine-to-coarse pixel average as acquisition"
    design = "compliant"
    if source_count is not None and source_count != len(tx):
        design = "extended_uniform_benchmark"
        tx = _uniform_ids(source_count)
        b = source_matrix(grid, electrical, angles(tx))
    seed = [ADJOINT_ENTROPY, 0 if cohort == "development" else 1, index, scale, side, len(tx)]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    coefficient = (rng.standard_normal((len(rx), len(tx))) + 1j*rng.standard_normal((len(rx), len(tx))))
    adjoint = s.conj().T @ (coefficient / np.sqrt(2 * len(rx)))
    observation = dict(id=name, cohort=cohort, index=index, scale=scale, side=side,
                       fine_side=SCALES[scale]["fine"], electrical=electrical,
                       material_origin=material_origin, material_family=provenance["family"],
                       material_frozen_peak=provenance["peak"], material_discrete_peak=float(material.max()),
                       material_occupied_cells=int(np.count_nonzero(material)),
                       source_design=design, tx_index=tx.tolist(), rx_index=rx.tolist(),
                       tx_count=len(tx), rx_count=len(rx), adjoint_seed=seed,
                       adjoint_rhs="S^H W; independent complex Gaussian receiver weights, E||W_s||²=1")
    kernel = make_kernel(side, electrical)
    prep = dict(wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu_start)
    return observation, prep, material, kernel, b, adjoint


def _result(result):
    def finite_array(tensor):
        return [value if np.isfinite(value) else None for value in tensor.detach().cpu().tolist()]

    residuals = finite_array(result.source_relative_residual)
    converged = result.source_converged.detach().cpu().tolist()
    iterations = result.source_iterations.detach().cpu().tolist()
    stop = []
    for valid, residual, steps in zip(converged, residuals, iterations):
        if valid:
            reason = "qualified"
        elif residual is None:
            reason = "nonfinite_original_residual"
        elif result.ledger["deadline_exceeded"]:
            reason = "deadline"
        elif result.method == "dense_lu":
            reason = "direct_residual_above_tolerance"
        elif steps >= result.ledger["maxiter"]:
            reason = "iteration_budget"
        else:
            reason = "Krylov_breakdown"
        stop.append(reason)
    return dict(relative_residuals=residuals, absolute_residuals=finite_array(result.source_absolute_residual),
                max_relative_residual=max(residuals) if all(value is not None for value in residuals) else None,
                converged=result.converged, qualified_rhs=sum(converged), source_converged=converged,
                iterations=iterations, source_stop_reason=stop, cost=result.ledger)


def _solve_pair(solver, b, adjoint, options, deadline_seconds):
    start, cpu_start = perf_counter(), process_time()
    deadline = start + deadline_seconds if deadline_seconds else None
    forward = solver.solve_forward(b, deadline=deadline, **options)
    backward = solver.solve(adjoint, adjoint=True, deadline=deadline, **options)
    wall, cpu = perf_counter()-start, process_time()-cpu_start
    elapsed = deadline is not None and (forward.ledger["deadline_exceeded"] or backward.ledger["deadline_exceeded"])
    return dict(wall_seconds=wall, cpu_seconds=cpu, deadline_exceeded=elapsed,
                qualified=forward.converged and backward.converged and not elapsed,
                forward=_result(forward), adjoint=_result(backward))


def benchmark_one(method, material, kernel, b, adjoint, observation, hardware, prep, contract):
    device = torch.device(hardware["device"])
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    start, cpu_start = perf_counter(), process_time()
    row = dict(method=method, observation=observation, hardware=hardware,
               common_input_preparation=prep, contract=contract, warm=[], setup=None, cold=None)
    side = observation["side"]
    try:
        reduced = method == SUPPORT_CONTROL
        solver = FullWaveSolver(kernel, (side, side), material, method="helmholtz9" if reduced else method,
                                device=device, reduce_to_support=reduced,
                                backend=contract["backend"], basis_budget_bytes=contract["basis_budget_bytes"],
                                k=2 * np.pi * observation["electrical"] / DOMAIN_SIZE,
                                side_length=DOMAIN_SIZE, radius=DOMAIN_SIZE/(side*np.sqrt(np.pi)))
        row["setup"] = solver.setup_ledger
        pair = _solve_pair(solver, b, adjoint, contract["options"], contract["pair_deadline_seconds"])
        row.update(cold=pair, qualified=pair["qualified"],
                   status=("qualified" if pair["qualified"] else
                           "time_limit" if pair["deadline_exceeded"] else "unqualified"),
                   cold_total_wall_seconds=solver.setup_ledger["wall_seconds"]+pair["wall_seconds"],
                   cold_total_cpu_seconds=solver.setup_ledger["cpu_seconds"]+pair["cpu_seconds"])
        if pair["qualified"]:
            # Same factor and a genuine fresh zero-initial iterate for each repeat.
            for _ in range(contract["warm_repeats"]):
                repeat = _solve_pair(solver, b, adjoint, contract["options"], contract["pair_deadline_seconds"])
                row["warm"].append(repeat)
        elif contract["warm_repeats"]:
            row["warm_skip_reason"] = "Initial forward and adjoint pair did not qualify"
    except BackendUnavailable as exc:
        row.update(status="unavailable", qualified=False, setup=exc.ledger, error=str(exc))
    except (RuntimeError, MemoryError) as exc:
        row.update(status="runtime_error", qualified=False, error=str(exc), traceback=traceback.format_exc())
    row.update(benchmark_wall_seconds=perf_counter()-start, benchmark_cpu_seconds=process_time()-cpu_start)
    return row


def _runs(args):
    torch.set_num_threads(args.threads)
    hardware = _host(torch.device(args.device))
    indices = _indices(args.indices or ("0" if args.cohort == "development" else "0:12"))
    if args.cohort == "main" and any(i not in range(12) for i in indices):
        raise ValueError("Main indices must be in the 12 registered independent materials")
    if args.cohort == "development" and indices != [0]:
        raise ValueError("The A2 calibration is registered for development material 0")
    scales = _indices(args.scales)
    views = set(_indices(args.sides)) if args.sides else None
    methods = args.methods.split(",")
    if (not methods or any(m not in (*METHODS, SUPPORT_CONTROL) for m in methods) or len(set(methods)) != len(methods)
            or any(scale not in SCALES for scale in scales)):
        raise ValueError("Requested unknown or duplicate A2 comparison arms or scales")
    if args.sources is not None and args.sources not in range(48, 97):
        raise ValueError("The extended benchmark is paired on 48–96 RHS")
    if args.warm_repeats < 0 or (args.pair_deadline_seconds is not None and args.pair_deadline_seconds <= 0):
        raise ValueError("Invalid warm-repeat count or pair deadline")
    contract = dict(options=dict(rtol=args.rtol, maxiter=args.maxiter, restart=args.restart,
                                 check_every=args.check_every, rhs_chunk=args.rhs_chunk),
                    warm_repeats=args.warm_repeats, basis_budget_bytes=args.basis_budget_mib*1024**2,
                    pair_deadline_seconds=args.pair_deadline_seconds, backend=args.backend,
                    arithmetic="complex128", warm_definition="same allocated factor and zero initial iterate")
    count = 0
    for index in indices:
        for scale in scales:
            for side in SCALES[scale]["coarse"]:
                if views is not None and side not in views:
                    continue
                obs, prep, material, kernel, b, rhs = original_inputs(
                    index, scale, side, args.cohort, args.data, args.sources)
                # Rotate arms by the registered case to distribute stable device-order effects.
                offset = (index + scale + side) % len(methods)
                rotated = methods[offset:] + methods[:offset]
                for method in rotated:
                    filename = f'{obs["id"]}__{side}sq__{obs["tx_count"]}rhs__{method}.json'
                    target = args.output / "rows" / filename
                    if target.is_file() and not args.overwrite:
                        saved = json.loads(target.read_text(encoding="utf-8"))
                        if saved["contract"] != contract or saved["hardware"] != hardware or saved["observation"] != obs:
                            raise ValueError(f"Existing A2 row has a different contract: {target}")
                        print("EXISTING", filename, saved["status"], flush=True)
                        count += 1
                        continue
                    row = benchmark_one(method, material, kernel, b, rhs, obs, hardware, prep, contract)
                    _atomic_json(target, row)
                    print(filename, row["status"], f'{row["benchmark_wall_seconds"]:.3f}s', flush=True)
                    count += 1
    if count == 0:
        raise ValueError("The requested A2 view filters selected no registered observations")
    print(f"Recorded {count} A2 pairs", flush=True)


def _summary(root):
    raw = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "rows").glob("*.json"))]
    rows, teams = [], {}
    for row in raw:
        obs, cold, setup = row["observation"], row["cold"], row["setup"]
        method = row["method"]
        warm_wall = [attempt["wall_seconds"] for attempt in row["warm"] if attempt["qualified"]]
        metric = dict(id=obs["id"], cohort=obs["cohort"], object_index=obs["index"],
                      scale=obs["scale"], side=obs["side"], tx=obs["tx_count"], rx=obs["rx_count"],
                      material_peak=obs["material_discrete_peak"], method=method, status=row["status"],
                      backend=None if setup is None else setup["backend"],
                      cold_total_wall_seconds=row.get("cold_total_wall_seconds"),
                      setup_wall_seconds=None if setup is None else setup["wall_seconds"],
                      pair_wall_seconds=None if cold is None else cold["wall_seconds"],
                      warm_pair_wall_seconds=warm_wall,
                      forward_wall_seconds=None if cold is None else cold["forward"]["cost"]["wall_seconds"],
                      adjoint_wall_seconds=None if cold is None else cold["adjoint"]["cost"]["wall_seconds"],
                      forward_max_residual=None if cold is None else cold["forward"]["max_relative_residual"],
                      adjoint_max_residual=None if cold is None else cold["adjoint"]["max_relative_residual"],
                      forward_qualified_rhs=None if cold is None else cold["forward"]["qualified_rhs"],
                      adjoint_qualified_rhs=None if cold is None else cold["adjoint"]["qualified_rhs"])
        if cold:
            metric.update(forward_max_iterations=max(cold["forward"]["iterations"]),
                          adjoint_max_iterations=max(cold["adjoint"]["iterations"]))
        rows.append(metric)
        key = (obs["id"], obs["side"], obs["tx_count"])
        teams.setdefault(key, {})[method] = row
    comparisons = []
    for (name, side, rhs), members in sorted(teams.items()):
        nine = members.get("helmholtz9")
        if not nine:
            continue
        for method, row in members.items():
            if row["method"] == "helmholtz9":
                continue
            matched = row["contract"] == nine["contract"] and row["hardware"] == nine["hardware"]
            both = matched and row["qualified"] and nine["qualified"]
            ratio = row["cold_total_wall_seconds"]/nine["cold_total_wall_seconds"] if both else None
            comparisons.append(dict(id=name, side=side, rhs=rhs, comparison=method,
                                    both_qualified=both, same_contract=matched,
                                    nine_point_status=nine["status"], comparison_status=row["status"],
                                    cold_speedup_nine_vs_comparison=ratio))
    _atomic_json(root / "A2_SUMMARY.json", dict(rows=rows, comparisons=comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--data", type=Path, help="Read concrete offline acquisition materials and public port geometry")
    run.add_argument("--cohort", choices=("main", "development"), default="main")
    run.add_argument("--indices", help="Comma-separated IDs or start:end range")
    run.add_argument("--scales", default="6,8,10")
    run.add_argument("--sides", help="Optional subset of declared coarse side lengths")
    run.add_argument("--methods", default=",".join(METHODS))
    run.add_argument("--device", default="cuda")
    run.add_argument("--backend", choices=("auto", "scipy", "cudss"), default="auto")
    run.add_argument("--sources", type=int, help="Alternative number of uniform benchmark sources from 48 to 96")
    run.add_argument("--warm-repeats", type=int, default=1)
    run.add_argument("--rtol", type=float, default=1.e-8)
    run.add_argument("--maxiter", type=int, default=192)
    run.add_argument("--restart", type=int, default=48)
    run.add_argument("--check-every", type=int, default=4)
    run.add_argument("--rhs-chunk", type=int)
    run.add_argument("--basis-budget-mib", type=int, default=384)
    run.add_argument("--pair-deadline-seconds", type=float)
    run.add_argument("--threads", type=int, default=2)
    run.add_argument("--overwrite", action="store_true")
    summary = commands.add_parser("summarize")
    summary.add_argument("--output", type=Path, required=True)
    mode = parser.parse_args()
    if mode.command == "summarize":
        _summary(mode.output)
    else:
        _runs(mode)
