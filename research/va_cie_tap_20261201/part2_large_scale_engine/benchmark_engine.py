"""Measure the six fixed-material scalar-TM solvers on the same RTX 4060."""
from __future__ import annotations

import argparse
import ctypes
from ctypes.util import find_library
from dataclasses import dataclass
import gc
from itertools import product
import json
import os
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, process_time, time

import numpy as np
import torch

import assets  # Locate the inherited modules.
from benchmark_a2 import _host, _result
from gpu_guard import GPUAvailability, contended_path
from large_data import (DOMAIN_SIZE, SCALES, _atomic_json, _uniform_ids, angles, case_name,
                        coords, load_offline, load_online, make_kernel, receiver_matrix,
                        source_matrix)
from large_helmholtz import BackendUnavailable
from volume_engine import VolumeEngine


METHODS = ("helmholtz9_support", "helmholtz9", "helmholtz5", "periodic_gmres",
           "fft_bicgstab", "dense_lu")
WIDTHS = (8, 16, 32, 48, 64, 72)
VIEWS = ((6, 96), (6, 128), (8, 128), (10, 160), (10, 192))
PEAKS = (8, 12, 16)


class _NvmlMemory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class _NvmlBusy(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class DevicePeak:
    """Device-wide sampled peak also sees allocations made directly by cuDSS."""

    def __init__(self, device, sample_seconds=.05, *, utilization=False):
        self.sample_seconds = sample_seconds
        self.samples = []
        self.utilization = [] if utilization else None
        self.started = perf_counter()
        self.thread = None
        self.stop = Event()
        if device.type != "cuda":
            return
        library = find_library("nvml") or "nvml.dll"
        try:
            self.library = ctypes.CDLL(library)
        except OSError:
            return
        self.handle = ctypes.c_void_p()
        if self.library.nvmlInit_v2() != 0:
            return
        # XINAN has one NVIDIA device; all formal rows use cuda:0.
        if self.library.nvmlDeviceGetHandleByIndex_v2(device.index or 0, ctypes.byref(self.handle)):
            self.library.nvmlShutdown()
            return
        self._sample()
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def _sample(self):
        state = _NvmlMemory()
        if self.library.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(state)) == 0:
            self.samples.append(state.used)
        if self.utilization is not None:
            busy = _NvmlBusy()
            query = getattr(self.library, "nvmlDeviceGetUtilizationRates", None)
            if query is not None and query(self.handle, ctypes.byref(busy)) == 0:
                self.utilization.append(dict(seconds=perf_counter()-self.started,
                                             gpu_percent=busy.gpu, memory_percent=busy.memory))

    def _run(self):
        while not self.stop.wait(self.sample_seconds):
            self._sample()

    def finish(self):
        if self.thread is not None:
            self.stop.set()
            self.thread.join()
            self._sample()
            self.library.nvmlShutdown()
        if not self.samples:
            return None
        result = dict(device_global_sampled_peak_bytes=max(self.samples),
                      device_global_before_bytes=self.samples[0],
                      sample_period_seconds=self.sample_seconds, samples=len(self.samples))
        if self.utilization is not None:
            result["utilization"] = self.utilization
        return result


@dataclass(frozen=True)
class Fixture:
    observation: dict
    material: np.ndarray
    kernel: np.ndarray
    b: np.ndarray
    adjoint: np.ndarray
    prep: dict


def load_fixture(data, cohort, index, scale, side, peak, *, scaling=False):
    start, cpu = perf_counter(), process_time()
    name = case_name(index, scale, cohort=cohort, peak=peak)
    public = load_online(data, name, side, "compliant", include_low=False)
    offline = load_offline(data, name, side)
    material = offline.material
    electrical = public.high.electrical
    tx, rx = public.high.tx_index, public.high.rx_index
    if scaling:
        tx = _uniform_ids(max(WIDTHS))
    b = source_matrix(coords(side), electrical, angles(tx)) if scaling else public.high.B
    seed = [2026120102, ("development", "main", "contrast").index(cohort), index, scale, side, peak or 0]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    shape = len(rx), len(tx)
    weights = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2 * len(rx))
    rhs = public.high.S.conj().T @ weights
    kernel = make_kernel(side, electrical)
    occupied = int(np.count_nonzero(material))
    obs = dict(id=name, cohort=cohort, index=index, scale=scale, electrical=electrical, side=side,
               family=offline.provenance["family"], peak_label=offline.provenance["peak"],
               sampled_peak=float(material.max()), support_cells=occupied,
               full_to_support_rows=side**2 / occupied if occupied else None,
               tx_index=tx.tolist(), rx_index=rx.tolist(), tx_count=len(tx), rx_count=len(rx),
               adjoint_seed=seed, source_design="near_uniform_from_same_master" if scaling else "sealed_compliant",
               observation_origin=str(data))
    prep = dict(wall_seconds=perf_counter() - start, cpu_seconds=process_time() - cpu)
    return Fixture(obs, material, kernel, b, rhs, prep)


def solve_pair(solver, b, adjoint, options, pair_limit):
    start, cpu = perf_counter(), process_time()
    deadline = None if pair_limit is None else start + pair_limit
    forward = _result(solver.solve_forward(b, **options, deadline=deadline))
    backward = _result(solver.solve(adjoint, **options, adjoint=True, deadline=deadline))
    return dict(wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu,
                qualified=forward["converged"] and backward["converged"],
                deadline_exceeded=(forward["cost"]["deadline_exceeded"] or
                                   backward["cost"]["deadline_exceeded"]),
                forward=forward, adjoint=backward)


def setup_engine(fixture, method, device, backend, contract):
    obs = fixture.observation
    side = obs["side"]
    return VolumeEngine(
        fixture.kernel, (side, side), fixture.material,
        method="helmholtz9" if method == METHODS[0] else method,
        reduce_to_support=method == METHODS[0], crop_support=contract["crop_support"],
        diagonal_shift=contract["diagonal_shift"], k=2*np.pi*obs["electrical"]/DOMAIN_SIZE,
        side_length=DOMAIN_SIZE, radius=DOMAIN_SIZE/(side*np.sqrt(np.pi)),
        stream_local=contract.get("stream_local", False),
        basis_budget_bytes=contract["basis_budget_bytes"], device=device, backend=backend)


def _row(fixture, method, hardware, contract, *, scaling):
    device = torch.device(hardware["device"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    gc.collect()
    peak = DevicePeak(device)
    start, cpu = perf_counter(), process_time()
    clock_start = time()
    solver = None
    row = dict(method=method, observation=fixture.observation, common_input_preparation=fixture.prep,
               hardware=hardware, contract=contract, panel="scaling" if scaling else "benchmark",
               status="unqualified", qualified=False, utc_start=clock_start, remote_pid=os.getpid())
    try:
        solver = setup_engine(fixture, method, device, contract["backend"], contract)
        row["setup"] = solver.setup_ledger
        options, cap = contract["options"], contract["pair_limit_seconds"]
        if scaling:
            row["scaling"] = []
            for width in WIDTHS:
                indices = np.arange(width) * len(fixture.observation["tx_index"]) // width
                start_pair, cpu_pair = perf_counter(), process_time()
                pair = solve_pair(solver, fixture.b[:, indices], fixture.adjoint[:, indices], options, cap)
                pair["source_selection_wall_seconds"] = perf_counter()-start_pair-pair["wall_seconds"]
                pair["source_selection_cpu_seconds"] = process_time()-cpu_pair-pair["cpu_seconds"]
                pair["tx_count"] = width
                pair["tx_index"] = np.asarray(fixture.observation["tx_index"])[indices].tolist()
                pair["total_if_factor_built_for_width_once_wall_seconds"] = (
                    fixture.prep["wall_seconds"] + solver.setup_ledger["wall_seconds"] +
                    pair["source_selection_wall_seconds"] + pair["wall_seconds"])
                row["scaling"].append(pair)
            row["qualified"] = all(pair["qualified"] for pair in row["scaling"])
            row["status"] = "qualified" if row["qualified"] else "one_or_more_unqualified_widths"
        else:
            cold = solve_pair(solver, fixture.b, fixture.adjoint, options, cap)
            row["cold"] = cold
            row["cold_total_wall_seconds"] = fixture.prep["wall_seconds"] + perf_counter()-start
            row["cold_total_cpu_seconds"] = fixture.prep["cpu_seconds"] + process_time()-cpu
            row["qualified"] = cold["qualified"]
            row["status"] = ("qualified" if cold["qualified"] else
                             "time_limit" if cold["deadline_exceeded"] else "unqualified")
            row["warm"] = []
            if cold["qualified"]:
                for _ in range(contract["warm_repeats"]):
                    row["warm"].append(solve_pair(solver, fixture.b, fixture.adjoint, options, cap))
            else:
                row["warm_skip_reason"] = "The cold pair did not satisfy both original residual tests."
    except BackendUnavailable as error:
        row.update(status="unavailable", error=str(error), setup=error.ledger)
    except torch.OutOfMemoryError as error:
        row.update(status="device_oom", error=str(error))
    finally:
        if solver is not None:
            solver.close()
        row["measured_wall_seconds"] = perf_counter()-start
        row["measured_cpu_seconds"] = process_time()-cpu
        row["utc_end"] = time()
        row["device_peak"] = peak.finish()
    return row


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=("development", "main", "contrast", "scaling"), required=True)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--views", nargs="+", help="Grid keys such as 6:96 8:128")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", choices=("cudss", "scipy"), default="cudss")
    parser.add_argument("--pair-limit-seconds", type=float, default=100)
    parser.add_argument("--basis-budget-mib", type=int, default=384)
    parser.add_argument("--rhs-chunk", type=int)
    parser.add_argument("--maxiter", type=int, default=192)
    parser.add_argument("--restart", type=int, default=48)
    parser.add_argument("--warm-repeats", type=int, default=1)
    parser.add_argument("--historical-product", action="store_true")
    parser.add_argument("--no-crop", action="store_true")
    parser.add_argument("--exclusive", action="store_true")
    return parser.parse_args()


def main():
    args = parse()
    print("PART2_PID", os.getpid(), flush=True)
    torch.set_num_threads(1)
    hardware = _host(torch.device(args.device))
    views = VIEWS if not args.views else tuple(tuple(map(int, view.split(":"))) for view in args.views)
    if not all(view in VIEWS for view in views):
        raise ValueError("Views must be registered Track A grids")
    if len(args.methods) != len(set(args.methods)):
        raise ValueError("Methods cannot repeat")
    if args.panel == "development":
        cohort, pairs = "development", ((0, None),)
    elif args.panel == "contrast":
        cohort, pairs = "contrast", tuple(product(range(4), PEAKS))
    else:
        cohort = "main"
        pairs = ((0, None),) if args.panel == "scaling" else tuple((i, None) for i in range(12))
    contract = dict(backend=args.backend, crop_support=not args.no_crop,
                    diagonal_shift=not args.historical_product,
                    exclusive_gpu=args.exclusive,
                    warm_repeats=args.warm_repeats, pair_limit_seconds=args.pair_limit_seconds,
                    basis_budget_bytes=args.basis_budget_mib*1024**2,
                    options=dict(rtol=1e-8, maxiter=args.maxiter, restart=args.restart,
                                 check_every=4, rhs_chunk=args.rhs_chunk))
    monitor = GPUAvailability(args.exclusive and torch.device(args.device).type == "cuda")
    for (scale, side), (index, peak) in product(views, pairs):
        fixture = load_fixture(args.data, cohort, index, scale, side, peak, scaling=args.panel == "scaling")
        rotation = (index + side + scale + (peak or 0)) % len(args.methods)
        for method in (*args.methods[rotation:], *args.methods[:rotation]):
            label = f'{fixture.observation["id"]}__{side}sq__{method}'
            target = args.output / args.panel / (label + ".json")
            if target.exists():
                old = json.loads(target.read_text(encoding="utf-8"))
                if (old["contract"] != contract or old["hardware"] != hardware or
                        old["observation"] != fixture.observation):
                    raise ValueError(f"Saved row differs from this experiment: {target}")
                print(f"EXISTING {label} {old['status']}", flush=True)
                continue
            attempt = 1
            while True:
                snapshot = monitor.ready()
                row = _row(fixture, method, hardware, contract, scaling=args.panel == "scaling")
                if not (interference := monitor.uncertainty(snapshot)):
                    break
                row["competing_gpu_clients"] = interference
                _atomic_json(contended_path(target, attempt), row)
                print("CONTENDED", label, attempt, flush=True)
                attempt += 1
            _atomic_json(target, row)
            print(f"{label} {row['status']} {row['measured_wall_seconds']:.3f}s", flush=True)
    monitor.close()


if __name__ == "__main__":
    main()
