"""Run the six frozen routes using only public complex training observations."""
from __future__ import annotations

import argparse
import gc
from itertools import product
import json
from math import log, pi, sqrt
import os
from pathlib import Path
from time import perf_counter, process_time, time

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F

import assets
from benchmark_engine import DevicePeak
from cie_band import CIEBand, METHODS
from gpu_guard import GPUAvailability, contended_path
from inverse_physics import BandModel, gauss_newton_step
from large_data import _atomic_json, _atomic_npz, coords
from multiband_data import SCHEDULES, VIEWS, cases, load_online


DEFAULTS = dict(upper=20., points_per_wavelength=24, first_fraction=.20, terminal_fraction=.44,
                prefix_seconds=6., prefix_max_steps=8, maxiter=192, restart=48, max_contrast_change=1.25,
                auxiliary_steps=60, audit_every=20, cg_iterations=2, max_gn_steps=12,
                cie_time_fraction=.84, common_polish_max_steps=2,
                seed_sigma_fraction=sqrt(2*log(2))/(4*pi), prefix_discrepancy=1.05,
                vl_depths=[1., .25, 0.])


def stage_ends(total, frequencies, settings):
    first = settings["first_fraction"]
    terminal = settings["terminal_fraction"]
    middle = (1.-first-terminal)/(len(frequencies)-2)
    return np.cumsum(np.asarray([first, *([middle]*(len(frequencies)-2)), terminal])*total)


def move_material(material, side, model):
    if material is None:
        return torch.zeros_like(model.upper)
    if material.numel() != side**2:
        old = int(material.numel()**.5)
        material = F.interpolate(material.reshape(1, 1, old, old), size=(side, side),
                                 mode="bilinear", align_corners=False).reshape(-1)
    return material.clamp_min(0).minimum(model.upper)


def first_band_seed(model, air, deadline, *, seed_image=None):
    # Magnitude of the coherent Born-adjoint image offers a seed even when the
    # signed derivative from air points outside the nonnegative material cone.
    if air is None or perf_counter() >= deadline:
        return air
    if seed_image is None:
        adjoint = model.ports.adjoint(model.ports.Y)
        seed_image = (model.b.conj()*adjoint).sum(1).abs()*model.roi
    side = model.shape[0]
    host = seed_image.reshape(model.shape).cpu().numpy()
    smooth = gaussian_filter(host, sigma=side*model.settings["seed_sigma_fraction"], mode="constant")
    shape = torch.as_tensor(smooth.reshape(-1), device=model.device)*model.roi
    shape /= shape.max().clamp_min(1e-30)
    for peak in (1., 2., 4., 8., 16.):
        if deadline-perf_counter() < .7*model.typical_audit():
            break
        candidate = model.audit(shape*peak, deadline, stage=f"born_seed_peak_{peak:g}")
        if candidate is not None and candidate is model.best:
            break
        if candidate is not None:
            candidate.close()
    noise_ratio = float(model.band.noise_sigma*model.ports.mask.sum().sqrt()/model.ports.y2.sqrt())
    polish(model, deadline, label="shared_1lambda_dbim", max_steps=model.settings["prefix_max_steps"],
           discrepancy=model.settings["prefix_discrepancy"]*noise_ratio)
    return model.best


def polish(model, deadline, *, label, max_steps=None, local_entry=None, discrepancy=None):
    if max_steps is None:
        max_steps = model.settings["max_gn_steps"]
    local = model.best if local_entry is None else local_entry
    for _ in range(max_steps):
        if local is None or deadline-perf_counter() < 3.*model.typical_audit():
            break
        if discrepancy is not None and local.row["train_residual"] <= discrepancy:
            model.receipts.append(dict(kind="discrepancy_stop", threshold=discrepancy,
                                       train_residual=local.row["train_residual"]))
            break
        candidate = gauss_newton_step(model, local, deadline,
                                      iterations=model.settings["cg_iterations"], stage=label)
        if candidate is None:
            break
        if local is not model.best:
            local.close()
        local = candidate
    if local is not None and local is not model.best:
        local.close()


def _consider(model, route, deadline, label):
    if deadline-perf_counter() < .70*model.typical_audit():
        return
    if model.best is not None and torch.equal(route.material.to(torch.float64), model.best.material):
        return
    initial = None if model.best is None else model.best.current
    trial = model.audit(route.material, deadline, stage=label, initial=initial)
    if trial is not None and trial is not model.best:
        trial.close()


def alternating(model, method, entry, deadline):
    if entry is None or deadline-perf_counter() < 1.8*model.typical_audit():
        return
    route = CIEBand(model, method, entry)
    start = perf_counter()
    interval = deadline-start
    windows = (.24, .48, 1.)
    for stage, (beta, depth, fraction) in enumerate(zip(
            (6., 2., .5), model.settings["vl_depths"], windows, strict=True)):
        until = start+fraction*interval
        if perf_counter() >= until:
            continue
        route.configure(stage, beta, depth)
        stage_stats = dict(kind="alternating", begun_wall=perf_counter()-model.started,
                           material_beta=beta, current_beta=route.current_beta, optical_depth=route.depth,
                           **route.init_record)
        model.receipts.append(stage_stats)
        steps = 0
        for j in range(model.settings["auxiliary_steps"]):
            if j % 4 == 0:
                if model.device.type == "cuda":
                    torch.cuda.synchronize(model.device)
                if until-perf_counter() < .90*model.typical_audit():
                    break
            route.step()
            steps += 1
            if steps % model.settings["audit_every"] == 0 and until-perf_counter() > 1.50*model.typical_audit():
                _consider(model, route, until, f"cie_stage_{stage}_checkpoint_{steps}")
        if steps:
            _consider(model, route, until, f"cie_stage_{stage}_end")
        stage_stats.update(auxiliary_updates=steps, completed_wall=perf_counter()-model.started,
                           exit="update_ceiling" if steps == model.settings["auxiliary_steps"]
                           else "wall_clock_or_audit_reserve")


def _tensor_storage(model, frequency, arrays):
    prefix = f"f{frequency}_"
    if model.materials:
        arrays[prefix+"candidate_materials"] = np.stack(model.materials)
        arrays[prefix+"candidate_prediction"] = np.stack(model.predictions)
    if model.best is not None:
        index = model.best.row["array_index"]
        arrays[prefix+"material"] = arrays[prefix+"candidate_materials"][index]
        arrays[prefix+"prediction"] = arrays[prefix+"candidate_prediction"][index]


@torch.no_grad()
def shared_prefix(data, output, case, side, device, settings):
    target = output / "prefix" / case.id
    known = target.with_suffix(".json")
    archive = target.with_suffix(".npz")
    if known.is_file():
        record = json.loads(known.read_text(encoding="utf-8"))
        if record["settings"] != settings or record["device"] != str(device) or not archive.is_file():
            raise ValueError(f"Existing shared seed has a different contract: {known}")
        with np.load(archive, allow_pickle=False) as data:
            return record, dict(data)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    peak = DevicePeak(device)
    start, cpu = perf_counter(), process_time()
    scan = load_online(data, case.id, side, frequencies=(1,),
                       points_per_wavelength=settings["points_per_wavelength"])
    band_side = scan.band_sides[0]
    model = BandModel(scan.bands[0], (band_side, band_side),
                      (coords(band_side)**2).sum(axis=1) <= .25, device, settings, start)
    limit = start + settings["prefix_seconds"]
    best = first_band_seed(model, model.audit(torch.zeros_like(model.upper), limit,
                                              stage="shared_air_reference"), limit)
    if best is None:
        raise RuntimeError(f"Shared 1λ seed was not audited within budget for {case.id}")
    arrays = dict(material=best.material.cpu().numpy(), original_current=best.current.cpu().numpy(),
                  prediction=best.prediction.cpu().numpy(),
                  candidate_materials=np.stack(model.materials), candidate_prediction=np.stack(model.predictions))
    best.close()
    _atomic_npz(archive, **arrays)
    record = dict(observation=case.id, device=str(device), settings=settings,
                  wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu,
                  side=band_side, selected_index=best.row["array_index"], counts=dict(model.counts),
                  events=model.receipts, device_peak=peak.finish())
    _atomic_json(known, record)
    print("PREFIX", case.id, f'{record["wall_seconds"]:.2f}s', flush=True)
    return record, arrays


@torch.no_grad()
def reconstruct(data, case, side, schedule, method, device, seconds, settings, prefix):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    peak = DevicePeak(device)
    prefix_record, prefix_arrays = prefix
    real_start, real_cpu = perf_counter(), process_time()
    clock_start = time()
    start = real_start-prefix_record["wall_seconds"]
    cpu = real_cpu-prefix_record["cpu_seconds"]
    frequencies = SCHEDULES[case.scale][schedule]
    precompute = 0.
    timing = stage_ends(seconds, frequencies, settings)
    warm = torch.as_tensor(prefix_arrays["material"], device=device)
    seed_index = prefix_record["selected_index"]
    selected = next(row for row in prefix_record["events"] if row.get("array_index") == seed_index)
    previous_end = timing[0]
    stages = [dict(frequency=1, side=prefix_record["side"], deadline_seconds=float(previous_end),
                   planned_window_seconds=float(previous_end), status="shared_1lambda",
                   selected_index=seed_index, selected_phi=selected["phi"],
                   selected_train_residual=selected["train_residual"],
                   stage_wall_seconds=prefix_record["wall_seconds"],
                   stage_cpu_seconds=prefix_record["cpu_seconds"], counts=prefix_record["counts"])]
    arrays = {f"f1_{name}": array for name, array in prefix_arrays.items() if name != "original_current"}
    for frequency, end in zip(frequencies[1:], timing[1:], strict=True):
        deadline = start+float(end)
        spent0, cpu0 = perf_counter(), process_time()
        if spent0 >= deadline:
            stages.append(dict(frequency=frequency, deadline_seconds=float(end),
                               status="budget_expired_before_band"))
            continue
        scan = load_online(data, case.id, side, frequencies=(frequency,),
                           points_per_wavelength=settings["points_per_wavelength"])
        band, local_side = scan.bands[0], scan.band_sides[0]
        roi = (coords(local_side)**2).sum(axis=1) <= .25
        model = BandModel(band, (local_side, local_side), roi, device, settings, start)
        precompute += perf_counter()-spent0
        incoming = move_material(warm, local_side, model)
        air = model.audit(torch.zeros_like(incoming), deadline, stage="air_reference")
        entry = (air if not bool(torch.count_nonzero(incoming)) else
                 model.audit(incoming, deadline, stage="frequency_handoff"))
        if method == "dbim":
            polish(model, deadline, label="dbim", local_entry=entry)
        else:
            remaining = max(0, deadline-perf_counter())
            auxiliary_end = perf_counter()+settings["cie_time_fraction"]*remaining
            alternating(model, method, entry if entry is not None else model.best, auxiliary_end)
            if entry is not None and entry is not model.best:
                entry.close()
            polish(model, deadline, label="common_maxwell_polish", max_steps=settings["common_polish_max_steps"])
        best = model.best
        _tensor_storage(model, frequency, arrays)
        if best is not None:
            warm = best.material
            best.close()
        if entry is not None and entry is not best:
            entry.close()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        stages.append(dict(frequency=frequency, side=local_side, deadline_seconds=float(end),
                           planned_window_seconds=float(end-previous_end),
                           stage_wall_seconds=perf_counter()-spent0, stage_cpu_seconds=process_time()-cpu0,
                           status="selected" if best is not None else "unqualified",
                           selected_index=None if best is None else best.row["array_index"],
                           selected_phi=None if best is None else best.row["phi"],
                           selected_train_residual=None if best is None else best.row["train_residual"],
                           tx=band.nt, rx=band.nr, noise_sigma=band.noise_sigma,
                           tx_index=band.tx_index.tolist(), rx_index=band.rx_index.tolist(),
                           counts=dict(model.counts), events=model.receipts))
        previous_end = end
        del model, air, entry, best
    elapsed = perf_counter()-start
    out = dict(observation=case.id, scale=case.scale, side=side, schedule=schedule,
               frequencies=list(frequencies), method=method, device=str(device),
               budget_seconds=seconds, settings=settings, port_setup_wall_seconds=precompute,
               run_wall_seconds=elapsed, run_cpu_seconds=process_time()-cpu,
               actual_route_wall_seconds=perf_counter()-real_start,
               actual_route_cpu_seconds=process_time()-real_cpu,
               shared_prefix_wall_seconds=prefix_record["wall_seconds"],
               shared_prefix_cpu_seconds=prefix_record["cpu_seconds"],
               shared_prefix_selected_index=prefix_record["selected_index"],
               utc_start=clock_start, utc_end=time(), remote_pid=os.getpid(),
               status="selected" if f"f{frequencies[-1]}_material" in arrays else "missing_final_band",
               device_peak=peak.finish(), stages=stages)
    return out, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, required=True, help="Only the online/ subtree is used")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort", choices=("development", "main", "fresh", "exposed"), required=True)
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--views", nargs="+", help="Filters such as 6:96 8:128")
    parser.add_argument("--schedules", nargs="+", default=("dense", "sparse"), choices=("dense", "sparse"))
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--prefix-root", type=Path)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--basis-budget-mib", type=int, help="Override the per-source-batch work area")
    parser.add_argument("--backend", choices=("cudss", "scipy"), default="cudss")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--exclusive", action="store_true")
    args = parser.parse_args()
    print("PART2_PID", os.getpid(), flush=True)
    torch.set_num_threads(1)
    settings = dict(DEFAULTS, backend=args.backend)
    budget = {}
    if args.settings:
        config = json.loads(args.settings.read_text(encoding="utf-8"))
        settings.update(config["settings"])
        budget = config["seconds_by_view"]
    if args.basis_budget_mib is not None:
        if args.basis_budget_mib < 1:
            parser.error("The source-batch work area must be positive.")
        settings["basis_budget_bytes"] = args.basis_budget_mib*2**20
    if args.cohort != "development" and (not args.settings or args.seconds is not None):
        parser.error("Main runs require the frozen settings and their stored time budgets.")
    picked = tuple(item for item in cases(args.cohort) if not args.case or item.id in args.case)
    if not picked:
        parser.error("Filters selected no registered cases.")
    elapsed = perf_counter()
    device = torch.device(args.device)
    monitor = GPUAvailability(args.exclusive and device.type == "cuda")
    seed_root = args.out if args.prefix_root is None else args.prefix_root
    for case in picked:
        prefix = None
        for side in VIEWS[case.scale]:
            view = f"{case.scale}:{side}"
            if args.views and view not in args.views:
                continue
            seconds = float(args.seconds if args.seconds is not None else budget[view])
            if seconds <= 0:
                parser.error("Time must be positive.")
            if prefix is None:
                target = (seed_root/"prefix"/case.id).with_suffix(".json")
                attempt = 1
                while prefix is None:
                    snapshot = monitor.ready()
                    already_sealed = target.is_file()
                    prefix = shared_prefix(args.online, seed_root, case, side, device, settings)
                    if already_sealed or not (interference := monitor.uncertainty(snapshot)):
                        break
                    record, images = prefix
                    rejected = contended_path(target, attempt)
                    _atomic_json(rejected, dict(record, competing_gpu_clients=interference))
                    target.with_suffix(".npz").replace(rejected.with_suffix(".npz"))
                    target.unlink()
                    prefix = None
                    attempt += 1
            combinations = tuple(product(args.schedules, args.methods))
            offset = (case.index+side) % len(combinations)
            for schedule, method in (*combinations[offset:], *combinations[:offset]):
                path = args.out / case.id / f"{side}sq" / schedule / method
                record_path, array_path = path.with_suffix(".json"), path.with_suffix(".npz")
                if record_path.exists():
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    if record["settings"] != settings or record["budget_seconds"] != seconds or not array_path.is_file():
                        raise ValueError(f"Existing row differs from the frozen experiment: {record_path}")
                    print("EXISTING", case.id, side, schedule, method, record["status"], flush=True)
                    continue
                attempt = 1
                while True:
                    snapshot = monitor.ready()
                    row, arrays = reconstruct(args.online, case, side, schedule, method,
                                              device, seconds, settings, prefix)
                    if not (interference := monitor.uncertainty(snapshot)):
                        break
                    rejected = contended_path(record_path, attempt)
                    _atomic_npz(rejected.with_suffix(".npz"), **arrays)
                    _atomic_json(rejected, dict(row, competing_gpu_clients=interference))
                    print("CONTENDED", case.id, side, schedule, method, attempt, flush=True)
                    attempt += 1
                output0 = perf_counter()
                _atomic_npz(array_path, **arrays)
                row["array_write_wall_seconds"] = perf_counter()-output0
                row["end_to_end_wall_seconds_before_json"] = row["run_wall_seconds"]+row["array_write_wall_seconds"]
                _atomic_json(record_path, row)
                print(case.id, side, schedule, method, row["status"],
                      f'{row["end_to_end_wall_seconds_before_json"]:.2f}s', flush=True)
    monitor.close()
    print(f"Queue completed in {perf_counter()-elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
