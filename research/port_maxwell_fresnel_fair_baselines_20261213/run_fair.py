"""Time one method using only frozen Fresnel online packets."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


TARGETS = ("target-01", "target-03")
METHODS = ("cie", "tsom", "cg", "dbim_direct", "dbim_continuation")
CALIBRATION = "TwoSpheres-treams-full-helicity-L10-iop_processed"
FIT_CHANNELS = {"target-01": 28107, "target-03": 28081}
BUDGET = 210.0


def safe_json(value):
    if isinstance(value, dict):
        return {k: safe_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_json(v) for v in value]
    if isinstance(value, (np.integer, np.bool_, np.floating)):
        return safe_json(value.item())
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_json(path, report):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(safe_json(report), ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    pending.replace(path)


def gpu_name(cp):
    name = cp.cuda.runtime.getDeviceProperties(0)["name"]
    return name.decode() if isinstance(name, bytes) else name


def load_packet(online, target):
    from fresnel_dbim import Calibration, load_online

    calibration = Calibration.load(online / "calibration.json")
    if calibration.id != CALIBRATION:
        raise ValueError(f"Unexpected calibration: {calibration.id}")
    return calibration, *load_online(online, target, calibration)


class Checkpoints:
    """Timestamp completed materials on the host and preserve causal prefixes."""

    def __init__(self, cp, start, directory, metadata):
        self.cp, self.start, self.directory = cp, start, directory
        self.metadata = metadata
        self.budget = self.last = self.stage_one = None
        self.budget_written = False

    def write(self, label, snapshot, **additional):
        from run_fresnel_t4 import save_material

        if snapshot is None:
            raise RuntimeError(f"No candidate for {label}")
        material, record = snapshot
        folder = self.directory / label
        folder.mkdir(parents=True, exist_ok=True)
        save_material(folder / "material.npz", material)
        write_json(folder / "checkpoint.json", {**self.metadata, **record, **additional, "endpoint": label})

    def observe(self, material, step, stage, stage_step, *, budget=True, terminal=True,
                source="completed_material_update"):
        if not isinstance(material, np.ndarray):
            material = self.cp.asnumpy(material)
        material = np.array(material, dtype=np.float32, copy=True)
        self.cp.cuda.get_current_stream().synchronize()
        elapsed = perf_counter() - self.start
        snapshot = material, dict(step=int(step), stage=int(stage), stage_step=int(stage_step),
                                  elapsed_s=elapsed, clock_point=source)
        if terminal:
            previous = self.last
            if previous is not None and previous[1]["stage"] == 0 and stage == 1:
                self.stage_one = previous
                self.write("stage1", self.stage_one)
            self.last = snapshot
        if budget and elapsed <= BUDGET:
            self.budget = snapshot
        if elapsed > BUDGET and self.budget is not None and not self.budget_written:
            self.write("budget210", self.budget)
            self.budget_written = True
            print(f"210 s material sealed at {self.budget[1]}", flush=True)
        if terminal and step and (step == 1 or step % 25 == 0):
            print(f"stage={stage + 1} step={step} elapsed={elapsed:.2f}s", flush=True)

    def contrast(self, contrast, event):
        chi = self.cp.asnumpy(contrast.real).reshape((24,) * 3)
        material = np.stack((chi, np.zeros_like(chi)))
        self.observe(material, event["step"], event["stage"], event["stage_step"])


def fit_subspace(args, model, keys, wave, cp, checkpoints):
    from cie3d import PAPER_STAGES, fresnel_cie_block, solve_cie3d
    from fresnel_dbim import FresnelPorts

    blocks = []
    for freq in np.unique(keys[:, 0]):
        rows = np.flatnonzero(keys[:, 0] == freq)
        ports = FresnelPorts(model.geometry, keys[rows], cp, np.complex64)
        backend = model.backend(int(freq))
        blocks.append(fresnel_cie_block(ports, wave[rows], model.calibration.by_frequency[int(freq)],
                                        backend.greengrid,
                                        lambda x, provider=backend: provider.greengrid(x, adjoint=True)))
    if args.method == "cie":
        checkpoints.observe(np.zeros((2, 24, 24, 24), np.float32), 0, 0, 0)
        result = solve_cie3d(
            blocks, (24,) * 3, xp=cp, stages=PAPER_STAGES, noise_relative=.10,
            bounds=((0., 7.), (0., 0.)), host_coefficients=False,
            on_iterate=checkpoints.contrast, return_currents=False
        )
    else:
        from fair_tsom import solve_tsom

        result = solve_tsom(blocks, (24,) * 3, xp=cp, stages=((6, 1000), (10, 1000)),
                            noise_relative=.10, host_coefficients=False, on_iterate=checkpoints.contrast)
    return {k: v for k, v in result.items() if k not in {"contrast", "auxiliary_currents"}}


def fit_cg(model, keys, wave, checkpoints):
    from fair_cg import fit_fair_cg

    def observe(material, _prediction, event):
        step = event["step"]
        checkpoints.observe(material, step, 0, step, budget=False, source="original_vie_refreshed")

    def propose(material, step):
        checkpoints.observe(material, step, 0, step, terminal=False, source="completed_frozen_field_update")

    result = fit_fair_cg(model, keys, wave, on_checkpoint=observe, on_proposal=propose,
                         include_checkpoint_wave=False)
    return dict(stop=result.stop_reason, history=result.history, optimizer_wall_s=result.fit_seconds)


def fit_dbim(args, model, keys, wave, checkpoints):
    from fresnel_dbim import _BudgetReached
    from run_fresnel_t4 import continuation_initial

    initial, prefix, accepted = None, None, 0
    if args.method == "dbim_continuation":
        args.bootstrap_grid, args.bootstrap_max_mhz, args.coarse_seed = 12, 5000, "air"
        args.refine_residual, args.ridge, args.smoothness = True, 5e-5, 1e-3
        initial, prefix = continuation_initial(model, keys, wave, 45., args)

    def observe(material, _prediction, event):
        nonlocal accepted
        accepted += int(event["event"] == "accepted")
        checkpoints.observe(material, accepted, 0, accepted)

    def fit(seed):
        remaining = max(0., BUDGET - (perf_counter() - checkpoints.start))
        model.options = replace(model.options, budget_seconds=remaining)
        return model.fit(keys, wave, initial=seed, on_checkpoint=observe)

    try:
        result = fit(initial)
    except (ArithmeticError, _BudgetReached) as failure:
        if prefix is None:
            raise
        prefix["fine_initial_rejected"] = str(failure) or "time_budget_in_seeded_original_audit"
        result = fit(None)
    return dict(stop=result.stop_reason, history=result.history, continuation_prefix=prefix,
                optimizer_wall_s=result.fit_seconds)


def main(args):
    sys.path.insert(0, str(args.refine.resolve().parent))
    sys.path.insert(0, str(args.refine.resolve()))
    import cupy as cp
    import scipy
    from fresnel_dbim import FresnelDBIM, LMOptions
    from gpu_backend import FrequencyBackends

    folder = args.out / args.target / args.method
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "fit.json").exists():
        raise FileExistsError(folder / "fit.json")
    setup = perf_counter()
    device = gpu_name(cp)
    cp.zeros((1,), dtype=cp.float32)
    cp.cuda.get_current_stream().synchronize()
    start = perf_counter()
    calibration, keys, waveform, _design = load_packet(args.online, args.target)
    if len(keys) != FIT_CHANNELS[args.target]:
        raise ValueError(f"Unexpected count of PP channels: {len(keys)}")
    geometry = calibration.geometry(24, .160, center_z_m=0.)
    state_method = "jacobi_recycle" if args.method == "dbim_direct" else "jacobi_fast"
    factory = FrequencyBackends(16, state_method, warm_ports=True, residual_refinement=True)
    model = FresnelDBIM(geometry, calibration, factory, xp=cp, reciprocal=True,
                       options=LMOptions(steps=18, cg_steps=10, loss_max=0., eps_max=8.,
                                         ridge=5e-5, smoothness=1e-3))
    metadata = dict(target=args.target, method=args.method, device=device, calibration_id=calibration.id,
                    n=24, width_mm=160, center_z_mm=0., budget_s=BUDGET, fit_channels=len(keys),
                    state_solver=state_method, runtime_init_s=start - setup)
    checkpoints = Checkpoints(cp, start, folder, metadata)
    print(f"Started {args.target} {args.method} on {device}", flush=True)
    if args.method in ("cie", "tsom"):
        result = fit_subspace(args, model, keys, waveform, cp, checkpoints)
    elif args.method == "cg":
        result = fit_cg(model, keys, waveform, checkpoints)
    else:
        result = fit_dbim(args, model, keys, waveform, checkpoints)
    cp.cuda.get_current_stream().synchronize()
    measured_wall = perf_counter() - start
    additional = dict(run_stop=result["stop"], fit_wall_seconds=measured_wall)
    checkpoints.write("budget210", checkpoints.budget, **additional)
    if args.method in ("cie", "tsom", "cg"):
        checkpoints.write("terminal", checkpoints.last, **additional)
    if checkpoints.stage_one is not None:
        checkpoints.write("stage1", checkpoints.stage_one, **additional)
    ram = cp.get_default_memory_pool().total_bytes()
    host = subprocess.run(["lscpu"], text=True, capture_output=True, check=False).stdout
    cpu = next((l.partition(":")[2].strip() for l in host.splitlines() if l.startswith("Model name:")), "")
    write_json(folder / "fit.json", {**metadata, **additional, "fit": result,
                                    "device_pool_retained_bytes": ram, "cpu": cpu,
                                    "python": platform.python_version(), "cupy": cp.__version__,
                                    "numpy": np.__version__, "scipy": scipy.__version__,
                                    "terminal_candidate_s": checkpoints.last[1]["elapsed_s"],
                                    "mvp_ledger": {str(k[0]): v.stats() for k, v in factory.all.items()}})
    print(f"{args.target} {args.method} finished in {measured_wall:.2f}s: {result['stop']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=TARGETS)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--refine", type=Path, required=True)
    parser.add_argument("--online", type=Path, required=True, help="Frozen online_verified/iop_processed folder")
    parser.add_argument("--out", type=Path, required=True, help="Root of evidence/runs")
    main(parser.parse_args())
