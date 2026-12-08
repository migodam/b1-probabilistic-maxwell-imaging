"""Run matched Fresnel voxel inversions and seal full complex-wave predictions on a T4."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import json

import cupy as cp
import numpy as np

from chaumet_cg import CGOptions, fit_chaumet_cg
from cie3d import fresnel_cie_block, solve_cie3d
from fresnel_dbim import (FIT_MHZ, Calibration, FresnelDBIM, FresnelPorts, LMOptions,
                         _BudgetReached, _validate_keys, load_online, save_predictions)
from gpu_backend import FrequencyBackends
from run_fresnel_t4 import continuation_initial, fit_cie, save_material, write_json
from tv import SmoothedTV


CASES = {"spheres": ("target-00", 0.), "cylinder_centered": ("target-02", 0.),
         "cylinder_aligned": ("target-02", 36.75), "two_cubes": ("target-01", 0.),
         "cube_spheres": ("target-03", 0.)}
ARMS = ("dbim_tv24", "dbim_tv48", "cie", "chaumet", "dbim_continuation", "cie_paper_schedule")


def read_online(root, target, calibration):
    if target != "target-00":
        return load_online(root, target, calibration)
    if (root / "fit_observation.txt").read_text().strip() != calibration.observation:
        raise ValueError("Online acquisition view and calibration differ")
    with np.load(root / "target-00_fit.npz", allow_pickle=False) as fit:
        if set(fit.files) != {"keys", "waveform"}:
            raise ValueError("Unexpected TwoSpheres fit key")
        keys, waves = fit["keys"], fit["waveform"]
    with np.load(root / "target-00_predict_keys.npz", allow_pickle=False) as query:
        if set(query.files) != {"keys"}:
            raise ValueError("TwoSpheres query may only contain port keys")
        design = query["keys"]
    _validate_keys(keys)
    _validate_keys(design)
    if len(waves) != len(keys) or tuple(np.unique(keys[:, 0])) != FIT_MHZ or np.any(keys[:, 4] != 0):
        raise ValueError("Incorrect TwoSpheres training mask")
    if set(map(tuple, keys)) & set(map(tuple, design)):
        raise ValueError("TwoSpheres fit and prediction overlap")
    return keys, waves, design


def native_schedule(model, keys, observed, output, deadline):
    """Use the published Fourier and beta schedule and retain its final iterate."""
    n = model.geometry.n
    blocks = []
    for frequency in np.unique(keys[:, 0]):
        take = keys[:, 0] == frequency
        ports = FresnelPorts(model.geometry, keys[take], cp, np.complex64)
        backend = model.backend(int(frequency))
        blocks.append(fresnel_cie_block(ports, observed[take], model.calibration.by_frequency[int(frequency)],
                                        backend.greengrid, lambda grid, b=backend: b.greengrid(grid, adjoint=True)))

    def save_iterate(contrast, event):
        if event["step"] == 1 or event["step"] % 10 == 0 or (event["coefficient_rms"] is not None
                                                            and event["coefficient_rms"] < 1e-3):
            current = cp.asnumpy(contrast.real).reshape(n, n, n)
            save_material(output / "last_auxiliary_material.npz", np.stack((current, np.zeros_like(current))))
            write_json(output / "last_auxiliary_step.json", event)
            print(json.dumps({"kind": "paper_schedule_prefix", **event}), flush=True)

    fit = solve_cie3d(blocks, (n, n, n), xp=cp, bounds=((0., 7.), (0., 0.)),
                      wall_seconds=max(.001, deadline - perf_counter()), on_iterate=save_iterate,
                      host_coefficients=True, return_currents=False)
    real = cp.asnumpy(fit.pop("contrast").real)
    fit.pop("auxiliary_currents")
    return np.stack((real, np.zeros_like(real))), fit


def fit_arm(model, arm, keys, waves, output, deadline, bootstrap_grid, bootstrap_max_mhz):
    def checkpoint(material, prediction, event):
        save_material(output / "checkpoint_material.npz", material)
        write_json(output / "checkpoint_receipt.json", event)
        print(json.dumps({"kind": "audited_training_prefix", **event}), flush=True)

    if arm == "cie":
        material, detail, _ = fit_cie(model, keys, waves, output, deadline)
        return material, detail, None
    if arm == "cie_paper_schedule":
        material, detail = native_schedule(model, keys, waves, output, deadline)
        return material, detail, None

    initial = None
    prefix = None
    if arm == "dbim_continuation":
        knobs = SimpleNamespace(bootstrap_grid=bootstrap_grid, bootstrap_max_mhz=bootstrap_max_mhz,
                                ridge=model.options.ridge, smoothness=model.options.smoothness,
                                refine_residual=True, coarse_seed="air")
        initial, prefix = continuation_initial(model, keys, waves, min(45., (deadline-perf_counter())/4), knobs)
    model.options = replace(model.options, budget_seconds=max(0., deadline-perf_counter()))
    if arm == "chaumet":
        fit = fit_chaumet_cg(model, keys, waves, on_checkpoint=checkpoint,
                             options=CGOptions(steps=200, trials_per_step=6))
    else:
        try:
            fit = model.fit(keys, waves, initial=initial, on_checkpoint=checkpoint)
        except (ArithmeticError, _BudgetReached) as error:
            if initial is None:
                raise
            prefix["fine_initial_rejected"] = str(error) or "time_budget_in_seeded_original_audit"
            model.options = replace(model.options, budget_seconds=max(0., deadline-perf_counter()))
            fit = model.fit(keys, waves, on_checkpoint=checkpoint)
    detail = {"stop_reason": fit.stop_reason, "history": fit.history,
              "final_training_rel_l2": float(np.linalg.norm(fit.fit_waveform-waves)/np.linalg.norm(waves))}
    if prefix is not None:
        detail["coarse_frequency_prefix"] = prefix
    return fit.material, detail, fit.fit_waveform


def run(args):
    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if "T4" not in device:
        raise RuntimeError("Fresnel experiments require the specified Colab Tesla T4")
    target, center_z_mm = CASES[args.case]
    calibration = Calibration.load(args.calibration or args.online / "calibration.json")
    keys, waves, design = read_online(args.online, target, calibration)
    n = 48 if args.arm == "dbim_tv48" else 24
    output = args.out / args.case / args.arm
    output.mkdir(parents=True, exist_ok=True)
    seal = output / "sealed_receipt.json"
    header = {"case": args.case, "arm": args.arm, "device": device, "target": target, "n": n,
              "center_z_mm": center_z_mm, "fit_budget_seconds": args.budget,
              "state_solver": args.solver, "calibration_id": calibration.id,
              "fit_channels": len(keys), "held_geometry_channels": len(design),
              "width_m": .160, "ry_dtype": "complex64", "audit_dtype": "complex128"}
    if seal.exists():
        receipt = json.loads(seal.read_text())
        if {k: receipt[k] for k in header} != header:
            raise ValueError("An existing seal belongs to a different original fitting contract")
        return
    print(json.dumps({"kind": "start", **header}), flush=True)
    started = perf_counter()
    geometry = calibration.geometry(n, .160, center_z_m=center_z_mm/1000.)
    use_tv = args.arm.startswith("dbim_tv")
    regularizer = SmoothedTV(cp, n) if use_tv else None
    factory = FrequencyBackends(4 if n == 48 else 16, args.solver, warm_ports=n == 24,
                                residual_refinement=True)
    model = FresnelDBIM(geometry, calibration, factory, xp=cp, regularizer=regularizer,
                       options=LMOptions(steps=200, cg_steps=10, loss_max=0., ridge=5e-5,
                                         smoothness=1e-3, cache_fields_on_host=n == 48))
    material, detail, train = fit_arm(model, args.arm, keys, waves, output, started+args.budget,
                                      args.bootstrap_grid, args.bootstrap_max_mhz)
    cp.cuda.get_current_stream().synchronize()
    fit_seconds = perf_counter()-started
    fit_mvp = {str(k[0]): b.stats() for k, b in factory.all.items()}
    save_material(output / "material.npz", material)
    receipt = {**header, "fit_s": fit_seconds, "fit_receipt": detail, "fit_mvp_ledger": fit_mvp,
               "tv_weight": regularizer.weight*n**3 if use_tv else 0.,
               "tv_delta": regularizer.delta if use_tv else None,
               "budget_excludes_frozen_readout": True}
    try:
        if train is None:
            train, training_audit = model.predict(material, keys, enforce_contract=False)
            receipt["training_audit"] = training_audit
        save_predictions(output / "training_prediction.npz", keys, train)
        readout, metadata = model.predict(material, design)
        save_predictions(output / "prediction.npz", design, readout)
    except ArithmeticError as error:
        write_json(output / "prediction_failure.json", {**receipt, "reason": str(error)})
        raise
    receipt.update(total_s=perf_counter()-started, prediction_metadata=metadata,
                   final_training_rel_l2=float(np.linalg.norm(train-waves)/np.linalg.norm(waves)),
                   overall_mvp_ledger={str(k[0]): b.stats() for k,b in factory.all.items()})
    write_json(seal, receipt)
    print(json.dumps({"kind": "sealed", "fit_s": fit_seconds, "total_s": receipt["total_s"],
                      "fit_rel": receipt["final_training_rel_l2"]}), flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--online", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--calibration", type=Path)
    cli.add_argument("--case", choices=CASES, required=True)
    cli.add_argument("--arm", choices=ARMS, required=True)
    cli.add_argument("--budget", type=float, default=210.)
    cli.add_argument("--solver", choices=("jacobi_fast", "jacobi_bicgstab", "jacobi_recycle"), default="jacobi_fast")
    cli.add_argument("--bootstrap-grid", type=int, choices=(12,24), default=12)
    cli.add_argument("--bootstrap-max-mhz", type=int, choices=(4000,5000), default=5000)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
