"""Pair incident and data-backprojected total illumination on two exposed 1λ scans."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

import assets
from cpu_reference import score_material
from inverse_physics import BandModel
from large_data import _atomic_json, _atomic_npz, coords, pixel_average
from multiband_data import FINE_SIDE, cases, load_offline, load_online
from reconstruct_part2 import DEFAULTS, first_band_seed, reconstruct
from score_part2 import Route, ScoreOptions, evaluate_holdout, score_sealed


def total_field_seed(model):
    direction = model.ports.adjoint(model.ports.Y)*model.roi[:, None]
    field = model.ports.apply(direction)
    scale = direction.norm().square()/field.norm().square().clamp_min(1e-300)
    current = scale*direction
    change = model.green.apply(current)
    total = model.b+change
    power = total.abs().square().sum(1)
    image = (total.conj()*current).sum(1).abs()/power.clamp_min(1e-300)
    properties = dict(projected_current_scale=float(scale),
                      projected_current_port_error=float((scale*field-model.ports.Y).norm()/model.ports.Y.norm()),
                      relative_internal_illumination_change=float(change.norm()/model.b.norm()),
                      port_projection_columns=model.band.nt, internal_green_columns=model.band.nt)
    return image*model.roi, properties


@torch.no_grad()
def paired(data, output, settings):
    device = torch.device("cpu")
    methods = ("incident", "total_field")
    rows = []
    for scale, side, order in ((6, 96, methods), (8, 128, methods[::-1])):
        case = f"part2_dev_{scale}l"
        sealed = {}
        for name in order:
            start, cpu = perf_counter(), process_time()
            scan = load_online(data, case, side, frequencies=(1,),
                               points_per_wavelength=settings["points_per_wavelength"])
            band_side = scan.band_sides[0]
            model = BandModel(scan.bands[0], (band_side, band_side), (coords(band_side)**2).sum(1) <= .25,
                              device, settings, start)
            deadline = start+settings["prefix_seconds"]
            air = model.audit(torch.zeros_like(model.upper), deadline, stage="shared_air_reference")
            seed_image, properties = (None, {}) if name == "incident" else total_field_seed(model)
            pick = first_band_seed(model, air, deadline, seed_image=seed_image)
            if pick is None:
                raise RuntimeError(f"No audited prefix found for {case} / {name}")
            material = pick.material.numpy().copy()
            pick.close()
            dest = output/case/name
            arrays = dict(material=material, candidates=np.stack(model.materials), ports=np.stack(model.predictions))
            if seed_image is not None:
                arrays["total_field_seed_image"] = seed_image.numpy()
            _atomic_npz(dest.with_suffix(".npz"), **arrays)
            ledger = dict(observation=case, method=name, side=band_side, settings=settings,
                          selected_index=pick.row["array_index"], training=pick.row["train_residual"],
                          wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu,
                          counts=dict(model.counts), candidate_events=model.receipts, **properties)
            _atomic_json(dest.with_suffix(".json"), ledger)
            sealed[name] = material, ledger
        truth = load_offline(data, case, FINE_SIDE)
        band = next(b for b in truth.bands if b.electrical == 1)
        target = pixel_average(truth.material, FINE_SIDE, band_side)
        options = ScoreOptions(data, output, output, "cpu", "scipy", False, settings["maxiter"], settings["restart"])
        for name in methods:
            material, ledger = sealed[name]
            prediction, proof = evaluate_holdout(material, band_side, band, options)
            metrics = score_material(material, target)
            joint = (metrics["rel_l2"] <= .5 and metrics["int_l2"] <= .5 and metrics["iou"] >= .7)
            rows.append(dict(observation=case, method=name, training=ledger["training"],
                             wall_seconds=ledger["wall_seconds"], joint_material_recovery=joint,
                             holdout=proof, **metrics))
            if prediction is not None:
                _atomic_npz(output/case/f"{name}_holdout.npz", field=prediction)
            print(case, name, ledger["training"], proof.get("held_source_common_rx_clean"),
                  metrics["rel_l2"], metrics["int_l2"], metrics["iou"], joint, flush=True)
    _atomic_json(output/"SUMMARY.json", dict(settings=settings, offline_cases=rows, order_swapped=True))


def continue_dense(data, output, settings, budget):
    case = next(c for c in cases("development") if c.scale == 8)
    route = Route(case.id, 8, 128, "dense", "dbim")
    experiment = output/"dense_8l"
    names = ("incident", "total_field")
    for name in names:
        source = output/case.id/name
        record = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        if record["settings"] != settings:
            raise ValueError(f"Sealed prefix uses a different contract: {source}")
        with np.load(source.with_suffix(".npz"), allow_pickle=False) as archive:
            arrays = dict(material=archive["material"], candidate_materials=archive["candidates"],
                          candidate_prediction=archive["ports"], prediction=archive["ports"][record["selected_index"]])
        record["events"] = record["candidate_events"]
        dest = route.path(experiment/"predictions"/name)
        if dest.with_suffix(".json").is_file() and dest.with_suffix(".npz").is_file():
            continue
        trial, candidates = reconstruct(data, case, route.side, route.schedule, route.method,
                                        torch.device("cpu"), budget, settings, (record, arrays))
        start = perf_counter()
        _atomic_npz(dest.with_suffix(".npz"), **candidates)
        trial["array_write_wall_seconds"] = perf_counter()-start
        trial["end_to_end_wall_seconds_before_json"] = trial["run_wall_seconds"]+trial["array_write_wall_seconds"]
        _atomic_json(dest.with_suffix(".json"), trial)
        print(name, [(stage["frequency"], stage.get("selected_train_residual")) for stage in trial["stages"]],
              trial["end_to_end_wall_seconds_before_json"], flush=True)
    scored = {}
    for name in names:
        options = ScoreOptions(data, experiment/"predictions"/name, experiment/"scoring"/name,
                               "cpu", "scipy", True, 320, 48)
        (metrics, stages), = score_sealed((route,), options, 1)
        scored[name] = dict(termination=metrics, stages=stages)
        print(name, metrics["rel_l2"], metrics["int_l2"], metrics["iou"],
              metrics["held_source_common_rx_clean"], metrics["success"], flush=True)
    _atomic_json(experiment/"SUMMARY.json", dict(cohort="development", pair=scored))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--settings", type=Path, required=True)
    p.add_argument("--propagate-only", action="store_true", help="Run the same 8λ dense DBIM from the two sealed 1λ starts.")
    args = p.parse_args()
    frozen = json.loads(args.settings.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    settings = dict(DEFAULTS, **frozen["settings"], backend="scipy")
    if args.propagate_only:
        continue_dense(args.data, args.out, settings, frozen["seconds_by_view"]["8:128"])
    else:
        paired(args.data, args.out, settings)
