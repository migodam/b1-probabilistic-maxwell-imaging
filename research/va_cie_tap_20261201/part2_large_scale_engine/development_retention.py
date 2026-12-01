"""Replay saved development candidates under a previous-band lossless discrepancy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import assets
from inverse_physics import BandModel
from large_data import _atomic_json, _atomic_npz, coords, pixel_average
from multiband_data import load_online


@torch.no_grad()
def replay(data, prediction, output, device, backend):
    run = json.loads(prediction.with_suffix(".json").read_text(encoding="utf-8"))
    if not run["observation"].startswith("part2_dev_"):
        raise ValueError("This analysis is registered only for the two exposed development objects.")
    terminal, previous = run["stages"][-1], run["stages"][-2]
    f, lower = terminal["frequency"], previous["frequency"]
    side = terminal["side"]
    settings = dict(run["settings"], backend=backend)
    scan = load_online(data, run["observation"], run["side"], frequencies=(lower,),
                       points_per_wavelength=settings["points_per_wavelength"])
    low_side = scan.band_sides[0]
    assert low_side == previous["side"]
    band = scan.bands[0]
    start = perf_counter()
    model = BandModel(band, (low_side, low_side), (coords(low_side)**2).sum(axis=1) <= .25,
                      device, settings, start)
    with np.load(prediction.with_suffix(".npz"), allow_pickle=False) as arrays:
        candidates = arrays[f"f{f}_candidate_materials"]
        high_fields = arrays[f"f{f}_candidate_prediction"]
    rows = {e["array_index"]: e for e in terminal["events"] if "array_index" in e}
    winner = terminal["selected_index"]
    warm = [idx for idx, row in rows.items() if row["stage"] == "frequency_handoff"]
    if not warm:
        output_record = dict(observation=run["observation"], skipped="no_nonzero_fully_audited_handoff",
                             route=run["schedule"], method=run["method"], side=side, low=lower, high=f)
        _atomic_json(output.with_suffix(".json"), output_record)
        return output_record
    warm = warm[0]
    gain = float(model.ports.mask.sum()*band.noise_sigma**2/(2*model.ports.y2))
    lower_cost = {}
    low_fields = {}

    def D(index):
        if index not in lower_cost:
            low_material = pixel_average(candidates[index], side, low_side)
            item = model.audit(torch.as_tensor(low_material, device=device), perf_counter()+90,
                               stage=f"audit_candidate_{index}", select=False)
            cost = None if item is None else .5*item.row["train_residual"]**2
            lower_cost[index] = cost
            if item is not None:
                low_fields[f"candidate_{index}"] = item.prediction.cpu().numpy()
                item.close()
        return lower_cost[index]

    threshold = D(warm)
    choice = None
    if threshold is not None:
        threshold += gain
        for index in sorted(rows, key=lambda n: rows[n]["phi"]):
            value = D(index)
            if value is not None and value <= threshold:
                choice = index
                break
    names = {"high_winner": winner, "warm": warm, "retained": choice}
    material = {}
    score_fields = {}
    for name, index in names.items():
        if index is not None:
            material[name] = candidates[index]
            score_fields["high_"+name] = high_fields[index]
    _atomic_npz(output.with_suffix(".npz"), **material, **score_fields, **low_fields)
    row = dict(observation=run["observation"], side=side, route=run["schedule"],
               method=run["method"], low=lower, high=f, low_native_side=low_side, noise_margin=gain,
               indices=names, previous_loss=lower_cost, threshold=threshold,
               high_original_phi={k: rows[i]["phi"] for k, i in names.items() if i is not None},
               original_solver_events=model.receipts, additional_wall_seconds=perf_counter()-start)
    _atomic_json(output.with_suffix(".json"), row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", default="scipy")
    args = parser.parse_args()
    torch.set_num_threads(1)
    row = replay(args.data, args.prediction, args.output, torch.device(args.device), args.backend)
    print({k: v for k, v in row.items() if k != "original_solver_events"})


if __name__ == "__main__":
    main()
