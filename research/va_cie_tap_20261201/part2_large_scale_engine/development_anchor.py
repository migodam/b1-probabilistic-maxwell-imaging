"""Compare legal warm projection with a fixed affine warm current at one hop."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

import assets
from cpu_reference import score_material
from inverse_physics import BandModel
from large_data import _atomic_json, _atomic_npz, coords
from multiband_data import load_offline, load_online
from reconstruct_part2 import alternating, move_material, polish
from score_part2 import ScoreOptions, evaluate_holdout


@torch.no_grad()
def run(data, source, output, *, seconds, method):
    initial = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    case, scale, side = initial["observation"], initial["scale"], initial["side"]
    low = initial["frequencies"][-2]
    if not case.startswith("part2_dev_") or initial["method"] != "dbim":
        raise ValueError("The ablation uses sealed development DBIM handoffs.")
    with np.load(source.with_suffix(".npz"), allow_pickle=False) as archive:
        warmer = archive[f"f{low}_material"]
    settings = dict(initial["settings"], backend="scipy")
    device = torch.device("cpu")
    scan = load_online(data, case, side, frequencies=(scale,))
    records, selected, predicted = {}, {}, {}
    for arm in ("projected", "affine"):
        begin, cpu = perf_counter(), process_time()
        limit = begin + seconds
        config = dict(settings, soft_affine_anchor=arm == "affine")
        model = BandModel(scan.high, (side, side), (coords(side)**2).sum(1) <= .25,
                          device, config, begin)
        model.audit(torch.zeros_like(model.upper), limit, stage="air_reference")
        entry = model.audit(move_material(torch.as_tensor(warmer), side, model),
                            limit, stage="shared_dbim_material")
        if entry is None:
            raise RuntimeError("The shared physical warm start did not qualify")
        phases = perf_counter()+.84*(limit-perf_counter())
        alternating(model, method, entry, phases)
        raw = model.best
        if entry is not raw:
            entry.close()
        polish(model, limit, label="common_maxwell_polish", max_steps=2)
        winner = model.best
        for label, state in (("warm", entry), ("prepolish", raw), ("endpoint", winner)):
            key = arm+"_"+label
            selected[key] = state.material.cpu().numpy()
            predicted[key+"_training"] = state.prediction.cpu().numpy()
        records[arm] = dict(wall_seconds=perf_counter()-begin, cpu_seconds=process_time()-cpu,
                            winner_phi=winner.row["phi"], before_polish_phi=raw.row["phi"],
                            warm_phi=entry.row["phi"], events=model.receipts)
        winner.close()
    assert np.array_equal(selected["projected_warm"], selected["affine_warm"])
    _atomic_npz(output.with_suffix(".npz"), **selected, **predicted)
    _atomic_json(output.with_suffix(".json"), dict(case=case, side=side, low=low, high=scale,
                 method=method, budget_seconds=seconds, paths=records))

    truth = load_offline(data, case, side)
    settings = ScoreOptions(data, source.parent, output.parent, str(device), "scipy", False, 240, 48)
    scores = {}
    field_arrays = {}
    for name in ("projected_warm", "projected_endpoint", "affine_endpoint"):
        blind, record = evaluate_holdout(selected[name], side, truth.high, settings)
        if blind is not None:
            field_arrays[name+"_blind"] = blind
        scores[name] = dict(score_material(selected[name], truth.material), blind=record)
    _atomic_npz(output.parent/(output.name+"_blind.npz"), **field_arrays)
    _atomic_json(output.parent/(output.name+"_score.json"), scores)
    print(case, method, {name: (v["rel_l2"], v["iou"]) for name, v in scores.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=95.)
    p.add_argument("--method", choices=("soft_cie", "vl_soft_cie"), default="soft_cie")
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.source, args.out, seconds=args.seconds, method=args.method)
