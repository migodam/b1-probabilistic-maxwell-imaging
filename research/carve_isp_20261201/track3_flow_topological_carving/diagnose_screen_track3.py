"""Check same-object development claims by opening sealed state arrays."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def data(path):
    with path.open() as stream:
        return {(r["id"],r["method"]): r for r in csv.DictReader(stream)}


def verb(value):
    return float(value) if value else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.root / "results"
    screen = data(root/"score_screen_v2_mixedfix/scores.csv")
    refine = data(root/"score_refinement_v2/scores.csv")
    comparison = {}
    for key in sorted({k for k, _ in refine}):
        with np.load(root/"screen_v2"/f"{key}__voxel.npz", allow_pickle=False) as base:
            checks = {}
            for name in ("d_margin", "d_amplitude"):
                p = root/"refinement_v2"/f"{key}__{name}"
                with np.load(p.with_suffix(".npz"), allow_pickle=False) as fitted:
                    equal_material = bool(np.array_equal(base["material"], fitted["material"]))
                    equal_prediction = bool(np.array_equal(base["prediction"], fitted["prediction"]))
                receipt = json.loads(p.with_suffix(".json").read_text())
                history = receipt["stages"].get("local_rankings", [])
                checks[name] = dict(same_voxel_material_values=equal_material,
                                    same_voxel_port_values=equal_prediction,
                                    number_certified_local=sum("accepted_index" in stage for stage in history),
                                    number_margin_rejections=sum(stage.get("margin_rejections",0) for stage in history),
                                    selected_stage=receipt["rows"][receipt["selected_index"]]["stage"])
        checks["d2_minus_d1"] = {field:(None if not a or not b else verb(a)-verb(b))
                                 for field in ("training","material_nrmse","hold_source_and_receiver",
                                               "background_peak_rms","iou")
                                 for a,b in [(refine[(key,"d_amplitude")].get(field),
                                              refine[(key,"d_margin")].get(field))]}
        comparison[key] = checks
    keys = sorted({k for k, _ in screen})
    def arm(stages, arm):
        key, metric = stages
        return float(screen[(key, arm)][metric])
    held = {}
    for key in keys:
        metric = "hold_source" if key.startswith("part2") else "hold_source_and_receiver"
        items = sorted((float(v[metric]), m) for (k,m),v in screen.items() if k==key and v.get(metric))
        if items:
            held[key] = {"method":items[0][1], "misfit":items[0][0]}
    report = dict(comparisons=comparison, best_holdout=held,
                  d0_loses_material_vs_voxel=sum(arm((key,"material_nrmse"),"d_block") >
                                                arm((key,"material_nrmse"),"voxel") for key in keys),
                  b_heun_beats_half_euler_training_small=sum(arm((key,"training"),"b_heun") <
                          arm((key,"training"),"b_euler") for key in keys if not key.startswith("part2")))
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
