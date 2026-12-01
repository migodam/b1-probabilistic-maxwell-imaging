"""Post-seal diagnostics by the latent physical family and object scale."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from inputs_track3 import FRESH_IDS
from run_track3 import atomic_json
from seal_track3 import verify


FEATURES = ("material_nrmse", "interior_nrmse", "background_peak_rms", "iou",
            "hold_source_and_receiver", "training")


def raw_num(row, field):
    value = row.get(field)
    if value is None or value == "":
        return None
    return float(value)


def by_axis(scores, cases, axis):
    groups = {}
    for capture in cases:
        if capture["status"] != "qualified":
            continue
        label = capture["recipe"]["family"] if axis == "family" else capture["terminal"]
        groups.setdefault(str(label), []).append(capture["key"])
    panels = {}
    for label, ids in groups.items():
        panel = {"independent_n": len(ids), "methods": {}}
        for arm, catalogue in scores.items():
            available = [catalogue.get(oid, {}) for oid in ids]
            measured = [record for record in available if record.get("status") == "selected"]
            aggregate = {}
            for metric in FEATURES:
                values = [raw_num(r, metric) for r in measured if raw_num(r, metric) is not None]
                aggregate[metric] = median(values) if values else None
            panel["methods"][arm] = dict(selected=len(measured), recovery=sum(
                int(r.get("recovery") or 0) for r in measured), medians=aggregate)
        panels[label] = panel
    return panels


def count_discordance(scores, target, base):
    effect = []
    for oid in FRESH_IDS:
        a, b = scores[target].get(oid), scores[base].get(oid)
        if a is None or b is None or any(s.get("status") != "selected" for s in (a, b)):
            continue
        if all(raw_num(row, field) is not None for row in (a,b) for field in
               ("training", "material_nrmse", "hold_source_and_receiver")):
            effect.append(tuple(raw_num(b, field) - raw_num(a, field)
                                for field in ("training", "material_nrmse", "hold_source_and_receiver")))
    improve = lambda v: v > 1.e-10
    worse = lambda v: v < -1.e-10
    return dict(paired_n=len(effect), train_better_material_worse=sum(
        improve(train) and worse(mat) for train, mat, hold in effect),
        train_better_holdout_worse=sum(improve(train) and worse(hold) for train, mat, hold in effect),
        train_worse_material_better=sum(worse(train) and improve(mat) for train, mat, hold in effect),
        material_better_holdout_better=sum(improve(mat) and improve(hold) for train, mat, hold in effect))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--acquisition", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    seal = verify(args.run)
    raw = json.loads(args.acquisition.read_text())
    if raw["planned"] != list(FRESH_IDS):
        raise ValueError("Acquisition IDs differ from the independent contract")
    assets = {}
    with args.scores.open() as file:
        for row in csv.DictReader(file):
            assets.setdefault(row["method"], {})[row["id"]] = row
    records = [row for row in raw["completed"] if row["status"] == "qualified"]
    diameters = [r["diameter_in_wavelengths"] for r in records]
    born = [r["relative_born_disagreement"] for r in records]
    comparisons = {}
    for variant in ("d_margin", "d_amplitude"):
        for base in ("hard_cie", "soft_cie", "nie", "som", "dbim"):
            comparisons[f"{variant}__{base}"] = count_discordance(assets, variant, base)
    atomic_json(args.out, dict(
        planned=len(raw["planned"]), qualified=len(records), online_manifest_sha256=seal["manifest_sha256"],
        material_diameter_lambda=[min(diameters), max(diameters)],
        actual_born_disagreement=dict(min=min(born), median=median(born), max=max(born)),
        maximum_fine_state=raw["max_forward_state_relative_residual"],
        generation_cpu_s=raw["cpu_seconds_summed"], generation_wall_s_summed=raw["wall_seconds_summed"],
        by_fine_family=by_axis(assets, raw["completed"], "family"),
        by_public_scale=by_axis(assets, raw["completed"], "scale"),
        discordance=comparisons,
    ))


if __name__ == "__main__":
    main()
