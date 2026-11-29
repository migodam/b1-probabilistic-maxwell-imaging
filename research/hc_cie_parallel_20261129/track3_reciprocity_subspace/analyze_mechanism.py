"""Recompute stage effects, within-object source interaction and projection cost."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

from run_track3 import ROOT, save_json


CONTRASTS = (("B0", "B1"), ("B1", "B2"), ("B1", "B3"), ("B0", "B2"), ("B2", "B3"))
MATERIAL = ("material_l2", "half_iou", "foreground_l2", "air_leakage")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def describe(pairs, positive_better=False):
    groups = defaultdict(list)
    for family, value in pairs:
        groups[family].append(value)
    if not groups:
        return {}
    group_means = [mean(v) for v in groups.values()]
    v = [x for _, x in pairs]
    polarity = 1 if positive_better else -1
    return {
        "cells": len(v), "families": len(groups),
        "family_mean": mean(group_means), "median_cell": median(v),
        "improved_cases": sum(polarity * x > 1e-12 for x in v),
        "worsened_cases": sum(polarity * x < -1e-12 for x in v),
        "improved_families": sum(polarity * x > 1e-12 for x in group_means),
        "min": min(v), "max": max(v),
    }


def stage_effects(scores, steps):
    groups = defaultdict(dict)
    for row in scores:
        step = int(row["steps"])
        if row["domain"] == "synthetic" and row["initial"] == "zero" and step in steps:
            groups[(row["case"], int(row["source_count"]), step)][row["arm"]] = row
    result = {}
    for step in steps:
        for s in ("all", 10, 18, 24, 36):
            for a, b in CONTRASTS:
                key = f"{step}/{s}/{b}-{a}"
                result[key] = {}
                for m in MATERIAL:
                    pairs = [(r[b]["family"], float(r[b][m]) - float(r[a][m]))
                             for (_, ns, t), r in groups.items()
                             if t == step and (s == "all" or ns == s) and a in r and b in r]
                    result[key][m] = describe(pairs, m == "half_iou")
    return result


def density_interaction(pairs):
    groups = defaultdict(dict)
    for p in pairs:
        if p["domain"] == "synthetic" and p["selection"] in ("selected", "equal_cpu") and p["initial"] == "zero":
            key = (p["selection"], p["contrast"], p["case"].rsplit("__s", 1)[0])
            groups[key][int(p["source_count"])] = p
    result = {}
    for selection in ("selected", "equal_cpu"):
        for a, b in CONTRASTS:
            contrast = f"{b}-{a}"
            for s in (18, 24, 36):
                key = f"{selection}/{contrast}/{s}-10"
                result[key] = {}
                for metric in ("material_l2", "half_iou", "holdout_residual"):
                    col = f"delta_{metric}"
                    values = [(g[s]["family"], float(g[s][col]) - float(g[10][col]))
                              for (rule, arm, _), g in groups.items()
                              if rule == selection and arm == contrast and s in g and 10 in g
                              and g[s].get(col) and g[10].get(col)]
                    result[key][metric] = describe(values, metric == "half_iou")
    return result


def projection_cost(status, pairs):
    result = {}
    for domain in ("synthetic", "measured"):
        for s in ("all", 10, 18, 24, 36):
            base = [r for r in status if r["domain"] == domain and r["status"] == "fixed_update_budget"
                    and (s == "all" or int(r["source_count"]) == s)]
            if not base:
                continue
            out = {}
            for arm in ("B2", "B3"):
                subset = [r for r in base if r["arm"] == arm]
                if not subset:
                    continue
                out[arm] = {"n": len(subset)}
                for clock in ("cpu", "wall"):
                    project = [float(x[f"rec_projection_{clock}_s"]) for x in subset]
                    svd = [float(x[f"rec_setup_{clock}_s"]) for x in subset]
                    totals = [float(x[f"{clock}_s"]) for x in subset]
                    shares = [t / d for t, d in zip(project, totals, strict=True)]
                    out[arm].update({
                        f"median_{clock}_s": median(totals),
                        f"median_projection_{clock}_s": median(project),
                        f"median_incident_svd_{clock}_s": median(svd),
                        f"median_projection_{clock}_fraction": median(shares),
                        f"median_projection_plus_svd_{clock}_fraction": median(
                            (p + h) / t for p, h, t in zip(project, svd, totals, strict=True)),
                    })
                out[arm]["projection_calls"] = sorted(set(int(float(r["rec_projection_calls"])) for r in subset))
            lookup = {(r["case"], r["initial"]) for r in base}
            contrast = [p for p in pairs if p["domain"] == domain and p["selection"] == "selected"
                        and p["contrast"] == "B3-B2" and (p["case"], p["initial"]) in lookup]
            for clock in ("cpu", "wall"):
                v = [float(p[f"{clock}_s_ratio"]) for p in contrast]
                if v:
                    out[f"B3_over_B2_median_wall_pair_ratio" if clock == "wall"
                        else "B3_over_B2_median_cpu_pair_ratio"] = median(v)
            result[f"{domain}/{s}"] = out
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=ROOT / "scores")
    p.add_argument("--out", type=Path, default=ROOT / "results/mechanism_summary.json")
    args = p.parse_args()
    summary = json.loads((args.scores / "score_summary.json").read_text())
    if not summary.get("seal_sha256"):
        raise ValueError("Use a sealed offline evaluation")
    pairs = rows(args.scores / "pairs.csv")
    save_json(args.out, {
        "stage_effects": stage_effects(rows(args.scores / "checkpoints.csv"), (120, 240, 480)),
        "density_interaction": density_interaction(pairs),
        "projection_cost": projection_cost(rows(args.scores / "status.csv"), pairs),
    })


if __name__ == "__main__":
    main()
