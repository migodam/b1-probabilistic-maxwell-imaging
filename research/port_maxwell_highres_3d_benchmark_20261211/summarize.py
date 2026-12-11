"""Summarize paired outcomes by independent specimen and the registered budgets."""
import argparse
import csv
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from contract import BUDGETS, METHODS, SNRS, TARGETS
from score import THRESHOLDS, write_csv

MAIN = ("rel_l2", "iou_30", "h1_sigma", "h2_sigma")
METRICS = (*MAIN, "fine_rel_l2", "target_interior_rel_l2", "background_rms", "volume_ratio",
           "h1_clean_contrast_relative", "h2_clean_contrast_relative", "train_coded_wave_sigma",
           "training_wave_sigma", "seconds", "cpu_seconds", "charged_seconds", "total_mvp")


def source(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def result(rows):
    return {(row["target"], int(row["snr_db"]), row["method"], row["budget"]): row for row in rows}


def f(row, key):
    return float(row[key])


def relative_direction(left, right, metric):
    """Positive means the direct method is better for the metric."""
    if metric.startswith("iou"):
        return f(left, metric) - f(right, metric)
    return f(right, metric) - f(left, metric)


def winner(gain):
    return "pm" if gain > 1e-10 else "vvna" if gain < -1e-10 else "tie"


def detailed(rows, snrs=SNRS):
    compared = result(rows)
    metrics = (*MAIN, "target_interior_rel_l2", "background_rms", "charged_seconds", "total_mvp")
    pairs, aggregations = [], []
    for target, snr, budget in product(TARGETS, snrs, BUDGETS):
        p = compared[target, snr, "pm_one_stage", budget]
        v = compared[target, snr, "vvna_passive_cov", budget]
        contrast_gains = {
            f"iou_{round(100 * threshold):02d}": relative_direction(
                p, v, f"iou_{round(100 * threshold):02d}") for threshold in THRESHOLDS
        }
        out = {"target": target, "snr_db": snr, "budget": budget}
        for metric in metrics:
            out[f"direct_{metric}"], out[f"passive_cov_{metric}"] = f(p, metric), f(v, metric)
            out[f"winner_{metric}"] = winner(relative_direction(p, v, metric))
        out["iou_relative_rank_reverses_between_thresholds"] = (
            min(contrast_gains.values()) < -1e-10 and max(contrast_gains.values()) > 1e-10)
        out["direct_stop"], out["passive_cov_stop"] = p["stop"], v["stop"]
        out["direct_optimality"], out["passive_cov_optimality"] = f(p, "optimality"), f(v, "optimality")
        for key, value in contrast_gains.items():
            out[f"direct_minus_passive_cov_{key}"] = value
        pairs.append(out)

    for budget, snr, method in product(BUDGETS, snrs, METHODS):
        observations = [compared[target, snr, method, budget] for target in TARGETS]
        medians = {metric: float(np.median([f(row, metric) for row in observations]))
                   for metric in METRICS}
        phases = dict(Counter(row["stop"] for row in observations))
        aggregations.append({"budget": budget, "snr_db": snr, "method": method, **medians,
                             "stops": " / ".join(f"{k} ({v})" for k, v in phases.items())})
    return pairs, aggregations


def markdown_summary(pairs, cohort):
    print("| SNR | Budget | Model | Rel-L2 | IoU .30 | H1/σ | H2/σ | Charged s | MVP |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for row in cohort:
        print(f"| {row['snr_db']} | {row['budget']} | {row['method']} | {row['rel_l2']:.4f} | "
              f"{row['iou_30']:.4f} | {row['h1_sigma']:.2f} | {row['h2_sigma']:.2f} | "
              f"{row['charged_seconds']:.1f} | {row['total_mvp']:.0f} |")
    for budget in BUDGETS:
        subset = [row for row in pairs if row["budget"] == budget]
        print(budget, {key: dict(Counter(row[f"winner_{key}"] for row in subset)) for key in MAIN})
        print("rank-reversing thresholds", sum(row["iou_relative_rank_reverses_between_thresholds"] for row in subset))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).with_name("evidence"))
    parser.add_argument("--snrs", nargs="+", type=int, choices=SNRS, default=SNRS)
    args = parser.parse_args()
    pairs, summary = detailed(source(args.evidence / "highres_3d_scores.csv"), args.snrs)
    write_csv(args.evidence / "highres_3d_paired_pm_vvna.csv", pairs)
    write_csv(args.evidence / "highres_3d_summary.csv", summary)
    markdown_summary(pairs, summary)
