"""Recompute official raw-wave scores from the archived complex arrays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from blind_models import Chart, OBS_BLOCKS, SIGMA


def rms(delta):
    return float(np.linalg.norm(delta) / (np.sqrt(delta.size)*SIGMA))


def verify(root):
    with (root / "aggregate/all_cases.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    aggregate = json.loads((root / "aggregate/summary.json").read_text())
    ids = {row["observation_id"] for row in rows}
    if len(rows) != 24 or len(ids) != 6:
        raise ValueError("Expected four armed predictions for each of six qualified materials")
    largest_arithmetic_gap = 0.
    held_sizes = {}
    for row in rows:
        case, arm = row["observation_id"], row["arm"]
        branch = "co_only" if arm == "co_only" else "legal"
        scored = (root / aggregate["status"][case]["source"]).parent
        with np.load(root / "qualified" / branch / f"{case}.npz", allow_pickle=False) as given, \
                np.load(root / "predictions" / f"{case}__{arm}.npz", allow_pickle=False) as pred:
            dimensions = Chart.dimension_for(str(pred["chart"]))
            if pred["material"].shape != (dimensions,) or not bool(given["qualified"]):
                raise ValueError(f"Illegal chart or training packet for {case} {arm}")
            fitter_error = np.concatenate([(pred[f"{block}_fit"]-given[block]).ravel() for block in OBS_BLOCKS[:3]])
            largest_arithmetic_gap = max(largest_arithmetic_gap, abs(rms(fitter_error)-float(row["train_sigma"])))
        own_pass, common_pass = True, True
        with np.load(scored / f"{case}__{arm}__held.npz", allow_pickle=False) as held, \
                np.load(root / "qualified/sealed" / f"{case}.npz", allow_pickle=False) as receiver:
            for block in ("H1", "H2"):
                y = held[f"{block}_observed"]
                if not np.array_equal(y, receiver[f"{block}_observed"]):
                    raise ValueError(f"Replayed {case} {block} uses a different target wave")
                held_sizes[block] = y.size
                threshold = np.sqrt(chi2.ppf(.975, 2*y.size)/(2*y.size))
                actual_own = rms(held[f"{block}_model_wave"]-y)
                actual_common = rms(held[f"{block}_common_wave"]-y)
                largest_arithmetic_gap = max(largest_arithmetic_gap,
                    abs(actual_own-float(row[f"{block.lower()}_sigma"])),
                    abs(actual_common-float(row[f"{block.lower()}_common_sigma"])))
                own_pass &= actual_own <= threshold
                common_pass &= actual_common <= threshold
        if own_pass != (row["both_passed"] == "True") or common_pass != (row["both_common_passed"] == "True"):
            raise ArithmeticError(f"Residual qualification does not replay for {case} {arm}")
    if largest_arithmetic_gap > 5e-10:
        raise ArithmeticError(f"Stored and replayed RMS disagree by {largest_arithmetic_gap}")
    result = dict(independent_cases=len(ids), matched_arms=len(rows), held_complex_counts=held_sizes,
                  largest_recomputed_sigma_difference=largest_arithmetic_gap)
    (root / "aggregate/evidence_verification.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path(__file__).resolve().parent)
    verify(parser.parse_args().study.resolve())
