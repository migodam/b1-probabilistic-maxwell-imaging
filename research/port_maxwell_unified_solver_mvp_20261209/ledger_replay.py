"""Independently replay the disputed 14³, 20 s tensor material and paired raw waves."""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / ".artifacts" / HERE.name
PHYSICS = ROOT / "research/port_maxwell_wideband_blind_20261208/em"
sys.path.insert(0, str(PHYSICS))
from blind_models import Chart
from phantoms import profile


def replay(rows):
    cohorts = defaultdict(list)
    maxima = defaultdict(float)
    for row in rows:
        if (row["variant"] == "main14/20s" and row["domain"] == "3D PEC"
                and row["method"] in ("zero_loose", "zero_tight4", "zero_woodbury")):
            cohorts[row["mother"]].append(row)
    if len(cohorts) != 6 or any(len(group) != 3 for group in cohorts.values()):
        raise ValueError("Expected three matched endpoints on each of six frozen mothers")
    for mother, group in sorted(cohorts.items()):
        with np.load(PHYSICS / "qualified/sealed" / f"{mother}.npz", allow_pickle=False) as archive:
            target = {key[6:]: archive[key] for key in archive.files if key.startswith("truth_")}
        coefficients = {}
        sums = {}
        for row in group:
            method = row["method"]
            with np.load(ROOT / row["candidate_artifact"], allow_pickle=False) as candidate:
                coefficients[method] = candidate["material"]
            with np.load(ROOT / row["holdout_artifact"], allow_pickle=False) as waves:
                axis = waves["relative_axis"]
                center = waves["center"]
                high = row["score_grid_high"]
                for label in ("H1", "H2"):
                    error = waves[f"{label}_predicted_n{high}"] - waves[f"{label}_observed"]
                    sigma_score = np.sqrt(np.mean(abs(error)**2)) / 2e-4
                    key = f"{label.lower()}_sigma"
                    maxima[key] = max(maxima[key], abs(float(sigma_score) - row[key]))
            sums[method] = np.zeros(8)
        points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3) + center
        for begin in range(0, len(points), 2500):
            locations = points[begin:begin+2500]
            true = profile(locations, target)
            mask = np.trace(true, axis1=-1, axis2=-2) / 3 > .5
            chart = Chart(locations, "normalized")
            for method, coeff in coefficients.items():
                material = chart.evaluate(coeff).real
                recovered = np.trace(material, axis1=-1, axis2=-2) / 3 > .5
                error_squared = np.sum(abs(material - true)**2, axis=(1, 2))
                true_squared = np.sum(abs(true)**2, axis=(1, 2))
                sums[method] += (error_squared.sum(), true_squared.sum(), error_squared[mask].sum(),
                                 true_squared[mask].sum(), error_squared[~mask].sum(), (~mask).sum(),
                                 (mask & recovered).sum(), (mask | recovered).sum())
        for row in group:
            n0, d0, n1, d1, n2, d2, overlap, union = sums[row["method"]]
            fields = dict(material_l2=np.sqrt(n0/d0), inside_l2=np.sqrt(n1/d1),
                          background_rms=np.sqrt(n2/d2), iou=overlap/union)
            for key, value in fields.items():
                maxima[key] = max(maxima[key], abs(float(value) - row[key]))
    if max(maxima.values()) > 5e-10:
        raise ArithmeticError(f"Tensor or raw-wave score mismatch {dict(maxima)}")
    return {"scope": "6 frozen 3D mothers × loose/tight4/Woodbury, 14³/20 s",
            "tensor_comparison": "all nine material tensor entries on 51³ grid; independent spatial sums",
            "independent_objects": len(cohorts), "replayed_endpoints": sum(map(len, cohorts.values())),
            "maximum_absolute_difference": dict(maxima)}


if __name__ == "__main__":
    score_rows = json.loads((DATA / "solver_results.json").read_text())
    result = replay(score_rows)
    (HERE / "ledger_tensor_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
