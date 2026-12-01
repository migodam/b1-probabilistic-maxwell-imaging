"""Compare the complex-wavenumber disk formula with each frozen public kernel at zero loss."""

import json
from pathlib import Path
import sys

import numpy as np


here = Path(__file__).resolve().parent
campaign = here.parents[2] / "hc_cie_tap_campaign_20261130"
sys.path.insert(0, str(campaign))
from campaign_inputs import _kernel


def compare(bundle):
    metadata = json.loads((bundle / "manifest.json").read_text())
    results = {}
    for row in metadata["observations"].values():
        key = row["operator_id"]
        if key in results:
            continue
        with np.load(bundle / "operators" / f"{key}.npz") as operator:
            centers = operator["centers"]
            shape = tuple(operator["shape"])
            k0 = float(operator["k0"])
            reference = operator["kernel0"]
            analytic = _kernel(centers, shape, float(operator["radius"]), k0 + 0j)
            grid = centers.reshape((*shape, 2))
            length = shape[0] * np.linalg.norm(grid[1, 0] - grid[0, 0])
            results[key] = {
                "example": row["case_id"],
                "roi_side_wavelengths": float(k0 * length / (2 * np.pi)),
                "kernel_relative_l2": float(np.linalg.norm(analytic - reference) / np.linalg.norm(reference)),
            }
    return {"public_operators": len(results), "comparison": list(results.values())}


if __name__ == "__main__":
    print(json.dumps(compare(campaign / "supplement_online"), indent=2))
