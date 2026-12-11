"""Freeze the complete predictions manifest without opening any scorer data."""
import argparse
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np

from contract import BUDGETS, DEFAULT_ARTIFACTS, METHODS, SNRS, TARGETS, write_json


def seal(root, targets=TARGETS, snrs=SNRS):
    path = root / "sealed_predictions.json"
    if path.exists():
        raise FileExistsError(f"existing prediction seal: {path}")
    with np.load(root / "legal" / "design.npz", allow_pickle=False) as design:
        n = int(design["n"])
    expected = {
        "x": (2, n, n, n), "h1": (2, 4, 24, 2, 4), "h2": (2, 24, 4, 4),
        "seconds": (2,), "iterations": (2,), "mvp": (2,), "objective": (2,),
        "prediction_state_residual": (2,),
    }
    files = []
    for name, snr, method in product(targets, snrs, METHODS):
        relative = f"predictions/{name}_{snr}_{method}.npz"
        with np.load(root / relative, allow_pickle=False) as payload:
            if tuple(payload["budget"]) != BUDGETS:
                raise ValueError(f"checkpoint contract mismatch: {relative}")
            for field, shape in expected.items():
                values = payload[field]
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f"{relative}: invalid {field} {values.shape}")
            if max(payload["prediction_state_residual"]) > 1e-5:
                raise ValueError(f"{relative} did not meet original Maxwell residual tolerance")
            if payload["solve_state_residual_max"] > 1e-5:
                raise ValueError(f"{relative} used an unqualified trial state")
            if payload["final_eval"][0] > 40:
                raise ValueError(f"{relative} has a compact endpoint beyond the frozen budget")
            if (payload["x"] < 0).any() or (payload["x"] > 5.5).any():
                raise ValueError(f"{relative} has an infeasible material")
        files.append(relative)
    receipt = {"complete": True, "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
               "targets": list(targets), "snrs": list(snrs),
               "files": files, "total_predictions": len(files) * len(BUDGETS)}
    write_json(path, receipt)
    print(f"sealed {receipt['total_predictions']} materials and both complex-wave predictions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    p.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    p.add_argument("--snrs", nargs="+", type=int, choices=SNRS, default=SNRS)
    args = p.parse_args()
    seal(args.artifacts, args.targets, args.snrs)
