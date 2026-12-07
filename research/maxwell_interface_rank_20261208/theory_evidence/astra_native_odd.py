"""Measure the native mixed-lattice odd spatial symbol without using any sphere data."""

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / "research/maxwell_interface_rank_20261208/bulk_native.py").is_file())
sys.path.insert(0, str(ROOT / "research/maxwell_interface_rank_20261208"))
from bulk_native import NativeSymbol


if __name__ == "__main__":
    symbol = NativeSymbol()
    ray = np.array([1.7, .6, .4])
    results = []
    for t in (.4, .2, .1, .05, .025):
        defect = (symbol.defect(t, t*ray) - symbol.defect(-t, -t*ray)) / 2
        magnitude = float(np.linalg.norm(defect))
        results.append(dict(kh=t, odd_norm=magnitude, scaled_cubic=magnitude/t**3,
                            scaled_quintic=magnitude/t**5))
    rows = dict(ray=ray.tolist(), analytic_quintic_frobenius=np.sqrt(3)*125/(144*np.pi), data=results)
    (HERE / "astra_native_odd.json").write_text(json.dumps(rows, indent=2) + "\n")
