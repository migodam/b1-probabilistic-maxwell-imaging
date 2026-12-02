"""File and array conventions for the Dir5 local CPU experiments."""
import csv
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("DIR5_WORKSPACE", next(
    (str(parent) for parent in HERE.parents if (parent / "research/experiment_handbook").is_dir()),
    str(HERE),
)))


def limit_threads():
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"


def save_npz(path, **arrays):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    temporary.write_text(text + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def relerr(actual, target):
    import numpy as np

    return float(np.linalg.norm(actual - target) / max(np.linalg.norm(target), 1e-30))
