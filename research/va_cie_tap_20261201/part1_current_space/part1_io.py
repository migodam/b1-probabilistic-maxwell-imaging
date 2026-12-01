"""Shared file contracts for portable observations, predictions and receipts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = Path(os.environ.get("VA_PART1_PARENT",
    HERE/"original" if (HERE/"original/gpu_solver.py").is_file()
    else HERE.parents[1]/"hc_cie_tap_campaign_20261130")).resolve()
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from campaign_inputs import ONLINE_OPERATOR_KEYS as OPERATOR_FIELDS
from campaign_inputs import ONLINE_OBSERVATION_KEYS as OBSERVATION_FIELDS


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                         encoding="utf-8")
    temporary.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def save_npy(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, array, allow_pickle=False)
    temporary.replace(path)
