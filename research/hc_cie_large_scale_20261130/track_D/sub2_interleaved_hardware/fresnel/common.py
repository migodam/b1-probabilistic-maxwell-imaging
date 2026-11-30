"""Fresnel measured acquisition constants and reusable scalar-TM operators."""

import json
import os
from pathlib import Path
import sys

THREAD_FLAGS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for flag in THREAD_FLAGS:
    os.environ[flag] = "1"
sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
SRAP_RELATIVE = Path("research/srap_cie_array_study_20261121")
workspace_override = os.environ.get("FRESNEL_WORKSPACE")
WORKSPACE = (Path(workspace_override) if workspace_override else
             next(parent for parent in HERE.parents if (parent/SRAP_RELATIVE/"legacy_la.py").is_file()))
RAW = Path(os.environ.get("FRESNEL_RAW_DIR",
                         WORKSPACE/"research/delegated/a2_literature/data"))
sys.path.insert(0, os.environ.get("FRESNEL_LEGACY_DIR", str(WORKSPACE/SRAP_RELATIVE)))
sys.path.insert(0, str(HERE/"vendor"))

import legacy_la
from research.research_max_struct_r8.src.fresnel_adapter import incident_fit, operators

LAYOUTS = ("continuous", "interleaved")
ARMS = ("soft_cie", "hard_cie", "nie", "som")
SPLITS = ("double", "source_only", "receiver_only")
RAW_CAP = 10.
PREFIX_CAP = 8.
LIGHT_CAP = 2.
COEFFICIENT_CAP = 500
MODES = (6, 10, 16)
BETAS = (6., 2., .5)
RANK = 5


def json_write(path, payload):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def save(path, **arrays):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def directions(angles):
    rad = np.deg2rad(angles)
    return np.column_stack((np.cos(rad), np.sin(rad)))


def receiver_operator(public):
    return operators(public["centers"], None, public["receiver_pos"],
                     float(public["width"])/int(public["side"]), float(public["k"]),
                     dense=False)["S"]
