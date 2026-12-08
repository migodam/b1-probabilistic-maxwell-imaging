"""Shared wave convention and safe NPZ operations for Paper 2 shell comparisons."""

from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "research/nonspherical_trace_20261208"
SOURCE_ARTIFACTS = ROOT / ".artifacts/nonspherical_trace_20261208"
ARTIFACTS = ROOT / ".artifacts/paper2_unified_benchmark_20261208/shell"
sys.path.insert(0, str(SOURCE))

from generate_groups import K, LEGAL_GROUPS, SIGMA, polar_modes, port_map

FIT = ("base", "lo", "hi", "ob2")
HELD = ("hold_port", "hold_freq")
FRESH = tuple(f"p2shell26_s{i:02d}" for i in range(1, 5))
HISTORICAL = tuple(f"ns_trace26_n{i:02d}" for i in (1, 2, 3, 4, 5, 7))
PACKET_KEYS = {"sigma", "identity"} | {
    f"{group}_{suffix}" for group in FIT for suffix in ("obs", "ratio", "directions")
}
QUERY_KEYS = {"identity"} | {
    f"{group}_{suffix}" for group in HELD for suffix in ("ratio", "directions")
}
REFERENCE_GATE = .1
CUBE_HALF = .4
NMODES = 32


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def group_geometry(packet, name):
    return float(packet[name + "_ratio"]), packet[name + "_directions"]


def read_packet(path, kind="fit"):
    allowed = PACKET_KEYS if kind == "fit" else QUERY_KEYS
    with np.load(path, allow_pickle=False) as packet:
        if set(packet.files) != allowed:
            raise ValueError(f"Unexpected {kind} fields in {path}: {set(packet.files) ^ allowed}")
        result = {key: packet[key] for key in packet.files}
    if str(result["identity"]) != path.stem:
        raise ValueError(f"Identity mismatch in {path}")
    if kind == "fit":
        if float(result["sigma"]) != SIGMA:
            raise ValueError(f"Noise convention mismatch in {path}")
        for name in FIT:
            if not np.isfinite(result[name + "_obs"]).all() or result[name + "_obs"].shape != (36,):
                raise ValueError(f"Expected 36 finite reciprocal raw waves in {path}/{name}")
    for name in (FIT if kind == "fit" else HELD):
        ratio, directions = group_geometry(result, name)
        expected = 4 if kind == "fit" else 2
        if (not np.isfinite(ratio) or ratio <= 0 or directions.shape != (expected, 3)
                or not np.isfinite(directions).all() or np.any(np.linalg.norm(directions, axis=1) == 0)):
            raise ValueError(f"Bad geometry in {path}/{name}")
    return result


def packed_wave(matrix):
    return port_map(matrix)[np.triu_indices(len(matrix))]
