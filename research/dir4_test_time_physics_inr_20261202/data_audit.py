"""Check imported fitting arrays and measured holdout masks without opening targets."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from data_online import CARVE, DEFAULT_OUT, HERE, ROOT, read_json, read_npz, regrid_public, write_json
from data_scoring import TERMINAL_SPLITS, _device_edges, _fresnel_parents
from data_topology import ARRAYS, _random_mask, parent_clean, parent_fit


def audit_masks(row, fit):
    ident = row["id"]
    tx_count = None if ident.startswith("fresnel_2001") else (18 if "Twin" in ident else 8)
    seen = _device_edges(fit, tx_count)
    seen_tx = fit["source_ids"][fit["train_mask"].any(axis=1)]
    seen_rx = fit["receiver_ids"][fit["train_mask"].any(axis=0)]
    record = dict(id=ident, fit_directed=int(fit["train_mask"].sum()), fit_unique=len(seen))
    for split in TERMINAL_SPLITS:
        parent = _fresnel_parents()[ident]
        path = CARVE / "sealed_scoring" / "measured" / f"{parent}__{split}.npz"
        with np.load(path, allow_pickle=False) as f:
            mask, tx, rx = f["mask"].T, f["source_ids"], f["receiver_ids"]
        edges = _device_edges(dict(train_mask=mask, source_ids=tx, receiver_ids=rx), tx_count)
        if not edges or len(edges) != mask.sum() or seen & edges:
            raise ValueError(f"Invalid reciprocal or directed holdout ports in {ident} {split}")
        if split in ("source", "joint") and np.intersect1d(seen_tx, tx[mask.any(axis=1)]).size:
            raise ValueError(f"Held-out transmitter leaks into fit on {ident}")
        if split in ("receiver", "joint") and np.intersect1d(seen_rx, rx[mask.any(axis=0)]).size:
            raise ValueError(f"Held-out receiver leaks into fit on {ident}")
        seen.update(edges)
        record[split] = len(edges)
    return record


@lru_cache(maxsize=6)
def _topology_parent(unit, view):
    _, _, original = parent_fit(unit, view)
    return parent_clean(unit, view, original)


def audit_topology(row, fit):
    view, unit = row["condition"], row["unit"]
    missing = view == ARRAYS[-1]
    clean, direction = _topology_parent(unit, ARRAYS[0] if missing else view)
    mask = _random_mask(unit, clean.shape) if missing else np.ones(clean.shape, dtype=bool)
    if not np.array_equal(fit["train_mask"], mask.T):
        raise ValueError(f"Frozen port mask changed in {row['id']}")
    difference = fit["y_train"].T[mask] - clean[mask]
    actual = np.linalg.norm(difference) / np.linalg.norm(clean[mask])
    level = float(fit["noise_relative"])
    expected = level * np.linalg.norm(clean[mask]) * direction[mask] / np.linalg.norm(direction[mask])
    mismatch = np.linalg.norm(difference - expected) / np.linalg.norm(expected)
    if abs(actual - level) > 1e-14 or mismatch > 1e-13:
        raise ValueError(f"Frozen paired noise changed in {row['id']}")
    return float(abs(actual - level)), float(mismatch)


def audit(online):
    rows = read_json(online / "manifest.json")["observations"]
    required = {"y_train", "train_mask", "source_ids", "receiver_ids", "b", "s",
                "kernel", "centers", "n", "side", "k", "pol", "chi_min", "chi_max",
                "m_init", "noise_relative", "noise_absolute"}
    counts = Counter()
    units = {}
    masks = []
    regrid = {}
    repeats = {}
    max_noise_fraction_error = max_noise_direction_error = 0.
    for row in rows:
        ident, lane = row["id"], row["lane"]
        counts[lane] += 1
        units.setdefault(lane, set()).add(row["unit"])
        fit = read_npz(online / f"{ident}.npz")
        expected = required | ({"theta", "rx_xy", "rx_pol"} if lane == "base" else set())
        if set(fit) != expected:
            raise ValueError(f"Unregistered solver array fields in {ident}")
        mask, y = fit["train_mask"], fit["y_train"]
        n, components = int(fit["n"]), (1 if row["pol"] == "TM" else 2)
        if (y.dtype != np.complex128 or not np.isfinite(y).all() or y.shape != mask.shape
                or mask.dtype != bool or np.any(y[~mask] != 0) or row["fit_ports"] != mask.sum()
                or fit["b"].shape != (components*n*n, y.shape[0])
                or fit["s"].shape != (y.shape[1], components*n*n)):
            raise ValueError(f"Mismatched numeric precision, fit port order, or mask in {ident}")
        if lane == "fresnel":
            masks.append(audit_masks(row, fit))
        if lane == "topology":
            noise_fraction_error, noise_direction_error = audit_topology(row, fit)
            max_noise_fraction_error = max(max_noise_fraction_error, noise_fraction_error)
            max_noise_direction_error = max(max_noise_direction_error, noise_direction_error)
        if lane in ("austria", "part1", "topology"):
            case_type = (lane, n, row["condition"].split("__")[0])
            if case_type not in regrid:
                regenerated = regrid_public(row, dict(fit, n=-1), n)
                error = {key: float(np.linalg.norm(fit[key] - regenerated[key]) /
                                    np.linalg.norm(fit[key])) for key in ("b", "s", "kernel")}
                if max(error.values()) > 2e-12:
                    raise ValueError(f"Port recreation differs from archived values for {ident}: {error}")
                regrid[case_type] = dict(id=ident, **error)
        parent = ROOT / row["source_path"]
        if lane == "topology" and "original 10% Y" not in row["provenance"]:
            continue
        with np.load(parent, allow_pickle=False) as f:
            original = f["y" if lane == "base" else "Y"].T
        if not np.array_equal(y[mask], original[mask]):
            raise ValueError(f"Stored original samples were changed in {ident}")
        repeats[lane] = repeats.get(lane, 0) + 1
    return dict(fit_views=dict(counts), independent_units={k: len(u) for k, u in units.items()},
                unchanged_original_fit_views=repeats, regrid_audits=list(regrid.values()),
                topology_max_noise_fraction_error=max_noise_fraction_error,
                topology_max_noise_direction_error=max_noise_direction_error,
                fresnel_physical_masks=masks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--out", type=Path, default=HERE / "DATA_VERIFICATION.json")
    args = parser.parse_args()
    receipt = audit(args.online)
    write_json(args.out, receipt)
    print(receipt["fit_views"], receipt["unchanged_original_fit_views"])
