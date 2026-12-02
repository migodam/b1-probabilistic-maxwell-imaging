"""Load offline Dir4 labels and independent ports only after prediction sealing."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from data_online import (
    BASE, CARVE, DEFAULT_OUT, HERE, PART1, ROOT, base_operators, disk_ports, fit_fields,
    read_json, read_npz, square_grid, xy_order,
)


TERMINAL_SPLITS = ("source", "receiver", "joint")


def _local_name(name):
    return isinstance(name, str) and bool(name) and Path(name).name == name and name not in (".", "..")


def _pair(entry):
    if isinstance(entry, dict):
        return entry["id"], entry["method"]
    ident, method = entry
    return ident, method


def area_project(material, n):
    """Average a pixel material onto a new grid by exact cell overlap."""
    scale = len(material) / n
    cuts = np.arange(n + 1) * scale
    pieces = np.arange(len(material))
    overlap = np.maximum(0., np.minimum(cuts[1:, None], pieces[None, :] + 1.) -
                         np.maximum(cuts[:-1, None], pieces[None, :])) / scale
    return overlap @ material @ overlap.T


@lru_cache(maxsize=1)
def _fresnel_parents():
    rows = read_json(CARVE / "online" / "manifest_fresnel.json")["observations"]
    return {row["id"]: row["parent"] for row in rows}


def _problem(fit, fields, b, s, kernel=None, n=None):
    n = int(fit["n"]) if n is None else n
    return dict(**fields, b=b, s=s, kernel=fit["kernel"] if kernel is None else kernel,
                n=n, side=fit["side"], k=fit["k"], pol=fit["pol"],
                chi_min=fit["chi_min"], chi_max=fit["chi_max"],
                noise_absolute=np.nan, noise_relative=np.nan)


def _device_edges(fields, tx_count=None):
    mask = fields["train_mask"]
    t, r = np.nonzero(mask)
    tx = fields["source_ids"][t]
    rx = fields["receiver_ids"][r]
    if tx_count is None:
        return set(zip(tx.tolist(), rx.tolist(), strict=True))
    if (np.any(tx < 0) or np.any(tx >= tx_count) or np.any(rx < 0) or np.any(rx >= 360)):
        raise ValueError("Invalid Fresnel 2005 physical direction IDs")
    tx = tx * 360 // tx_count
    return set(zip(np.minimum(tx, rx).tolist(), np.maximum(tx, rx).tolist(), strict=True))


def _fresnel(row, fit, n):
    if n != int(fit["n"]):
        raise ValueError("Fresnel port scoring requires the registered calibration grid")
    ident = row["id"]
    same_ring = not ident.startswith("fresnel_2001")
    tx_count = (18 if "Twin" in ident else 8) if same_ring else None
    seen = _device_edges(fit, tx_count)
    seen_tx = fit["source_ids"][fit["train_mask"].any(axis=1)]
    seen_rx = fit["receiver_ids"][fit["train_mask"].any(axis=0)]
    order = xy_order(n)
    held = {}
    for split in TERMINAL_SPLITS:
        path = CARVE / "sealed_scoring" / "measured" / f"{_fresnel_parents()[ident]}__{split}.npz"
        raw = read_npz(path)
        fields = fit_fields(raw["Y"], raw["mask"], raw["source_ids"], raw["receiver_ids"])
        used = fields["train_mask"]
        tx = fields["source_ids"][used.any(axis=1)]
        rx = fields["receiver_ids"][used.any(axis=0)]
        edges = _device_edges(fields, tx_count)
        if len(edges) != int(used.sum()) or seen & edges:
            raise ValueError(f"Repeated physical port or reciprocal mate in {ident}, {split}")
        if split in ("source", "joint") and np.intersect1d(seen_tx, tx).size:
            raise ValueError(f"Fit transmitter appears in the {ident} {split} holdout")
        if split in ("receiver", "joint") and np.intersect1d(seen_rx, rx).size:
            raise ValueError(f"Fit receiver appears in the {ident} {split} holdout")
        seen.update(edges)
        held[split] = _problem(fit, fields, raw["B"][order], raw["S"][:, order])
    return dict(truth_native=None, truth_fine=None, holdouts=held, availability="measured_ports_only",
                physical_fit_edges=len(_device_edges(fit, tx_count)))


def _base(row, fit, n):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from research.base_polarization_20261202.materials import moments

    ident = row["parent_id"]
    raw = read_npz(BASE / "offline" / f"{ident}.npz")
    native = moments(row["unit"], n, sub=16)
    target = native["mean"].reshape(n, n).T.copy()
    truth_inside = native["frac"].reshape(n, n).T.copy()
    truth_square = native["square"].reshape(n, n).T.copy()
    with np.load(BASE / "fields" / f"{ident}.npz", allow_pickle=False) as field:
        truth_fine = (field["material"] - 1.).T.copy()
        fine_axis = field["axis"]
    held = {}
    for split, tx, rx in (
        ("source", raw["tx_out"], raw["rx_train"]),
        ("receiver", raw["tx_train"], raw["rx_out"]),
        ("joint", raw["tx_out"], raw["rx_out"]),
    ):
        values = raw["clean"][np.ix_(rx, tx)]
        fields = fit_fields(values, np.ones_like(values, dtype=bool), tx, rx)
        b, s, kernel = base_operators(n, float(fit["side"]), float(fit["k"]), str(fit["pol"]),
                                      raw["theta"][tx], raw["rx_xy"][rx], raw["rx_pol"][rx])
        held[split] = _problem(fit, fields, b, s, kernel, n=n)
    return dict(truth_native=target, truth_fine=truth_fine, truth_fine_axis=fine_axis,
                truth_inside=truth_inside, truth_square=truth_square,
                truth_inside_mean=native["inside_mean"].reshape(n, n).T.copy(),
                truth_inside_square=native["inside_square"].reshape(n, n).T.copy(),
                holdouts=held, availability="analytic_material_and_fvm_ports")


def _part1(row, fit, n):
    path = PART1 / "sealed" / "primary" / f"{row['unit']}.npz"
    raw = read_npz(path)
    values = raw["held_y"]
    ns, nr = values.shape[1], values.shape[0]
    fields = fit_fields(values, np.ones_like(values, dtype=bool),
                        20 + np.arange(ns), 40 + np.arange(nr))
    if n == int(fit["n"]):
        order = xy_order(n)
        b, s, kernel = raw["held_b"][order], raw["held_s"][:, order], fit["kernel"]
        native = raw["material_coarse"].T.copy()
    else:
        a = raw["held_rx_angles"]
        rx_xy = 1.75 * np.stack((np.cos(a), np.sin(a)), axis=-1)
        b, s, kernel = disk_ports(n, float(fit["side"]), float(fit["k"]),
                                   raw["held_tx_angles"], rx_xy, sign=-1)
        native = area_project(raw["material_fine"].T, n)
    held = _problem(fit, fields, b, s, kernel, n=n)
    return dict(truth_native=native, truth_fine=raw["material_fine"].T.copy(),
                holdouts={"independent": held}, availability="fine_material_and_independent_ports")


def _austria(row, fit, n):
    prefix = row["id"].split("_")[1].removeprefix("eps")
    epsilon = float(prefix.replace("p", "."))
    side = float(fit["side"])
    # TOP's reference is the original union of two disks and one annulus.
    def values(n, subs):
        g = square_grid(n * subs, side)
        x, y = g.T
        disks = ((x - .3)**2 + (y - .6)**2 <= .2**2) | ((x + .3)**2 + (y - .6)**2 <= .2**2)
        radius2 = x*x + (y + .2)**2
        material = (epsilon - 1.) * (disks | ((radius2 >= .3**2) & (radius2 <= .6**2)))
        return material.reshape(n, subs, n, subs).mean(axis=(1, 3))
    return dict(truth_native=values(n, 8), truth_fine=values(150, 1),
                holdouts={}, availability="known_material_only; TOP saved no independent ports")


def _topology(row, fit, n):
    srap = ROOT / "research/srap_cie_array_study_20261121/data"
    with np.load(srap / "truth" / f"{row['parent_id']}.npz", allow_pickle=False) as truth:
        native = truth["m"].reshape(32, 32).T.copy() if n == 32 else None
    path = HERE / "data" / "private_topology" / f"{row['unit']}.npz"
    if not path.is_file():
        return dict(truth_native=native, truth_fine=None, holdouts={},
                    availability="native_material_only; independent latent remeasurement pending")
    raw = read_npz(path)
    if native is None:
        native = area_project(raw["material_fine"], n)
    y = raw["held_y"]
    b, s, kernel = disk_ports(n, float(fit["side"]), float(fit["k"]), raw["held_theta"],
                               raw["held_rx_xy"], sign=1)
    fields = fit_fields(y, np.ones_like(y, dtype=bool), raw["held_tx_ids"], raw["held_rx_ids"])
    held = _problem(fit, fields, b, s, kernel, n=n)
    return dict(truth_native=native, truth_fine=raw["material_fine"],
                holdouts={"independent": held}, availability="fine_material_and_new_independent_ports")


class ScoringBatch:
    """Verify the frozen terminal pair list and open evidence for a sealed pair."""

    def __init__(self, run_root, online_root=DEFAULT_OUT):
        self.run_root = Path(run_root).resolve()
        self.online_root = Path(online_root).resolve()
        self.entries = {r["id"]: r for r in read_json(self.online_root / "manifest.json")["observations"]}
        seal = read_json(self.run_root / "seal.json")
        listed = tuple(_pair(pair) for pair in seal["pairs"])
        if not listed or len(set(listed)) != len(listed):
            raise ValueError("Prediction seal must list unique terminal pairs")
        for ident, method in listed:
            if ident not in self.entries or not _local_name(ident) or not _local_name(method):
                raise ValueError(f"Unregistered prediction pair {(ident, method)}")
            prefix = self.run_root / "lanes" / ident / method
            receipt = prefix.with_name(prefix.name + ".json")
            prediction = prefix.with_name(prefix.name + ".npz")
            if not receipt.is_file() or not prediction.is_file():
                raise ValueError(f"Incomplete sealed prediction pair {(ident, method)}")
            metadata = read_json(receipt)
            if (metadata["id"], metadata["method"]) != (ident, method) or "rows" not in metadata:
                raise ValueError(f"Terminal receipt does not match the sealed pair {(ident, method)}")
        self.pairs = frozenset(listed)

    def load(self, ident, method, n=None):
        if (ident, method) not in self.pairs:
            raise PermissionError(f"No prediction seal for {(ident, method)}")
        return dict(self._evidence(ident, n), method=method)

    @lru_cache(maxsize=4)
    def _evidence(self, ident, n):
        row = self.entries[ident]
        fit = read_npz(self.online_root / f"{ident}.npz")
        loader = {"base": _base, "austria": _austria, "part1": _part1,
                  "fresnel": _fresnel, "topology": _topology}[row["lane"]]
        if n is None:
            n = int(fit["n"])
        return dict(**loader(row, fit, n), pol=str(fit["pol"]), observation_id=ident,
                    side=float(fit["side"]))
