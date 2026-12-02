"""Offline material and held-port references. Do not import from solvers."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json

import numpy as np

from pcie_data import PART1, SRAP, TOP, _legacy_directory, _read_json, load_case


FRESNEL_OFFLINE = PART1 / "dispatch/fresnel_restore_verification/offline"


@dataclass(frozen=True)
class Holdout:
    split: str
    S: np.ndarray
    B: np.ndarray
    Y: np.ndarray
    M: np.ndarray
    source_ids: np.ndarray
    receiver_ids: np.ndarray
    source_angles: np.ndarray | None = None
    receiver_angles: np.ndarray | None = None

    @property
    def mask(self):
        return self.M


@dataclass(frozen=True)
class ScoreCase:
    case_id: str
    object_id: str
    material: np.ndarray | None
    holdouts: dict[str, Holdout]
    source: str
    reference_material: np.ndarray | None = None


def _verify_holdout(case, held):
    nr, ns = len(held.receiver_ids), len(held.source_ids)
    if (held.S.shape != (nr, case.n) or held.B.shape != (case.n, ns)
            or held.Y.shape != (nr, ns) or held.M.shape != (nr, ns)
            or held.M.dtype != np.bool_ or not held.M.any()
            or len(np.unique(held.receiver_ids)) != nr or len(np.unique(held.source_ids)) != ns
            or not all(np.isfinite(x).all() for x in (held.S, held.B, held.Y))
            or np.any(held.Y[~held.M] != 0)):
        raise ValueError(f"Invalid offline split {case.id}/{held.split}")


def _ports(mask, source, receiver, source_count=None):
    """Keys for directed ports, or for unordered colocated Fresnel 2005 pairs."""
    if source_count is None:
        return (receiver[:, None] * 360 + source)[mask]
    tx, rx = (source * 360 // source_count)[None, :], receiver[:, None]
    return (np.minimum(tx, rx) * 360 + np.maximum(tx, rx))[mask]


def _port_grid(source, receiver, source_count):
    full = np.ones((len(receiver), len(source)), dtype=bool)
    return _ports(full, source, receiver, source_count).reshape(full.shape)


def _check_fresnel_channels(case, held, strict_independence, source_count):
    _verify_holdout(case, held)
    if not np.array_equal(case.receiver_ids, held.receiver_ids):
        raise ValueError(f"Fresnel original receiver identity mismatch for {case.id}")
    overlap = np.intersect1d(case.source_ids, held.source_ids)
    if held.split == "source" and overlap.size:
        raise ValueError(f"Fresnel source holdout uses training sources for {case.id}")
    if held.split == "receiver":
        if len(overlap) != len(held.source_ids):
            raise ValueError(f"Fresnel receiver holdout uses an untrained source for {case.id}")
        ordered_positions = {int(key): col for col, key in enumerate(case.source_ids)}
        train_cols = [ordered_positions[int(key)] for key in held.source_ids]
        if not np.allclose(held.B, case.B[:, train_cols], rtol=2e-11, atol=0.):
            raise ValueError(f"Fresnel illumination calibration mismatch for {case.id}")
    orbit = source_count if strict_independence else None
    train = _ports(case.M, case.source_ids, case.receiver_ids, orbit)
    test = _ports(held.M, held.source_ids, held.receiver_ids, orbit)
    if np.intersect1d(train, test).size:
        raise ValueError(f"Train/holdout port overlap for {case.id}/{held.split}")
    if strict_independence and len(test) != len(np.unique(test)):
        raise ValueError(f"Repeated physical Fresnel port in {case.id}/{held.split}")


def _fresnel(case):
    paths = _read_json(FRESNEL_OFFLINE / "manifest.json")["files"][case.id]
    group = case.metadata["group"]
    original = group == "2005_original"
    is_2005 = group.startswith("2005")
    n_tx = (18 if "FoamTwin" in case.id else 8) if is_2005 else None
    holdouts = {}
    for split in ("source",) if original else ("source", "receiver"):
        path = FRESNEL_OFFLINE / "splits" / paths[split]
        with np.load(path, allow_pickle=False) as raw:
            held = Holdout(split, case.S, raw["B"], raw["Y"], raw["mask"],
                           raw["source_ids"], raw["receiver_ids"])
        _check_fresnel_channels(case, held, strict_independence=not original, source_count=n_tx)
        holdouts[split] = held
    if original:
        directed = holdouts["source"]
        train_edges = _ports(case.M, case.source_ids, case.receiver_ids, n_tx)
        held_edges = _port_grid(directed.source_ids, directed.receiver_ids, n_tx)
        canonical = directed.M & ~np.isin(held_edges, train_edges)
        holdouts["source_directed"] = replace(directed, split="source_directed")
        holdouts["source_primary"] = replace(directed, split="source_primary", M=canonical,
                                              Y=np.where(canonical, directed.Y, 0.))
        # Preserve the Part 1 score mask above. Also expose an orbit-unique
        # version for comparisons that additionally deduplicate inside held-out.
        options = np.flatnonzero(canonical)
        _, first = np.unique(held_edges.flat[options], return_index=True)
        unique = np.zeros_like(canonical)
        unique.flat[options[first]] = True
        holdouts["source_orbit_unique"] = replace(directed, split="source_orbit_unique",
                                                   M=unique, Y=np.where(unique, directed.Y, 0.))
        holdouts["source"] = holdouts["source_orbit_unique"]
    else:
        source, receiver = (holdouts[name] for name in ("source", "receiver"))
        indices = [_ports(h.M, h.source_ids, h.receiver_ids, n_tx) for h in (source, receiver)]
        if np.intersect1d(*indices).size:
            raise ValueError(f"Fresnel source/receiver test ports overlap for {case.id}")
    return ScoreCase(case.id, case.object_id, None, holdouts, str(FRESNEL_OFFLINE / "manifest.json"))


def _p1(case):
    cohort = "development" if case.queue == "development" else "primary"
    path = PART1 / "sealed" / cohort / f"{case.object_id}.npz"
    identity = _read_json(path.with_suffix(".json"))["object_id"]
    if identity != case.object_id:
        raise ValueError(f"Part 1 material identity mismatch for {case.id}")
    with np.load(path, allow_pickle=False) as raw:
        material = raw["material_coarse"]
        S, B, Y = (raw[key] for key in ("held_s", "held_b", "held_y"))
        tx, rx = (raw[key] for key in ("held_tx_angles", "held_rx_angles"))
    held = Holdout("independent_ports", S, B, Y, np.ones(Y.shape, dtype=bool),
                   np.arange(B.shape[1]), np.arange(S.shape[0]), tx, rx)
    _verify_holdout(case, held)
    if tx.shape != (8,) or rx.shape != (16,):
        raise ValueError(f"Part 1 held geometry mismatch for {case.id}")
    return material, {"independent_ports": held}, path


def _synthetic(case):
    if case.queue in {"p1", "development"}:
        return _p1(case)
    if case.queue == "austria":
        path = PART1 / "sealed/archive_truth.npz"
        with np.load(TOP / "public" / f"{case.id}.npz", allow_pickle=False) as raw:
            meta = json.loads(raw["case_json"].item())
            agrees = (meta["case"] == case.id and np.array_equal(raw["Y"], case.Y)
                      and np.array_equal(meta["tx"], case.source_ids)
                      and np.array_equal(meta["rx"], case.receiver_ids))
            if not agrees:
                raise ValueError(f"Archived Austria identity mismatch for {case.id}")
        with np.load(path, allow_pickle=False) as raw:
            material = raw[case.id]
    elif case.queue == "srap":
        path = SRAP / "truth" / f"{case.id}.npz"
        with np.load(path, allow_pickle=False) as raw:
            if raw["object_id"].item() != case.object_id:
                raise ValueError(f"SRAP material identity mismatch for {case.id}")
            material = raw["m"]
    else:
        study, subset = _legacy_directory(case.queue)
        path = study / "sealed_truth" / subset / f"{case.id}.npz"
        with np.load(path, allow_pickle=False) as raw:
            if (not np.array_equal(raw["Y_clean"] + raw["noise"], case.Y)
                    or raw["forward_side"].item() != case.metadata["forward_side"]):
                raise ValueError(f"Legacy material/noisy observation mismatch for {case.id}")
            material = raw["material_coarse"]
    return material, {}, path


def as_reference_grid(material, target_side):
    """Area-average a piecewise constant square-grid image onto another grid."""
    image = np.asarray(material)
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError("Material must use a square grid")
    source_side = image.shape[0]
    if source_side == target_side:
        return image
    source = np.linspace(0., 1., source_side + 1)
    target = np.linspace(0., 1., target_side + 1)
    lo = np.maximum(target[:-1, None], source[None, :-1])
    hi = np.minimum(target[1:, None], source[None, 1:])
    weights = np.maximum(hi - lo, 0.) * target_side
    return weights @ image @ weights.T


def load_score_case(case_id, *, native_legacy=False):
    """Read sealed reference arrays after the caller has frozen its predictions."""
    case = load_case(case_id, native_legacy=native_legacy)
    if case.measured:
        return _fresnel(case)
    material, holdouts, path = _synthetic(case)
    reference_side = 24 if case.queue in {"r13", "r14"} else case.side
    if (material.size != reference_side**2 or np.iscomplexobj(material)
            or not np.isfinite(material).all() or np.any(material < 0)):
        raise ValueError(f"Invalid archived material for {case.id}")
    reference = material.reshape(reference_side, reference_side)
    return ScoreCase(case_id, case.object_id, as_reference_grid(reference, case.side),
                     holdouts, str(path), reference)
