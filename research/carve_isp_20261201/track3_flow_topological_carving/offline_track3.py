"""Truth and unseen-port loader for scoring sealed Track 3 predictions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inputs_track3 import (
    FRESH_IDS, FRESNEL_IDS, HERE, LARGE_IDS, PART1, PART1_IDS, PART2, SMOKE_ID,
    InputContext, angles, large_scale, large_side, load_online, port_model, tap,
)
from large_data import pixel_average


@dataclass(frozen=True)
class Holdout:
    split: str
    B: np.ndarray
    S: np.ndarray
    Y: np.ndarray
    mask: np.ndarray
    source_ids: np.ndarray
    receiver_ids: np.ndarray
    clean: np.ndarray | None = None


@dataclass(frozen=True)
class OfflineReference:
    object_id: str
    material: np.ndarray | None
    holdouts: tuple[Holdout, ...]
    material_fine: np.ndarray | None = None


@dataclass(frozen=True)
class ScoringContext:
    online: InputContext = InputContext()
    part1_sealed: Path = PART1 / "sealed/primary"
    large_offline: Path = PART2 / "dataset_multiband/offline"
    fresnel_offline: Path = tap.BALANCED_FRESNEL / "offline_local"
    fresh_offline: Path = HERE / "inputs/fresh20/offline"
    reference_bundle: Path = HERE / "inputs/reference_bundle"


def _synthetic_holdout(path, oid, *, fresh):
    with np.load(path, allow_pickle=False) as raw:
        m = raw["material_coarse"]
        fine = raw["material_fine"]
        B, S, Y = (raw[key] for key in ("held_b", "held_s", "held_y"))
        clean = raw["held_clean"] if fresh else Y
        tx, rx = (
            (raw["held_source_ids"], raw["held_receiver_ids"]) if fresh else
            (np.arange(B.shape[1]), np.arange(S.shape[0]))
        )
    unseen = Holdout("source_and_receiver", B, S, Y, np.ones(Y.shape, dtype=bool), tx, rx, clean)
    return OfflineReference(oid, m, (unseen,), fine)


def _measured_holdouts(key, context):
    case, = load_online(key, context.online)
    base = key.rsplit("__", 1)[0]
    holdouts = []
    with np.load(context.fresnel_offline / f"{base}.npz", allow_pickle=False) as raw:
        edge_keys = raw["edge_keys"]
        available = raw["raw_mask"]
        train = np.zeros_like(available)
        train[:, case.source_ids] = case.mask
        layout = key.rsplit("__", 1)[1]
        if not np.array_equal(train, raw[layout]) or np.any(train & ~available):
            raise ValueError(f"{key}: online training mask differs from archival layout")
        train_edges = edge_keys[train]
        source_mask, receiver_mask = raw["source"], raw["receiver"]
        if (np.intersect1d(edge_keys[source_mask], edge_keys[receiver_mask]).size
                or np.any(train.any(axis=0) & source_mask.any(axis=0))
                or np.any(train.any(axis=1) & receiver_mask.any(axis=1))):
            raise ValueError(f"{key}: overlapping source/receiver holdout roles")
        for kind in ("source", "receiver"):
            mask = raw[kind]
            if not np.any(mask) or np.any(mask & ~available) or np.intersect1d(train_edges, edge_keys[mask]).size:
                raise ValueError(f"{key}: overlapping or invalid {kind} holdout")
            cols = np.flatnonzero(mask.any(axis=0))
            y, b, selected = raw["Y"][:, cols], raw["E"][:, cols], mask[:, cols]
            holdouts.append(Holdout(kind, b, case.S, np.where(selected, y, 0),
                                    selected, cols, case.receiver_ids))
    return tuple(holdouts)


def _large_reference(key, context, side, frequency):
    scale = large_scale(key)
    side = large_side(scale, side)
    frequency = scale if frequency is None else frequency
    with np.load(context.large_offline / f"{key}.npz", allow_pickle=False) as raw:
        stamp = f"f{frequency}_"
        tx, rx = raw[stamp + "heldout_index"], raw[stamp + "rx_index"]
        y, clean = raw[stamp + "heldout_master_noisy"], raw[stamp + "heldout_master_clean"]
        fine = raw["material_fine"]
        m = raw[f"material_{side}"] if f"material_{side}" in raw else pixel_average(fine, 256, side)
    B, S = port_model(side, frequency, angles(tx), angles(rx))
    unseen = Holdout("source", B, S, y, np.ones(y.shape, dtype=bool), tx, rx, clean)
    return OfflineReference(key, m, (unseen,), fine)


def _archived_half_holdout(key, context):
    full, = load_online(key.removesuffix("__paired_half") + "__paired_full", context.online)
    half, = load_online(key, context.online)
    shared = np.isin(full.receiver_ids, half.receiver_ids)
    if (not np.array_equal(full.source_ids, half.source_ids)
            or not np.array_equal(full.B, half.B)
            or not np.array_equal(full.S[shared], half.S)
            or not np.array_equal(full.Y[shared], half.Y)):
        raise ValueError(f"{key}: archived receive layout lacks the matching original channels")
    return Holdout("receiver_pair_complement", full.B, full.S[~shared], full.Y[~shared],
                   full.mask[~shared], full.source_ids, full.receiver_ids[~shared])


def load_offline(key, context=None, *, side=None, frequency=None):
    """Read material and available unseen-port measurements for the fixed endpoint."""
    context = ScoringContext() if context is None else context
    from portable_references import bundle_file, read_reference
    portable = bundle_file(context.reference_bundle, key, side, frequency)
    if portable.is_file():
        return read_reference(portable)
    if key in FRESH_IDS or key == SMOKE_ID:
        return _synthetic_holdout(context.fresh_offline / f"{key}.npz", key, fresh=True)
    if key in PART1_IDS:
        oid = key.split("__", 1)[0]
        return _synthetic_holdout(context.part1_sealed / f"{oid}.npz", oid, fresh=False)
    if key in FRESNEL_IDS:
        oid = key.rsplit("__", 1)[0].rsplit("_", 1)[0]
        return OfflineReference(oid, None, _measured_holdouts(key, context))
    if key in LARGE_IDS:
        return _large_reference(key, context, side, frequency)
    if key in tap.AUSTRIA_IDS:
        return OfflineReference("Austria_template", tap.load_truth(key), ())
    if key in tap.PAIRED_APERTURE_IDS or key == "r13_fresh_0021":
        oid = key.split("__", 1)[0]
        complement = ()
        if oid in tap.R13_IDS + tap.R14_IDS and key.endswith("__paired_half"):
            complement = (_archived_half_holdout(key, context),)
        return OfflineReference(oid, tap.load_truth(key), complement)
    raise KeyError(f"No Track 3 reference for {key}")
