"""Offline audit of planned geometry supports and archived measured port splits."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

import campaign_inputs as inputs
import synthetic_forward as synthetic

HERE = inputs.HERE
RAW = inputs.ROOT / "research/delegated/a2_literature/data"
SIZES = (24, 32)
COUNTS = {"train": 1536, "validation": 192, "pressure": 8, "development": 4, "repair_dev": 12}


def _identity_digest(value):
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.blake2b(content.encode("utf-8"), digest_size=20).hexdigest()


def _support_digests(planes):
    return {str(side): synthetic.geometry_digest(mask) for side, mask in planes.items()}


def _generated_group(role, count):
    records, masks = {}, {}
    for index in range(count):
        object_id = f"tap_{role}_{index:04d}"
        grids = SIZES + (64, 128) if role == "pressure" else SIZES
        masks[object_id] = {}
        for side in grids:
            _, support, provenance = synthetic.make_material(role, index, side)
            masks[object_id][side] = support.reshape(side, side)
        source = {"generator": "synthetic_forward.make_material", "seed": provenance["seed"],
                  "role": role, "index": index, "family": provenance["family"], "samples": 4}
        records[object_id] = dict(source=source, source_blake2b=_identity_digest(source),
                                  support_blake2b=_support_digests(masks[object_id]))
    return records, masks


def _nearest_grid(native, side):
    index = (np.arange(side) + .5) * native.shape[0] / side
    rows = np.floor(index).astype(np.int64)
    return native[np.ix_(rows, rows)]


def _truth_source(case):
    if case.id in inputs.R13_IDS + inputs.R14_IDS:
        root, family = inputs._r13_r14_dir(case.id)
        return str((root / "sealed_truth" / family / f"{case.id}.npz").relative_to(inputs.ROOT))
    if case.id in inputs.SRAP_FULL:
        return str((inputs.SRAP_ROOT / "data/truth" / f"{case.id}.npz").relative_to(inputs.ROOT))
    return "TOP raw case_json and native Austria 8x8 subcell area reference"


def _archived_group(ids):
    records, masks = {}, {}
    for key in ids:
        case = inputs.load_case(key)
        geometry = case.centers.reshape(case.shape + (2,))
        if not (np.all(np.diff(geometry[0, :, 0]) > 0) and np.all(np.diff(geometry[:, 0, 1]) > 0)):
            raise ValueError(f"Unexpected native axis orientation in {key}")
        m = inputs.load_truth(key).reshape(case.shape)
        threshold = .6 if key in inputs.R13_IDS + inputs.R14_IDS else .1 * float(m.max())
        native = m > threshold
        object_id = case.metadata["material_id"]
        masks[object_id] = {side: _nearest_grid(native, side) for side in SIZES}
        source = {"cohort": case.cohort, "observation_id": key,
                  "online_archive": case.metadata["observation_path"],
                  "offline_material_reference": _truth_source(case),
                  "native_grid": case.shape, "threshold": threshold}
        records[object_id] = {
            "source": source, "source_blake2b": _identity_digest(source),
            "native_support_blake2b": synthetic.geometry_digest(native),
            "support_blake2b": _support_digests(masks[object_id]),
        }
    return records, masks


def _buckets(records, side):
    groups = defaultdict(list)
    for object_id, rec in records.items():
        groups[rec["support_blake2b"][str(side)]].append(object_id)
    return groups


def _highest_iou(left, right, side):
    left_id, right_id = tuple(left), tuple(right)
    a = np.stack([left[i][side].ravel() for i in left_id]).astype(np.float32)
    b = np.stack([right[i][side].ravel() for i in right_id]).astype(np.float32)
    dot = a @ b.T
    norm = a.sum(axis=1)[:, None] + b.sum(axis=1)
    sim = dot / np.maximum(1, norm-dot)
    row, col = np.unravel_index(sim.argmax(), sim.shape)
    return {"iou": float(sim[row, col]), "objects": [left_id[row], right_id[col]]}


def shape_audit():
    labels, masks = {}, {}
    for role, count in COUNTS.items():
        labels[role], masks[role] = _generated_group(role, count)
    labels["historical_96"], masks["historical_96"] = _archived_group(
        inputs.R13_IDS + inputs.R14_IDS + inputs.SRAP_FULL)
    standard_austria = inputs.AUSTRIA_IDS[1]
    labels["austria"], masks["austria"] = _archived_group((standard_austria,))

    austria_instances = {}
    for key in inputs.AUSTRIA_IDS:
        repeated, _ = _archived_group((key,))
        austria_instances[key] = next(iter(repeated.values()))["support_blake2b"]
    if any(digest != austria_instances[standard_austria] for digest in austria_instances.values()):
        raise ValueError("Austria variants do not share the declared geometry support")

    within = {}
    cross = {}
    for side in SIZES:
        index = {group: _buckets(records, side) for group, records in labels.items()}
        within[str(side)] = {
            group: [{"digest": key, "objects": objects} for key, objects in bank.items() if len(objects) > 1]
            for group, bank in index.items()
        }
        matches = {}
        for left, right in combinations(labels, 2):
            common = sorted(index[left].keys() & index[right].keys())
            exact = [{"digest": key, left: index[left][key], right: index[right][key]} for key in common]
            matches[left + "__" + right] = {
                "exact": exact, "maximum_same_registration_iou": _highest_iou(masks[left], masks[right], side)
            }
        cross[str(side)] = matches

    def sources(group):
        return {rec["source_blake2b"] for rec in group.values()}

    source_overlap = {
        left + "__" + right: sorted(sources(labels[left]) & sources(labels[right]))
        for left, right in combinations(labels, 2)
    }
    seeds = [tuple(rec["source"]["seed"]) for role in COUNTS for rec in labels[role].values()]
    return {
        "counts": {group: len(records) for group, records in labels.items()},
        "geometry_label_definition": {
            "synthetic": "generator per-cell majority of the level > 0.12 predicate on 4x4 subcell samples",
            "r13_r14": "native stored real material greater than 0.6 (host 0.1 plus 0.5)",
            "srap_austria": "native stored or reconstructed area-averaged material greater than 0.1 times peak",
            "grid_mapping": "physical ROI centered, fixed native +x columns and +y rows; archived masks nearest-cell-center mapped to both 24 and 32, synthetic sampled directly",
            "digest": "BLAKE2b-160 of little-endian int32 shape followed by little-bitorder C-order flattened bool mask",
            "source_digest": "BLAKE2b-160 of sorted-key, compact UTF-8 JSON provenance record",
            "scope": "Exact equality of two registered raster representations. Max IoU is a fuzzy same-registration diagnostic. Neither applies rotation, translation, scale alignment or continuous-shape equivalence.",
        },
        "generator_file_blake2b": hashlib.blake2b(Path(synthetic.__file__).read_bytes(), digest_size=20).hexdigest(),
        "seed_tuples": {"total": len(seeds), "unique": len(set(seeds)), "role_tags": synthetic.ROLES,
                        "root_entropy": synthetic.ROOT_ENTROPY},
        "source_digest_intersection": source_overlap,
        "austria_observation_supports": austria_instances,
        "groups": labels, "within_group_exact_support_repeats": within,
        "cross_group_resolved": cross,
    }


def _physical_edges(tx_degrees, rx_degrees, same_radius):
    if not same_radius:
        return np.arange(len(rx_degrees) * len(tx_degrees)).reshape(len(rx_degrees), len(tx_degrees))
    tx = np.asarray(tx_degrees).astype(int)[None, :]
    rx = np.asarray(rx_degrees).astype(int)[:, None]
    return np.minimum(tx, rx) * 360 + np.maximum(tx, rx)


def _channel_info(mask, edges):
    return {"channels": int(mask.sum()), "independent_edges": int(np.unique(edges[mask]).size),
            "source_count": int(mask.any(axis=0).sum()), "receiver_count": int(mask.any(axis=1).sum()),
            "physical_mask_blake2b": synthetic.geometry_digest(mask)}


def _compare_ports(train, held, raw_lawful, edges):
    train_info, held_info = _channel_info(train, edges), _channel_info(held, edges)
    return {
        "training": train_info, "heldout": held_info,
        "directed_overlap": int((train & held).sum()),
        "reciprocal_edge_overlap": int(np.intersect1d(edges[train], edges[held]).size),
        "training_outside_physical_mask": int((train & ~raw_lawful).sum()),
        "holdout_outside_physical_mask": int((held & ~raw_lawful).sum()),
    }


@lru_cache(maxsize=8)
def _raw_port_mask(path, freq, receivers):
    records = np.loadtxt(path, comments="#", usecols=(0, 1, 2))
    records = records[np.isclose(records[:, 2], freq)]
    tx, rx = records[:, :2].astype(np.int64).T - 1
    raw = np.zeros((receivers, tx.max()+1), dtype=bool)
    raw[rx, tx] = True
    if int(raw.sum()) != len(records):
        raise ValueError(f"Duplicate original source/receiver pair in {path}")
    return raw


def _top_source_ports(key):
    view = inputs.TOP_RUNS / "public" / f"{key}.npz"
    with np.load(view, allow_pickle=False) as archive:
        meta = json.loads(archive["case_json"].item())
        train_tx, held_tx = (np.asarray(meta[f"{split}_sources"])-1 for split in ("train", "held"))
        rx_ids = archive["rx_ids"]

    source = RAW / "2005_iop_21_6_S09" / (meta["object"] + ".exp")
    raw = _raw_port_mask(source, meta["frequency"]/1e9, 360)
    train = np.zeros_like(raw)
    train[rx_ids.T, train_tx] = True
    hold = np.zeros_like(raw)
    hold[:, held_tx] = raw[:, held_tx]
    if int(hold.sum()) != meta["held_channels"] or int(train.sum()) != meta["train_channels"]:
        raise ValueError(f"TOP directed split differs from original source/RX channel count: {key}")
    edges = _physical_edges(np.arange(raw.shape[1])*360/raw.shape[1], np.arange(360), True)
    result = _compare_ports(train, hold, raw, edges)
    result.update(raw_source=str(source.relative_to(inputs.ROOT)),
                  online_archive=str(view.relative_to(inputs.ROOT)),
                  train_source_ids_0based=train_tx.tolist(), held_source_ids_0based=held_tx.tolist(),
                  shared_source_ids=int(np.intersect1d(train_tx, held_tx).size),
                  explicit_receiver_holdout_available=False)
    return result


def _balanced_ports(key):
    base, layout = key.split("__", 1)
    score = inputs.BALANCED_FRESNEL / "offline_local" / f"{base}.npz"
    online = inputs.BALANCED_FRESNEL / "public_local" / f"{key}.npz"
    geom = inputs._balanced_geometry()[base]
    with np.load(score, allow_pickle=False) as archive:
        raw, train = archive["raw_mask"], archive[layout]
        tx, rx, edges = archive["tx_degrees"], archive["rx_degrees"], archive["edge_keys"]
        hold = {key: archive[key] for key in ("source", "receiver", "source_all", "receiver_all")}
    with np.load(online, allow_pickle=False) as archive:
        train_tx, rx_ids, valid = (archive[key] for key in ("source_ids", "rx_ids", "valid_mask"))
    train_scattered = np.zeros_like(train)
    train_scattered[rx_ids.T[valid], np.broadcast_to(train_tx, valid.shape)[valid]] = True
    same_radius = geom["source_radius_m"] == geom["receiver_radius_m"]
    year_dir = "2001_iop_17_6_301" if key in inputs.FRESNEL_2001_IDS else "2005_iop_21_6_S09"
    source = RAW / year_dir / geom["raw_file"]
    if not np.array_equal(raw, _raw_port_mask(source, geom["frequency_GHz"], len(rx))):
        raise ValueError(f"Archived availability does not match original source/receiver rows: {key}")
    if not np.array_equal(train, train_scattered) or not np.array_equal(edges, _physical_edges(tx, rx, same_radius)):
        raise ValueError(f"Archived training mask or edge keys disagree with acquisition: {key}")

    return {
        "training_archive": str(online.relative_to(inputs.ROOT)),
        "offline_mask_archive": str(score.relative_to(inputs.ROOT)),
        "raw_measurement_file": str(source.relative_to(inputs.ROOT)), "same_radius": same_radius,
        "splits": {split: _compare_ports(train, mask, raw, edges) for split, mask in hold.items()},
        "held_source_receiver_shared_edges": int(np.intersect1d(edges[hold["source"]], edges[hold["receiver"]]).size),
        "any_training_receivers_withheld_for_receiver_split": int(
            (train.any(axis=1) & hold["receiver"].any(axis=1)).sum()),
        "any_training_sources_withheld_for_source_split": int(
            (train.any(axis=0) & hold["source"].any(axis=0)).sum()),
    }


def measured_audit():
    cases_top = {key: _top_source_ports(key) for key in inputs.FRESNEL_2005_IDS}
    cases_balanced = {
        key: _balanced_ports(key) for key in inputs.FRESNEL_2001_IDS + inputs.FRESNEL_2005_BALANCED_IDS
    }
    for key, row in cases_top.items():
        checks = ("directed_overlap", "training_outside_physical_mask", "holdout_outside_physical_mask",
                  "shared_source_ids")
        if any(row[name] for name in checks):
            raise ValueError(f"Invalid original source split for {key}")
    for key, row in cases_balanced.items():
        checks = ("directed_overlap", "reciprocal_edge_overlap", "training_outside_physical_mask",
                  "holdout_outside_physical_mask")
        if any(v[name] for v in row["splits"].values() for name in checks):
            raise ValueError(f"Invalid balanced directed/reciprocal split for {key}")
        if any(row[name] for name in (
            "held_source_receiver_shared_edges", "any_training_receivers_withheld_for_receiver_split",
            "any_training_sources_withheld_for_source_split",
        )):
            raise ValueError(f"Invalid balanced source/receiver role boundary for {key}")

    return {
        "top_2005_historical_source_split": cases_top, "balanced_layout_separation": cases_balanced,
        "coincident_2005_edge_rule": "unordered pair of integer-degree source and receiver locations on the 1.67 m ring",
        "different_radius_2001_edge_rule": "directed source/receiver identity at 0.72/0.76 m",
        "measured_shape_audit": "unavailable: Fresnel objects have no measured pixel-wise material reference",
        "training_and_tuning": "no training, fine-tuning, or model outputs accessed by this audit",
        "amplitudes": "audit reads measured archive geometry and mask arrays, and original source/receiver/frequency columns",
    }


def _read_gate(path):
    if not path.is_file():
        return {"input_path": str(path), "receipt_available": False, "authorizes_network_training": False}
    row = json.loads(path.read_text())
    return {"input_path": str(path), "receipt_available": True,
            "authorizes_network_training": row.get("authorizes_network_training") is True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"LEAKAGE_AUDIT.json")
    parser.add_argument("--gate", type=Path, default=HERE/"results/stage1_gate.json")
    parser.add_argument("--training-input",type=Path,help="Export only the train and validation records for XINAN")
    parser.add_argument("--weights",type=Path,help="Attach the completed labeled-train/validation verification")
    args = parser.parse_args()
    t0, c0 = perf_counter(), process_time()
    gate = _read_gate(args.gate)
    shape = shape_audit()
    measured = measured_audit()
    matches = sum(len(pair["exact"]) for grid in shape["cross_group_resolved"].values() for pair in grid.values())
    source_matches = sum(len(x) for x in shape["source_digest_intersection"].values())
    run_ok = not (matches or source_matches or shape["seed_tuples"]["total"] != shape["seed_tuples"]["unique"])
    result = {
        "schema": "tap_offline_leakage_audit_v1",
        "scope": "offline mask-and-provenance preflight before training or inference",
        "evidence": {"planned_support_only": True, "forward_observations_generated_here": 0,
                     "trained_models_read": 0, "predictions_read": 0},
        "physical_gate": gate,
        "stage2_materialization_and_training_audit": "NOT_RUN; requires a passing numerical and physical gate, a sealed generated roster, and verification against these source and support identities",
        "exact_synthetic_and_archive_preflight": "PASS" if run_ok else "REVIEW_REQUIRED",
        "cross_grid_representation_digest_intersections": matches,
        "source_digest_intersections": source_matches,
        "shape": shape, "measured": measured,
        "offline_wall_s": perf_counter()-t0, "offline_cpu_s": process_time()-c0,
    }
    if args.weights:
        weights=json.loads(args.weights.read_text())
        actual=weights["geometry_replay_matches_audit"]
        expected={role:len(shape["groups"][role]) for role in ("train","validation")}
        if not (run_ok and gate["authorizes_network_training"] and actual==expected):
            raise ValueError("Completed training does not match the sealed geometry roster")
        result["stage2_materialization_and_training_audit"]={
            "actual_training_and_validation_supports_verified_by_training_entry":actual,
            "fitted_weights_and_loss_selection_were_train_validation_only":weights["selected_only_with_independent_validation"],
            "overlap_full_resolution_and_32_cell_supports":matches,
        }
    if args.training_input:
        if not run_ok or not gate["authorizes_network_training"]:
            raise ValueError("The gate and the source/geometry partitions must pass before training export")
        allowed={key:result[key] for key in
                 ("schema","cross_grid_representation_digest_intersections","source_digest_intersections")}
        allowed["shape"]={"seed_tuples":shape["seed_tuples"],
                          "groups":{role:shape["groups"][role] for role in ("train","validation")}}
        args.training_input.parent.mkdir(parents=True,exist_ok=True)
        inputs._save_json(args.training_input,allowed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    inputs._save_json(args.out, result)
    print(json.dumps({"audit": str(args.out), "exact_preflight": result["exact_synthetic_and_archive_preflight"],
                      "objects_compared": shape["counts"], "support_matches": matches,
                      "gate_authorizes_training": gate["authorizes_network_training"]}))
    return int(not run_ok)


if __name__ == "__main__":
    raise SystemExit(main())
