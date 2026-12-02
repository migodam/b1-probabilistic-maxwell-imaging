"""Offline custodian checks for ordered ports, exposure, and split legality."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from data import DATA, load_online
from prep_data import arrays, json_read, json_write, measured_description, reciprocal_edges


COMPLETION = dict(part1=80, srap=96, austria=6, history=9, tm_bound=2, fresnel=22)


def verify_measured(row, fit, held):
    src, rx = fit["source_ids"], fit["receiver_ids"]
    take = np.ix_(rx, src)
    train = held["train_mask"]
    if (not np.array_equal(held["tx_geometry"][src], fit["tx_geometry"])
            or not np.array_equal(held["rx_geometry"][rx], fit["rx_geometry"])
            or not np.array_equal(held["B"][:, src], fit["B"])
            or not np.array_equal(held["S"][rx], fit["S"])
            or not np.array_equal(train[take], fit["mask"])
            or not np.array_equal(held["Y"][take][fit["mask"]], fit["Y"][fit["mask"]])):
        raise ValueError(f"Fit axes failed exact training replay for {row['id']}")
    year, nt, nr, rt, rr, *_ = measured_description({"parent": row["original_observation_id"]})
    edges = reciprocal_edges(nt, nr, rt == rr)
    masks = [train, *(held[k] for k in ("source_only", "receiver_only", "double"))]
    assigned = np.unique(edges[masks[0]])
    if len(assigned) != masks[0].sum():
        raise ValueError(f"Training has a duplicated edge in {row['id']}")
    for mask in masks[1:]:
        keys = np.unique(edges[mask])
        if not mask.any() or len(keys) != mask.sum() or np.intersect1d(keys, assigned).size:
            raise ValueError(f"Reciprocity leak or repeated scored edge for {row['id']}")
        assigned = np.union1d(assigned, keys)
    fitted_rx, fitted_tx = train.any(axis=1), train.any(axis=0)
    source_only, receiver_only, double = masks[1:]
    if (np.any(source_only[:, fitted_tx]) or np.any(receiver_only[fitted_rx])
            or np.any(double[:, fitted_tx]) or np.any(double[fitted_rx])):
        raise ValueError(f"A held role was used during fitting for {row['id']}")
    if np.any(held["joint_physical"] & ~double):
        raise ValueError(f"The stronger double physical mask must be a subset for {row['id']}")
    if rt == rr:
        tx_bearings, rx_bearings = np.arange(nt) * (360 // nt), np.arange(nr)
        fit_bearings = np.union1d(tx_bearings[fitted_tx], rx_bearings[fitted_rx])
        physical = held["joint_physical"]
        if (np.intersect1d(tx_bearings[physical.any(axis=0)], fit_bearings).size
                or np.intersect1d(rx_bearings[physical.any(axis=1)], fit_bearings).size):
            raise ValueError(f"The stronger double mask contains a seen physical bearing for {row['id']}")
    if np.any(held["Y"][~np.logical_or.reduce(masks)]):
        raise ValueError(f"Unallocated Fresnel field values present for {row['id']}")
    return dict(observation_id=row["id"], year=year, unit=row["unit"], fitting_ports=int(train.sum()),
                fit_reciprocal_repeats_removed=row["repeats_removed"],
                held_unseen_tx=int(source_only.sum()), held_unseen_rx=int(receiver_only.sum()),
                held_double_by_role=int(double.sum()), held_double_physically_unseen=int(held["joint_physical"].sum()),
                overlap_with_fit_edges=0, raw_scatter_relative_error=row["raw_scatter_relative_error"],
                receiver_registration_relative_error=row["receiver_registration_relative_error"])


def verify_synthetic(row, fit, truth):
    shape = tuple(fit["shape"])
    for field in ("material", "interior", "background", "cavity"):
        if truth[field].shape != shape or not np.isfinite(truth[field]).all():
            raise ValueError(f"Malformed offline material region {field} for {row['id']}")
    active = (truth["material"] < fit["lower"]) | (truth["material"] > fit["upper"])
    if active.any():
        raise ValueError(f"Offline material exceeds the fixed real box for {row['id']}")
    if "training_clean" in truth:
        y, clean, fraction = fit["Y"], truth["training_clean"], row["noise_fraction"]
        actual = float(np.linalg.norm(y - clean) / np.linalg.norm(clean))
        if not np.isclose(actual, fraction, rtol=1e-11):
            raise ValueError(f"Noise ratio changed for {row['id']}: {actual}")
    if "held_y" in truth:
        b, s, y = (truth[k] for k in ("held_b", "held_s", "held_y"))
        if b.shape[0] != np.prod(shape) or s.shape[1] != np.prod(shape) or y.shape != (len(s), b.shape[1]):
            raise ValueError(f"Held port orientation mismatch for {row['id']}")
        if not np.isfinite(y).all() or not y.size:
            raise ValueError(f"Held port values invalid for {row['id']}")
    return "held_y" in truth


def paired_measured_check(root, rows):
    paired = defaultdict(list)
    for row in rows:
        if row["condition"] in ("continuous", "interleaved"):
            paired[row["source_observation_id"].rsplit("__", 1)[0]].append(row)
    for key, pair in paired.items():
        left, right = (arrays(root / row["offline_path"]) for row in pair)
        a = left["train_mask"].sum(axis=0)
        b = right["train_mask"].sum(axis=0)
        if not np.array_equal(a[a != 0], b[b != 0]):
            raise ValueError(f"Fresnel continuous/interleaved per-source quotas differ at {key}")
        for channel in ("source_only", "receiver_only", "double"):
            mask = left[channel]
            if not np.array_equal(mask, right[channel]) or not np.array_equal(left["Y"][mask], right["Y"][mask]):
                raise ValueError(f"Paired Fresnel scoring endpoints differ for {key}/{channel}")
    return len(paired)


def verify_part1_crop(root, rows):
    largest_direction_error = 0.
    largest_phase_model_error = 0.
    count = 0
    for row in rows:
        if row["condition"] != "arc12010":
            continue
        count += 1
        narrow = load_online(row["id"], root)
        full = load_online(row["source_observation_id"], root)
        narrow_truth = arrays(root / row["offline_path"])
        full_truth = arrays(root / "offline" / f'{row["source_observation_id"]}.npz')
        tx, rx = narrow["source_ids"], narrow["receiver_ids"]
        crop = np.ix_(rx, tx)
        parent_noise = (full["Y"] - full_truth["training_clean"])[crop]
        narrow_noise = narrow["Y"] - narrow_truth["training_clean"]
        differences = ((narrow["B"], full["B"][:, tx]), (narrow["S"], full["S"][rx]),
                       (narrow["tx_geometry"], full["tx_geometry"][tx]),
                       (narrow["rx_geometry"], full["rx_geometry"][rx]),
                       (narrow_truth["training_clean"], full_truth["training_clean"][crop]),
                       *((narrow_truth[key], full_truth[key]) for key in ("material", "material_fine", "held_y")))
        if (not np.array_equal(tx, np.arange(7)) or not np.array_equal(rx, np.arange(14))
                or any(not np.array_equal(a, b) for a, b in differences)):
            raise ValueError(f"Aperture crop altered the parent material, clean field or physical array for {row['id']}")
        direction_error = np.linalg.norm(parent_noise / np.linalg.norm(parent_noise)
                                         - narrow_noise / np.linalg.norm(narrow_noise))
        incident = np.exp(-1j * float(narrow["k0"]) * (narrow["centers"] @ narrow["tx_geometry"].T))
        phase_error = np.linalg.norm(incident - narrow["B"]) / np.linalg.norm(narrow["B"])
        if max(direction_error, phase_error) > 1e-12:
            raise ValueError(f"The archived noise direction or illumination phase changed for {row['id']}")
        largest_direction_error = max(largest_direction_error, float(direction_error))
        largest_phase_model_error = max(largest_phase_model_error, float(phase_error))
    return dict(narrow_views=count, nominal_aperture_deg=120, same_parent_material=True,
                cropped_clean_field_bitwise_equal=True, shared_held_field_bitwise_equal=True,
                noise_direction_max_absolute_error=largest_direction_error,
                incident_phase_max_relative_error=largest_phase_model_error)


def write_registry(root, rows):
    with (root / "observations_registry.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("dataset", "object_id", "observation_id", "version", "path", "parent_or_note"))
        for row in rows:
            writer.writerow(("dir3_sampling_routed_ap_20261202", row["unit"], row["id"], "dir3_training_1",
                             f"data/{row['online_path']}", f"{row['source_observation_id']} | {row['condition']} | {row['exposure']}"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    args = cli.parse_args()
    manifest = json_read(args.data / "manifest.json")
    rows = manifest["observations"]
    if Counter(row["group"] for row in rows) != COMPLETION:
        raise ValueError("Direction 3 manifest is missing physical data conditions")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Observations use duplicated IDs")
    synthetic_held = Counter()
    measured = []
    for row in rows:
        fit = load_online(row["id"], args.data)
        if not all(np.isfinite(fit[key]).all() for key in ("B", "S", "kernel0", "tx_geometry", "rx_geometry")):
            raise ValueError(f"Nonfinite geometry or operator values for {row['id']}")
        if not fit["mask"].any(axis=0).all() or not fit["mask"].any(axis=1).all():
            raise ValueError(f"Inactive source or receiver leaked to online view for {row['id']}")
        held = arrays(args.data / row["offline_path"])
        if row["measured"]:
            measured.append(verify_measured(row, fit, held))
        elif verify_synthetic(row, fit, held):
            synthetic_held[row["group"]] += 1
    paired = paired_measured_check(args.data, [r for r in rows if r["measured"]])
    crop = verify_part1_crop(args.data, [r for r in rows if r["group"] == "part1"])
    tm = [r for r in rows if r["group"] == "tm_bound"]
    tm_arrays = [load_online(r["id"], args.data) for r in tm]
    changes = [key for key in tm_arrays[0] if not np.array_equal(tm_arrays[0][key], tm_arrays[1][key])]
    if changes != ["loss"] or any(not r["physical_arrays_match_certificate"] for r in tm):
        raise ValueError("Shell material-loss variants changed the saved binary data or original Green")
    audit = dict(schema=manifest["schema"], online_observations_verified=len(rows),
                 offline_scoring_records_verified=len(rows), synthetic_held_records=dict(synthetic_held),
                 measured_paired_layouts_with_exact_shared_held_ports=paired,
                 measured_records=measured, part1_120_crop=crop, tm_bound_changed_fields=changes,
                 measured_recipient_value_policy="local physical and original measured values excluded from public publication",
                 authorized_generated_units=0, summary=manifest["summary"])
    write_registry(args.data, rows)
    json_write(args.data / "AUDIT.json", audit)
    print(f"Verified {len(rows)} training+offline pairs and {paired} matched Fresnel layout pairs.")


if __name__ == "__main__":
    main()
