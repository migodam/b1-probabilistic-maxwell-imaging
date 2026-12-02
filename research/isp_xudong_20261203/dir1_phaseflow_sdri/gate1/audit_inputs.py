"""Read-only acquisition checks and preparation of train-only Fresnel empty ports."""
import argparse
import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits

from inputs import HERE, LEGACY, PART2, TAP, cases, legacy_band, load_bands, restore_measured_reference
from features import build_grid


def inspect_part2(case):
    ident = case["id"]
    original = PART2 / "dataset_multiband"
    split = TAP / "inputs/paired"
    evidence = {
        "original_online": (original/"online"/(ident+".npz")).is_file(),
        "original_offline": (original/"offline"/(ident+".npz")).is_file(),
        "tap_online": (split/"online"/(ident+".npz")).is_file(),
        "tap_offline": (split/"offline"/(ident+".npz")).is_file(),
        "tap_paired_results_local": {name: (TAP/"results"/f"{ident}__{name}.json").is_file()
                                      for name in ("fft","full9","support9")},
        "tap_final_score_local": (TAP/"verification/synthetic").is_dir(),
    }
    for reference in (PART2/"results/analysis_first_6_96_r07/CANDIDATE_DIAGNOSTIC.json",
                      TAP/"verification/active_support_archive.json"):
        evidence[reference.name] = reference.is_file() and ident in reference.read_text()
    return evidence


def inspect_case(case, restore):
    calibration = {}
    for band in case["bands"] if case["group"] == "fresnel" and restore else ():
        calibration[band] = restore_measured_reference(case, band, legacy_band(case, band))
    bands = list(load_bands(case))
    grid = build_grid(case, bands)
    n_frequency = len(grid.edges.frequency)
    by_band = []
    for arrays, ref, tx, rx in bands:
        mask = arrays["mask"]
        if np.any(arrays["Y"][~mask]) or not np.isfinite(arrays["Y"]).all():
            raise ValueError("Training array contains values outside its exact mask")
        by_band.append(dict(shape=arrays["shape"].tolist(), loss=float(arrays["loss"]),
                            contrast_upper=float(arrays["upper"]), rows=int(mask.shape[0]), cols=int(mask.shape[1]),
                            legal=int(mask.sum()), physical_tx=len(tx), physical_rx=len(rx),
                            empty_median=float(np.median(abs(ref[mask])))))
    status = case["qualification"]
    if status == "qualified" and not (len(grid.edges.angular) or n_frequency):
        status = "zero_neighbor_edges"
    return case | dict(phaseflow_qualification=status, angular_edges=len(grid.edges.angular),
                       frequency_edges=n_frequency, bands_audit=by_band, calibration=calibration,
                       archive=inspect_part2(case) if case["source"] == "tap" else None)


def old_score_summary(registered):
    wanted = {case["id"] for case in registered}
    path = LEGACY / "scoring/metrics.csv"
    result = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["case"] not in wanted or row["endpoint"] != "selected" or row["band"] != "pooled":
                continue
            if row["arm"] not in ("dbim_tv","soft_cie","hard_cie"):
                continue
            keys = ("arm","audit_check","relative_l2","train","source_only","receiver_only","double",
                    "joint_physical","cavity_fill","cavity_iou","feature_retention","negative_to_positive")
            result.setdefault(row["case"], []).append({key: row[key] for key in keys})
    return result


def save_online_registry(rows):
    keys = ("id", "group", "cluster", "bands", "wall_cap_s", "source", "qualification",
            "phaseflow_qualification")
    registry = [{key: row[key] for key in keys} for row in rows]
    (HERE/"online_registry.json").write_text(json.dumps({"cases": registry}, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore-empty", action="store_true")
    args = parser.parse_args()
    registered = cases()
    with threadpool_limits(limits=1, user_api="blas"):
        rows = [inspect_case(c, args.restore_empty) for c in registered]
    save_online_registry(rows)
    saved = {row["id"]: row for row in rows}
    for row in rows:
        print(row["id"], row["phaseflow_qualification"], row["angular_edges"], row["frequency_edges"], flush=True)
    output = {"cases": saved, "inherited_baseline_metrics": old_score_summary(registered)}
    (HERE/"input_audit.json").write_text(json.dumps(output, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
