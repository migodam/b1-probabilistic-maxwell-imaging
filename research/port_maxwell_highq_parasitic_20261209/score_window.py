"""Score sealed truth and independent waves after the material endpoints are written."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

from window import ACTIVE, checkpoint, fit_schedule, make_model, read_json, read_npz, write_json

import numpy as np
from threadpoolctl import threadpool_limits
from acquire import rms, save_npz
from design import HOLDOUT_SIGMA, H2_FREQUENCY
from evaluate import holdout_metrics, material_metrics
from network import load, upper, z_to_s

HOLDOUT_KEYS = ("h1_clean_rms", "h2_clean_rms", "h1_noisy_rms", "h2_noisy_rms")
METRICS = ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "volume_ratio", *HOLDOUT_KEYS,
           "h1_clean_rms_over_sigma", "h2_clean_rms_over_sigma", "h2_modulated_rel_l2", "fit_seconds")


def save_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class Holdouts:
    def __init__(self, contract, sealed):
        kind = contract["geometry"]
        config = contract["geometry_config"]
        self.h1_model = make_model(kind, 1., holdout=True, geometry_config=config)
        self.h2_model = make_model(kind, H2_FREQUENCY, geometry_config=config)
        self.h1_idx = tuple(sealed["h1_obs_indices"])
        self.gamma = sealed["h2_gamma"]
        self.active = sealed["h2_active"]
        self.h1_offset = sealed["z_h1_empty"] - self.h1_model.forward(np.zeros(self.h1_model.shape))[0]
        self.h2_offset = sealed["z_h2_empty"] - self.h2_model.forward(np.zeros(self.h2_model.shape))[0]

    @lru_cache(maxsize=288)
    def waves(self, material):
        x = np.frombuffer(material, dtype=np.float64)
        z_h1 = self.h1_model.forward(x)[0] + self.h1_offset
        z_h2 = self.h2_model.forward(x)[0] + self.h2_offset
        s1, s2 = z_to_s(z_h1)[0], z_to_s(z_h2)[0]
        return s1[self.h1_idx], load(s2, self.active, self.gamma)[0]


def centered_modulation(waves):
    return waves - waves.mean(axis=-3, keepdims=True)


def initialize_score(directory):
    global SCORE_STATE, SCORE_THREAD
    SCORE_THREAD = threadpool_limits(limits=1)
    contract = read_json(directory / "contract.json")
    legal = read_npz(directory / "legal.npz")
    sealed = read_npz(directory / "sealed.npz")
    cell_volume = float(np.prod(np.diff(legal["axes"], axis=1)[:, 0]))
    SCORE_STATE = directory, contract, legal, sealed, Holdouts(contract, sealed), cell_volume


def score_job(job):
    directory, contract, legal, sealed, hold, cell_volume = SCORE_STATE
    condition, method, index = job
    path = checkpoint(directory, *job)
    fit = read_npz(path)
    receipt = json.loads(fit["receipt"].item())
    cells = contract["conditions"][condition]
    x = np.ascontiguousarray(fit["x"], dtype=np.float64)
    h1, h2 = hold.waves(x.tobytes())
    truth = sealed["truth"][index].ravel()
    row = {
        "observation_id": f"{legal['objects'][index]}/{directory.name}/{condition}",
        "object": str(legal["objects"][index]), "index": index, "name": str(sealed["names"][index]),
        "condition": condition, "method": method, "snr": cells["snr"], "na": cells["na"],
        "k": cells["k"], "ron": cells.get("ron"), "loss": cells.get("loss"),
        "fit_seconds": receipt["solver_seconds"], "compute_in_budget": receipt["in_budget"],
        "fit_nfev": receipt["nfev"], "fit_stop": receipt["stop"], "stage1_seconds": receipt.get("stage1_seconds"),
        "stage1_rank": receipt.get("stage1_rank"), "stage1_informed_rank": receipt.get("stage1_informed_rank"),
        "stage1_max_sv": float(np.linalg.norm(fit["S_stage1"], 2)) if "S_stage1" in fit else None,
        "physical_S_max_sv": float(np.linalg.norm(fit["S"], 2)),
        "train_rms": rms(upper(fit["prediction"] - legal[f"{condition}_raw"][index])),
        "train_thermal_sigma_complex": np.sqrt(2) * cells["thermal_sigma"],
        "train_model_sigma_complex": np.sqrt(2) * cells["model_sigma"],
    }
    row.update(material_metrics(x, truth, cell_volume), **holdout_metrics("h1", h1, sealed, index),
               **holdout_metrics("h2", h2, sealed, index, triangle=True))
    for name in ("h1", "h2"):
        for mode in ("clean", "noisy"):
            key = f"{name}_{mode}_rms"
            row[f"{key}_over_sigma"] = row[key] / (np.sqrt(2) * HOLDOUT_SIGMA)
    clean_delta = sealed["h2_clean"][index] - sealed["h2_empty"]
    diff = h2 - sealed["h2_clean"][index]
    row["h2_modulated_rel_l2"] = rms(upper(centered_modulation(diff))) / max(
        rms(upper(centered_modulation(clean_delta))), 1e-30)
    key = f"{condition}__{method}__{index:02}"
    return row, {f"{key}_x": x.reshape(sealed["truth"].shape[1:]), f"{key}_h1": h1, f"{key}_h2": h2}


def score(directory, output, partial=False, workers=1):
    start = perf_counter()
    legal = read_npz(directory / "legal.npz")
    contract = read_json(directory / "contract.json")
    schedule = list(fit_schedule(contract))
    available = [job for job in schedule if checkpoint(directory, *job).is_file()]
    if len(available) != len(schedule) and not partial:
        raise FileNotFoundError(f"{len(schedule) - len(available)} fits missing in {directory}")
    sealed = read_npz(directory / "sealed.npz")
    outputs, records = {"truth": sealed["truth"], "axes": legal["axes"]}, []
    if workers == 1:
        initialize_score(directory)
        for row, raw in map(score_job, available):
            records.append(row)
            outputs.update(raw)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_score, initargs=(directory,)) as pool:
            for row, raw in pool.map(score_job, available, chunksize=4):
                records.append(row)
                outputs.update(raw)
    lookup = {(r["condition"], r["method"], r["index"]): r for r in records}
    pairs, summaries = [], []
    for condition, settings in contract["conditions"].items():
        if settings["method"] != "switch":
            continue
        n = len(legal["objects"])
        group = []
        for index in range(n):
            compare = ((condition, "native"), (condition, "virtual"),
                       (settings["static"], "static"), (settings["full"], "full"))
            if not all((*key, index) in lookup for key in compare):
                continue
            direct, virtual, static, full = [lookup[(*key, index)] for key in compare]
            gap_l2 = direct["rel_l2"] - full["rel_l2"]
            gap_iou = full["iou"] - direct["iou"]
            beats_virtual = all(direct[g] < virtual[g] for g in HOLDOUT_KEYS)
            beats_static = all(direct[g] < static[g] for g in HOLDOUT_KEYS)
            near = bool(direct["compute_in_budget"] and full["compute_in_budget"]
                        and gap_l2 <= .08 and gap_iou <= .08)
            useful = bool(full["rel_l2"] <= .65 and full["iou"] >= .45 and full["compute_in_budget"])
            passivity = all(item["physical_S_max_sv"] < 1 + 1e-10
                            for item in (direct, virtual, static, full))
            row = {
                "condition": condition, "object": direct["object"], "index": index,
                "snr": settings["snr"], "na": settings["na"], "k": settings["k"],
                "ron": settings["ron"], "loss": settings["loss"],
                "rel_l2_gap": gap_l2, "iou_gap": gap_iou, "material_near": near,
                "beats_static_on_holds": beats_static, "beats_virtual_on_holds": beats_virtual,
                "reference_useful": useful, "physical_passivity": passivity,
                "joint": bool(near and beats_virtual and beats_static and passivity and
                              virtual["compute_in_budget"] and static["compute_in_budget"]),
            }
            for name, arm in zip(("native", "virtual", "static", "full"), (direct, virtual, static, full)):
                row.update({f"{name}_{key}": arm[key] for key in METRICS})
            group.append(row)
        if not group:
            continue
        pairs.extend(group)
        summary = {key: group[0][key] for key in ("condition", "snr", "na", "k", "ron", "loss")}
        summary.update(n=len(group), **{key: sum(item[key] for item in group) for key in (
            "material_near", "beats_static_on_holds", "beats_virtual_on_holds", "reference_useful",
            "physical_passivity", "joint")})
        for method in ("native", "virtual", "static", "full"):
            summary.update({f"{method}_{key}": float(np.median([r[f"{method}_{key}"] for r in group]))
                            for key in METRICS})
        summary["median_material_gap"] = float(np.median([r["rel_l2_gap"] for r in group]))
        summary["median_iou_gap"] = float(np.median([r["iou_gap"] for r in group]))
        summaries.append(summary)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "objects.csv", records)
    save_csv(output / "pairs.csv", pairs)
    save_csv(output / "hardware.csv", summaries)
    if not partial:
        save_npz(output / "predictions.npz", outputs)
    compare = [row for row in summaries if row["na"] == 4 and row["snr"] in (75, 80)
               and row["loss"] >= .5 and row["reference_useful"] >= 4 and row["n"] == 6]
    if not compare:
        compare = [row for row in summaries if row["na"] == 4 and row["snr"] in (75, 80)
                   and row["loss"] >= .5 and row["n"] == 6]
    key = lambda row: (row["joint"], row["reference_useful"], row["material_near"],
                       row["beats_virtual_on_holds"], -row["native_rel_l2"])
    eligible = [row for row in summaries if row["na"] == 4 and row["snr"] <= 80
                and row["ron"] >= 2. and row["loss"] >= .5 and row["reference_useful"] >= 4 and row["n"] == 6]
    rankings = {str(na): max((row for row in summaries if row["na"] == na and row["n"] == 6),
                              key=key, default=None) for na in ACTIVE}
    summary = {"n_expected": len(schedule), "n_scored": len(records), "n_cells": len(summaries),
               "bridge_choice": max(compare, key=key) if compare else None,
               "best_eligible": max(eligible, key=key, default=None), "best_by_active": rankings,
               "qualifying_joint_cells": [row["condition"] for row in eligible if row["joint"] >= 4],
               "completed_seconds": perf_counter() - start}
    write_json(output / "summary.json", summary)
    print(directory.name, "score", summary["n_scored"], summary["n_cells"],
          "bridge", summary["bridge_choice"]["condition"] if compare else None,
          f"{summary['completed_seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        score(args.directory, args.output or args.directory / "scores", args.partial, args.workers)


if __name__ == "__main__":
    main()
