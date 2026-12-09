"""Score sealed material and independent PCB/Maxwell holds after fitting."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from time import perf_counter

from imaging_model import (EVIDENCE, HERE, PEC, WORK, cases, fro_rel, save_npz, write_json)

import numpy as np
from threadpoolctl import threadpool_limits

from evaluate import Holdouts, holdout_metrics, material_metrics
from imaging_fit import get_arrays, schedule
from network import upper


CURVE_METRICS = {"rel_l2": "Rel-L2", "iou": "IoU", "h1_clean_norm": "H1", "h2_clean_norm": "H2"}
THRESHOLDS = (2, 5)


def rms(x):
    return float(np.sqrt(np.mean(np.abs(x) ** 2)))


def scalar_error(row, label, predicted, clean, zero, noisy=None):
    error = predicted - clean
    row[f"{label}_rms"] = rms(upper(error))
    row[f"{label}_max_abs_rms"] = float(np.max(np.sqrt(np.mean(np.abs(upper(error)) ** 2, axis=-1))))
    row[f"{label}_max_pct"] = float(100 * np.max(fro_rel(error, clean)))
    row[f"{label}_fixed_den_max_pct"] = float(100 * np.max(fro_rel(error, zero)))
    if noisy is not None:
        row[f"{label}_noisy_rms"] = rms(upper(predicted - noisy))


def score_one(run, ni, ci, index, method, legal, circuit, sealed, holdouts, volume):
    label, family, cap, drift, drift_kind = list(cases())[ci]
    receipt = json.loads(run["receipt"].item())
    x = np.array(run["x"], np.float64).reshape(sealed["truth"][index].shape)
    h1, h2 = holdouts.predict(x.ravel().tobytes())
    row = {
        "noise": str(legal["noise_id"][ni]), "case": label, "family": family, "cap_ff": cap, "drift_pct": drift,
        "drift_kind": drift_kind, "method": method, "object_id": str(legal["ids"][index]), "object_index": index,
        "specimen": str(sealed["names"][index]), "seconds": receipt["seconds"], "dbim_seconds": receipt["dbim_seconds"],
        "calibration_seconds": receipt["calibration_seconds"], "nfev": receipt["nfev"], "success": receipt["success"],
        "stop": receipt["stop"], "weighted_sse": receipt["weighted_sse"], "sigma_per_real": receipt["sigma"],
    }
    row.update(material_metrics(x, sealed["truth"][index], volume))
    row.update(holdout_metrics("h1", h1, sealed, index))
    row.update(holdout_metrics("h2", h2, sealed, index, triangle=True))
    row["absolutely_useful"] = row["rel_l2"] <= .65 and row["iou"] >= .45
    if method in ("ideal_q", "ideal_full"):
        kind = "q" if method == "ideal_q" else "full"
        scalar_error(row, "target", run["train_pred"], circuit[f"{kind}_clean"][index],
                     circuit[f"{kind}_clean"][index], legal[f"{kind}_reference"][ni, index])
    else:
        zero = circuit["target_clean"][0, index]
        scalar_error(row, "target", run["train_pred"], circuit["target_clean"][ci, index], zero,
                     legal["target"][ni, ci, index])
        zero = circuit["external_clean"][0, index]
        clean = circuit["external_clean"][ci, index]
        raw = circuit["external_noisy"][ni, ci, index]
        scalar_error(row, "p_before", run["p_hold_before"], clean, zero, raw)
        scalar_error(row, "p_5p1", run["p_hold_cal"], clean, zero, raw)
        scalar_error(row, "p_closedloop", run["p_hold_pred"], clean, zero, raw)
        qdelta = circuit["u_target"][index] - legal["u_bg"]
        row["q_5p1_delta_rms_rel"] = float(np.linalg.norm(run["q_proxy"] - circuit["u_target"][index])
                                           / max(np.linalg.norm(qdelta), 1e-30))
        row["q_fit_delta_rms_rel"] = float(np.linalg.norm(run["q_pred"] - circuit["u_target"][index])
                                          / max(np.linalg.norm(qdelta), 1e-30))
        aud = receipt["calibration_audit"]
        row.update(blank_fit_max_rms=max(item["raw_wave_rms"] for item in aud),
                   blank_fit_median_rms=float(np.median([item["raw_wave_rms"] for item in aud])),
                   blank_max_whitened_rms=max(item["weighted_rms_per_real_coordinate"] for item in aud),
                   blank_min_jacobian_sv=min(item["jacobian_sigma_min"] for item in aud),
                   blank_fallback_count=sum(item["fallback"] for item in aud),
                   blank_success_count=sum(item["success"] and item["locally_identifiable"] for item in aud))
        prefix = "coupon_" if method == "coupon" else ""
        if method == "characterized":
            row["load_bg_max_pct"] = 0.
            row["load_hold_max_pct"] = float(100 * np.max(circuit["background_to_hold_state_rel"][ci, index]))
        else:
            row["load_bg_max_pct"] = float(100 * np.max(circuit[f"{prefix}load_bg_rel"][ci]))
            row["load_hold_max_pct"] = float(100 * np.max(circuit[f"{prefix}load_hold_rel"][ci, index]))
    return row, (x, h1, h2)


def paired(rows):
    baseline = {(r["method"], r["noise"], r["object_id"]): r for r in rows if r["case"] == "zero"}
    for row in rows:
        if row["method"] in ("ideal_q", "ideal_full"):
            continue
        ref = baseline.get((row["method"], row["noise"], row["object_id"]))
        if ref is None:
            continue
        row["zero_useful"] = ref["absolutely_useful"]
        for metric in CURVE_METRICS:
            v, v0 = row[metric], ref[metric]
            row[f"zero_{metric}"] = v0
            if metric == "iou":
                row["iou_abs_loss_pp"] = 100 * (v0 - v)
                row["iou_zero_fallback"] = v0 == 0.
                change = 100 * (1 - v / v0) if v0 else row["iou_abs_loss_pp"]
            else:
                if v0 == 0:
                    raise ArithmeticError(f"exactly zero baseline for {metric}, {row['object_id']}")
                change = 100 * (v / v0 - 1)
            row[f"degrade_{metric}_pct"] = change
        metric = max(CURVE_METRICS, key=lambda name: row[f"degrade_{name}_pct"])
        row["worst_degradation_metric"] = metric
        row["worst_degradation_pct"] = row[f"degrade_{metric}_pct"]
        for threshold in THRESHOLDS:
            row[f"passes_{threshold}"] = row["worst_degradation_pct"] <= threshold


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["noise"], row["method"], row["case"])].append(row)
    out = []
    medians = ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "pred_volume", "truth_volume", "h1_clean_norm",
               "h2_clean_norm", "h1_clean_rms", "h2_clean_rms", "h1_noisy_norm", "h2_noisy_norm", "seconds",
               "dbim_seconds", "calibration_seconds", "target_rms", "q_5p1_delta_rms_rel", "q_fit_delta_rms_rel",
               "p_5p1_rms", "p_closedloop_rms", "blank_fit_median_rms", "iou_abs_loss_pp")
    maxima = ("load_bg_max_pct", "load_hold_max_pct", "p_before_rms", "p_before_fixed_den_max_pct", "p_5p1_max_pct",
              "p_5p1_fixed_den_max_pct", "p_5p1_max_abs_rms", "p_closedloop_fixed_den_max_pct", "p_closedloop_max_abs_rms",
              "blank_fit_max_rms", "blank_max_whitened_rms", *(f"degrade_{m}_pct" for m in CURVE_METRICS))
    for group in groups.values():
        line = {key: group[0][key] for key in ("noise", "case", "family", "cap_ff", "drift_pct", "drift_kind", "method")}
        line.update(count=len(group), useful=sum(r["absolutely_useful"] for r in group),
                    converged=sum(r["success"] for r in group), seconds_sum=sum(r["seconds"] for r in group))
        if all("passes_2" in r for r in group):
            worst = max(group, key=lambda r: r["worst_degradation_pct"])
            line.update(worst_object=worst["object_id"], worst_metric=worst["worst_degradation_metric"],
                        worst_pct=worst["worst_degradation_pct"], zero_iou_count=sum(r["iou_zero_fallback"] for r in group),
                        zero_useful=sum(r["zero_useful"] for r in group))
            line.update({f"pass_count_{t}": sum(r[f"passes_{t}"] for r in group) for t in THRESHOLDS})
        for stats, keys, fn in (("median", medians, np.median), ("max", maxima, np.max)):
            for metric in keys:
                if metric in group[0]:
                    line[f"{stats}_{metric}"] = float(fn([r[metric] for r in group]))
        out.append(line)
    return out


def score_curve(summaries):
    out = []
    for noise in sorted({r["noise"] for r in summaries}):
        for method, family in (("coupon", "cap"), ("nominal", "cap"), ("nominal", "pure"),
                               ("nominal", "parent"), ("coupon", "joint"), ("nominal", "joint")):
            levels = [r for r in summaries if r["method"] == method and r["noise"] == noise
                      and r["family"] in (family, "zero") and "worst_pct" in r]
            levels.sort(key=lambda r: (r["cap_ff"], r["drift_pct"]))
            for threshold in THRESHOLDS:
                before_fail = []
                first_fail = None
                maximum_pass = None
                for line in levels:
                    if line["count"] != 6:
                        break
                    if line[f"pass_count_{threshold}"] == 6:
                        maximum_pass = line
                        if first_fail is None:
                            before_fail.append(line)
                    elif first_fail is None:
                        first_fail = line
                last = before_fail[-1] if before_fail else None
                if not last:
                    continue
                first_broken = [name for name in CURVE_METRICS if first_fail is not None
                                and first_fail[f"max_degrade_{name}_pct"] > threshold]
                out.append({"noise": noise, "method": method, "family": family, "threshold_pct": threshold,
                            "zero_useful": last["zero_useful"], "tested_complete": sum(r["count"] == 6 for r in levels),
                            "last_before_first_failure": last["case"], "first_failure": first_fail["case"] if first_fail else "",
                            "first_failure_metric": first_fail["worst_metric"] if first_fail else "",
                            "all_broken_metrics_at_first_failure": " + ".join(first_broken),
                            "first_failure_object": first_fail["worst_object"] if first_fail else "",
                            "first_failure_worst_pct": first_fail["worst_pct"] if first_fail else None,
                            "last_passing_even_if_nonmonotone": maximum_pass["case"]})
    return out


def save_csv(path, rows):
    if not rows:
        return
    columns = dict.fromkeys(key for row in rows for key in row)
    temp = path.with_suffix(".tmp.csv")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def score(work, output, partial=False):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    legal = get_arrays(work / "imaging_legal.npz")
    circuit = get_arrays(work / "imaging_sealed.npz")
    sealed = get_arrays(PEC / "evidence" / "sealed_3d.npz")
    with np.load(PEC / "evidence" / "legal_3d.npz", allow_pickle=False) as data:
        spacing = np.diff(data["axes"], axis=1).mean(axis=1)
    volume = float(np.prod(spacing))
    jobs = list(schedule(legal))
    fits = [(job, work / "fit" / f"{legal['noise_id'][job[0]]}__{legal['case'][job[1]]}__{job[3]}__{job[2]:02d}.npz")
            for job in jobs]
    missing = [str(path) for _, path in fits if not path.is_file()]
    if missing and not partial:
        raise FileNotFoundError(f"{len(missing)}/{len(fits)} fits are pending: {missing[:3]}")
    rows, predictions = [], []
    with threadpool_limits(limits=1):
        holdouts = Holdouts("3d", 6, sealed)
        for job, path in fits:
            if path.is_file():
                row, maps = score_one(get_arrays(path), *job, legal, circuit, sealed, holdouts, volume)
                rows.append(row)
                predictions.append(maps)
    if not rows:
        return [], []
    paired(rows)
    summaries = summarize(rows)
    save_csv(output / "imaging_objects.csv", rows)
    save_csv(output / "imaging_conditions.csv", summaries)
    save_csv(output / "imaging_thresholds.csv", score_curve(summaries))
    x, h1, h2 = (np.stack(point) for point in zip(*predictions, strict=True))
    save_npz(work / ("imaging_predictions_partial.npz" if partial else "imaging_predictions.npz"), x=x, h1_pred=h1, h2_pred=h2,
             **{key: np.asarray([r[key] for r in rows]) for key in ("noise", "case", "method", "object_id", "object_index")})
    write_json(output / "imaging_scoring_receipt.json", {"planned_fits": len(jobs), "scored": len(rows),
               "complete_conditions": sum(r["count"] == 6 for r in summaries), "seconds": perf_counter() - start,
               "fit_checkpoint_directory": ".artifacts/" + HERE.name + "/imaging/fit"})
    print(f"scored {len(rows)}/{len(jobs)} fits in {perf_counter() - start:.2f} s", flush=True)
    return rows, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    score(args.work, args.output or (args.work / "partial" if args.partial else EVIDENCE), args.partial)
