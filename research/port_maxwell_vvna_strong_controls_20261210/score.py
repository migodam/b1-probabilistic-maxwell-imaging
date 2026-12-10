"""Open frozen truth only after both the primary and sensitivity endpoints are sealed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from campaign import (ANCHOR_ARMS, ARCHIVE_ARMS, EXTENDED_ARMS, GEOMETRIES, LAMBDAS, LONG_MATERIAL_ARMS,
                      LONG_MATERIAL_SNRS, MAIN_ARMS, NEW_ARMS, OUT,
                      PARENT_ART, Case, anchor, arms_for, lambda_name, path_for, phase_cases,
                      prior_window, schedule)

import numpy as np
from threadpoolctl import threadpool_limits

from acquire import rms, save_npz
from design import HOLDOUT_SIGMA
from evaluate import holdout_metrics, material_metrics
from network import upper, z_to_s
from score_window import Holdouts, centered_modulation, save_csv

METRICS = (
    "l2", "iou", "h1_rms_sigma", "h2_rms_sigma", "h1_noisy_rms_over_sigma", "h2_noisy_rms_over_sigma",
    "inside_rel_l2", "bg_rms", "volume_ratio", "seconds",
)
WIN_METRICS = METRICS[:6]
STAGE1_ARMS = ("vvna_free", "vvna_passive", "vvna_cov", "vvna_passive_cov")
PASSIVE_METHODS = {"vvna_passive", "vvna_passive_cov", "vvna_passive_ols", "vvna_passive_projection"}


def safe_ratio(numerator, denominator):
    return float(numerator / max(denominator, 1e-30))


def read_result(path):
    arrays = prior_window.read_npz(path)
    return arrays, json.loads(arrays.pop("receipt").item())


def initialize(parent, geometry, out):
    global SCORE_STATE, THREADS
    THREADS = threadpool_limits(limits=1)
    directory = parent / geometry
    contract = prior_window.read_json(directory / "contract.json")
    legal = prior_window.read_npz(directory / "legal.npz")
    sealed = prior_window.read_npz(directory / "sealed.npz")
    cell_volume = float(np.prod(np.diff(legal["axes"], axis=1)[:, 0]))
    coarsest = sealed["z_same_clean"] + legal["z_empty_fine"] - legal["z_empty_coarse"]
    coarse_s = z_to_s(coarsest)[0]
    sign_bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    hidden = np.setdiff1d(np.arange(12), prior_window.ACTIVE[4])
    signs = np.ones((256, 12))
    signs[:, hidden] = 1. - 2. * sign_bits
    sign_mask = signs[:, :, None] * signs[:, None, :]
    SCORE_STATE = directory, out, contract, legal, sealed, Holdouts(contract, sealed), cell_volume, coarse_s, sign_mask


def measures(case, fit, data, legal, sealed, holdout, cell_volume):
    x = np.ascontiguousarray(fit["x"], dtype=np.float64)
    truth = sealed["truth"][case.index]
    h1, h2 = holdout.waves(x.tobytes())
    results = material_metrics(x, truth.ravel(), cell_volume)
    results["l2"] = results["rel_l2"]
    for label, prediction in (("h1", h1), ("h2", h2)):
        results.update(holdout_metrics(label, prediction, sealed, case.index, triangle=label == "h2"))
        for mode in ("clean", "noisy"):
            metric = f"{label}_{mode}_rms"
            results[f"{metric}_over_sigma"] = results[metric] / (np.sqrt(2.) * HOLDOUT_SIGMA)
        results[f"{label}_rms_sigma"] = results[f"{label}_clean_rms_over_sigma"]
    clean_delta = sealed["h2_clean"][case.index] - sealed["h2_empty"]
    difference = h2 - sealed["h2_clean"][case.index]
    results["h2_modulated_rel_l2"] = safe_ratio(rms(upper(centered_modulation(difference))),
                                               rms(upper(centered_modulation(clean_delta))))
    results["train_rms"] = float(rms(upper(fit["prediction"] - data)))
    results["physical_s_max_sv"] = float(np.linalg.norm(fit["S"], 2))
    return results, x, h1, h2


def stage_diagnostics(row, stage, fit, coarse, sealed, data, sign_mask):
    estimate = stage["S"]
    reference = sealed["s_train_clean"][row["object_index"]]
    reference_norm = np.linalg.norm(reference)
    rel_s = safe_ratio(np.linalg.norm(estimate - reference), reference_norm)
    quotient_error = np.linalg.norm(sign_mask * estimate - reference, axis=(1, 2))
    rel_gauge = safe_ratio(np.min(quotient_error), reference_norm)
    relative_stage2 = safe_ratio(np.linalg.norm(fit["S"] - reference), reference_norm)
    s1_rms = float(rms(upper(stage["prediction"] - data)))
    sing = stage["singular_values"]
    gap = 1. - stage["scattering_singular_values"]
    covariance_auditing = row["method"] in ("vvna_cov", "vvna_passive_cov")
    variant = row["variant"]
    transfer_sing = sing[sing > sing[0] * (1e-3 if variant == "cut" else stage["rank_rtol"])]
    if variant == "damped":
        transfer_sing = np.sqrt(transfer_sing ** 2 + stage["damping_delta"])
    diagnostic = {name: row[name] for name in ("geometry", "condition", "snr", "ron", "loss", "object_id",
                                              "object_index", "method", "variant")}
    return dict(diagnostic, sigma_max=stage["sigma_max"], violation=stage["sigma_max"] > 1.,
                violation_1e12=stage["sigma_max"] > 1. + 1e-12, singular_gap_min=float(gap[0]),
                singular_gap_le_1e6=int(np.count_nonzero(gap <= 1e-6)),
                singular_gap_le_1e4=int(np.count_nonzero(gap <= 1e-4)),
                singular_gap_le_1e3=int(np.count_nonzero(gap <= 1e-3)),
                rel_full_s=rel_s, rel_full_s_oracle_sign=rel_gauge,
                signs_oracle_changes=int(np.count_nonzero(
                    sign_mask[np.argmin(quotient_error), prior_window.ACTIVE[4][0]] < 0)),
                rel_stage1_to_coarse_truth=safe_ratio(np.linalg.norm(estimate - coarse), np.linalg.norm(coarse)),
                rel_stage2_to_fine_true_s=relative_stage2, rel_s_transfer_amplification=safe_ratio(relative_stage2, rel_s),
                material_l2_over_rel_s=safe_ratio(row["l2"], rel_s), train_rms_stage1=s1_rms,
                train_rms_stage2=row["train_rms"], train_rms_transfer_amplification=safe_ratio(row["train_rms"], s1_rms),
                stage1_to_stage2_frobenius_relative=safe_ratio(np.linalg.norm(estimate - fit["S"]), np.linalg.norm(estimate)),
                fine_to_coarse_truth_s_floor=safe_ratio(np.linalg.norm(coarse - reference), reference_norm),
                stage1_rank=stage["rank"], stage1_informed_rank=stage["informed_rank_vs_prior"],
                stage1_rank_rtol=stage["rank_rtol"], fisher_condition=stage["condition_fisher_retained"],
                fisher_max_s=float(sing[0]), fisher_min_s=float(sing[-1]),
                transfer_rank=len(transfer_sing) if covariance_auditing or row["method"] in ("vvna_passive", "vvna_free") else None,
                transfer_precision_condition=float((transfer_sing[0] / transfer_sing[-1]) ** 2),
                damping_delta=stage["damping_delta"] if variant == "damped" else 0.,
                retained_score_norm=float(np.linalg.norm(stage["score_offset"])),
                stage1_stop=stage["stop"], stage1_nfev=stage["nfev"], stage1_seconds=stage["seconds"],
                stage1_archive_seconds=stage["archive_seconds"], stage1_profile_seconds=stage["profile_seconds"],
                stage1_initial_blank_relative=stage["initial_blank_relative"])


def score_case(case):
    directory, out, contract, legal, sealed, holdout, cell_volume, coarse, sign_mask = SCORE_STATE
    setting = contract["conditions"][case.condition]
    arms = [(method, "default") for method in ARCHIVE_ARMS] + list(NEW_ARMS)
    branch_labels = ["free", "passive"]
    if anchor(setting):
        arms.extend(ANCHOR_ARMS)
        arms.extend(EXTENDED_ARMS)
        arms.extend(arms_for("lambda", setting))
        branch_labels.append("passive_extended")
        if setting["snr"] in LONG_MATERIAL_SNRS[case.geometry]:
            arms.extend(LONG_MATERIAL_ARMS)
    branches = {}
    for branch in branch_labels:
        values, receipt = read_result(path_for(out, case, branch, kind="stage1"))
        branches[branch] = {**values, **receipt}
    rows, stage_rows, raw_predictions = [], [], {}
    for method, variant in arms:
        input_condition = case.condition
        if method in ("fixed_4p", "ideal_12p_ref"):
            input_condition = setting[ARCHIVE_ARMS[method]]
        archived = variant == "default" and method in ARCHIVE_ARMS
        path = prior_window.checkpoint(directory, input_condition, ARCHIVE_ARMS[method], case.index) if archived else (
            path_for(out, case, method, variant))
        fit, receipt = read_result(path)
        data = legal[f"{input_condition}_raw"][case.index]
        metrics, x, h1, h2 = measures(case, fit, data, legal, sealed, holdout, cell_volume)
        row = dict(geometry=case.geometry, condition=case.condition, input_condition=input_condition,
                   object_id=str(legal["objects"][case.index]), object_index=case.index,
                   object_name=str(sealed["names"][case.index]), method=method, variant=variant,
                   snr=setting["snr"], ron=setting["ron"], loss=setting["loss"],
                   observation_id=f"{legal['objects'][case.index]}/{case.geometry}/{input_condition}",
                   lambda_weight=float(variant[7:]) if variant.startswith("lambda_") else (0. if variant == "projection" else 1.),
                   origin="parent-archive" if archived else "same-input-replay",
                   seconds=receipt["solver_seconds"], stage1_seconds=receipt.get("stage1_seconds"),
                   stage2_seconds=receipt.get("stage2_seconds"), shared_setup_seconds=receipt["shared_setup_seconds"],
                   fit_nfev=receipt["nfev"], fit_stop=receipt["stop"], success=receipt["success"],
                   fit_nfev_limit=receipt.get("material_evaluation_limit", 45),
                   fit_in_budget=receipt["in_budget"], prefix_fallback=receipt["prefix_fallback"],
                   prefix_time=receipt.get("prefix_time"), training_weight_sigma=receipt["combined_component_sigma"],
                   train_data_sse=receipt["data_sse"], **metrics)
        rows.append(row)
        if method.startswith("vvna_") and not variant.startswith("lambda_"):
            branch = "passive_extended" if variant == "extended" else ("passive" if method in PASSIVE_METHODS else "free")
            stage = branches[branch]
            stage_rows.append(stage_diagnostics(row, stage, fit, coarse[case.index], sealed, data, sign_mask))
        key = f"{case.geometry}__{case.condition}__{case.index}__{method}__{variant}"
        raw_predictions.update({key: x, f"{key}__h1": h1, f"{key}__h2": h2})
    return rows, stage_rows, raw_predictions


def group_posthoc(rows):
    """Train each weight on the other five independent materials in that cell."""
    groups = {}
    for row in rows:
        if row["method"] in MAIN_ARMS and (row["variant"] == "default" or row["variant"].startswith("lambda_")):
            keys = row["geometry"], row["condition"], row["method"]
            groups.setdefault(keys, {})[row["object_index"], row["lambda_weight"]] = row
    cv, response = [], []
    for items in groups.values():
        if len(items) == 6:
            continue
        if set(items) != {(index, weight) for index in range(6) for weight in LAMBDAS}:
            raise ValueError("Incomplete matched lambda grid")
        for index in range(6):
            means = {weight: float(np.mean([items[other, weight]["l2"] for other in range(6) if other != index]))
                     for weight in LAMBDAS}
            weight = min(means, key=lambda value: (means[value], abs(np.log2(value)), value))
            cv.append(dict(items[index, weight], variant="loocv", training_mean_l2=means[weight],
                           selection_pool=",".join(items[other, weight]["object_id"] for other in range(6) if other != index)))
        for weight in LAMBDAS:
            group = [items[index, weight] for index in range(6)]
            response.append(dict(summarize_group(group), variant=lambda_name(weight), mean_l2=np.mean([row["l2"] for row in group])))
        best = min(LAMBDAS, key=lambda weight: (np.mean([items[i, weight]["l2"] for i in range(6)]),
                                                abs(np.log2(weight)), weight))
        response[-len(LAMBDAS):] = [dict(item, posthoc_best=item["lambda_weight"] == best)
                                    for item in response[-len(LAMBDAS):]]
    return cv, response


def summarize_group(rows):
    item = rows[0]
    summary = {name: item[name] for name in ("geometry", "condition", "snr", "ron", "loss", "method", "variant", "lambda_weight")}
    if item["variant"] == "loocv":
        summary["lambda_weight"] = None
        summary["lambda_selected_by_object"] = ",".join(f"{row['lambda_weight']:g}" for row in rows)
    summary.update(n=len(rows), success_count=sum(row["success"] for row in rows),
                   eval_limit_count=sum("maximum number" in row["fit_stop"] for row in rows),
                   wall_limit_count=sum(row["prefix_fallback"] or "wall-clock" in row["fit_stop"] for row in rows),
                   out_of_budget_count=sum(not row["fit_in_budget"] for row in rows),
                   nfev_median=float(np.median([row["fit_nfev"] for row in rows])))
    for metric in METRICS:
        q25, q50, q75 = np.quantile([row[metric] for row in rows], (.25, .5, .75))
        summary.update({f"{metric}_q25": q25, f"{metric}_median": q50, f"{metric}_q75": q75})
    return summary


def group_totals(rows):
    groups = {}
    for row in rows:
        keys = row["geometry"], row["condition"], row["method"], row["variant"]
        groups.setdefault(keys, []).append(row)
    if any(len(group) != 6 for group in groups.values()):
        raise ValueError("Condition-method totals require exactly six independent targets")
    return [summarize_group(group) for group in groups.values()]


def paired_comparisons(rows):
    direct = {(row["geometry"], row["condition"], row["object_index"], row["variant"]): row
              for row in rows if row["method"] == "pm_one_stage" and row["variant"] in ("default", "loocv", "long_material")}
    pairs, groups = [], {}
    for row in rows:
        if row["method"] in ("pm_one_stage", "vvna_passive_projection") or row["variant"].startswith("lambda_"):
            continue
        reference = direct[row["geometry"], row["condition"], row["object_index"],
                           row["variant"] if row["variant"] in ("loocv", "long_material") else "default"]
        item = {field: row[field] for field in ("geometry", "condition", "snr", "ron", "loss", "object_index",
                                               "object_id", "method", "variant")}
        for metric in (*WIN_METRICS, "seconds"):
            item[f"direct_advantage_{metric}"] = (reference[metric] - row[metric]) if metric == "iou" else (
                row[metric] - reference[metric])
        item["direct_joint_clean"] = all(item[f"direct_advantage_{metric}"] > 1e-12 for metric in WIN_METRICS[:4])
        item["two_stage_joint_clean"] = all(item[f"direct_advantage_{metric}"] < -1e-12 for metric in WIN_METRICS[:4])
        pairs.append(item)
        groups.setdefault((row["geometry"], row["condition"], row["method"], row["variant"]), []).append(item)
    summary = []
    for group in groups.values():
        row = {field: group[0][field] for field in ("geometry", "condition", "snr", "ron", "loss", "method", "variant")}
        row.update(n=len(group), direct_joint_clean=sum(item["direct_joint_clean"] for item in group),
                   two_stage_joint_clean=sum(item["two_stage_joint_clean"] for item in group))
        for metric in (*WIN_METRICS, "seconds"):
            margins = np.array([item[f"direct_advantage_{metric}"] for item in group])
            row.update({f"direct_wins_{metric}": int(np.sum(margins > 1e-12)),
                        f"comparator_wins_{metric}": int(np.sum(margins < -1e-12)),
                        f"ties_{metric}": int(np.sum(np.abs(margins) <= 1e-12)),
                        f"median_direct_advantage_{metric}": float(np.median(margins))})
        summary.append(row)
    return pairs, summary


def stage1_totals(rows):
    groups = {}
    for row in rows:
        keys = row["geometry"], row["condition"], row["method"], row["variant"]
        groups.setdefault(keys, []).append(row)
    output = []
    for group in groups.values():
        item = {name: group[0][name] for name in ("geometry", "condition", "snr", "ron", "loss", "method", "variant")}
        item.update(n=len(group), n_violations=sum(row["violation"] for row in group),
                    n_violations_1e12=sum(row["violation_1e12"] for row in group),
                    sigma_max_worst=max(row["sigma_max"] for row in group),
                    n_with_gap_below_1e4=sum(row["singular_gap_le_1e4"] > 0 for row in group))
        for metric in ("rel_full_s", "rel_full_s_oracle_sign", "stage1_rank", "stage1_informed_rank",
                       "fisher_condition", "rel_s_transfer_amplification", "train_rms_transfer_amplification",
                       "material_l2_over_rel_s", "stage1_to_stage2_frobenius_relative"):
            value = np.quantile([row[metric] for row in group], (.25, .5, .75))
            item.update({f"{metric}_{label}": point for label, point in zip(("q25", "median", "q75"), value)})
        output.append(item)
    return output


def timing(parent, out):
    rows = []
    for geometry in GEOMETRIES:
        directory = parent / geometry
        contract = prior_window.read_json(directory / "contract.json")
        for case in phase_cases(parent, geometry, "timing"):
            setting = contract["conditions"][case.condition]
            for method in MAIN_ARMS:
                repeated, receipt = read_result(path_for(out, case, method, kind="timing"))
                if method in ARCHIVE_ARMS:
                    mode = ARCHIVE_ARMS[method]
                    condition = setting[mode] if mode in ("static", "full") else case.condition
                    endpoint = prior_window.checkpoint(directory, condition, mode, case.index)
                else:
                    endpoint = path_for(out, case, method)
                archived, original_receipt = read_result(endpoint)
                rows.append(dict(geometry=geometry, condition=case.condition, snr=setting["snr"],
                                 object_index=case.index, object_id=contract["observations"][case.index], method=method,
                                 seconds=receipt["solver_seconds"], original_seconds=original_receipt["solver_seconds"],
                                 stage1_seconds=receipt.get("stage1_seconds"), setup_seconds=receipt["shared_setup_seconds"],
                                 nfev=receipt["nfev"], stop=receipt["stop"],
                                 prefix=receipt["prefix_fallback"], in_budget=receipt["in_budget"],
                                 relative_x_difference=safe_ratio(np.linalg.norm(repeated["x"] - archived["x"]),
                                                                 np.linalg.norm(archived["x"])) ))
    return rows


def run(parent, out, evidence, workers):
    if not (out / "endpoints_sealed.json").is_file():
        raise FileNotFoundError("Seal all primary and sensitivity predictions before opening truth")
    rows, stages, raw = [], [], {}
    evidence.mkdir(parents=True, exist_ok=True)
    for geometry in GEOMETRIES:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(parent, geometry, out)) as pool:
            for records, diagnostics, arrays in pool.map(score_case, schedule(parent, geometry), chunksize=2):
                rows.extend(records)
                stages.extend(diagnostics)
                raw.update(arrays)
        sealed = prior_window.read_npz(parent / geometry / "sealed.npz")
        for index, truth in enumerate(sealed["truth"]):
            raw[f"{geometry}__truth__{index}"] = truth
    cv, response = group_posthoc(rows)
    rows.extend(cv)
    pairs, wins = paired_comparisons(rows)
    save_csv(evidence / "scores.csv", rows)
    save_csv(evidence / "summary.csv", group_totals(rows))
    save_csv(evidence / "stage1_objects.csv", stages)
    save_csv(evidence / "stage1_summary.csv", stage1_totals(stages))
    save_csv(evidence / "pairs.csv", pairs)
    save_csv(evidence / "paired_wins.csv", wins)
    save_csv(evidence / "lambda_sensitivity.csv", response)
    save_csv(evidence / "timing_repeat.csv", timing(parent, out))
    save_npz(out / "predictions.npz", raw)
    print(f"Scored {len(rows) - len(cv)} frozen fits and {len(cv)} leave-one-object selections; "
          f"{len(stages)} stage diagnostics; {len(pairs)} comparisons", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=PARENT_ART)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parent / "evidence")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.parent, args.out, args.evidence, args.workers)


if __name__ == "__main__":
    main()
