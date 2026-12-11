"""Recompute V6 numerical tables, rank plots and formula examples from archived records."""

import csv
import itertools
import json
from pathlib import Path
import re

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT / "research"
ARTIFACTS = ROOT / ".artifacts"
FAIR = RESEARCH / "port_maxwell_fair_controls_20261210/evidence"
HIGHQ = RESEARCH / "port_maxwell_highq_parasitic_20261209"
SENSITIVITY = "port_maxwell_sensitivity_and_nullspace_20261210"
VVNA = RESEARCH / "port_maxwell_vvna_strong_controls_20261210/evidence"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / "evidence" / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def r3_table():
    raw = read_csv(FAIR / "r3_equal_total_time_dut.csv")
    rows = []
    for index in sorted(set((r["scope"], int(r["switch_ms"]), int(r["triple_budget_multiplier"]), int(r["ports"]))
                            for r in raw)):
        scope, settle, integration, ports = index
        sub = [r for r in raw if (r["scope"], int(r["switch_ms"]), int(r["triple_budget_multiplier"]), int(r["ports"])) == index]
        base = dict(scope=scope, switch_ms=settle, multiplier=integration, ports=ports, independent_duts=3)
        for name, method in sorted(set((row["arm"], row["method"]) for row in sub)):
            group = [row for row in sub if row["arm"] == name and row["method"] == method]
            assert len(group) == 3 and len(set(r["dut"] for r in group)) == 3
            worst = max(group, key=lambda row: float(row["worst_delta_q_pct"]))
            rows.append(dict(base, arm=name, method=method, charged_ms=float(worst["charged_total_ms"]),
                             full_ms=float(worst["total_with_anchors_ms"]), worst_delta_q_pct=float(worst["worst_delta_q_pct"]),
                             worst_dut=worst["dut"], worst_ghz=worst["worst_ghz"],
                             wrong_branches=sum(int(r["wrong_branch_bins"]) for r in group),
                             all_rejections=sum(int(r["witness_rejected_all_bins"]) for r in group),
                             passes=sum(float(r["worst_delta_q_pct"]) <= 5 and int(r["wrong_branch_bins"]) == 0
                                        for r in group)))
    write_csv("f_table4_replay", rows)


def vvna_table():
    raw = read_csv(VVNA / "scores.csv")
    times = read_csv(VVNA / "timing_repeat.csv")
    table, budgets, by_observation = [], [], []
    for geometry, condition in sorted({(r["geometry"], r["condition"]) for r in raw}):
        folder = ARTIFACTS / "port_maxwell_highq_parasitic_20261209" / geometry
        contract = json.loads((folder / "contract.json").read_text())
        sub = [r for r in raw if (r["geometry"], r["condition"]) == (geometry, condition)]
        for input_id in sorted({r["input_condition"] for r in sub}):
            settings = contract["conditions"][input_id]
            budgets.append(dict(geometry=geometry, table_condition=condition, input_condition=input_id,
                                truth_grid=contract["fine_n"], reconstruction_grid=contract["coarse_n"],
                                same_grid=contract["model_matched"], fit_real_sigma=np.hypot(settings["thermal_sigma"],
                                settings["model_sigma"]), complex_holdout_rms=.0002, **settings))
        for r in sub:
            if r["variant"] == "default" and r["lambda_weight"] == "1.0":
                by_observation.append({key: r[key] for key in ("geometry", "condition", "input_condition", "observation_id",
                    "object_id", "method", "fit_nfev_limit", "fit_nfev", "fit_stop", "fit_in_budget", "lambda_weight",
                    "training_weight_sigma", "h1_clean_rms_over_sigma", "h1_noisy_rms_over_sigma",
                    "h2_clean_rms_over_sigma", "h2_noisy_rms_over_sigma", "rel_l2", "iou")})
        if geometry != "closed_modal" or not condition.endswith("r2_l1"):
            continue
        for method, variant in sorted({(r["method"], r["variant"]) for r in sub if r["variant"] in ("default", "long_material")}):
            group = [r for r in sub if r["method"] == method and r["variant"] == variant]
            assert len(set(r["object_id"] for r in group)) == 6
            valid = [r for r in group if r["fit_in_budget"] == "True"]
            timing = [float(r["seconds"]) for r in times if r["geometry"] == geometry and
                      r["condition"] == condition and r["method"] == method] if variant == "default" else []
            row = dict(geometry=geometry, condition=condition, snr=group[0]["snr"], method=method, variant=variant,
                       n=len(group), scored=len(valid), material_limit=int(group[0]["fit_nfev_limit"]),
                       limit_count=sum(r["fit_nfev"] == r["fit_nfev_limit"] for r in group),
                       prefix_count=sum(r["prefix_fallback"] == "True" for r in group),
                       serial_total_seconds=float(np.median(timing)) if timing else None)
            for metric in ("rel_l2", "iou", "h1_clean_rms_over_sigma", "h1_noisy_rms_over_sigma", "h2_clean_rms_over_sigma",
                           "h2_noisy_rms_over_sigma", "seconds", "fit_nfev", "stage1_seconds"):
                vals = [float(r[metric]) for r in valid if r[metric]]
                if vals:
                    q1, median, q3 = np.quantile(vals, (.25, .5, .75))
                    row.update({metric + "_q1": q1, metric + "_median": median, metric + "_q3": q3})
            table.append(row)
    write_csv("f_table6_replay", table)
    write_csv("f_observation_budgets", budgets)
    write_csv("f_table6_object_contract", by_observation)


def timing_table():
    raw = read_csv(FAIR / "timing_runs.csv")
    comparisons = read_csv(FAIR / "timing_woodbury_comparison.csv")
    recomputed = []
    for setting in comparisons:
        geometry, k = setting["fixture"], setting["patterns"]
        group = [r for r in raw if r["fixture"] == geometry and r["patterns"] == k]
        arms = {arm: sorted((r for r in group if r["arm"] == arm), key=lambda r: int(r["repetition"]))
                for arm in {r["arm"] for r in group}}
        pm_name, = [name for name in arms if "maxwell" in name]
        for arm, values in sorted(arms.items()):
            assert len(values) == 8 and len({r["position"] for r in values}) == 4
            row = dict(fixture=geometry, k=k, arm=arm, repetitions=len(values),
                       incremental_precompiled_mb=setting["extra_naive_resident_operand_mb"],
                       incremental_pm_mb=setting["extra_port_maxwell_resident_operand_mb"],
                       common_geometry_seconds=setting["common_geometry_wall_seconds"],
                       max_wave_difference=setting["max_all_wave_relative"], max_jacobian_difference=setting["max_all_jac_relative"])
            for clock in ("wall_ms", "cpu_ms"):
                comparable = np.array([float(r[clock]) for r in values])
                pm = np.array([float(r[clock]) for r in arms[pm_name]])
                q1, q2, q3 = np.quantile(comparable / pm, [.25, .5, .75])
                row.update({f"{clock}_median": np.median(comparable), f"{clock}_ratio_of_medians": np.median(comparable) / np.median(pm),
                            f"{clock}_paired_ratio_q1": q1, f"{clock}_paired_ratio_median": q2, f"{clock}_paired_ratio_q3": q3,
                            f"{clock}_paired_wins_for_pm": int((pm < comparable).sum())})
            recomputed.append(row)
    write_csv("f_table7_replay", recomputed)


def link_budget():
    raw = read_csv(HIGHQ / "evidence/rank_budget.csv")
    cases = []
    with np.load(ARTIFACTS / HIGHQ.name / "link/rank_spectra.npz", allow_pickle=False) as spectra:
        for row in raw:
            key = (f"{row['fixture']}_{row['anchor']}_p{row['na']}_k{row['k']}_r{float(row['ron']):g}_"
                   f"l{float(row['loss']):g}_s{row['snr']}")
            full = spectra[key + "_effective"]
            approximation = spectra[key + "_forecast_64"]
            epsilon = float(row["series_epsilon_bound"])
            rank = int(np.count_nonzero(full >= 1))
            estimate = int(np.count_nonzero(approximation >= 1))
            low = int(np.count_nonzero(approximation >= 1 + epsilon))
            high = min(int(row["count_ceiling"]), int(np.count_nonzero(approximation >= 1 - epsilon)))
            assert (rank, estimate, low, high) == tuple(int(row[k]) for k in ("effective_rank", "forecast_64_rank", "series_rank_low", "series_rank_high"))
            assert low <= rank <= high
            cases.append(dict(observation_key=key, fixture=row["fixture"], k=int(row["k"]), n_active=int(row["na"]),
                              anchor=row["anchor"], snr=int(row["snr"]), Ron=float(row["ron"]), one_way_loss_db=float(row["loss"]),
                              exact_rank=rank, truncated_rank=estimate, rank_lower=low, rank_upper=high,
                              full_wave_central_difference_rank=row["maxwell_fd_rank"], first_return_wave_db=float(row["first_path_db"])))
    scope = []
    for name, preds in (("all", cases), ("closed_modal", [r for r in cases if r["fixture"] == "closed_modal"]),
                        ("all_k15", [r for r in cases if r["k"] == 15]),
                        ("closed_modal_k15", [r for r in cases if r["fixture"] == "closed_modal" and r["k"] == 15])):
        fd = [r for r in preds if r["full_wave_central_difference_rank"] != ""]
        scope.append(dict(slice=name, cases=len(preds), collapsed=sum(r["rank_lower"] == r["rank_upper"] for r in preds),
                          mean_rank_difference=np.mean([abs(r["exact_rank"] - r["truncated_rank"]) for r in preds]),
                          central_difference_rank_count=len(fd),
                          max_tangent_vs_central_difference_ranks=max(abs(r["exact_rank"] - int(r["full_wave_central_difference_rank"])) for r in fd)))
    write_csv("f_rank_scope", scope)
    write_csv("f_rank_rescore", cases)


def nullspace():
    source = ARTIFACTS / SENSITIVITY / "jacobian_nullspace"
    raw = read_csv(RESEARCH / SENSITIVITY / "evidence/jacobian_nullspace_decomp.csv")
    rows = []
    for row in raw:
        identity = {key: row[key] for key in ("geometry", "object_id", "anchor", "mode", "condition", "reference_plane")}
        key = "__".join(identity[k] for k in ("geometry", "object_id", "anchor", "mode"))
        with np.load(source / (key + ".npz"), allow_pickle=False) as arrays:
            jacobian = arrays["J_real"]
            basis = arrays["right_singular_vectors"].T
            detectable, algebraic, total = arrays["dimension_cutoffs"].astype(int)
            error, truth = [arrays[k] for k in ("raw_material_error", "raw_material_truth")]
            _, singular, _ = np.linalg.svd(jacobian, full_matrices=False)
            np.testing.assert_allclose(singular, arrays["singular_values_raw"][:len(singular)], atol=2e-13, rtol=2e-8)
            # Orthogonal bases in three labeled coordinate ranges are stored as rows.
            cuts = (("detectable", 0, detectable), ("weak", detectable, algebraic), ("null", algebraic, total))
            parts = {}
            for label, lo, hi in cuts:
                block = basis[lo:hi]
                for name, vector in (("error", error), ("truth", truth)):
                    predicted = block.T @ (block @ vector)
                    np.testing.assert_allclose(predicted, arrays[f"projected_{name}_{label}"], atol=1e-12, rtol=2e-8)
                    parts[f"{name}_{label}_fraction"] = np.linalg.norm(predicted)**2 / max(np.linalg.norm(vector)**2, 1e-30)
            weakest_ratio = singular[algebraic - 1] / singular[0]
            rows.append(dict(identity, detectable=detectable, algebraic=algebraic, nullity=total-algebraic,
                             min_signal_relative=weakest_ratio, nominal_load_thermal_rank=row["nominal_gamma_effective_rank"],
                             thermal_plus_model_rank=row["rank_effective_plus_model"],
                             relative_norm_jacobian_on_kernel=np.linalg.norm(jacobian @ basis[algebraic:].T) / np.linalg.norm(jacobian),
                             orthogonality=np.linalg.norm(basis @ basis.T - np.eye(total)), **parts))
    write_csv("f_nullspace_replay", rows)


def formulas():
    known = json.loads((HIGHQ / "theory_verification.json").read_text())
    indirect = known["indirect_visibility"]
    formulas = [("section_6_1_indirect_recovery", "full network relative error", 2.90e-19,
                 indirect["recovered_network_relative_error_mod_sign"], "theory_verification.json")]
    formulas += [("section_6_1_indirect_recovery", "off-grid absolute error", None, indirect["off_grid_prediction_error"],
                  "theory_verification.json")]
    previous = ARTIFACTS / "port_maxwell_20261203/report_v5/v51_formula_audit.json"
    for heading, values in json.loads(previous.read_text()).items():
        for test, value in values.items():
            if isinstance(value, (int, float)):
                formulas.append((heading, test, None, value, str(previous.relative_to(ROOT))))
    for n in (4, 8, 16, 32, 64):
        laplacian = 2 * np.eye(n) - np.roll(np.eye(n), 1, axis=0) - np.roll(np.eye(n), -1, axis=0)
        gap = float(np.linalg.eigvalsh(laplacian)[1])
        np.testing.assert_allclose(gap, 4 * np.sin(np.pi / n) ** 2, rtol=1e-11, atol=1e-15)
        formulas.append(("section_2_4_ring_laplacian", f"n={n} spectral gap", None, gap, "independent_eigendecomposition"))
    write_csv("f_formula_source_checks", [dict(section=s, metric=m, report_value=p, computed_value=v, origin=o)
                                           for s, m, p, v, o in formulas])


def vector_replay():
    """Keep instrument-only and material-inversion scopes disjoint."""
    parent = ARTIFACTS / "paper1_unified_benchmark_20261208"
    case_type = {"TEWB": "TE", "pmwb3d": "3D"}
    raw = read_csv(parent / "rf/mechanisms.csv")
    source = {"stale_solt", "perport_refresh", "native_five", "downstream_nocomp", "oracle", "known_feed"}
    group = {}
    for row in raw:
        family = next((value for prefix, value in case_type.items() if row["case"].startswith(prefix)), None)
        if family is not None and row["same_material_state_holdout_sigma"]:
            key = (family, row["case"], row["regime"], row["method"])
            group.setdefault(key, []).append(float(row["same_material_state_holdout_sigma"]))
    rows = [dict(physics=key[0], case=key[1], regime=key[2], method=key[3], trial_frequencies=len(values),
                 noiseless_held_load_over_reference_sigma=float(np.median(values)),
                 scope="fixed material; independent load") for key, values in sorted(group.items())
            if key[3] in source or "oracle" in key[3] or "downstream" in key[3]]
    write_csv("f_figure5_vector_rf", rows)
    table = RESEARCH / "paper1_unified_benchmark_20261208/tables/UNIFIED_MAIN_TABLE.csv"
    cases = [row for row in read_csv(table) if (row["physics"], row["regime"], row["calibration"], row["solver"]) ==
             ("3D", "R2", "native_five", "dbim")]
    fields = ("mother", "regime", "model", "status", "stop", "rel_l2", "iou", "h1_sigma", "h2_sigma", "both_wave_pass",
              "fit_limit_s", "h1_reference_step_sigma", "h2_reference_step_sigma", "score_arrays", "parent_observations")
    write_csv("f_figure6_vector_material", [{key: row[key] for key in fields} for row in cases])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        r3_table()
        vvna_table()
        timing_table()
        link_budget()
        nullspace()
        formulas()
        vector_replay()
