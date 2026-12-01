"""Apply only the prespecified material-wise thresholds to independent replay scores."""
import argparse
from collections import Counter
import csv
from itertools import product
import json
from math import exp, inf, isfinite, isnan, log
from pathlib import Path
from statistics import mean, median

from scipy.stats import binomtest


HERE = Path(__file__).resolve().parent
OBJECTS = tuple(f"s2d_{i:03}" for i in range(5, 17))
N_CORE = 7
N_NATIVE = 2
METHODS = ("blind", "joint", "explicit", "oracle", "implicit", "implicit_gls",
           "raw_profile", "blind_native", "oracle_native")
REFS = ("joint", "explicit")
ARRAYS = (16, 24)
LEVELS = (1, 3, 5, 10)
VALID_FIELDS = ("whole", "inside", "background", "iou", "holdout_clean", "holdout_noisy",
                "holdout_innovation", "raw_relative_fit", "raw_absolute_fit", "reduced_noise_energy",
                "d_relative_error", "accepted", "wall_seconds", "cpu_seconds", "selected_wall_seconds",
                "reported_profile_projected_gradient", "independent_d_projected_gradient",
                "independent_chi_raw_projected_gradient", "target_mean_inside", "chi_mean_inside",
                "chi_at_upper_fraction", "chi_at_lower_fraction")


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def metric(row, key):
    if row["has_candidate"] == "False":
        if key == "iou":
            return 0
        if key == "accepted":
            return 0
        if "error" in key or key in ("whole", "inside", "background", "holdout_clean", "holdout_noisy",
                                     "holdout_innovation", "raw_relative_fit", "reduced_noise_energy"):
            return inf
    value = row.get(key)
    return None if value in ("", None) else float(value)


def sanitize(obj):
    if isinstance(obj, float) and not isfinite(obj):
        return "unresolved_inf_minus_inf" if isnan(obj) else ("Infinity" if obj > 0 else "-Infinity")
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [sanitize(v) for v in obj]
    return obj


def primary(m):
    test_rows = []
    for eta, ref in product(LEVELS[:3], REFS):
        effects = []
        for obj in OBJECTS:
            log_effect, float_notes = [], []
            for r in ARRAYS:
                e_b = metric(m[obj, r, eta, "raw_profile"], "inside")
                e_ref = metric(m[obj, r, eta, ref], "inside")
                if e_b == e_ref == inf:
                    log_effect.append(0.)
                    float_notes.append(f"r{r}: both arms missing")
                elif e_b == inf:
                    log_effect.append(inf)
                elif e_ref == inf:
                    log_effect.append(-inf)
                else:
                    log_effect.append(log((e_b + 1e-8) / (e_ref + 1e-8)))
            if set(log_effect) == {-inf, inf}:
                q = 0.
                float_notes.append("opposing infinities across array sizes")
            else:
                q = sum(log_effect) / 2
            effects.append(dict(object_id=obj, q=q, by_array=list(zip(ARRAYS, log_effect)),
                                sign=-1 if q < -1e-12 else 1 if q > 1e-12 else 0, notes=float_notes))
        w = sum(e["sign"] == -1 for e in effects)
        l = sum(e["sign"] == 1 for e in effects)
        p = binomtest(w, w + l, alternative="greater").pvalue if w + l else 1.
        middle = median(e["q"] for e in effects)
        if isnan(middle):
            middle = inf
        test_rows.append(dict(noise_percent=eta, comparator=ref, effects=effects,
                              wins=w, ties=len(OBJECTS) - w - l, losses=l,
                              median_q=middle, error_ratio=exp(middle) if middle < 709 else inf, raw_p=p))
    adjusted = 0.
    for rank, result in enumerate(sorted(test_rows, key=lambda x: x["raw_p"])):
        adjusted = max(adjusted, min(1., (len(test_rows) - rank) * result["raw_p"]))
        result["holm_p"] = adjusted
        result["passes"] = bool(adjusted <= .05 and result["median_q"] <= log(.90))

    threshold = []
    for eta in LEVELS:
        measures = dict()
        margins = []
        native_oracle_margins = []
        deltas = {method: [] for method in ("blind", "blind_native")}
        for obj in OBJECTS:
            def values(method, field):
                return [metric(m[obj, r, eta, method], field) for r in ARRAYS]
            e_b = values("raw_profile", "inside")
            for key in ("inside", "iou", "holdout_clean"):
                measures.setdefault(key, []).append(mean(values("raw_profile", key)))
            margins.append(sum(e - 1.1 * o for e, o in zip(e_b, values("oracle", "inside"))) / len(ARRAYS))
            if all((obj, r, eta, "oracle_native") in m for r in ARRAYS):
                native_oracle_margins.append(sum(e - 1.1 * o for e, o in
                                                 zip(e_b, values("oracle_native", "inside"))) / len(ARRAYS))
            for method in deltas:
                if all((obj, r, eta, method) in m for r in ARRAYS):
                    deltas[method].append({
                        "object_id": obj,
                        "B_minus_blind_inside": list(zip(ARRAYS, [e - o for e, o in
                                                          zip(e_b, values(method, "inside"))])),
                    })
        result = {key: median(v) for key, v in measures.items()}
        result["oracle_gap"] = inf if any(isnan(x) for x in margins) else median(margins)
        result["oracle_native_gap"] = (inf if any(isnan(x) for x in native_oracle_margins)
                                       else median(native_oracle_margins) if native_oracle_margins else None)
        result["absolute_pass"] = (result["inside"] <= .35 and result["iou"] >= .50 and
                                   result["holdout_clean"] <= .20)
        result["oracle_pass"] = bool(result["oracle_gap"] <= .02)
        result["noise_percent"] = eta
        result["per_material"] = [{key: values[i] for key, values in measures.items()} |
                                  {"object_id": obj, "oracle_gap": margins[i]}
                                  for i, obj in enumerate(OBJECTS)]
        result["blind_deltas"] = deltas
        threshold.append(result)
    go = all(r["passes"] for r in test_rows) and all(r["absolute_pass"] and r["oracle_pass"]
                                                      for r in threshold[:3])
    return dict(decision="GO" if go else "NO-GO", full_noise_range_pass=bool(go and threshold[-1]["absolute_pass"]),
                paired_comparisons=test_rows, absolute_and_oracle=threshold)


def aggregate(scores):
    groups = {}
    for row in scores:
        family = ("SRAP" if row["object_id"] in OBJECTS else
                  "stress" if row["drift"] == "empty_tuned" else "exemplars")
        key = (family, int(row["noise_percent"]), int(row["r"]), row["method"], float(row["budget_seconds"]))
        groups.setdefault(key, []).append(row)
    result = []
    for (cohort, eta, r, method, budget), entries in sorted(groups.items()):
        fields = {name: [metric(row, name) for row in entries] for name in VALID_FIELDS}
        medians = {k: median([v for v in a if v is not None]) for k, a in fields.items()
                   if any(v is not None for v in a)}
        result.append(dict(cohort=cohort, noise_percent=eta, r=r, method=method,
                           budget_seconds=budget, observations=len(entries), **medians))
    return result


def audit_summary(scores, cases):
    good = [r for r in scores if r["has_candidate"] == "True"]
    floatmax = lambda key: max(float(row[key]) for row in good)
    passivity_over = [r for r in good if float(r["S_max_singular"]) > 1 + 1e-9]
    chi_oracle_or_blind = [r for r in good if int(r["d_box_violations"])]
    receipts = [r for r in scores if float(r["budget_seconds"]) == 4]
    no_valid = [r for r in scores if r["has_candidate"] != "True"]
    groups = {}
    for row in receipts:
        groups.setdefault(row["method"], []).append(row)
    method_audit = {}
    for key, entries in groups.items():
        method_audit[key] = dict(
            observed=len(entries), stop_reasons=dict(Counter(r["stop_reason"] for r in entries)),
            accepted_median=median(int(r["accepted"]) for r in entries),
            iterations_median=median(int(r["optimizer_iterations"]) for r in entries),
            selected_initial_count=sum(r.get("selected_iteration") == "0" for r in entries),
            raw_upper_bound_max=max((float(r["chi_at_upper_fraction"]) for r in entries
                                     if r.get("chi_at_upper_fraction") not in (None, "")), default=None),
            wall_median=median(float(r["wall_seconds"]) for r in entries),
            wall_max=max(float(r["wall_seconds"]) for r in entries),
            cpu_median=median(float(r["cpu_seconds"]) for r in entries),
            rejected_overdeadline_total=sum(int(r["process_timing_late_evals"]) for r in entries),
        )
    profile = [r for r in good if r["method"] == "raw_profile" and float(r["budget_seconds"]) == 4]
    diagnostics = dict(
        replay_rows=len(scores), replay_valid_rows=len(good),
        max_saved_b_difference=floatmax("replay_b_pred_relative"),
        max_saved_K_difference=floatmax("replay_K_pred_relative"),
        max_saved_H_difference=floatmax("replay_H_pred_relative"),
        max_independent_current_residual=floatmax("independent_current_residual"),
        max_saved_current_residual=floatmax("highest_reported_current_residual"),
        max_independent_port_equilibrium=floatmax("port_equilibrium"),
        max_independent_reciprocity=floatmax("K_reciprocity"),
        max_rebuilt_S_singular=floatmax("S_max_singular"),
        max_generated_S_singular=max(float(r["clean_S_max_singular"]) for r in cases),
        passivity_over_1e_9=[{k: r[k] for k in ("observation_id", "method", "budget_seconds", "S_max_singular")}
                            for r in passivity_over],
        d_box_violations=[r["observation_id"] for r in chi_oracle_or_blind],
        no_valid_candidates=[{k: r[k] for k in ("observation_id", "method", "budget_seconds", "status")}
                             for r in no_valid],
        method_audit=method_audit,
    )
    if profile:
        diagnostics["profile"] = dict(
            selected_nuisance_pg_exceeds_threshold=sum(float(r["reported_profile_projected_gradient"]) >= 2e-7
                                                      for r in profile),
            selected_nuisance_pg_median=median(float(r["reported_profile_projected_gradient"]) for r in profile),
            selected_nuisance_pg_max=max(float(r["reported_profile_projected_gradient"]) for r in profile),
            optimizer_incomplete_evals_median=median(int(r["profile_incomplete_evaluations"] or "0") for r in profile),
            optimizer_incomplete_evals_total=sum(int(r["profile_incomplete_evaluations"] or "0") for r in profile),
            d_bound_fraction_median=median(float(r["d_bound_fraction"]) for r in profile),
        )

    summary_cases = {}
    for eta in LEVELS:
        sample = [r for r in cases if int(r["noise_percent"]) == eta and
                  r["drift"] == "random" and r["object_id"] in OBJECTS]
        diagnostics_names = ("actual_training_noise_incident", "actual_training_noise_total",
                             "actual_training_noise_target", "actual_training_noise_scattered",
                             "actual_holdout_noise_target", "actual_holdout_noise_total",
                             "fine_projected_coarse_truth_clean_mismatch",
                             "fine_projected_coarse_truth_target_mismatch",
                             "fine_projected_coarse_truth_heldout_target_mismatch",
                             "noise_offdiagonal_inverse_relative_target", "training_K_noise_relative",
                             "Kobs_condition", "noise_antisymmetric_relative_energy")
        field = {k: sorted(float(r[k]) for r in sample) for k in diagnostics_names}
        summary_cases[str(eta)] = {k: dict(min=v[0], median=median(v), max=v[-1]) for k, v in field.items() if v}
    diagnostics["SRAP_forward"] = summary_cases
    stress = {}
    for r in ARRAYS:
        which = [w for w in cases if int(w["r"]) == r and int(w["noise_percent"]) == 1]
        reference = [float(w["M_empty_sigma_min"]) for w in which if w["drift"] == "random"]
        tuned = [w for w in which if w["drift"] == "empty_tuned"]
        if tuned and reference:
            ratio = float(tuned[0]["M_empty_sigma_min"]) / median(reference)
            stress[str(r)] = dict(qualified=ratio <= .65, empty_ratio=ratio,
                                  empty_random_median=median(reference),
                                  stress_empty_sigma=float(tuned[0]["M_empty_sigma_min"]),
                                  stress_loaded_sigma=float(tuned[0]["M_loaded_sigma_min"]),
                                  stress_empty_condition=float(tuned[0]["M_empty_condition"]),
                                  stress_loaded_condition=float(tuned[0]["M_loaded_condition"]))
    diagnostics["stress_qualification"] = stress
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="independent")
    args = parser.parse_args()
    scores = rows(HERE / f"{args.label}_metrics.csv")
    cases = rows(HERE / f"{args.label}_cases.csv")
    m = {(r["object_id"], int(r["r"]), int(r["noise_percent"]), r["method"]): r for r in scores
         if r["drift"] == "random" and float(r["budget_seconds"]) == 4}
    required = set(product(OBJECTS, ARRAYS, LEVELS, ("raw_profile", "joint", "explicit", "oracle")))
    missing = sorted(required.difference(m))
    payload = (primary(m) if not missing else {"decision": "PENDING", "missing_required_results": missing})
    payload["audit"] = audit_summary(scores, cases)
    payload["by_array_noise_and_method"] = aggregate(scores)
    payload["official_replay_complete"] = len(cases) == 136 and len(scores) == 2 * 136 * len(METHODS)
    dest = HERE / f"{args.label}_gates.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(sanitize(payload), indent=2, allow_nan=False) + "\n")
    temp.replace(dest)
    print(payload["decision"], payload["official_replay_complete"])


if __name__ == "__main__":
    main()
