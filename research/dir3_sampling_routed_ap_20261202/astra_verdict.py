"""Independent adjudication of the frozen experiment after all physical scoring.

Reads the per-observation scorer receipts, sealed arrays, and preregistered manifest.
Never imports the online solver, campaign scorer, or their aggregation functions.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A, B, C, D = "air_pr_reset", "init_pr_reset", "air_ap", "init_ap"
SOFT = "soft_cie"
ALL = (A, B, C, D, SOFT, "hard_cie", "nie", "som", "dbim", "init_no_ap")
CONTRASTS = {
    "sampling_after_reset": {A: 1, B: -1},
    "sampling_with_route": {C: 1, D: -1},
    "route_after_air": {A: 1, C: -1},
    "route_after_sampling": {B: 1, D: -1},
    "interaction": {B: 1, C: 1, A: -1, D: -1},
    "combined_vs_reset": {A: 1, D: -1},
    "combined_vs_soft": {SOFT: 1, D: -1},
}


def cluster_mean(values):
    """Give each parent equal weight, with dependent conditions averaged within it."""
    unit = np.array([np.mean(v) for _, v in sorted(values.items())], dtype=float)
    if not len(unit):
        return {"parents": 0, "observations": 0, "mean": None, "lo": None, "hi": None}
    rng = np.random.default_rng(1202026)
    resampled = unit[rng.integers(len(unit), size=(20_000, len(unit)))].mean(axis=1)
    lo, hi = np.quantile(resampled, (0.025, 0.975))
    return {"parents": len(unit), "observations": sum(map(len, values.values())),
            "mean": float(unit.mean()), "lo": float(lo), "hi": float(hi),
            "parents_better": int((unit > 1e-12).sum()), "parents_worse": int((unit < -1e-12).sum())}


def material_error(estimate, truth):
    """Recalculate material error directly from the sealed image."""
    target = truth.reshape(-1)
    estimate = estimate.reshape(-1)
    return float(np.linalg.norm(estimate - target) / np.linalg.norm(target))


def future_port_scores(fields, scoring):
    """Reconstruct each registered holdout directly from archived complex predictions."""
    if "selected_held" not in fields:
        return {}
    if "double" not in scoring:
        target = scoring["held_y"]
        return {f"{branch}_held_native": float(np.linalg.norm(fields[f"{branch}_held"] - target)
                                               / np.linalg.norm(target))
                for branch in ("selected", "raw")}
    names = [k for k in ("source_only", "receiver_only", "double", "joint_physical") if k in scoring]
    any_mask = np.logical_or.reduce([scoring[k] for k in names])
    grid = np.ix_(np.flatnonzero(any_mask.any(axis=1)), np.flatnonzero(any_mask.any(axis=0)))
    target = scoring["Y"][grid]
    result = {}
    for name in names:
        mask = scoring[name][grid]
        if mask.any():
            for branch in ("selected", "raw"):
                result[f"{branch}_held_{name}"] = float(np.linalg.norm(
                    fields[f"{branch}_held"][mask] - target[mask]) / np.linalg.norm(target[mask]))
    return result


def subgroups(example):
    group = example["group"]
    result = [group]
    if group == "srap":
        result.append("srap_line_to_plane_wave" if "line" in example["condition"] else "srap_plane_wave")
    if group == "fresnel":
        epoch = example["measured_group"]
        result.append(epoch)
        if epoch == "fresnel_2005_balanced":
            result.append("fresnel_2005_balanced_" + example["condition"])
        elif epoch == "fresnel_2001":
            result.append("fresnel_2001_" + example["condition"])
    return result


def main(data_root, scored, sealed):
    readiness = scored / "independent_replay.json"
    if not readiness.is_file():
        raise SystemExit("Complete the sealed campaign and offline replay before adjudication.")
    observations = json.loads((data_root / "manifest.json").read_text())["observations"]
    all_cases = {}
    max_primary_error = 0.
    coverage = Counter()
    seed_totals = defaultdict(Counter)
    stages = defaultdict(Counter)
    matched = {}
    seed_kinds = {}
    shell = {}
    costs = Counter()
    extra_by_case = {}
    max_held_error = 0.
    paid_count, max_late, max_obj_error = 0, 0., 0.
    for example in observations:
        oid, group = example["observation_id"], example["group"]
        stat = example.get("statistical_cluster") or example["unit"]
        arm_values, seeds = {}, {}
        with np.load(data_root / example["offline_path"], allow_pickle=False) as private:
            for arm in ALL:
                summary_path = scored / oid / f"{arm}.json"
                sealed_path = sealed / oid / f"{arm}.json"
                if not summary_path.is_file() or not sealed_path.is_file():
                    coverage[(group, "missing_pair")] += 1
                    continue
                summary = json.loads(summary_path.read_text())
                proposal = json.loads(sealed_path.read_text())
                if summary.get("status") != "scored" or proposal.get("status") != "sealed" or summary.get("flags"):
                    coverage[(group, "failed_or_flagged")] += 1
                    continue
                with np.load(sealed_path.with_suffix(".npz"), allow_pickle=False) as pack:
                    result = proposal["result"]
                    read = lambda k: pack[result[k]["array"]]
                    when = read("candidate_wall")
                    native_sse = read("candidate_rel_sse")
                    paid = np.flatnonzero(when <= proposal["budget_s"])
                    chosen = paid[int(np.argmin(native_sse[paid]))]
                    material, candidates = read("selected_m"), read("candidate_m")
                    if not np.array_equal(candidates[chosen], material):
                        raise ValueError(f"Unpaid or wrong selected candidate {oid} {arm}")
                    paid_count += len(paid)
                    max_late = max(max_late, float(when[chosen] - proposal["budget_s"]))
                    max_obj_error = max(max_obj_error, abs(float(native_sse[chosen]) /
                                         2 - float(summary["selected"]["phi"])))
                    with np.load(summary_path.with_suffix(".npz"), allow_pickle=False) as modes:
                        extra = future_port_scores(modes, private)
                    for k, val in extra.items():
                        branch, field = k.split("_", maxsplit=1)
                        max_held_error = max(max_held_error, abs(val - summary[branch][field]))
                    primary = (extra["selected_held_double"] if group == "fresnel" else
                               material_error(material, private["material"]))
                    for field in ("relative_l2", "inside_rms", "background_rms", "cavity_rms", "support_iou"):
                        if summary["selected"].get(field) is not None:
                            extra["selected_" + field] = summary["selected"][field]
                    extra_by_case[(oid, arm)] = extra
                    key = "held_double" if group == "fresnel" else "relative_l2"
                    max_primary_error = max(max_primary_error, abs(primary - summary["selected"][key]))
                    if arm in (B, D):
                        init = result["initializer"]
                        name = init.get("selected_sampler")
                        value = (pack[init["calibrated_m"][name]["array"]] if name else np.zeros_like(material))
                        seeds[arm] = value
                    if arm == B:
                        init = result["initializer"]
                        t = list(init.get("calibrated_wall", {}).values())
                        local = seed_totals[group]
                        local["registered"] += 1
                        local["qualified"] += bool(t)
                        local["any_qualified_by_50ms"] += bool(t and min(t) <= 0.05)
                        local["map_compute_by_50ms"] += init.get("map_wall_s", float("inf")) <= 0.05
                        for rec in init.get("trials", []):
                            if rec.get("status") == "qualified":
                                local[str(rec.get("verification"))] += 1
                    if group == "tm_bound":
                        shell.setdefault(oid, {})[arm] = {
                            k: summary["selected"].get(k) for k in
                            ("phi", "relative_l2", "inside_rms", "cavity_rms", "background_rms",
                             "original_strong_rms", "original_cavity_rms", "original_background_rms",
                             "joint_material_gate", "joint_data_gate", "below_original_vertex",
                             "estimate_holes", "target_holes")}
                    ap_events = [e for e in result.get("history", []) if e["event"] == "routed_ap"]
                    effective_events = [e for e in ap_events if e.get("injected_current_l2", 0) > 1e-10]
                    stages[(group, arm)]["registered"] += 1
                    stages[(group, arm)]["had_ap_event"] += bool(ap_events)
                    stages[(group, arm)]["had_nonzero_ap"] += bool(effective_events)
                    stages[(group, arm)]["chosen_after_first_nonzero_ap"] += any(
                        e["wall_s"] <= when[chosen] for e in effective_events)
                arm_values[arm] = primary
                costs["wall_process_sum_s"] += proposal["actual_wall_s"]
                costs["cpu_sum_s"] += proposal["actual_cpu_s"]
                coverage[(group, "scored")] += 1
        if set(seeds) == {B, D}:
            matched[oid] = bool(np.array_equal(seeds[B], seeds[D]))
            if matched[oid]:
                seed_kinds[oid] = "same_nonzero" if np.any(seeds[B]) else "same_air"
            else:
                seed_kinds[oid] = "different"
        all_cases[oid] = (group, stat, example.get("measured_group", ""), arm_values)

    if max_primary_error > 2e-10 or max_held_error > 2e-10 or max_late > 0 or max_obj_error > 2e-5:
        raise ValueError(f"Score/candidate mismatch {max_primary_error}, {max_held_error}, {max_late}, {max_obj_error}")
    by_group = {}
    for name in ("part1", "srap", "history", "austria", "tm_bound",
                 "fresnel", "fresnel_2001", "fresnel_2005"):
        requested = {oid: (stat, scores) for oid, (grp, stat, epoch, scores) in all_cases.items()
                     if grp == name or (name.startswith("fresnel_") and epoch.startswith(name))}
        effects = {}
        for kind, signs in CONTRASTS.items():
            data = defaultdict(list)
            for _, (stat, scores) in requested.items():
                if all(arm in scores for arm in signs):
                    data[stat].append(sum(sign * scores[arm] for arm, sign in signs.items()))
            effects[kind] = cluster_mean(data)
        exact = defaultdict(list)
        for oid, (stat, scores) in requested.items():
            if matched.get(oid) and B in scores and D in scores:
                exact[stat].append(scores[B] - scores[D])
        effects["route_after_sampling_identical_seed_descriptive"] = cluster_mean(exact)
        for kind in ("same_nonzero", "same_air", "different"):
            unit_values = defaultdict(list)
            for oid, (stat, scores) in requested.items():
                if seed_kinds.get(oid) == kind and B in scores and D in scores:
                    unit_values[stat].append(scores[B] - scores[D])
            effects["route_after_sampling_" + kind + "_descriptive"] = cluster_mean(unit_values)
        by_group[name] = {"registered_observations": len(requested), "effects": effects}

    full = all(i["effects"]["combined_vs_soft"]["observations"] == i["registered_observations"]
               for i in by_group.values()) and not any(
                   key[1] != "scored" and count for key, count in coverage.items())
    positive = {k: by_group[k]["effects"]["combined_vs_soft"] for k in
                ("part1", "srap", "fresnel", "fresnel_2001", "fresnel_2005")}
    gates = {}
    if full:
        gates.update({g: positive[g]["lo"] > 0 for g in ("part1", "srap")})
        gates["fresnel"] = positive["fresnel"]["mean"] > 0
        gates.update({g: positive[g]["mean"] >= -0.05 for g in ("fresnel_2001", "fresnel_2005")})
    port_slices = defaultdict(list)
    for example in observations:
        for label in subgroups(example):
            port_slices[label].append(example)
    detailed_endpoints = {}
    for label, members in port_slices.items():
        results = {}
        for arm in ALL:
            metrics = defaultdict(lambda: defaultdict(list))
            for case in members:
                oid = case["observation_id"]
                cluster = case.get("statistical_cluster") or case["unit"]
                for metric, value in extra_by_case.get((oid, arm), {}).items():
                    metrics[metric][cluster].append(value)
            results[arm] = {metric: {"parents": len(units), "observations": sum(map(len, units.values())),
                                    "mean": float(np.mean([np.mean(v) for v in units.values()]))}
                            for metric, units in metrics.items()}
        paired = {}
        for metric in results[D]:
            units = defaultdict(list)
            for case in members:
                oid = case["observation_id"]
                cluster = case.get("statistical_cluster") or case["unit"]
                first, second = extra_by_case.get((oid, SOFT), {}), extra_by_case.get((oid, D), {})
                if metric in first and metric in second:
                    units[cluster].append(first[metric] - second[metric])
            paired[metric] = cluster_mean(units)
        detailed_endpoints[label] = {"parent_means": results, "soft_minus_combined": paired}
    return {
        "scientific_decision": ("GO" if all(gates.values()) else "NO-GO") if full else "INCOMPLETE",
        "frozen_gates": gates, "effects": by_group, "expected_observations": len(observations),
        "registered_common_arms": len(ALL),
        "coverage": {f"{g}:{k}": n for (g, k), n in sorted(coverage.items())},
        "certified_seed_counts_by_observation": {g: dict(v) for g, v in seed_totals.items()},
        "seed_array_identity": dict(Counter(map(str, matched.values()))),
        "seed_array_categories": dict(Counter(seed_kinds.values())),
        "ap_reach": {f"{g}:{a}": dict(v) for (g, a), v in stages.items() if a in (C, D)},
        "closed_shell": shell, "paid_original_candidates": paid_count,
        "primary_score_recompute_largest_difference": max_primary_error,
        "all_scored_complex_holdouts_largest_difference": max_held_error,
        "native_and_regional_endpoints": detailed_endpoints,
        "selected_vs_scored_phi_largest_difference": max_obj_error,
        "selected_lateness_s": max_late, "main_cost": dict(costs),
        "scope": "All sealed original selections and primary metrics independently recomputed; paired bootstrap uses seed 1202026."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--data-root", type=Path,
                        help="Directory holding the restored manifest.json and offline/ inputs; defaults to ROOT/data.")
    parser.add_argument("--scored", type=Path, default=HERE / "results/audit")
    parser.add_argument("--sealed", type=Path, default=HERE / "results/main")
    parser.add_argument("--out", type=Path, default=HERE / "results/astra_verdict.json")
    args = parser.parse_args()
    evidence = main(args.data_root or (args.root / "data"), args.scored, args.sealed)
    args.out.write_text(json.dumps(evidence, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(evidence["scientific_decision"], evidence["frozen_gates"], evidence["seed_array_identity"])
