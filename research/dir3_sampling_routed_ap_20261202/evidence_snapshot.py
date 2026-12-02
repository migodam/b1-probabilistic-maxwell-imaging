"""Collect the decision figures from already sealed and independently replayed results."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from data import DATA
from run_campaign import ARMS, HERE, atomic_record, case_id_of, cases_from_manifest, selected_cases
from summarize_campaign import aggregate_units, bootstrap, read_csv, real


def median(items):
    values = [item for item in items if item is not None and np.isfinite(item)]
    return float(np.median(values)) if values else None


def timing_only_trigger(results, manifest):
    cases = selected_cases(manifest, set(), "fresnel_native")
    counts = Counter()
    for row in cases:
        for arm in ("air_ap", "init_ap"):
            file = results / "main" / case_id_of(row) / f"{arm}.json"
            if not file.is_file():
                raise RuntimeError("Native Fresnel timing trigger requires the complete main receipts")
            record = json.loads(file.read_text())
            result = record.get("result", {})
            counts[arm] += any(event["event"] == "routed_ap" and event.get("injected_current_l2", 0) > 1e-10
                               for event in result.get("history", []))
    return {"trigger": min(counts.values()) < 4, "native_cases": len(cases), "main_actual_ap_cases": dict(counts)}


def collapsed_seeds(summary):
    rows = read_csv(summary / "samplers.csv")
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["observation_id"]].append(row)
    output = {}
    for group in ("all", "part1", "srap", "history", "austria", "fresnel", "tm_bound"):
        cases = [bundle for bundle in by_id.values() if group in {"all", bundle[0]["group"]}]
        representative = [bundle[0] for bundle in cases]
        any_qualified = lambda buf, key: sum(any(row.get(key) == "True" for row in case) for case in buf)
        output[group] = {"observations": len(cases), "any_seed": any_qualified(cases, "qualified"),
                         "any_within_50ms": any_qualified(cases, "full_candidate_by_50ms"),
                         "map_within_50ms": sum(row.get("map_by_50ms") == "True" for row in representative),
                         "all_within_50ms": sum(real(bundle[0], "initialization_wall_s") is not None
                                                and real(bundle[0], "initialization_wall_s") <= .05
                                                and any(row.get("qualified") == "True" for row in bundle) for bundle in cases),
                         "median_map_s": median(real(row, "map_wall_s") for row in representative),
                         "median_calibration_s": median(real(row, "initialization_wall_s") for row in representative),
                         "winner_counts": dict(Counter(row["sampler"] for case in cases for row in case if row.get("selected") == "True"))}
    for name in ("half10", "arc12010", "pw180_10x20", "pw120_10x20", "ls_line_same_10x20", "ls_line_opposite_10x20"):
        subset = [row for row in rows if row["condition"] == name and real(row, "aspect_ratio_to_target") is not None]
        stretched = [row for row in subset if real(row, "aspect_ratio_to_target") >= 1.5]
        cavity = [row for row in subset if real(row, "indicator_cavity_iou") is not None]
        output[name] = {"sampler_condition_pairs": len(subset), "stretched_at_least_1p5": len(stretched),
                        "stretched_and_qualified": sum(row.get("qualified") == "True" for row in stretched),
                        "stretched_and_selected": sum(row.get("selected") == "True" for row in stretched),
                        "cavity_median_iou": median(real(row, "indicator_cavity_iou") for row in cavity)}
    return output


def summarize_route(path):
    data = json.loads(path.read_text())
    metadata = {record["observation_id"]: record for record in data["included"]}
    subsets = ("all", "part1", "srap", "history", "fresnel", "austria")
    output = {}
    keys = ("direct_per_current", "propagation_per_current", "rescattered_return_per_current", "total_return_per_current")
    for group in subsets:
        rows = [r for key, r in data["cases"].items() if group in {"all", metadata[key]["group"]}]
        statuses = Counter(r["status"] for r in rows)
        complete = [r for r in rows if r["status"] == "complete"]
        report = {"statuses": dict(statuses), "median_largest_group_coverage": median(r["coverage_fraction"] for r in complete),
                  "median_rank": median(r["stage_route_rank"] for r in complete)}
        for key in keys:
            values = [r["routed_over_random_median"][key] for r in complete]
            valid = [x for x in values if x is not None]
            report[key] = {"median_ratio": median(valid), "testable": len(valid), "above_random": sum(x > 1 for x in valid)}
        output[group] = report
    return output


def compare_correction(original, correction):
    ref = {(row["observation_id"], row["arm"]): row for row in original}
    result = {}
    for group in ("part1", "srap", "history", "austria", "fresnel", "tm_bound", "all"):
        metric_groups = ("phi", "held_double") if group == "fresnel" else ("phi", "relative_l2")
        if group == "all":
            metric_groups = ("phi",)
        subset = [row for row in correction if group in {"all", row["group"]} and row["status"] == "scored"]
        groups = {}
        for metric in metric_groups:
            values = []
            for row in subset:
                before = real(ref[(row["observation_id"], row["arm"])], metric)
                after = real(row, metric)
                if before is not None and after is not None:
                    values.append(before - after)
            groups[metric] = {"cases_arms": len(values), "improved": sum(value > 1e-8 for value in values),
                              "unchanged": sum(abs(value) <= 1e-8 for value in values),
                              "worsened": sum(value < -1e-8 for value in values), "median_reduction": median(values)}
        result[group] = groups
    return result


def stages(scores):
    result = {}
    for group in ("part1", "srap", "history", "austria", "tm_bound", "fresnel_2001", "fresnel_2005_original",
                  "fresnel_2005_balanced"):
        result[group] = {}
        for arm in ("air_ap", "init_ap"):
            rows = [row for row in scores if row["status"] == "scored" and row["arm"] == arm
                    and (row.get("measured_group") or row["group"]) == group]
            result[group][arm] = {"rows": len(rows), "nonzero_ap": sum(int(row["ap_effective"]) > 0 for row in rows),
                                  "first_ap_opportunity_missed": sum(int(row["steps"]) < 16 for row in rows),
                                  "no_nonzero_ap_after_opportunity": sum(int(row["steps"]) >= 16 and int(row["ap_effective"]) == 0
                                                                        for row in rows),
                                  "median_cpu_s": median(real(row, "cpu_s") for row in rows),
                                  "median_steps": median(real(row, "steps") for row in rows),
                                  "wall_limit": sum(row["stop"] == "wall_budget" for row in rows)}
    return result


def summarize_long(results, folder, manifest, subset):
    rows = read_csv(results / folder / "scores.csv")
    observations = selected_cases(manifest, set(), subset)
    by_id = defaultdict(dict)
    for row in rows:
        if row["status"] == "scored":
            by_id[row["observation_id"]][row["arm"]] = row
    if subset == "closed_shell":
        columns = ("phi", "below_original_vertex", "relative_l2", "held_double", "joint_material_gate", "joint_data_gate",
                   "init_selected_rel_sse", "steps", "ap_effective")
        return {case: {arm: {key: row.get(key) for key in columns} for arm, row in pack.items()}
                for case, pack in sorted(by_id.items())}
    metric = "held_double"
    output = {}
    for arm in ARMS:
        differences = {}
        ap = 0
        steps = []
        for case, pack in by_id.items():
            if not {arm, "soft_cie"} <= pack.keys():
                continue
            soft, current = real(pack["soft_cie"], metric), real(pack[arm], metric)
            if soft is not None and current is not None:
                differences[case] = soft - current
            ap += int(pack[arm]["ap_effective"]) > 0
            steps.append(real(pack[arm], "steps"))
        output[arm] = {"ap_observations": ap, "median_steps": median(steps),
                       "soft_minus_this": bootstrap(subset, aggregate_units(observations, differences))}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.json")
    parser.add_argument("--trigger-only", action="store_true")
    args = parser.parse_args()
    manifest = cases_from_manifest(args.manifest)
    trigger = timing_only_trigger(args.results, manifest)
    atomic_record(args.results / "native_timing_trigger.json", trigger)
    if args.trigger_only:
        print(json.dumps(trigger))
        return
    scores = read_csv(args.results / "audit/scores.csv")
    out = {"timing_trigger": trigger, "samplers": collapsed_seeds(args.results / "summary"), "stages": stages(scores)}
    if (args.results / "route_return_audit.json").is_file():
        out["route_return"] = summarize_route(args.results / "route_return_audit.json")
    if (args.results / "correction_audit/scores.csv").is_file():
        out["correction"] = compare_correction(scores, read_csv(args.results / "correction_audit/scores.csv"))
    for folder, subset in (("shell30_audit", "closed_shell"), ("native36_audit", "fresnel_native")):
        if (args.results / folder / "scores.csv").is_file():
            out[folder] = summarize_long(args.results, folder, manifest, subset)
    atomic_record(args.results / "summary/evidence_snapshot.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
