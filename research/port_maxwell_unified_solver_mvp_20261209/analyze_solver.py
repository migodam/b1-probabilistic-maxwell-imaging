"""Paired object statistics, paid objective races, and leave-one-object-out EIV policies."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
from sys import float_info

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
OBJECTIVE_METRICS = ("material_l2", "h1_sigma", "h2_sigma")
MODELS = ("zero_loose", "zero_jacobi_loose", "zero_tight2", "zero_tight3", "zero_tight4",
          "zero_woodbury", "classic", "pf", "adaptive")
TOLERANCE = {"zero_tight2": 1e-2, "zero_tight3": 1e-3, "zero_tight4": 1e-4}
EIV_THRESHOLDS = (0., .10, .20, .35, .5, .75, 1., 2., 8.)


def read(path):
    return json.loads(path.read_text())


def center(values):
    present = [v for v in values if v is not None]
    return median(present) if present else None


def center_field(records, name):
    return center(r.get(name) for r in records)


def compare(pairs):
    matched = [(a, b) for a, b in pairs if all(k in a and k in b for k in OBJECTIVE_METRICS)]
    deltas = {k: [a[k] - b[k] for a, b in matched] for k in (*OBJECTIVE_METRICS, "iou")}
    return {
        "declared_pairs": len(pairs),
        "scored_pairs": len(matched),
        "joint_3_strictly_better": sum(all(a[k] < b[k] for k in OBJECTIVE_METRICS) for a, b in matched),
        "joint_3_strictly_worse": sum(all(a[k] > b[k] for k in OBJECTIVE_METRICS) for a, b in matched),
        "joint_3_no_worse": sum(all(a[k] <= b[k] for k in OBJECTIVE_METRICS) for a, b in matched),
        "delta_summary": {k: {"median": center(ds), "minimum": min(ds) if ds else None,
                              "maximum": max(ds) if ds else None,
                              "better": sum(d * (-1 if k == "iou" else 1) < 0 for d in ds),
                              "ties": sum(d == 0 for d in ds)} for k, ds in deltas.items()},
        "paired_relative_change": {k: center(a[k] / max(b[k], float_info.min) - 1 for a, b in matched)
                                   for k in OBJECTIVE_METRICS},
        "objects": [{"mother": a["mother"], "a_method": a["method"], "b_method": b["method"],
                     "a": {k: a[k] for k in (*OBJECTIVE_METRICS, "iou")},
                     "b": {k: b[k] for k in (*OBJECTIVE_METRICS, "iou")}}
                    for a, b in matched],
    }


def paired(groups, left, right):
    return [(arms[left], arms[right]) for arms in groups.values() if left in arms and right in arms]


def earliest_objective(record, target):
    events = read(ROOT / record["record_artifact"])["history"]
    matches = [event.get("wall_s", event.get("wall_seconds")) for event in events
               if event.get("objective", float("inf")) <= target * (1. + 5e-12)]
    return min(matches) if matches else None


def first_races(pairs):
    data = []
    for a, b in pairs:
        objective = b.get("train_objective")
        if objective is None:
            continue
        a_time, b_time = earliest_objective(a, objective), earliest_objective(b, objective)
        data.append({"mother": a["mother"], "objective": objective,
                     "a_first_paid_s": a_time, "b_first_paid_s": b_time,
                     "a_reaches": a_time is not None,
                     "a_earlier": a_time is not None and b_time is not None and a_time < b_time})
    return {"reference_final_objective": "comparator's paid final objective in this budget",
            "enrolled": len(data), "reached": sum(r["a_reaches"] for r in data),
            "earlier": sum(r["a_earlier"] for r in data),
            "median_time_ratio_on_reaches": center(r["a_first_paid_s"] / r["b_first_paid_s"]
                                                   for r in data if r["a_first_paid_s"] is not None
                                                   and r["b_first_paid_s"] and r["b_first_paid_s"] > 0),
            "objects": data}


def objective_at_equal_audits(pairs):
    def objectives(row):
        return [event["objective"] for event in read(ROOT / row["record_artifact"])["history"]
                if "objective" in event]

    rows = []
    for a, b in pairs:
        left, right = objectives(a), objectives(b)
        count = min(len(left), len(right))
        if count:
            rows.append({"mother": a["mother"], "largest_common_audit_count": count,
                         "a_paid_audits": len(left), "b_paid_audits": len(right),
                         "a_best_at_equal_work": min(left[:count]), "b_best_at_equal_work": min(right[:count])})
    return {"a_better_at_equal_work": sum(r["a_best_at_equal_work"] < r["b_best_at_equal_work"] for r in rows),
            "comparable_objects": len(rows), "objects": rows}


def linear_stats(rows):
    completed, interrupted, above_gate = [], 0, 0
    for row in rows:
        for item in read(ROOT / row["record_artifact"])["linear_trace"]:
            if item["status"] != "completed":
                interrupted += 1
                continue
            completed.append(item)
            intended = item.get("requested_tolerance")
            actual = item.get("normal_relative_residual")
            above_gate += int(intended is not None and actual is not None and actual > intended * (1 + 1e-7))
    return {"completed": len(completed), "interrupted_or_in_flight": interrupted,
            "median_real_rows": center_field(completed, "real_rows"),
            "median_free_coordinates": center_field(completed, "free_coordinates"),
            "median_step_wall_s": center_field(completed, "wall_s"),
            "median_step_cpu_s": center_field(completed, "cpu_s"),
            "median_normal_relative_residual": center_field(completed, "normal_relative_residual"),
            "worst_normal_relative_residual": max((e["normal_relative_residual"] for e in completed), default=None),
            "solver_nonzero_info": sum(bool(e["solver_info"]) for e in completed),
            "above_requested_tolerance": above_gate}


def main_cells(rows):
    cells = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["variant"].startswith("main"):
            cells[r["domain"], r["grid"], r["budget_s"]][r["mother"]][r["method"]] = r
    result = []
    for (domain, grid, budget), groups in sorted(cells.items()):
        records, times, comparisons, equal_work = {}, {}, {}, {}
        for method in MODELS:
            arms = [arm[method] for arm in groups.values() if method in arm]
            if not arms:
                continue
            fields = (*OBJECTIVE_METRICS, "iou", "inside_l2", "background_rms", "h1_clean_sigma", "h2_clean_sigma",
                      "paid_candidate_s", "fit_wall_s", "parent_measured_wall_s", "parent_measured_cpu_s",
                      "setup_wall_s", "complete_original_wave_audits", "linear_iterations", "linear_completed_wall_s")
            records[method] = {"objects": len(arms), "scored": sum("material_l2" in r for r in arms),
                               "stops": {s: sum(r["stop"] == s for r in arms) for s in sorted({r["stop"] for r in arms})},
                               "mesh_qualified": (sum(r.get("mesh_qualified", False) for r in arms)
                                                  if any("mesh_qualified" in r for r in arms) else None),
                               "both_waves_pass": (sum(r.get("both_waves_pass", False) for r in arms)
                                                   if any("both_waves_pass" in r for r in arms) else None),
                               "median": {key: center_field(arms, key) for key in fields},
                               "linear": linear_stats(arms)}
            if method != "zero_woodbury":
                same = paired(groups, method, "zero_woodbury")
                times[method] = first_races(same)
                equal_work[method] = objective_at_equal_audits(same)
            for baseline in ("zero_woodbury", "zero_loose", "classic", "zero_tight4"):
                if method == baseline or not any(baseline in arms for arms in groups.values()):
                    continue
                comparisons[f"{method}/{baseline}"] = compare(paired(groups, method, baseline))
        result.append({"domain": domain, "grid": grid, "budget_s": budget, "independent_objects": len(groups),
                       "methods": records, "paid_objective_races_vs_woodbury": times,
                       "objective_at_equal_audits_vs_woodbury": equal_work, "paired": comparisons})
    return result


def policy_chooses_pf(row, threshold):
    ratio = row.get("pf_feedback_eiv_ratio")
    condition = row.get("pf_inverse_wave_condition")
    return ratio is not None and ratio <= threshold and condition is not None and condition < 1e8


def average_utility(items, threshold):
    by_mother = defaultdict(list)
    for a, b in items:
        chosen = a if policy_chooses_pf(a, threshold) else b
        # Each metric contributes its signed fractional change against the same paid Classic endpoint.
        loss = sum(chosen[k] / max(b[k], float_info.min) - 1. for k in OBJECTIVE_METRICS) / len(OBJECTIVE_METRICS)
        by_mother[a["mother"]].append(loss)
    scores = [sum(v) / len(v) for v in by_mother.values()]
    return sum(scores) / len(scores)


def eiv_cells(rows):
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if (row["variant"].startswith("noise")
                or row["variant"].startswith("main") and row["method"] in ("classic", "pf", "zero_tight4")):
            grouped[row["domain"], row["grid"], row["budget_s"]][row["mother"], row["noise_lane"]][row["method"]] = row
    results = []
    for (physics, grid, budget), groups in sorted(grouped.items()):
        lanes = {}
        for label in ("native", "mid", "high"):
            items = {m: a for (m, n), a in groups.items() if n == label}
            approved_ratios = [a["pf"]["pf_feedback_eiv_ratio"] for a in items.values()
                               if "pf" in a and a["pf"].get("pf_feedback_eiv_ratio") is not None]
            fixed_pairs = paired(items, "pf_gated", "classic")
            lanes[label] = {"independent_objects": len(items),
                            "eiv_min": min(approved_ratios) if approved_ratios else None,
                            "eiv_median": center(approved_ratios), "eiv_max": max(approved_ratios) if approved_ratios else None,
                            "fixed_0p5_pf_uses": sum(a.get("initializer_used") == "pf_born" for a, b in fixed_pairs),
                            "actual_fixed_gate_vs_classic": compare(fixed_pairs),
                            "pure_pf_vs_classic": compare(paired(items, "pf", "classic")),
                            "pure_pf_vs_zero": compare(paired(items, "pf", "zero_tight4")),
                            "classic_vs_zero": compare(paired(items, "classic", "zero_tight4")),
                            "actual_fixed_gate_vs_zero": compare(paired(items, "pf_gated", "zero_tight4"))}
        candidates = [(a, b) for a, b in paired(groups, "pf", "classic") if
                      all(k in a and k in b for k in OBJECTIVE_METRICS)]
        folds = []
        for test in sorted({a["mother"] for a, _ in candidates}):
            training = [(a, b) for a, b in candidates if a["mother"] != test]
            if not training:
                continue
            threshold = min(EIV_THRESHOLDS, key=lambda t: average_utility(training, t))
            trial = [(a, b) for a, b in candidates if a["mother"] == test]
            folds.append({"held_mother": test, "chosen_threshold": threshold,
                          "training_independent_objects": len({a["mother"] for a, _ in training}),
                          "test_switch": [{"noise": a["noise_lane"], "pf_used": policy_chooses_pf(a, threshold)}
                                          for a, _ in trial],
                          "test_average_fractional_change": average_utility(trial, threshold)})
        results.append({"domain": physics, "grid": grid, "budget_s": budget,
                        "noise_cells": lanes, "loo": folds,
                        "loo_scope": "offline branch selection without charging the cost of the gate on refusals",
                        "loo_avg_fractional_change": (sum(f["test_average_fractional_change"] for f in folds) /
                                                       len(folds)) if folds else None})
    return results


def boundary(path):
    data = defaultdict(list)
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
        keys = ("tangent", "damping", "port_order", "complex_channels")
        dual = {tuple(row[k] for k in keys): float(row["max_normal_residual"])
                for row in rows if row["method"] == "woodbury"}
        for row in rows:
            if not row["method"].startswith("jacobi"):
                continue
            id_set = (row["tangent"], row["damping"], row["port_order"], row["method"])
            r_min, r_max, ratio = (float(row[key]) for key in ("ratio_min", "ratio_max", "woodbury_over_method"))
            gate = float(row["max_normal_residual"])
            dual_residual = dual[tuple(row[k] for k in keys)]
            tolerance = 1e-4 if row["method"] == "jacobi_1e-4" else 1e-10
            if gate > tolerance and dual_residual > tolerance:
                winner = "neither reaches tolerance"
            elif gate > tolerance:
                winner = "Woodbury only reaches tolerance"
            elif dual_residual > tolerance:
                winner = "Jacobi CG only reaches tolerance"
            elif r_min > 1.10:
                winner = "Jacobi CG"
            elif r_max < 1. / 1.10:
                winner = "Woodbury"
            else:
                winner = "within 10% or runs overlap"
            data[id_set].append({"complex_channels": int(row["complex_channels"]),
                                 "free_coordinates": int(row["free_coordinates"]),
                                 "field_voxels": int(row["field_voxels"]),
                                 "median_woodbury_over_jacobi": ratio,
                                 "min_woodbury_over_jacobi": r_min, "max_woodbury_over_jacobi": r_max,
                                 "cg_max_normal_residual": gate, "woodbury_max_normal_residual": dual_residual,
                                 "winner": winner})
    summaries = []
    for (name, damping, mask, method), items in sorted(data.items()):
        items.sort(key=lambda a: a["complex_channels"])
        brackets = [{"low": x["complex_channels"], "high": y["complex_channels"],
                     "low_winner": x["winner"], "high_winner": y["winner"]}
                    for x, y in zip(items, items[1:]) if x["winner"] != y["winner"]]
        summaries.append({"tangent": name, "damping": float(damping), "port_order": int(mask),
                          "cg": method, "transition_brackets": brackets, "reported_points": items})
    return summaries


def brackets_by_material(crossover):
    grouped = defaultdict(list)
    for series in crossover:
        if not series["tangent"].startswith("voxel_"):
            continue
        for entry in series["reported_points"]:
            group = (entry["complex_channels"], series["damping"], series["port_order"], series["cg"])
            grouped[group].append(entry)
    output = []
    for (channels, damping, sector, cg_label), sequence in sorted(grouped.items()):
        sequence.sort(key=lambda point: point["free_coordinates"])
        transitions = [{"lower_measured_m": a["free_coordinates"], "upper_measured_m": b["free_coordinates"],
                        "lower_label": a["winner"], "upper_label": b["winner"]}
                       for a, b in zip(sequence, sequence[1:]) if a["winner"] != b["winner"]]
        sustained = next((a["free_coordinates"] for i, a in enumerate(sequence)
                          if all(b["winner"] == "Jacobi CG" for b in sequence[i:])), None)
        output.append({"complex_channels": channels, "damping": damping, "port_order": sector, "cg": cg_label,
                       "transition_brackets": transitions, "sustained_jacobi_from_measured_m": sustained})
    return output


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--rows", type=Path)
    p.add_argument("--write", type=Path)
    args = p.parse_args()
    rows = read(args.rows or args.out / "solver_results.json")
    crossover = boundary(args.out / "crossover/crossover.csv")
    payload = {"main": main_cells(rows), "eiv": eiv_cells(rows), "crossover": crossover,
               "crossover_by_material_size": brackets_by_material(crossover)}
    (args.write or args.out / "solver_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(len(rows), "endpoints;", len(payload["main"]), "main cells;", len(payload["eiv"]), "EIV cells")


if __name__ == "__main__":
    main()

