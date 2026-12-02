"""Compute the frozen material-cluster effects, endpoints, and provenance summaries."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from data import DATA
from run_campaign import ARMS, FACTORIAL, HERE, atomic_record, case_id_of, cases_from_manifest
from score_campaign import write_csv


@dataclass(frozen=True)
class Slice:
    name: str
    group: str
    where: dict
    metric: str

    def select(self, observations):
        return [row for row in observations if (row["group"] == self.group or self.group == "all")
                and all(row.get(key) in values for key, values in self.where.items())]


def slices():
    material, held = "relative_l2", "held_double"
    conditions = {
        "part1": ("half10", "arc12010", "full10", "full20"),
        "srap": ("pw180_10x20", "pw120_10x20", "ls_line_same_10x20", "ls_line_opposite_10x20"),
        "tm_bound": ("certificate_exact", "lossless_model"),
    }
    rows = [Slice(name, name, {}, material) for name in ("part1", "srap", "history", "austria", "tm_bound")]
    for group, names in conditions.items():
        rows.extend(Slice(f"{group}:{cond}", group, {"condition": {cond}}, material) for cond in names)
    rows.append(Slice("three_synthetic_cohorts", "all", {"group": {"part1", "srap", "history"}}, material))
    rows.append(Slice("fresnel", "fresnel", {}, held))
    subsets = ("fresnel_2001", "fresnel_2005_original", "fresnel_2005_balanced")
    rows.extend(Slice(name, "fresnel", {"measured_group": {name}}, held) for name in subsets)
    rows.append(Slice("fresnel_2005", "fresnel", {"measured_group": set(subsets[1:])}, held))
    for layout in ("continuous", "interleaved"):
        rows.append(Slice(f"fresnel_2005_{layout}", "fresnel",
                          {"measured_group": {"fresnel_2005_balanced"}, "condition": {layout}}, held))
    return rows


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def real(row, key):
    value = row.get(key)
    if value in ("", None):
        return None
    return float(value) if np.isfinite(float(value)) else None


def usable(row, metric):
    return bool(row and row["status"] == "scored" and int(row.get("audit_flags", 0)) == 0 and real(row, metric) is not None)


def unit_of(row):
    return row.get("statistical_cluster") or row["unit"]


def aggregate_units(observations, values):
    grouped = defaultdict(list)
    for case in observations:
        identifier = case_id_of(case)
        if identifier in values:
            grouped[unit_of(case)].append(values[identifier])
    return {unit: float(np.mean(records)) for unit, records in sorted(grouped.items())}


def bootstrap(group, units, repeats=20_000):
    if not units:
        return {"n_units": 0, "mean": None, "lo95": None, "hi95": None, "wins_units": 0}
    data = np.asarray(list(units.values()), dtype=float)
    n = len(data)
    generator = np.random.default_rng(1202026)
    sampled = data[generator.integers(n, size=(repeats, n))].mean(axis=1)
    lo, hi = np.quantile(sampled, [0.025, 0.975])
    return {"n_units": n, "mean": float(data.mean()), "lo95": float(lo), "hi95": float(hi),
            "wins_units": int(np.count_nonzero(data > 1e-12)),
            "ties_units": int(np.count_nonzero(abs(data) <= 1e-12)),
            "median_units": float(np.median(data))}


def effect_rows(spec, observations, index, prefix=""):
    a, b, c, d = FACTORIAL
    s = "soft_cie"
    arms = ((a, b, c, d), (s, d), (s, "init_no_ap"), (s, a), ("air_ap_control", "air_ap_diag"))
    names = (("sampling_alone", "sampling_with_ap", "ap_from_air", "ap_after_sampling", "interaction", "joint"),
             ("joint_vs_soft",), ("sampling_plain",), ("reset_alone",), ("spectral_vs_random",))
    def effects(values):
        a0, b0, c0, d0 = values
        return (a0-b0, c0-d0, a0-c0, b0-d0, b0+c0-a0-d0, a0-d0)
    metric = prefix + spec.metric
    pairs = []
    for arm_list, terms in zip(arms, names, strict=True):
        values = {term: {} for term in terms}
        for case in observations:
            oid = case_id_of(case)
            observed = [index.get((oid, arm)) for arm in arm_list]
            if not all(usable(row, metric) for row in observed):
                continue
            measured = [real(row, metric) for row in observed]
            result = effects(measured) if len(terms) > 1 else (measured[0] - measured[1],)
            for term, value in zip(terms, result, strict=True):
                values[term][oid] = value
        for term, items in values.items():
            units = aggregate_units(observations, items)
            pairs.append({"slice": spec.name, "metric": metric, "effect": term,
                          "n_observations": len(items), "n_registered": len(observations),
                          "wins_observations": sum(value > 1e-12 for value in items.values()),
                          "ties_observations": sum(abs(value) <= 1e-12 for value in items.values()),
                          **bootstrap(spec.name, units)})
    return pairs


def med(values):
    valid = [x for x in values if x is not None]
    return float(np.median(valid)) if valid else None


def scoreboard(spec, observations, index):
    result = []
    for arm in ARMS:
        recorded = [index.get((case_id_of(row), arm), {}) for row in observations]
        filtered = [row for row in recorded if usable(row, spec.metric)]
        values = {row["observation_id"]: real(row, spec.metric) for row in filtered}
        units = aggregate_units(observations, values)
        row = {"slice": spec.name, "metric": spec.metric, "arm": arm,
               "n_observations": len(filtered), "n_registered": len(observations),
               **bootstrap(spec.name, units),
               "median_case": med(values.values()),
               "air_selected": sum(real(item, "phi") is not None and abs(real(item, "phi") - .5) <= 1e-12
                                   for item in filtered),
               "any_effective_ap": sum(int(item.get("ap_effective", 0)) > 0 for item in filtered),
               "wall_budget_stop": sum(item.get("stop") == "wall_budget" for item in filtered)}
        for field in ("fit_relative", "support_iou", "inside_rms", "background_rms", "cavity_rms", "raw_" + spec.metric,
                      "half_" + spec.metric, "held_source_only", "held_receiver_only", "held_joint_physical", "held_native",
                      "wall_s", "cpu_s", "paid_audits", "steps"):
            row[f"median_{field}"] = med(real(item, field) for item in filtered)
        result.append(row)
    return result


def matched_measured_layouts(observations, index):
    groups = defaultdict(dict)
    for case in observations:
        if case["group"] == "fresnel" and case["condition"] in {"continuous", "interleaved"}:
            name = case_id_of(case).rsplit("__", 1)[0]
            groups[name][case["condition"]] = case
    records = []
    for era in ("all", "fresnel_2001", "fresnel_2005_balanced"):
        for arm in ARMS:
            tracked = defaultdict(list)
            contrasts = []
            for paired in groups.values():
                if set(paired) != {"continuous", "interleaved"}:
                    raise ValueError("Fresnel layout has no matched geometry")
                continuous, interleaved = paired["continuous"], paired["interleaved"]
                if era not in {"all", continuous["measured_group"]}:
                    continue
                same_roles = all(continuous["held_channels"][name] == interleaved["held_channels"][name]
                                 for name in ("source_only", "receiver_only", "double"))
                if not same_roles or unit_of(continuous) != unit_of(interleaved):
                    raise ValueError("Fresnel matched layouts changed the scoring contract or physical subject")
                a = index.get((case_id_of(continuous), arm))
                b = index.get((case_id_of(interleaved), arm))
                if usable(a, "held_double") and usable(b, "held_double"):
                    value = real(a, "held_double") - real(b, "held_double")
                    contrasts.append(value)
                    tracked[unit_of(continuous)].append(value)
            units = {unit: float(np.mean(values)) for unit, values in sorted(tracked.items())}
            records.append({"era": era, "arm": arm, "n_matched_layouts": len(contrasts),
                            "contrast": "continuous_minus_interleaved", **bootstrap(era, units)})
    return records


def same_seed(sealed, identifier):
    arrays = []
    for arm in ("init_pr_reset", "init_ap"):
        path = sealed / identifier / f"{arm}.json"
        if not path.exists():
            return None
        run = json.loads(path.read_text())
        if run["status"] != "sealed":
            return None
        seed = run["result"]["initializer"]
        name = seed.get("selected_sampler")
        if name is None:
            arrays.append(None)
        else:
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as stored:
                arrays.append(stored[seed["calibrated_m"][name]["array"]])
    return (arrays[0] is None and arrays[1] is None) or (
        arrays[0] is not None and arrays[1] is not None and np.array_equal(*arrays))


def seed_summary(audit, sealed, observations):
    rows = []
    pair_flags = Counter()
    matching = set()
    for obs in observations:
        oid = case_id_of(obs)
        def load(arm):
            path = audit / oid / f"{arm}.json"
            return json.loads(path.read_text()) if path.is_file() else None
        base = load("init_pr_reset")
        if base is None:
            continue
        initial = base["initializer"]
        gate = initial.get("selected_sampler")
        same = same_seed(sealed, oid)
        if same is not None:
            pair_flags["matched_selected_seed" if same else "different_selected_seed"] += 1
            if same:
                matching.add(oid)
        sampling = initial.get("samplers", {})
        for name in ("osm", "dsm", "lsm", "focus"):
            metrics = sampling.get(name)
            if metrics is None:
                rows.append({"observation_id": oid, "group": obs["group"], "condition": obs["condition"],
                             "sampler": name, "present": False})
                continue
            certified_wall = metrics.get("selected_at_wall_s")
            map_wall = initial.get("map_wall_s")
            rows.append({"observation_id": oid, "group": obs["group"], "condition": obs["condition"],
                         "unit": unit_of(obs), "sampler": name, "present": True, "selected": gate == name,
                         "map_wall_s": map_wall, "all_calibration_wall_s": initial.get("calibration_wall_s"),
                         "initialization_wall_s": initial.get("initialization_wall_s"),
                         "map_by_50ms": map_wall is not None and map_wall <= 0.05,
                         "full_candidate_by_50ms": certified_wall is not None and certified_wall <= 0.05,
                         "finite_trials": initial.get("finite_candidate_count"), **metrics})
    return rows, dict(pair_flags), matching


def decide(factorial):
    def at(name):
        return next(row for row in factorial if row["slice"] == name and row["effect"] == "joint_vs_soft")
    targets = {name: at(name) for name in ("part1", "srap", "fresnel", "fresnel_2001", "fresnel_2005")}
    coverage = {name: row["n_observations"] == row["n_registered"] for name, row in targets.items()}
    passes = {name: row["lo95"] is not None and row["lo95"] > 0
              for name, row in targets.items() if name in {"part1", "srap"}}
    passes["fresnel"] = targets["fresnel"]["mean"] is not None and targets["fresnel"]["mean"] > 0
    for name in ("fresnel_2001", "fresnel_2005"):
        passes[name] = targets[name]["mean"] is not None and targets[name]["mean"] >= -.05
    return {"decision": ("GO" if all(passes.values()) else "NO-GO") if all(coverage.values()) else "INCOMPLETE",
            "complete_cases": coverage, "passes": passes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.json")
    parser.add_argument("--audit", type=Path, default=HERE / "results/audit")
    parser.add_argument("--sealed", type=Path, default=HERE / "results/main")
    parser.add_argument("--diagnostic-audit", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results/summary")
    args = parser.parse_args()
    observations = cases_from_manifest(args.manifest)
    rows = read_csv(args.audit / "scores.csv")
    if args.diagnostic_audit is not None:
        diagnostic = read_csv(args.diagnostic_audit / "scores.csv")
        rows.extend(row | {"arm": "air_ap_diag" if row["arm"] == "air_ap" else row["arm"]} for row in diagnostic)
    index = {(row["observation_id"], row["arm"]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Repeated score for a case/arm")
    factors, half, endpoints = [], [], []
    for spec in slices():
        subset = spec.select(observations)
        factors.extend(effect_rows(spec, subset, index))
        half.extend(effect_rows(spec, subset, index, "half_"))
        endpoints.extend(scoreboard(spec, subset, index))
    sampling, seeds, matching = seed_summary(args.audit, args.sealed, observations)
    layouts = matched_measured_layouts(observations, index)
    matching_effects = []
    for spec in slices():
        subset = [row for row in spec.select(observations) if case_id_of(row) in matching]
        matching_effects.extend(row for row in effect_rows(spec, subset, index)
                                if row["effect"] in {"ap_after_sampling", "interaction"})
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in (("factorial", factors), ("factorial_half_budget", half),
                          ("factorial_identical_seed", matching_effects), ("scoreboard", endpoints),
                          ("fresnel_layout_pairs", layouts),
                          ("samplers", sampling)):
        write_csv(args.out / f"{name}.csv", records)
    metadata = {"observations": len(observations), "observed_scores": len(rows), "seed_replay": seeds,
                "scores_by_status": dict(Counter(row["status"] for row in rows)),
                "primary_cpu_s": sum(real(row, "cpu_s") or 0 for row in rows if row["arm"] in ARMS),
                "tap": decide(factors)}
    atomic_record(args.out / "campaign_summary.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
