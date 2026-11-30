"""Evaluate gates with specimen-level pooling, complete condition lists and real wall times."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path, PureWindowsPath

import numpy as np

from eval_inputs import ARRAY_NAMES, RANDOM_IDS, RANDOM_INDICES, TAP_ROOT, dump_json
from campaign_inputs import (
    AUSTRIA_IDS, FRESNEL_2001_IDS, FRESNEL_2005_BALANCED_IDS, FRESNEL_2005_IDS,
    R13_IDS, R14_IDS, SRAP_FULL, SRAP_HALF,
)
from baseline_eval import request_paths

METHODS = ("soft_cie", "avl_repaired", "avl_cie_net", "iclm_vl", "vl_som_net", "unrolled_physics")
LEARNED = ("iclm_vl", "vl_som_net")
REFERENCES = ("soft_cie", "avl_repaired")
EDITORIAL_NAME = dict(zip(METHODS, ("Soft-CIE 900", "Stage 1 修订物理", "旧 AVL-CIE-Net",
    "ICLM-VL", "VL-SOM-Net", "八步无学习"), strict=True))
MATERIAL = "rel_l2", "int_l2", "bg_l2", "iou"
EPS = 1e-9
SOURCE_KEY = "held_source_res"
RECIPROCAL_KEY = "held_source_reciprocal_res"
RECEIVER_KEY = "held_receiver_res"
COMBOS = {
    "Fresnel 2001 配平": FRESNEL_2001_IDS,
    "Fresnel 2005 原档": FRESNEL_2005_IDS,
    "Fresnel 2005 配平": FRESNEL_2005_BALANCED_IDS,
}
MEASURED = tuple(key for keys in COMBOS.values() for key in keys)
NATIVE = R13_IDS + R14_IDS + SRAP_FULL + SRAP_HALF
ARRAYS = {name: tuple(f"s2d_{i:03d}__{name}" for i in RANDOM_INDICES) for name in ARRAY_NAMES}
ARRAYS["random_missing"] = RANDOM_IDS


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for record in rows for k in record))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return float(np.mean(list(values)))


def median(values):
    return float(np.median(list(values)))


def good(row):
    return row["rel_l2"] <= .50 and row["iou"] >= .70


def uncontrolled(row):
    return row["rel_l2"] > 1.50


def objects(records, keys, arm):
    groups = defaultdict(list)
    for key in keys:
        r = records[key, arm]
        groups[r["material_unit"]].append(r)
    return {m: {metric: mean(float(r[metric]) for r in group) for metric in MATERIAL}
            for m, group in groups.items()}


def material_summary(group):
    return {k: mean(s[k] for s in group.values()) for k in MATERIAL} | dict(
        n=len(group), hq=sum(good(s) for s in group.values()), runaway=sum(uncontrolled(s) for s in group.values()))


def paired_mean(candidate, reference, key):
    deltas = np.array([candidate[name][key] - reference[name][key] for name in candidate])
    rng = np.random.default_rng(20261130)
    sample = deltas[rng.integers(len(deltas), size=(10000, len(deltas)))].mean(axis=1)
    return dict(delta=float(deltas.mean()), interval=np.quantile(sample, [.025, .975]).tolist(),
                wins=int((deltas < -EPS).sum()), ties=int((np.abs(deltas) <= EPS).sum()),
                losses=int((deltas > EPS).sum()))


def paired_material(cand, ref):
    c, r = material_summary(cand), material_summary(ref)
    new = [name for name in cand if uncontrolled(cand[name]) and not uncontrolled(ref[name])]
    stats = dict(hq_delta=c["hq"]-r["hq"], new_runaways=new,
                 **{k: paired_mean(cand, ref, k) for k in MATERIAL})
    stats["go"] = (stats["hq_delta"] > 0 and stats["rel_l2"]["delta"] < -EPS
                   and stats["bg_l2"]["delta"] < -EPS and not new)
    return stats


def comparable_times(path, out, predictions, scores):
    time_data = json.loads(path.read_text(encoding="utf-8"))
    selected = METHODS[:5]
    stage = defaultdict(list)
    for r in time_data["records"]:
        stage[r["obs_key"], r["arm"]].append(r)
    if set(stage) != {(key, arm) for key in MEASURED for arm in selected}:
        raise ValueError("Measured timing is incomplete")
    compare_arr, changed_fields = [], {}
    for (key, arm), records in stage.items():
        if len({r["repeat"] for r in records}) != len(records) or len(records) < 2:
            raise ValueError("Invalid repeated timing")
        source_receipt = scores[key, arm]
        _, payload = request_paths(predictions, key, arm, "cuda_graph")
        with np.load(payload, allow_pickle=False) as p:
            ref = p["material"].reshape(-1).astype(np.float64)
        offline_replays = []
        for r in records:
            payload = path.parent.joinpath(*PureWindowsPath(r["prediction"]).parts)
            with np.load(payload, allow_pickle=False) as p:
                m = p["material"].reshape(-1).astype(np.float64)
            change = np.linalg.norm(m-ref) / max(1., np.linalg.norm(ref))
            exact = np.array_equal(m, ref)
            if exact:
                metric = source_receipt
            else:
                from eval_all_benchmarks import score_measured
                metric = score_measured(key, m)
            proof = dict(obs_key=key, arm=arm, repeat=r["repeat"],
                         relative_material_drift=float(change), identical=bool(exact))
            for axis in (SOURCE_KEY, RECIPROCAL_KEY, RECEIVER_KEY):
                if metric.get(axis) not in (None, ""):
                    proof[axis] = float(metric[axis])
            compare_arr.append(proof)
            offline_replays.append(proof)
        for axis in (SOURCE_KEY, RECIPROCAL_KEY, RECEIVER_KEY):
            if axis in offline_replays[0]:
                changed_fields[key, arm, axis] = median(row[axis] for row in offline_replays)
    if compare_arr:
        write_rows(out / "timing_endpoint_equivalence.csv", compare_arr)
    worst = max((r["relative_material_drift"] for r in compare_arr), default=None)
    bounded, prior = set(), False
    for sample in time_data["samples"]:
        quiet = (sample["active"]["status"] == "recorded"
                 and sum("python.exe" in worker.casefold() for worker in sample["active"]["rows"]) == 1)
        if sample.get("repeat") is not None and prior and quiet:
            bounded.add((sample["when"], sample["repeat"]))
        prior = quiet
    quiet_wall = {key: median(r["wall_s"] for r in records if (key[0], r["repeat"]) in bounded)
                  for key, records in stage.items() if any((key[0], r["repeat"]) in bounded for r in records)}
    quiet_comparisons = {}
    for arm in LEARNED:
        for reference in REFERENCES:
            ratios = [quiet_wall[k, reference] / quiet_wall[k, arm] for k in MEASURED
                      if (k, reference) in quiet_wall and (k, arm) in quiet_wall]
            quiet_comparisons[arm + "/" + reference] = dict(
                conditions=len(ratios), fivefold=sum(x >= 5. for x in ratios),
                min_speed=min(ratios) if ratios else None)
    profile = {
        "runs": sum(len(v) for v in stage.values()), "gpu": time_data["device"],
        "repeats": sorted({r["repeat"] for r in time_data["records"]}),
        "environment": time_data.get("environment", "legacy"),
        "samples_with_another_python_gpu_worker": sum(
            len([p for p in v["active"]["rows"] if "python.exe" in p.casefold()]) > 1
            for v in time_data["samples"]),
        "worst_timing_material_drift": worst,
        "non_equivalent_timing_runs": sum(r["relative_material_drift"] > 1e-3 for r in compare_arr),
        "no_extra_python_at_adjacent_samples": quiet_comparisons,
        "active_samples": time_data["samples"],
    }
    return ({key: median(r["wall_s"] for r in records) for key, records in stage.items()}, profile, changed_fields)


def cost_ledger(records, predictions, output):
    rows = []
    for (key, arm), score in records.items():
        receipt, _ = request_paths(predictions, key, arm, score["backend"])
        result = json.loads(receipt.read_text(encoding="utf-8"))
        c = result["counts"]
        qualification = [r["max_state_relres"] for r in result["audits"]
                         if r.get("qualified") and "max_state_relres" in r]
        rows.append(dict(
            obs_key=key, arm=arm, end_to_end_wall_s=result["wall_s"], core_wall_s=result["core_wall_s"],
            CPU_s=result["CPU_s"], iterations=result["updates"], selected_step=result.get("best_step"),
            physical_train_residual=result["train_res"], FFT_2D=result.get("FFT_2D"),
            LU=c.get("LU", 0), LU_RHS=c.get("LU_RHS", 0), DR_Cholesky=c.get("DR_Cholesky", 0),
            DR_dense_G_RHS=c.get("DR_dense_G_RHS", 0), original_audits=c.get("physical_audits", 0),
            original_forward_RHS=c.get("physical_forward_RHS", 0), original_adjoint_RHS=c.get("physical_adjoint_RHS", 0),
            max_qualified_state_relres=max(qualification) if qualification else None,
        ))
    write_rows(output / "cost_ledger.csv", rows)


def measured_cross(records, timings, timed_accuracy, candidate, reference):
    table, grouped = [], defaultdict(list)
    for experiment, ids in COMBOS.items():
        for k in ids:
            c, b = records[k, candidate], records[k, reference]
            metric = RECIPROCAL_KEY if k in FRESNEL_2005_IDS else SOURCE_KEY
            cs, bs = (timed_accuracy[k, a, metric] for a in (candidate, reference))
            crow = dict(obs_key=k, experiment=experiment, material=c["material_unit"],
                        new_arm=candidate, long_arm=reference, held_source_candidate=cs,
                        held_source_long=bs, held_source_difference=cs-bs,
                        held_source_direct_candidate=float(c[SOURCE_KEY]), held_source_direct_long=float(b[SOURCE_KEY]))
            receiver = None
            if k not in FRESNEL_2005_IDS:
                cr, br = (timed_accuracy[k, a, RECEIVER_KEY] for a in (candidate, reference))
                receiver = cr - br
                crow.update(held_receiver_candidate=cr, held_receiver_long=br, held_receiver_difference=receiver)
            speed = timings[k, reference] / timings[k, candidate]
            crow.update(
                candidate_wall_s=timings[k, candidate], long_wall_s=timings[k, reference],
                speed_ratio=speed, source_ok=cs <= bs + EPS,
                receiver_ok=(receiver is None or receiver <= EPS),
                both_available_axes_ok=(cs <= bs + EPS and (receiver is None or receiver <= EPS)))
            crow["quality_and_5x"] = crow["both_available_axes_ok"] and speed >= 5.
            table.append(crow)
            grouped[experiment].append(crow)

    def summary(rows):
        units = defaultdict(list)
        for row in rows:
            units[row["material"]].append(row)
        receive_units = {k: [r for r in v if "held_receiver_difference" in r] for k, v in units.items()}
        receive_units = [r for r in receive_units.values() if r]
        return dict(
            specimens=len(units), observations=len(rows),
            source_macro_difference=mean(mean(r["held_source_difference"] for r in unit) for unit in units.values()),
            receiver_macro_difference=mean(mean(r["held_receiver_difference"] for r in unit)
                                           for unit in receive_units) if receive_units else None,
            source_wins_or_ties=sum(row["source_ok"] for row in rows),
            receiver_axis_available=sum("held_receiver_difference" in row for row in rows),
            receiver_wins_or_ties=sum(row["receiver_ok"] and "held_receiver_difference" in row for row in rows),
            quality=sum(row["both_available_axes_ok"] for row in rows),
            fivefold=sum(row["speed_ratio"] >= 5. for row in rows),
            quality_and_5x=sum(row["quality_and_5x"] for row in rows),
            speed_min=min(row["speed_ratio"] for row in rows), speed_median=median(row["speed_ratio"] for row in rows),
            speed_max=max(row["speed_ratio"] for row in rows),
        )

    return summary(table) | {"groups": {name: summary(rows) for name, rows in grouped.items()}}, table


def run(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    wanted = {r["obs_key"] for r in manifest["observations"]}
    source = csv_rows(args.scores)
    records = {(r["obs_key"], r["arm"]): r for r in source}
    if len(source) != len(records) or set(records) != {(k, a) for k in wanted for a in METHODS}:
        raise ValueError("Every frozen observation and method must be scored once")
    grid = csv_rows(args.grid)
    if len(grid) != 16 * 2 * len(METHODS):
        raise ValueError("Paired cross-grid cohort is incomplete")
    timings, profile, timed_accuracy = comparable_times(args.timing, args.out, args.predictions, records)
    prior = json.loads((TAP_ROOT / "results/repair06_stage1_gate.json").read_text(encoding="utf-8"))
    reference_thresholds = {r["obs_key"]: (r["threshold"], r["obs_key"] in AUSTRIA_IDS[:2])
                            for r in prior["austria"]}
    summary, gates, measured_detail, detail_rows, grid_lines = {}, {}, [], [], []
    for arm in METHODS:
        native = objects(records, NATIVE, arm)
        a_rows = {key: {axis: float(records[key, arm][axis]) for axis in MATERIAL} for key in AUSTRIA_IDS}
        passed = [k for k, a in a_rows.items() if
                  a["rel_l2"] < reference_thresholds[k][0] or
                  (not reference_thresholds[k][1] and a["rel_l2"] <= reference_thresholds[k][0])]
        summary[arm] = dict(native=material_summary(native), austria=material_summary(a_rows),
                            austria_gate_count=len(passed), austria_gate_ids=passed,
                            arrays={name: material_summary(objects(records, ids, arm)) for name, ids in ARRAYS.items()},
                            times={name: median(timings[k, arm] for k in ids) if arm in METHODS[:5] else None
                                   for name, ids in COMBOS.items()})
        for name, ids in COMBOS.items():
            archive = ids == FRESNEL_2005_IDS
            summary[arm][name] = dict(
                source=median(float(records[k, arm][RECIPROCAL_KEY if archive else SOURCE_KEY]) for k in ids),
                source_direct=median(float(records[k, arm][SOURCE_KEY]) for k in ids),
                receiver=None if archive else median(float(records[k, arm][RECEIVER_KEY]) for k in ids))
    for arm in LEARNED:
        gates[arm] = {}
        for base in REFERENCES:
            nat = paired_material(objects(records, NATIVE, arm), objects(records, NATIVE, base))
            a, b = summary[arm], summary[base]
            austria = dict(l2_delta=a["austria"]["rel_l2"]-b["austria"]["rel_l2"],
                           bg_delta=a["austria"]["bg_l2"]-b["austria"]["bg_l2"],
                           lost=list(set(b["austria_gate_ids"])-set(a["austria_gate_ids"])))
            austria["go"] = austria["l2_delta"] < -EPS and austria["bg_delta"] < -EPS and not austria["lost"]
            arrays = {}
            for name, ids in ARRAYS.items():
                measured = paired_material(objects(records, ids, arm), objects(records, ids, base))
                safe = a["arrays"][name]["runaway"] == 0
                arrays[name] = measured | dict(safe=safe, ok=safe and
                    measured["rel_l2"]["delta"] <= EPS and measured["bg_l2"]["delta"] <= EPS)
            canonical = [m for k, m in arrays.items() if k != "ls_arc_10x20"]
            passed_arrays = all(m["ok"] for m in canonical) and mean(m["rel_l2"]["delta"] for m in canonical) < -EPS
            grid_stats = {}
            for side in (24, 36):
                by_method = {}
                for method in (arm, base):
                    selected = [r for r in grid if r["arm"] == method and int(r["inverse_side"]) == side]
                    by_method[method] = {r["material_unit"]: {k: float(r[k]) for k in MATERIAL} for r in selected}
                change = paired_material(by_method[arm], by_method[base])
                change["ok"] = change["rel_l2"]["delta"] <= EPS and change["bg_l2"]["delta"] <= EPS
                grid_stats[str(side)] = change
                grid_lines.append(dict(arm=arm, reference=base, side=side,
                    relative_l2_change=change["rel_l2"]["delta"], background_change=change["bg_l2"]["delta"],
                    hq_diff=change["hq_delta"]))
            real, rows = measured_cross(records, timings, timed_accuracy, arm, base)
            measured_detail.extend(rows)
            passed_real = real["quality_and_5x"] == len(MEASURED)
            gates[arm][base] = dict(native=nat, austria=austria, arrays=arrays, arrays_go=passed_arrays,
                grid=grid_stats, grid_go=all(g["ok"] for g in grid_stats.values()), measured=real,
                measured_go=passed_real)
            for key in wanted:
                candidate = records[key, arm]
                if key not in MEASURED:
                    reference = records[key, base]
                    detail_rows.append(dict(obs_key=key, arm=arm, reference=base, **{
                        axis+"_difference": float(candidate[axis])-float(reference[axis]) for axis in MATERIAL
                    }))
    decisions = {}
    for arm, stats in gates.items():
        decisions[arm] = "Go" if all(
            r["native"]["go"] and r["austria"]["go"] and r["arrays_go"] and r["grid_go"] and r["measured_go"]
            for r in stats.values()) else "No-Go"
    args.out.mkdir(parents=True, exist_ok=True)
    dump_json(args.out / "gate_summary.json", dict(summary=summary, comparisons=gates, verdict=decisions,
                         observations=len(wanted), scores=len(records), timing=profile))
    write_rows(args.out / "fresnel_pairwise.csv", measured_detail)
    write_rows(args.out / "synthetic_pairwise.csv", sorted(detail_rows, key=lambda r:(r["obs_key"],r["arm"],r["reference"])))
    write_rows(args.out / "grid_pairwise.csv", grid_lines)
    cost_ledger(records, args.predictions, args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("PUBLIC_MANIFEST.json"))
    p.add_argument("--scores", type=Path, default=Path("offline/scores.csv"))
    p.add_argument("--grid", type=Path, default=Path("offline/grid_scores.csv"))
    p.add_argument("--timing", type=Path, default=Path("offline/time_fresnel.json"))
    p.add_argument("--predictions", type=Path, default=Path("predictions_cuda"))
    p.add_argument("--out", type=Path, default=Path("offline"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
