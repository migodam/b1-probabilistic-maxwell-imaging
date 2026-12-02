"""Join sealed scores, record decision criteria, and total the CPU study ledger."""

import csv
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
GATE1 = ROOT / "gate1"
PART2 = GATE1 / "part2"
CLASSICAL = ("dbim_tv", "soft_cie", "hard_cie")
FIELDS = ("relative_l2", "train", "source_only", "receiver_only", "double")


def load(path):
    return json.loads(path.read_text())


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def value(record, key):
    return float(record[key]) if record.get(key) else None


def verified_scores():
    file_a = GATE1 / "scoring" / "metrics.csv"
    file_b = PART2 / "scoring" / "metrics.csv"
    records = csv_rows(file_a) + csv_rows(file_b)
    indices = {}
    for row in records:
        if row["band"] == "pooled" and row["endpoint"] == "selected":
            indices.setdefault(row["case"], {})[row["arm"]] = row
    return indices


def compare(by_case, config):
    rows = []
    for case, meta in config.items():
        entries = by_case.get(case, {})
        valid = {arm: row for arm, row in entries.items() if row["audit_check"] == "verified"}
        classical = {arm: row for arm, row in valid.items() if arm in CLASSICAL}
        fields = {}
        gains = {}
        flow, rytov = valid.get("phase_flow", {}), valid.get("rytov_unwrapped", {})
        for field in FIELDS:
            baseline = min(((value(row, field), arm) for arm, row in classical.items()
                            if value(row, field) is not None), default=(None, None))
            measured = value(flow, field)
            fields[field] = {"classical": baseline[0], "classical_arm": baseline[1],
                             "rytov": value(rytov, field), "phase_flow": measured}
            gains[field] = baseline[0] - measured if baseline[0] is not None and measured is not None else None
        group = meta["group"]
        official = meta["phaseflow_qualification"] == "qualified"
        joined = all(arm in valid for arm in (*CLASSICAL, "phase_flow"))
        negative = "_null__" in case
        form = dict(id=case, group=group, cluster=meta["cluster"],
                    phaseflow_qualification=meta["phaseflow_qualification"],
                    deadline=meta["wall_cap_s"], verified_arms=sorted(valid),
                    fields=fields, absolute_reductions=gains,
                    flow_inner_rms=value(flow, "inside_rms"), flow_background_rms=value(flow, "background_rms"),
                    flow_feature_retention=value(flow, "feature_retention"),
                    flow_negative_to_positive=value(flow, "negative_to_positive"),
                    flow_cavity_fill=value(flow, "cavity_fill"))
        if official and joined and not negative:
            keys = ("source_only", "receiver_only", "double") if group == "fresnel" else ("relative_l2", "double")
            passes = all(gains[k] is not None and fields[k]["classical"] > 0
                         and gains[k] >= .10 * fields[k]["classical"] for k in keys)
            form.update(pass_relative_10pct=passes, material_available=group != "fresnel",
                        pass_parent_absolute_floor=passes and all(
                            gains[k] >= (.05 if k == "relative_l2" else .02) for k in keys))
        if negative and official:
            negative_amplitude = form["flow_negative_to_positive"]
            form["pass_null_guard"] = negative_amplitude is not None and negative_amplitude < .25
        rows.append(form)
    return rows


def render_cases(rows, qualified_groups):
    labels = {
        "basin": "认证闭壳与 Austria",
        "weak": "弱目标阳性与阴性",
        "fresnel": "Institut Fresnel 实测",
        "multiring": "Part 2 的 6λ／96² 双频跳频",
    }
    text = [
        "# Gate-1 逐案复场与材料误差",
        "数值三元组依次为经典三臂逐指标最小误差／直接 Rytov／Phase-Flow。经典最优臂可随指标变化。所有读数来自付费原频候选的独立回代。双未见同时留出发射和接收。每个配对频段、孔径和损耗律沿用其母对象。",
        f"达到材料与双未见端口同时改善至少 10% 的独立组数为 **{len(qualified_groups)}**。"
    ]
    tags = {"qualified": "合格", "diagnostic": "上界诊断",
            "zero_neighbor_edges": "零边诊断", "not_eligible": "上界未过"}
    for group, label in labels.items():
        text.extend(["", "## " + label, "",
            "|观测|状态|材料 L2|训练复场|未见源|未见收|双未见|",
            "|---|---|---:|---:|---:|---:|---:|"])
        for row in rows:
            if row["group"] != group:
                continue
            ident = row["id"]
            figure_dir = "gate1/part2/scoring/figures" if group == "multiring" else "gate1/scoring/figures"
            image = ROOT / figure_dir / f"{ident}.png"
            ident_cell = f"[{ident}]({figure_dir}/{ident}.png)" if image.is_file() else ident
            status = tags.get(row["phaseflow_qualification"], row["phaseflow_qualification"])
            fmt = lambda x: f"{x:.3f}" if x is not None else "—"
            values = [" / ".join(fmt(row["fields"][f][a]) for a in ("classical", "rytov", "phase_flow"))
                      for f in FIELDS]
            if group == "fresnel":
                values[0] = "实测"
            text.append("|" + "|".join((ident_cell, status, *values)) + "|")
    text.extend(["", "[四个判据的程序表](GATE1_COMPARISON.json) · "
        "[既有视图逐频与区域](gate1/scoring/metrics.csv) · "
        "[Part 2 逐频与区域](gate1/part2/scoring/metrics.csv) · "
        "[留出定义与复现](REPRODUCE_ZH.md)"])
    (ROOT / "GATE1_CASES_ZH.md").write_text("\n\n".join(text[:3]) + "\n" +
                                          "\n".join(text[3:]) + "\n")


def receipt_cost(path):
    receipts = [load(file) for file in path.glob("*/*.json")]
    audit_receipts = [(r, r.get("selected_wall_s")) for r in receipts]
    return dict(runs=len(receipts),
        configured_wall_s=sum(r["budget_s"] for r in receipts),
        paid_wall_s=sum(r["elapsed_wall_s"] for r in receipts),
        paid_cpu_s=sum(r["elapsed_cpu_s"] for r in receipts),
        max_overshoot_s=max((max(0., r["elapsed_wall_s"]-r["budget_s"]) for r in receipts), default=0.),
        original_paid_candidates=sum(r["paid_candidates"] for r in receipts),
        terminal_stop_counts=dict(Counter(r["stop"] for r in receipts)),
        selected_on_time=sum(t is not None and t <= r["budget_s"] for r, t in audit_receipts),
        counts=dict(sum((Counter(r["counts"]) for r in receipts), Counter())))


def basin_cost(summary):
    cells = []
    for label in ("slab", "cylinder"):
        for name in ("200ms", "900ms"):
            completed = summary[label][name]
            raw = load(ROOT / "basin" / label / name / "costs.json")
            cells.append(dict(specimen=label, cap=raw["cap"], setup=raw["setup"],
                 step_cap=raw["step_cap"], arms=completed["arm"], score=completed["scoring_cost"],
                 max_overshoot_s=max(max(0., r["wall"]-raw["cap"]) for r in raw["rows"])))
    return dict(scans=sum(m["runs"] for c in cells for m in c["arms"].values()),
        timed_wall_s=sum(m["wall_s"] for c in cells for m in c["arms"].values()),
        timed_cpu_s=sum(m["cpu_s"] for c in cells for m in c["arms"].values()),
        cells=cells, figures={label: summary[label].get("figure_cost") for label in ("slab","cylinder")})


def legacy_offline_cost():
    elapsed = dict(wall_s=0., cpu_s=0., distinct_endpoints=0)
    arms = {}
    for row in csv_rows(GATE1 / "scoring" / "metrics.csv"):
        if row["band"] == "pooled" and row["replay"] == "resolved":
            arms.setdefault((row["case"], row["arm"]), {})[row["endpoint"]] = row
    for (case, arm), endpoints in arms.items():
        with np.load(GATE1 / "runs" / case / f"{arm}.npz", allow_pickle=False) as saved:
            same_endpoint = np.array_equal(saved["raw_m"], saved["selected_m"])
        for name, row in endpoints.items():
            if name == "raw" and same_endpoint and "selected" in endpoints:
                continue
            elapsed["wall_s"] += float(row["replay_wall_s"])
            elapsed["cpu_s"] += float(row["replay_cpu_s"])
            elapsed["distinct_endpoints"] += 1
    return elapsed | {"scope": "replay timings only; plotting, setup and writing are separate"}


def write_ledger(basin_summary):
    previews = []
    for path in (PART2 / "runs_pre_fix_receipt").glob("*/*.npz"):
        with np.load(path, allow_pickle=False) as f:
            clock = f["paid_wall"]
            previews.append(dict(case=path.parent.name, arm=path.stem, receipt="interrupted_during_json",
                                 paid_candidates=len(clock), last_audit_wall_s=float(clock.max(initial=0))))
    g1_comparisons = load(GATE1 / "scoring" / "gate1_comparisons.json")
    group_a = receipt_cost(GATE1 / "runs")
    group_b = receipt_cost(PART2 / "runs")
    upper = [load(p) for p in sorted(PART2.glob("*_upper.json"))]
    gradient = load(ROOT / "gradient_check_results.json")
    neon = []
    for path in sorted(ROOT.glob("neon-*/receipt.json")):
        row = load(path)
        neon.append(dict(run=path.parent.name, verified=row["verified_response"],
                         wall_seconds=row["wall_seconds"], recorded_tools=row["tool_names_with_recorded_activity"]))
    phases = {}
    for path in sorted((PART2 / "runs").glob("*/phase_flow.json")):
        row = load(path)
        n = row["counts"]
        phases[path.parent.name] = dict(phase_updates=n.get("transformed_updates", 0),
               original_updates=n.get("inverse_updates", 0)-n.get("transformed_updates", 0),
               transformed_stop=row["transformed_stop"], final_stop=row["stop"], record=row["elapsed_wall_s"],
               cpu=row["elapsed_cpu_s"])
    shadow = load(GATE1 / "observed_shadow.json")
    recovery = PART2 / "scoring" / "recovery_cost.json"
    independent = {key: load(ROOT / name)["cost_seconds"] for key, name in (
        ("gate0", "astra_check_gate0.json"), ("gate1", "astra_check_gate1.json"))}
    astra_part2 = ROOT / "astra_check_part2.json"
    if astra_part2.is_file():
        recorded = load(astra_part2)
        independent["part2"] = recorded.get("cost_seconds", recorded.get("timing"))
    ledger = dict(accounting="durations sum per arm; simultaneous lanes overlap elapsed calendar time",
        to_gate2="see ASTRA_VERDICT_ZH.md",
        hardware=dict(platform=platform.platform(), python=platform.python_version(),
                      numpy=np.__version__, gpu_used=False, mac_cpu_only=True, blas_threads_per_worker=1,
                      maximum_part2_workers=4),
        gate0=basin_cost(basin_summary),
        gradient_suite=dict(wall_s=gradient["elapsed_wall_s"], cpu_s=gradient["elapsed_cpu_s"],
                            astra=load(ROOT / "astra_check_phaseflow.json")["runtime"]),
        eta_sensitivity=load(ROOT / "basin" / "diagnostic" / "summary.json"),
        gate1=dict(official_and_diagnostic=group_a, breakdown=g1_comparisons["arm_costs"],
                   part2_joint_upper=upper, part2_official=group_b, part2_stages=phases,
                   part2_offline=load(PART2 / "scoring" / "cost.json"),
                   part2_offline_recovery=load(recovery) if recovery.is_file() else None,
                   legacy_offline=legacy_offline_cost(),
                   previews=load(GATE1 / "preserved_previews_cost.json"),
                   part2_unsealed_previews=previews,
                   part2_unsealed_cost_scope="last certified audit clock is a lower bound, CPU totals unavailable"),
        observation_depth_readout=dict(wall_s=shadow["wall_s"], cpu_s=shadow["cpu_s"]),
        independent_replay=independent, independent_review_neon=neon)
    dump(ROOT / "COST_LEDGER.json", ledger)


def main():
    config = load(GATE1 / "input_audit.json")["cases"]
    part2 = load(PART2 / "online_eligibility.json")
    for ident, info in part2.items():
        config[ident]["phaseflow_qualification"] = "qualified" if info["qualified"] else "not_eligible"
    rows = compare(verified_scores(), config)
    groups = sorted({row["group"] for row in rows if row.get("material_available")
                     and row.get("pass_relative_10pct")})
    basin = load(ROOT / "basin" / "SUMMARY.json")
    nulls = {row["id"]: row["pass_null_guard"] for row in rows if "pass_null_guard" in row}
    result = dict(cases=rows, material_and_double_groups=groups, null_guards=nulls,
                  gate0_effect_gate_pass=basin["effect_gate_pass"],
                  gate2=bool(basin["effect_gate_pass"] and len(groups) >= 2 and len(nulls) == 2
                             and all(nulls.values())))
    dump(ROOT / "GATE1_COMPARISON.json", result)
    render_cases(rows, groups)
    write_ledger(basin)
    print(len(rows), "views", "groups", groups, "gate2", result["gate2"])


if __name__ == "__main__":
    main()
