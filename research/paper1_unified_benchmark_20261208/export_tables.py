"""Assemble the case-indexed master results and the submission table fragments."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from reference_inventory import HERE, OUT, ROOT


RF_NAME = {
    "oracle":"Known RF network, equal VNA time",
    "known_rf_matched":"Known RF network, identical science waves",
    "stale_solt":"Stale offline SOLT",
    "per_port_refresh":"Per-port refresh",
    "shared_m_seven":"Seven-state shared-map plug-in",
    "native_five":"Native 5+1 fixed GLS",
    "four_0p5":"Resistive 4+1, 0.5% load tolerance",
    "four_1p0":"Resistive 4+1, 1% load tolerance",
    "shallow":"Upstream series",
    "shallow_profile":"Upstream series with fitted shunt",
    "deep_plain":"Deep series, no compensation",
    "deep_fixed":"Deep series, fixed protection",
    "deep_adaptive":"Deep series, two-step compensation",
    "immediate_joint":"Immediate joint RF fit",
    "fisher_joint":"Fisher-constrained RF fit",
}
MODEL_NAME = {"full":"Full Port–Maxwell", "point":"Coupled point dipoles",
              "drop_feedback":"No port feedback", "drop_long":"No direct longitudinal term",
              "drop_cross":"No cross-polarized increment"}
METHOD_NAME = {"dbim":"DBIM–GN/LM", "tsom":"Port-TSOM", "fft_tsom":"Port-FFT-TSOM",
               "shifted":"Shifted-state"}
COLS = ("study", "physics", "regime", "mother", "calibration", "model", "solver", "status", "stop",
        "rel_l2", "inside_rel_l2", "outside_rms", "iou", "h1_sigma", "h2_sigma", "h1_rms", "h2_rms",
        "h1_of_signal", "h2_of_signal", "h1_reference_step_sigma", "h2_reference_step_sigma",
        "h1_native_sigma", "h2_native_sigma", "h1_native_step_sigma", "h2_native_step_sigma",
        "both_wave_pass", "fit_limit_s", "last_candidate_s", "fit_wall_s", "fit_cpu_s", "setup_s",
        "calibration_s", "score_wall_s", "current_vna_time_s", "source_observation", "candidate",
        "score_arrays", "parent_observations")


def numeric(value):
    return value if value is not None and value != "" else None


def vector_rows(predictions, scores, required):
    design = json.loads((predictions/"design.json").read_text())
    parents = defaultdict(list)
    with (OUT/"reference_inventory.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            parents[record["mother"]].append(record["observation"])
    rows, pending = [], []
    for job in design["jobs"]:
        case, regime, front, model, method = job
        key = "__".join(job)
        metadata = predictions/f"{key}.json"
        post = scores/f"{key}.json"
        if not metadata.is_file() or not post.is_file():
            pending.append(dict(mother=case, regime=regime, calibration=front, model=model, method=method,
                                fit_exists=metadata.is_file(), score_exists=post.is_file()))
            continue
        pre = json.loads(metadata.read_text())
        item = json.loads(post.read_text())
        status = item["scoring_status"]
        if "metrics" in item:
            if (item["grid"] != (design["fit_grid_2d"] if case.startswith("TEWB") else design["fit_grid_3d"])
                    or pre["budget_s"] != design["wall_budget_s"]
                    or pre["iteration_limit"] != design["max_trials"]
                    or not (0 <= pre["paid_candidate_s"] <= pre["budget_s"])
                    or not post.with_suffix(".npz").is_file()):
                raise ValueError(f"Fit/score budget or artifact mismatch for {key}")
            if not item["refined_reference"]:
                status = "held-wave replay above refinement tolerance"
        if status == "scored" and not item.get("candidate"):
            raise ValueError(f"Score missing sealed candidate path for {key}")
        m = item.get("metrics", {})
        h1, h2 = m.get("H1", {}), m.get("H2", {})
        h1_native, h2_native = m.get("H1_native", h1), m.get("H2_native", h2)
        rows.append(dict(study="Matched vector campaign", physics="TE" if case.startswith("TEWB") else "3D",
                         regime=regime, mother=case, calibration=front, model=model, solver=method,
                         status=status, stop=pre["stop"], rel_l2=m.get("rel_l2"), inside_rel_l2=m.get("inside_rel_l2"),
                         outside_rms=m.get("outside_rms"), iou=m.get("iou"),
                         h1_sigma=h1.get("sigma"), h2_sigma=h2.get("sigma"), h1_rms=h1.get("rms"), h2_rms=h2.get("rms"),
                         h1_of_signal=h1.get("bias_over_signal"), h2_of_signal=h2.get("bias_over_signal"),
                         h1_reference_step_sigma=h1.get("refinement_sigma"), h2_reference_step_sigma=h2.get("refinement_sigma"),
                         h1_native_sigma=h1_native.get("sigma"), h2_native_sigma=h2_native.get("sigma"),
                         h1_native_step_sigma=h1_native.get("refinement_sigma"),
                         h2_native_step_sigma=h2_native.get("refinement_sigma"),
                         both_wave_pass=item.get("passes_both_wave_tests"), fit_limit_s=pre["budget_s"],
                         last_candidate_s=pre.get("paid_candidate_s"), fit_wall_s=pre["wall_s"],
                         fit_cpu_s=pre.get("cpu_s"), setup_s=pre["setup_wall_s"],
                         calibration_s=pre.get("fixed_calibration_wall_s"), score_wall_s=item.get("scoring_wall_s"),
                         current_vna_time_s=48., source_observation=f"{case}__{regime}",
                         candidate=item["candidate"],
                         score_arrays=str(post.with_suffix(".npz").relative_to(ROOT)) if "metrics" in item else None,
                         parent_observations=";".join(parents[case])))
    if pending and required:
        raise ValueError(f"Missing {len(pending)} of {len(design['jobs'])} declared vector fit/score pairs.")
    return rows, pending


def tm_rows(directory, classical, required):
    name = "classic" if classical else "strong"
    store = directory/"scores"/name/"metrics.json"
    if not store.is_file():
        if required:
            raise FileNotFoundError(store)
        return []
    rows = json.loads(store.read_text())
    want = 32 if classical else 40
    if required and len(rows) != want:
        raise ValueError(f"Incomplete TM {name} results ({len(rows)}/{want})")
    result = []
    for row in rows:
        case = row["mother"]
        if row.get("paid_candidate_s") is not None and float(row["paid_candidate_s"]) > float(row["budget_s"]):
            raise ValueError(f"Unpaid selected TM candidate {case}")
        result.append(dict(study="Matched scalar TM replay", physics="TM", regime="Classic" if classical else "Strong",
                           mother=case, calibration="known_rf_matched" if row["calibration"] == "oracle" else row["calibration"],
                           model="full", solver=row["method"], status="scored" if "material_rel_l2" in row else row["status"],
                           stop=row["stop"], rel_l2=row.get("material_rel_l2"), inside_rel_l2=row.get("material_inside_rel_l2"),
                           outside_rms=row.get("material_background_rms"), iou=row.get("iou"), h1_sigma=row.get("h1_sigma"),
                           h2_sigma=row.get("h2_sigma"), h1_rms=row.get("h1_rms"), h2_rms=row.get("h2_rms"),
                           h1_native_sigma=row.get("h1_native_sigma"), h2_native_sigma=row.get("h2_native_sigma"),
                           h1_of_signal=row.get("h1_rel"), h2_of_signal=row.get("h2_rel"), fit_limit_s=row["budget_s"],
                           last_candidate_s=row.get("paid_candidate_s"), fit_wall_s=row["wall_s"], fit_cpu_s=row.get("cpu_s"),
                           setup_s=row["setup_wall_s"], calibration_s=row.get("fixed_calibration_wall_s"),
                           source_observation="paper1_tm_masked__"+row["source_observation"],
                           parent_observations=row["source_observation"], candidate=row.get("candidate"),
                           score_arrays=row.get("score_arrays"),
                           score_wall_s=row.get("offline_wall_seconds")))
    return result


def export_csv(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLS)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = defaultdict(list)
    for item in rows:
        key = (item["physics"], item["regime"], item["calibration"], item["model"], item["solver"])
        groups[key].append(item)
    derived = []
    for k, items in groups.items():
        if len(set(row["mother"] for row in items)) != len(items):
            raise ValueError(f"A mother occurs twice within the same comparison: {k}")
        completed_field = [x for x in items if x.get("rel_l2") is not None]
        certified_wave = [x for x in items if x["status"] == "scored"]
        cols = ("rel_l2", "inside_rel_l2", "outside_rms", "iou", "h1_sigma", "h2_sigma", "fit_wall_s")
        med = {}
        for col in cols:
            relevant = certified_wave if col.startswith(("h1", "h2")) else completed_field
            values = [float(x[col]) for x in relevant if numeric(x.get(col)) is not None]
            med[col] = median(values) if values else None
        count = (len(items), len(completed_field), len(certified_wave),
                 sum(x.get("both_wave_pass") is True for x in items) if k[0] in ("TE", "3D") else None)
        derived.append((k, count, med))
    return derived


def pretty(value):
    return f"{value:.3g}" if value is not None else "—"


def labels(key):
    domain, regime, front, model, method = key
    method_text = METHOD_NAME[method]
    if model != "full":
        method_text += f", {MODEL_NAME[model]}"
    return domain, regime, RF_NAME[front], method_text


def markdown(file, groups, count, pending):
    rows = ["# 统一成像结果", "", f"结果表收录 {count} 条实验记录，逐件 CSV 保留母材料与观测编号。",
            "", "H1 是未参与拟合的 VNA 端口组，H2 是未参与拟合的频率。TE 与 3D 只在留出交叉极化通道评分，以完整 Maxwell 模型和独立参考仪器重解各方法的材料。TM 使用原有留出频率与本轮屏蔽的当前端口。", "",
            "材料列取已有候选的中位数。TE 与三维的波列取重解网格已收敛的母材料中位数。TM 的波列来自原参考分辨率下的独立重放。直接成对比较使用两侧都有相应指标的同一批母材料。"]
    if pending:
        rows.extend([f"本次导出时还有 {pending} 条计划内反演或评分未完成。", ""])
    rows.extend(["", "| 场景 | RF 标定 | 后端或模型 | 实验/有材料/可计波分/两波通过 | 材料 Rel-L2 | 目标内 Rel-L2 | 背景 RMS | IoU | H1 / σ | H2 / σ | 反演 s |",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for key, count, med in groups:
        domain, regime, front, method = labels(key)
        row = [f"{domain} {regime}", front, method, "/".join(map(pretty, count)), *map(pretty, med.values())]
        rows.append("| " + " | ".join(row) + " |")
    file.write_text("\n".join(rows)+"\n")


def sanitize_tex(text):
    return text.replace("%",r"\%").replace("–", "--").replace("—", "--")


def latex(file, groups):
    body = [r"% Requires array and booktabs. H1/H2 are normalized complex RMS in the common physical model."]
    partitions = defaultdict(list)
    for group in groups:
        partitions[group[0][:2]].append(group)
    for (domain, regime), subset in partitions.items():
        order = sorted(subset, key=lambda x:(x[0][3] != "full", x[0][4] != "dbim",
                                             list(RF_NAME).index(x[0][2]), list(METHOD_NAME).index(x[0][4])))
        for offset in range(0, len(order), 15):
            part = order[offset:offset+15]
            suffix = str(1+offset//15)
            scenario = {"R1":"Weak coupling", "R2":"Coupled shared drift", "R3":"Target-period drift and shunt jump",
                        "Classic":"reference materials", "Strong":"nonlinear specimens"}[regime]
            scoring = ("Wave scores use the reference instrument and cross-polarized readout. Counts give experiments, materials, "
                       "qualified wave replays, and joint noise passes." if domain != "TM" else
                       "Wave scores use disjoint ports and the original independent frequency reference. Counts give experiments, "
                       "materials, and completed wave replays. Joint noise passes are reported for the vector tests.")
            body.extend((r"\begin{table*}[t]", r"\centering", r"\footnotesize",
                         rf"\caption{{{domain}, {scenario}. Entries are independent-material medians. H1/H2 denote held ports and frequency. {scoring}}}",
                         rf"\label{{tab:matched-{domain.lower()}-{regime.lower()}-{suffix}}}",
                         r"\setlength{\tabcolsep}{2.8pt}",
                         r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.45in}>{\raggedright\arraybackslash}p{1.3in}rrrrrrrr@{}}",
                         r"\toprule",
                         r"RF estimate & Backend or field & Counts & Rel-$L_2$ & Inside & Outside & IoU & H1/$\sigma$ & H2/$\sigma$ & Fit (s) \\",
                         r"\midrule"))
            for key, count, scores in part:
                _, _, front, method = labels(key)
                row = [front, method, "/".join(map(pretty, count)), *map(pretty, scores.values())]
                body.append(" & ".join(map(sanitize_tex, row)) + r" \\")
            body.extend((r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""))
    file.write_text("\n".join(body)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=OUT/"predictions")
    p.add_argument("--scores", type=Path, default=OUT/"scores")
    p.add_argument("--tm", type=Path, default=OUT/"backends/tm")
    p.add_argument("--out", type=Path, default=HERE/"tables")
    p.add_argument("--progress", action="store_true")
    a = p.parse_args()
    a.predictions = a.predictions.resolve()
    a.scores = a.scores.resolve()
    a.tm = a.tm.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, pending = vector_rows(a.predictions, a.scores, not a.progress)
    for classical in (True, False):
        rows.extend(tm_rows(a.tm, classical, not a.progress))
    if not rows:
        print(f"No scored results yet. {len(pending)} vector comparisons are still waiting.")
        return
    groups = summarize(rows)
    prefix = a.out/"UNIFIED_MAIN_TABLE"
    export_csv(prefix.with_suffix(".csv"), rows)
    markdown(prefix.with_suffix(".md"), groups, len(rows), len(pending))
    latex(prefix.with_suffix(".tex"), groups)
    print(f"{len(rows)} rows, {len(groups)} comparison groups, {len(pending)} outstanding vector cases")


if __name__ == "__main__":
    main()
