"""Summarize measured paired comparisons and render common-scale Fresnel maps."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

from prepare_fresnel import HERE, SPECIMENS

LABELS = {
    "phaseless_csi": "CSI", "phaseless_dbim": "DBIM", "phaseless_hard_cie": "Hard-CIE",
    "phaseless_som": "SOM", "phaseless_soft_cie": "Soft-Visible CIE",
    "phaseless_soft_cie_amplitude": "Soft-Visible CIE (amplitude)", "coherent_dbim": "Coherent DBIM",
}
PRIMARY = tuple(route for route in LABELS if route != "coherent_dbim")
HOLDS = ("hold_tx", "hold_rx")
FIELD_METRICS = (
    "scatter_raw_complex_nrmse", "scatter_raw_amplitude_nrmse", "scatter_raw_weighted_phase_rms_deg",
    "scatter_blank_gauge_complex_nrmse", "scatter_blank_gauge_weighted_phase_rms_deg",
    "total_raw_complex_nrmse", "total_raw_amplitude_nrmse", "total_raw_weighted_phase_rms_deg",
)


def load_scores(directory):
    with (directory / "fresnel_all_scores.csv").open() as source:
        rows = list(csv.DictReader(source))
    numeric = ("frequency_GHz", "count", "source_count", "receiver_count",
               "independent_state_relative", *FIELD_METRICS)
    for row in rows:
        for key in numeric:
            row[key] = float(row[key])
        for key in ("frequency_used_in_inverse", "anchor_frequency"):
            row[key] = row[key] == "True"
    return rows


def pcts(values):
    return " / ".join(f"{100 * x:.1f}%" for x in values)


def aggregate(rows, metric):
    per_object = {}
    for row in rows:
        per_object.setdefault(row["object_id"], []).append(row[metric])
    return float(np.mean([np.mean(values) for values in per_object.values()]))


def render_material(specimen, scores, figures, vmax, *, full_range=False):
    name, id_ = specimen.member, specimen.identifier
    index = {tuple(p.stem.removeprefix(id_ + "__").split("__")): p
             for p in (scores / "predicted_fields").glob(f"{id_}__*.npz")}
    if not index:
        return
    extent = np.array([-1, 1, -1, 1]) * specimen.width * 50
    fig, axes = plt.subplots(4, len(LABELS), sharex=True, sharey=True, figsize=(16, 8), constrained_layout=True)
    color = PowerNorm(gamma=0.35 if full_range else 0.5, vmin=1, vmax=vmax)
    anchors = (f"{specimen.anchor_ghz}GHz", "2to8GHz_joint")
    row_labels = (f"{specimen.anchor_ghz} GHz total", "2–8 GHz total",
                  f"{specimen.anchor_ghz} GHz scatter", "2–8 GHz scatter")
    for i, label in enumerate(row_labels):
        schedule = anchors[i % 2]
        contract = "total" if i < 2 else "scattered"
        for j, route in enumerate((*PRIMARY, "coherent_dbim")):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(LABELS[route])
            if j == 0:
                ax.set_ylabel(label + "\ny (cm)")
            if i == 3:
                ax.set_xlabel("x (cm)")
            path = index.get((schedule, "coherent" if route == "coherent_dbim" else contract, route))
            if path is None:
                ax.set_facecolor("#efefef")
                continue
            with np.load(path, allow_pickle=False) as data:
                image = ax.imshow(1 + data["chi"], extent=extent, origin="lower",
                                  cmap="magma", norm=color, interpolation="nearest")
    extend = "neither" if full_range else "max"
    fig.colorbar(image, ax=axes, label="Relative permittivity", pad=0.015, extend=extend)
    fig.suptitle(f"Fresnel {specimen.year} · {name} · reconstructed material")
    suffix = "_material_full_range" if full_range else "_material"
    target = figures / f"{name}{suffix}.png"
    temporary = target.with_suffix(".pending")
    fig.savefig(temporary, format="png", dpi=145)
    temporary.replace(target)
    plt.close(fig)


def render_ports(specimen, scores, figures, measured):
    anchor, id_ = specimen.anchor_ghz, specimen.identifier
    titles = ("Recorded", "Single total", "Joint total", "Single scatter", "Joint scatter")
    contracts = ("total", "total", "scattered", "scattered")
    with np.load(measured / "offline" / id_ / f"{anchor:02d}GHz.npz", allow_pickle=False) as raw:
        fields = [raw["scattered"]]
        masks = (raw["hold_tx"], raw["hold_rx"])
        nt, nr = fields[0].shape
    for i, contract in enumerate(contracts):
        schedule = "2to8GHz_joint" if i % 2 else f"{anchor}GHz"
        path = scores / "predicted_fields" / f"{id_}__{schedule}__{contract}__phaseless_soft_cie.npz"
        if not path.is_file():
            return
        with np.load(path, allow_pickle=False) as data:
            fields.append(data[f"{anchor}GHz_scattered"])
    scale = max(float(np.max(abs(part[mask]))) for field in fields for part in (field.real, field.imag)
                for mask in masks)
    fig, axes = plt.subplots(4, len(titles), figsize=(15, 8), sharex=True, sharey=True, constrained_layout=True)
    extent = [-180/nr, 360-180/nr, -180/nt, 360-180/nt]
    for col, (title, field) in enumerate(zip(titles, fields, strict=True)):
        for m, (label, mask) in enumerate(zip(("Unseen Tx", "Unseen Rx"), masks, strict=True)):
            for p, (component, part) in enumerate((("real", field.real), ("imaginary", field.imag))):
                row = m * 2 + p
                ax = axes[row, col]
                ax.set_facecolor("#eef0f2")
                image = ax.imshow(np.ma.masked_where(~mask, part), interpolation="nearest", origin="lower",
                                  cmap="RdBu_r", aspect="auto", vmin=-scale, vmax=scale, extent=extent)
                if row == 0:
                    ax.set_title(title)
                if row == 3:
                    ax.set_xlabel("Receiver azimuth (°)")
                if col == 0:
                    ax.set_ylabel(f"{label}, {component}\nTx azimuth (°)")
    fig.colorbar(image, ax=axes, label="Scattered voltage component", pad=0.015)
    fig.suptitle(f"Fresnel {specimen.year} · {specimen.member} · {anchor} GHz · raw complex scores")
    fig.savefig(figures / f"{specimen.member}_holdout.png", dpi=175)
    plt.close(fig)


def paired(rows, route, contract, metric, joint, anchor_only=True, split=None):
    use = [r for r in rows if r["route"] == route and r["input_arm"] == contract
           and (r["schedule"] == "2to8GHz_joint") == joint and (r["anchor_frequency"] or not anchor_only)]
    return [aggregate([r for r in use if r["split"] == subset], metric) for subset in ((split,) if split else HOLDS)]


def comparison(rows, contract):
    report = [
        f"### {'总场功率' if contract == 'total' else '归档散射场功率'}",
        "",
        "| 路线 | 单频复散射 Tx / Rx | 联合复散射 Tx / Rx | 单频散射幅值 Tx / Rx | 联合散射幅值 Tx / Rx | 联合复总场 Tx / Rx | 联合散射相位 RMS Tx / Rx |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for route in PRIMARY:
        if not any(row["route"] == route for row in rows):
            continue
        values = []
        for joint, metric in ((False, "scatter_raw_complex_nrmse"), (True, "scatter_raw_complex_nrmse"),
                              (False, "scatter_raw_amplitude_nrmse"), (True, "scatter_raw_amplitude_nrmse"),
                              (True, "total_raw_complex_nrmse"), (True, "scatter_raw_weighted_phase_rms_deg")):
            pair = paired(rows, route, contract, metric, joint)
            values.append(" / ".join(f"{x:.1f}°" for x in pair) if metric.endswith("_deg") else pcts(pair))
        report.append("| " + " | ".join([LABELS[route], *values]) + " |")
    return report


def scope_and_results(rows):
    strict = [r for r in rows if r["domain"] == "amplitude_only"]
    key = "scatter_raw_complex_nrmse"
    findings = []
    for label, contract in (("总场功率", "total"), ("散射功率", "scattered")):
        present = [route for route in PRIMARY
                   if all(any(r["route"] == route and r["input_arm"] == contract
                              and r["object_id"] == item.identifier for r in strict) for item in SPECIMENS)]
        if not present:
            continue
        candidates = {route: paired(strict, route, contract, key, True) for route in present}
        winner = min(candidates, key=lambda route: np.mean(candidates[route]))
        single = paired(strict, winner, contract, key, False)
        if contract == "total" and all(
            np.all(np.array(candidates[route]) > np.array(paired(strict, route, contract, key, False)))
            for route in present
        ):
            findings.append(f"总场功率的 {len(present)} 条严格幅值路线中，"
                            "七频联合的未见 Tx 和 Rx 原相位复散射误差均比单频更大。")
        findings.append(f"{label}的联合路线中，{LABELS[winner]} 在此五件的 Tx/Rx 等权平均复散射误差最低，"
                        f"同一路线单频为 {pcts(single)}，七频为 {pcts(candidates[winner])}。")
    counterexample = [r for r in strict if r["object_id"] == "fresnel_2001_dielTM_dec8f"
                      and r["route"] == "phaseless_dbim" and r["input_arm"] == "scattered"
                      and r["schedule"] == "2GHz" and r["anchor_frequency"] and r["split"] in HOLDS]
    if len(counterexample) == len(HOLDS):
        values = [np.mean([r[metric] for r in counterexample]) for metric in (
            "scatter_raw_amplitude_nrmse", "scatter_raw_complex_nrmse", "scatter_blank_gauge_complex_nrmse"
        )]
        findings.append("2001 偏置单圆柱的 2 GHz 散射功率 DBIM 是直接反例。"
                        f"未见 Tx／Rx 等权的散射幅值误差只有 {100*values[0]:.1f}%，"
                        f"绝对相位复散射误差为 {100*values[1]:.1f}%，"
                        f"按独立空场规约后仍为 {100*values[2]:.1f}%。")
    return " ".join(findings)


def cost_table(receipt):
    listing = receipt.get("inverse_costs", [])
    if not listing:
        return []
    report = ["", "### 计算费用", "",
              "| 路线 | 单频 CPU 中位数 | 联合 CPU 中位数 | 单频实际墙钟中位数 | 联合实际墙钟中位数 |",
              "|---|---:|---:|---:|---:|"]
    strict = [row for row in listing if row["domain"] == "amplitude_only"]
    for route in PRIMARY:
        run = [row for row in strict if row["route"] == route]
        if not run:
            continue
        medians = []
        for name in ("runner_cpu_seconds", "runner_wall_seconds"):
            for joint in (False, True):
                values = [row[name] for row in run if (row["schedule"] == "2to8GHz_joint") == joint]
                medians.append(f"{np.median(values):.2f} 秒")
        report.append("| " + " | ".join([LABELS[route], *medians]) + " |")
    cpu = sum(r["runner_cpu_seconds"] for r in listing)
    report.extend(["", f"全部封存反演共 {cpu:.2f} CPU 秒。时钟为共享 Mac 的并发实测，"
                   "包括加载、求解、原波数审计与保存。各路线共用 12 CPU 秒上限，"
                   "迭代上限使部分路线提前停止。数字只能说明给定上限下的结果。"])
    return report


def reference_closure(scores):
    report_file = scores / "FRESNEL_BLANK_REFERENCE_DIAGNOSTIC.json"
    if not report_file.is_file():
        return []
    stats = json.loads(report_file.read_text())["statistics"]
    all_groups = stats["acquired"]["all"]
    body = [
        "", "### 总场参考的独立体检", "",
        "将原档真实复散射放入相同几何前向模型，仅替换总场表达式中的散射项。"
        "相位规约由独立空场预先确定，每个发射源只乘一个单位复数。"
        "用实测总功率减实测空场功率的 L2 作为目标引起的功率变化分母。",
        f"分析覆盖 35 个物体-频率条件。真实散射加几何空场后，物体功率变化的相对误差"
        f"中位数为 {100*all_groups['median']:.1f}%，范围 {100*all_groups['minimum']:.1f}%–"
        f"{100*all_groups['maximum']:.1f}%。若改用总功率 L2 作分母，中位数是 "
        f"{100*all_groups['total_power_relative_median']:.1f}%。在相同规约下改用原始实测复空场，"
        f"最大相对缺陷降到 {all_groups['exact_blank_maximum']:.2e}。"
        "因此几何参考的端口相位缺陷足以妨碍总场功率在本合同下对应真实散射。"
        "这个体检只改变评分诊断中的参考，未用于候选选择。",
        "",
        "| 端口组 | 2001 中位相对缺陷 | 2005 中位相对缺陷 |",
        "|---|---:|---:|",
    ]
    for key, name in (("acquired", "全部原始获取"), ("train", "训练"), ("hold_tx", "未见发射"), ("hold_rx", "未见接收")):
        body.append(f"| {name} | {100*stats[key]['2001']['median']:.1f}% | "
                    f"{100*stats[key]['2005']['median']:.1f}% |")
    body.extend(["", "[各频端口统计](scores/fresnel_blank_reference_closure.csv) · "
                 "[独立诊断回执](scores/FRESNEL_BLANK_REFERENCE_DIAGNOSTIC.json)"])
    return body


def make_report(rows, receipt, scores):
    anchor_rows = [r for r in rows if r["anchor_frequency"]]
    report = [
        "# Fresnel 暗室无相位重放",
        "",
        f"五个已曝光实物配置的 {receipt['scored']} 个封存端点，用原始复数未见发射与未见接收分别评分。"
        "同锚频比较单频和七频联合反演，评价相同实物、频率及端口。实物没有逐像素材料真值。",
        "",
        scope_and_results(rows),
        "",
        "Institut Fresnel 2001 与 2005 的本地官方原件共 16 个七列 .exp 成员。主组使用其中五份实介质 TM 采集。"
        "两期原文规定列 4、5 是有物体总场，列 6、7 是无物体空场。总场功率直接取总场模平方。"
        "散射功率由矢网的原始复场相减后取模平方，实际两次平方律采集缺少该相减所需的交叉项。"
        "严格幅值条件只以空场幅度拟合实数源增益，入射和端口参考相位由几何产生。"
        "2005 原件在不同视角复用同一相对接收角的空场，其源留出是物体读数整列未参与训练。"
        "按真实坐标排除跨组物理互易端口，每个未见集合内同一无序端口对只保留一次。"
        "[Fresnel 2001](https://doi.org/10.1088/0266-5611/17/6/301) · [Fresnel 2005](https://doi.org/10.1088/0266-5611/21/6/S09)",
        "",
        "| 物体原文件 | 单频 | 训练 | 未见源 | 未见接收 |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in SPECIMENS:
        one = [r for r in anchor_rows if r["object_id"] == item.identifier]
        counts = [next(int(r["count"]) for r in one if r["split"] == split) for split in ("train", *HOLDS)]
        report.append(f"| {item.member}.exp | {item.anchor_ghz} GHz | {counts[0]} | {counts[1]} | {counts[2]} |")
    report.extend([
        "",
        "2001 的发射及接收半径为 0.72 和 0.76 m，发射视角间隔 10°，实际每源 49 个接收。"
        "2005 两侧半径均 1.67 m，八源实物的发射间隔 45°，十八源实物间隔 20°，实际每源 241 个接收。"
        "2001 偏置介质圆柱直径约 30 mm，2 GHz 锚点的单圆柱约为 0.20 个自由空间波长。"
        "暗室组同时含尺寸和对比度不同的配置，各自频率属于配对观测。"
        "严格几何空场以每源前向 ±30° 区间作独立幅值标定，留用三分之一的点检查幅值。"
        "逐配置逐频的中位相对误差范围为 9.0%–22.4%，因此相位参考的模型误差可能传入目标预测。",
        "",
        "联合反演以同一实值介电图拟合 2、3、4、5、6、7、8 GHz，各频重解原物理。"
        "表中每格在每件的单频锚点比较，五件等权。复场误差使用原始场的共轭约定，保留绝对相位，"
        "每组以相应实测场 L2 作分母。相位 RMS 使用实测散射功率作权重。"
        "预测振幅严格为零时相位按 180° 计。非零但低于该组实测 RMS 的 10⁻⁸ 倍时仍计入相位，"
        "其对应的实测功率比例在明细中另列。"
        "各经典路线采用本轮共同物理与预算合同的公开实现。"
        "总场的误差分母含入射功率，散射独立预测仍需看单列指标。",
        "",
        *comparison(rows, "total"), "", *comparison(rows, "scattered"), "",
        "### 每件物体的 Soft-Visible CIE 同锚频配对",
        "",
        "| 实物 | 输入 | 单频原相位复散射 Tx / Rx | 联合原相位复散射 Tx / Rx | 联合仅按空场转相位 Tx / Rx |",
        "|---|---|---:|---:|---:|",
    ])
    for item in SPECIMENS:
        isolated = [r for r in rows if r["object_id"] == item.identifier]
        for contract in ("total", "scattered"):
            values = [pcts(paired(isolated, "phaseless_soft_cie", contract, metric, joint))
                      for joint, metric in ((False, "scatter_raw_complex_nrmse"),
                                            (True, "scatter_raw_complex_nrmse"),
                                            (True, "scatter_blank_gauge_complex_nrmse"))]
            report.append(f"| {item.member} | {contract} | " + " | ".join(values) + " |")
    report.extend(["", "### 总场功率拟合的总场幅值读数", "",
                   "| 路线 | 单频总场幅值 Tx / Rx | 联合总场幅值 Tx / Rx |",
                   "|---|---:|---:|"])
    for route in PRIMARY:
        if any(r["route"] == route for r in rows):
            values = [pcts(paired(rows, route, "total", "total_raw_amplitude_nrmse", joint))
                      for joint in (False, True)]
            report.append(f"| {LABELS[route]} | " + " | ".join(values) + " |")
    if any(r["route"] == "coherent_dbim" for r in rows):
        report.extend(["", "### 有相位基线与独立空场相位诊断", "",
                       "| 条件 | 单频锚点原相位复散射 Tx / Rx | 联合锚点原相位复散射 Tx / Rx | 联合空场规约复散射 Tx / Rx |",
                       "|---|---:|---:|---:|"])
        for route, arm in (("coherent_dbim", "coherent"), ("phaseless_soft_cie", "total"),
                           ("phaseless_soft_cie", "scattered"),
                           ("phaseless_soft_cie_amplitude", "total"),
                           ("phaseless_soft_cie_amplitude", "scattered")):
            if not any(r["route"] == route and r["input_arm"] == arm for r in rows):
                continue
            values = [pcts(paired(rows, route, arm, metric, joint)) for joint, metric in
                      ((False, "scatter_raw_complex_nrmse"), (True, "scatter_raw_complex_nrmse"),
                       (True, "scatter_blank_gauge_complex_nrmse"))]
            report.append(f"| {LABELS[route]} · {arm} | " + " | ".join(values) + " |")
        report.append("")
        report.append("有相位基线使用训练物体复场，经独立空场的每源单位旋转映射到几何核的相位规约。"
                      "表中的原相位是严格按归档硬件规约比较，保留了仪器与模型相位零点的差异。"
                      "空场规约列只用独立空场确定单位旋转，物体拟合和评分端口均与该规约无关。"
                      "有相位基线的空场规约列可作为这套几何及算法的对照。")
    report.extend(reference_closure(scores))
    if any(r["input_arm"] == "total_blank_coherent" for r in rows):
        report.extend(["", "FoamDielExtTM 的 6 GHz 总场另做 R8 空场相位对照，使用独立空场的实测幅相及多极照明。"
                       "物体数据仍只有功率。此处同时改变了空场相位和照明模型。"
                       "比较采用相同配置、频率、测量掩码和路线。", "",
                       "| 路线 | 严格幅值未见 Tx / Rx 复散射 | R8 独立空场复标定未见 Tx / Rx 复散射 |",
                       "|---|---:|---:|"])
        isolated = [r for r in rows if r["object_id"] == "fresnel_2005_FoamDielExtTM"]
        for route in ("phaseless_dbim", "phaseless_soft_cie"):
            scores_by_calibration = [pcts(paired(isolated, route, arm, "scatter_raw_complex_nrmse", False))
                                     for arm in ("total", "total_blank_coherent")]
            report.append(f"| {LABELS[route]} | " + " | ".join(scores_by_calibration) + " |")
    if any(r["route"].endswith("_equal8s") for r in rows):
        report.extend(["", "### FoamDielExtTM 联合总场的等 CPU 比较", "",
                       "三条路线使用同一 8 CPU 秒候选选择时限，迭代允许继续到时限。仍按 6 GHz 锚频评分。", "",
                       "| 路线 | 原相位复散射 Tx / Rx | 空场规约复散射 Tx / Rx | 散射幅值 Tx / Rx | 实际选择 CPU |",
                       "|---|---:|---:|---:|---:|"])
        for route in ("phaseless_csi", "phaseless_dbim", "phaseless_soft_cie"):
            values = [pcts(paired(rows, route + "_equal8s", "total", metric, True))
                      for metric in ("scatter_raw_complex_nrmse", "scatter_blank_gauge_complex_nrmse",
                                     "scatter_raw_amplitude_nrmse")]
            ledger = next(x for x in receipt["inverse_costs"] if x["route"] == route + "_equal8s")
            values.append(f"{ledger['selection']['cpu_seconds']:.2f} 秒")
            report.append(f"| {LABELS[route]} | " + " | ".join(values) + " |")
    report.extend(cost_table(receipt))
    peak = max(r["independent_state_relative"] for r in rows)
    report.extend(["", "### 独立核验与图", "",
                   f"在相同 24 × 24 反演格独立重装稠密核并重解 {receipt['independently_rebuilt_dense_solves']} 次，"
                   f"最大相对方程缺陷 {peak:.2e}。留出全评分包含各物体、各频率的复场、幅值及功率误差，"
                   "以及复相位 RMS。单频端点在另外六频的误差属于频率外推。"
                   "主画廊五件共用 [1,6] 介电色标与 0.5 指数映射，超过 6 的像素显示为饱和色。"
                   "全范围附图采用一致无截幅色标与 0.35 指数映射。"
                   "测量和含相位输入留在本地。"
                   "[留出全评分](scores/fresnel_all_scores.csv) · [输入核验](INDEPENDENT_INPUT_AUDIT.json) · "
                   "[前向核验](scores/INDEPENDENT_SCORE_RECEIPT.json)", "",
                   "| 配置 | 同色标介电图 [1,6] | 全范围介电图 | 实测与预测端口的实部及虚部 |", "|---|---|---|---|"])
    for item in SPECIMENS:
        name = item.member
        report.append(f"| {name} | [材料](figures/{name}_material.png) | "
                      f"[全范围](figures/{name}_material_full_range.png) | [端口](figures/{name}_holdout.png) |")
    return "\n".join(report) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured", type=Path, default=HERE)
    parser.add_argument("--scores", type=Path, default=HERE / "scores")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    parser.add_argument("--report", type=Path, default=HERE / "FRESNEL_REPORT_ZH.md")
    args = parser.parse_args()
    rows = load_scores(args.scores)
    receipt = json.loads((args.scores / "INDEPENDENT_SCORE_RECEIPT.json").read_text())
    args.figures.mkdir(parents=True, exist_ok=True)
    vmax = 1 + max(run["material_max"] for run in receipt["runs"])
    for item in SPECIMENS:
        render_material(item, args.scores, args.figures, 6.0)
        render_material(item, args.scores, args.figures, vmax, full_range=True)
        render_ports(item, args.scores, args.figures, args.measured)
    args.report.write_text(make_report(rows, receipt, args.scores))


if __name__ == "__main__":
    main()
