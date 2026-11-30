"""Assemble traceable 2D results from the paired statistics and generation receipts."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from acquire import HERE, LAYOUTS, NOISE_PERCENT
import numpy as np

NAMES = {"continuous":"连续", "interleaved":"交错", "coprime":"互质步长", "asymmetric":"异半径交错",
         "random":"平衡随机", "asymmetric_continuous":"异半径连续"}
METHOD = {"soft":"Soft-Visible CIE", "nie":"NIE"}


def pair_table(rows):
    return {(x["family"], x["cap"], x["version"], x["method"], x["pair"], x["subset"], x["metric"]):x for x in rows}


def fmt(value, interval=True, fraction=True):
    r = value["relative"]
    n = value["independent"]
    w = r["wins"]
    t, l = r['ties'], r['losses']
    scale = 100 if fraction else 1
    units = "%" if fraction else ""
    base = f"{w}/{n} · {scale*r['median']:+.2f}{units}"
    if n > 1 and interval:
        lo, hi = r["median_ci95"]
        return f"{base} [{scale*lo:+.2f}, {scale*hi:+.2f}]"
    return base if not t else f"{base}（{t}平{l}负）"


def rows_primary(table):
    metrics = ("l2", "inside", "background", "iou", "heldout_clean")
    for m, name in METHOD.items():
        for a in LAYOUTS[1:]:
            prefix = ("srap", 100, "raw", m, f"{a}_vs_continuous", "all")
            values = [fmt(table[prefix+(metric,)], fraction=metric != "iou") for metric in metrics]
            yield f"| {name} | {NAMES[a]} | " + " | ".join(values) + " |"


def effects_record(table, cap=100, version="raw"):
    for method, name in METHOD.items():
        for family in ("srap", "austria"):
            for pair in ("interleaved_vs_continuous", "asymmetric_vs_asymmetric_continuous", "asymmetric_vs_interleaved",
                         "asymmetric_continuous_vs_continuous"):
                active, base = pair.split("_vs_")
                lookup = (family,cap,version,method,pair,"all")
                tag = "SRAP" if family=="srap" else "Austria"
                values = [fmt(table[lookup+(metric,)], interval=cap==500) for metric in ("l2","inside","heldout_clean")]
                yield f"| {name} | {tag} | {NAMES[active]} / {NAMES[base]} | " + " | ".join(values) + " |"


def strata_rows(table):
    for method, name in METHOD.items():
        for strength in ("2p5", "3", "6"):
            keys = [("srap",100,"raw",method,"interleaved_vs_continuous",f"chi_{strength}_noise_{p}","inside") for p in NOISE_PERCENT]
            yield f"| {name} | {strength.replace('p','.')} | " + " | ".join(fmt(table[k], interval=False) for k in keys) + " |"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE / "run")
    cli.add_argument("--report", type=Path, default=HERE / "RESULTS_ZH.md")
    args = cli.parse_args()
    out = args.output
    rows = {k:json.loads((out/f"{k}.json").read_text()) for k in
            ("MANIFEST", "PAIRED", "GEOMETRY", "GEOMETRY_TO_IMAGES", "SCORING_COSTS")}
    metrics = list(csv.DictReader((out/"METRICS.csv").open()))
    t = pair_table(rows["PAIRED"])
    result = ["# 二维等独立端口配对结果", "", "6 GHz，连续、交错、互质步长、异半径、平衡随机五种布局每次各读 64 条独立复边。"
              "下文每物体先合并配对条件，再跨物体重抽。相对误差百分比以所列对照为分母，正数表示改善，IoU 则用绝对增加。"
              "区间为 10,000 次物体配对 bootstrap 的中位数 95% 区间。",
              "", "## 五布阵的白化线性谱", "",
              "| 布阵 | 6 GHz 独立边 | 占格（/全 Ewald 圆格数） | 最弱 Born 模态 | 最弱接收模态 | 最近间距 cm |",
              "|---|---:|---:|---:|---:|---:|"]
    for k, a in rows["GEOMETRY"]["bands"]["6"].items():
        result.append(f"| {NAMES[k]} | {a['M']} | {a['occupied']}/{a['ambient_bins']} | {a['minimum_singular']:.5f} | "
                      f"{a['receiver_singular_values'][-1]:.2f} | {a['min_port_separation_m']*1e2:.2f} |")
    random = rows["GEOMETRY"]["random"]
    rmin, rmed, rmax = np.quantile([r["minimum_singular"] for r in random],[0,.5,1])
    result.extend(["", f"32 次预定随机切分的 6 GHz 最弱白化 Born 值为 {rmin:.5f}–{rmax:.5f}（中位 {rmed:.5f}）。"
                   "主随机臂固定为第 0 次。不同频段的白化值保持 6 GHz 一次空场标定的 10% 绝对噪声。",
                   "", "[布阵和 Ewald 图](figures/ewald_and_layouts_6GHz.png) · [4/6/8 GHz 完整谱](figures/near_field_born_three_bands.pdf) · "
                   "[逐频几何与孔径账](run/GEOMETRY.json)", "", "## 主比较，12 件 SRAP", "",
                   "每件三对比度和四噪声共十二次配对。胜数以物体内的相对变化中位数判定。",
                   "", "| 方法 | 布阵 vs 连续 | 全图 L2 | 内部 L2 | 背景 L2 | 半峰 IoU | 独立干净复场 |",
                   "|---|---|---:|---:|---:|---:|---:|"])
    result.extend(rows_primary(t))
    result.extend(["", "### 交错相对连续，内部 L2 的噪声与对比度分层", "",
                   "| 方法 | 细网峰值 χ | 5% | 10% | 20% | 30% |", "|---|---:|---:|---:|---:|---:|"])
    result.extend(strata_rows(t))
    result.extend(["", "[全图分层](figures/paired_noise_contrast_l2.pdf) · [内部分层](figures/paired_noise_contrast_inside.pdf) · "
                   "[复场分层](figures/paired_noise_contrast_heldout_clean.pdf)", "", "## 长预算和异半径控制", "",
                   "三个冻结 SRAP 材料和一个 Austria 模板在 χ=3、10% 固定条件再跑最多 500 步每级。"
                   "异半径连续保留异半径交错的两类端口距离，只改变角域的分配。",
                   "", "| 方法 | 材料 | 布阵 / 对照 | 全图 | 内部 | 独立干净复场 |", "|---|---|---|---:|---:|---:|"])
    result.extend(effects_record(t, cap=500))
    result.extend(["", "[Soft 同色标](figures/blind_soft_long_all_layouts.pdf) · [NIE 同色标](figures/blind_nie_long_all_layouts.pdf) · "
                   "[六步校正及全强度、全噪声、带噪场逐格账](run/PAIRED.json)", "", "## 几何指标可以预测到哪里", ""])
    for method, name in METHOD.items():
        for key in ("l2", "inside", "heldout_clean"):
            sample = [x for x in rows["GEOMETRY_TO_IMAGES"] if x["method"]==method and x["metric"]==key and not x["case"].startswith("austria")]
            counts = Counter(x["minimum_error_layout"] for x in sample)
            spectrum = np.median([x["rho_spectrum"] for x in sample if x["rho_spectrum"] is not None])
            area = np.median([x["rho_occupied"] for x in sample if x["rho_occupied"] is not None])
            heads = "、".join(f"{NAMES[k]} {v}" for k,v in counts.most_common())
            metric_label = {"l2":"全图 L2", "inside":"内部 L2", "heldout_clean":"独立复场"}[key]
            result.append(f"- {name} 的 {metric_label}有 {len(sample)} 次配对。五布阵的误差排名与近场谱的 Spearman 相关中位 {spectrum:+.2f}，与 Ewald 占格 {area:+.2f}。最低误差次数分别为 {heads}。这些条件共享同一组对象。")
    result.extend(["", "## 费用、停止和数组", ""])
    g = rows["MANIFEST"]["rows"]
    raw = [x for x in metrics if x["version"]=="raw"]
    for phase, tag in ((100,"短"), (500,"长")):
        for host, suffix in (("Mac","mac"),("XINAN","windows")):
            closed = json.loads((out/f"COMPLETION_{suffix}.json").read_text())
            take = [x for x in raw if int(x["cap"])==phase and x["object"] in closed["objects"]]
            result.append(f"- {host} {tag}账 {len(take)} 实际端点，累计 {sum(float(x['fit_cpu_s']) for x in take):.1f} CPU 秒。")
    result.extend([f"- {len(g)} 次细网仿真合计 {sum(x['cpu_s'] for x in g):.1f} CPU 秒，真实离散状态缺陷最大 "
                   f"{max(x['generation']['fine_state_residual'] for x in g):.2e}，互易差最大 {max(x['reciprocity_relative_error'] for x in g):.2e}。"
                   f"离线场与材料评分合计 {sum(x['cpu_s'] for x in rows['SCORING_COSTS']):.1f} CPU 秒，含 {sum(float(x['correction_cpu_s']) for x in metrics):.1f} CPU 秒轻校正。",
                   "", "[冻结设计](FREEZE_ZH.md) · [逐行读数与费用](run/MANIFEST.json) · [逐臂预测评分](run/METRICS.csv) · [实际配对与置信区间](run/PAIRED.json)"])
    args.report.write_text("\n".join(result)+"\n")


if __name__ == "__main__":
    main()
