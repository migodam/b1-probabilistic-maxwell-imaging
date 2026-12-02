"""Generate the citable numerical tables from independent full-wave scores."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from data import DATA
from run_campaign import ARMS, FACTORIAL, HERE, case_id_of, cases_from_manifest
from summarize_campaign import read_csv, real


NAMES = dict(zip(ARMS, ("Soft-Visible CIE", "Hard-CIE", "NIE", "SOM", "DBIM", "A · Air + PR reset",
                       "B · Sampling + PR reset", "Sampling + Soft-CIE", "C · Air + Routed AP", "D · Sampling + Routed AP"),
                 strict=True))
GROUPS = {
    "part1": "Part 1", "part1:half10": "Part 1 · 180° / 10%", "part1:arc12010": "Part 1 · 120° / 10%",
    "part1:full10": "Part 1 · 360° / 10%", "part1:full20": "Part 1 · 360° / 20%",
    "srap": "SRAP", "srap:pw180_10x20": "SRAP · 180°", "srap:pw120_10x20": "SRAP · 120°",
    "srap:ls_line_same_10x20": "SRAP · 同侧线阵", "srap:ls_line_opposite_10x20": "SRAP · 对侧线阵",
    "history": "11 月 20 日半环", "three_synthetic_cohorts": "Part 1 + SRAP + 历史", "austria": "Austria",
    "fresnel": "Fresnel 合并", "fresnel_2001": "Fresnel 2001 配平", "fresnel_2005": "Fresnel 2005 合并",
    "fresnel_2005_original": "Fresnel 2005 原组", "fresnel_2005_balanced": "Fresnel 2005 配平",
    "fresnel_2005_continuous": "Fresnel 2005 连续", "fresnel_2005_interleaved": "Fresnel 2005 交错",
}


def f(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def med(values):
    valid = [x for x in values if x is not None]
    return float(np.median(valid)) if valid else None


def milliseconds(values):
    value = med(values)
    return f(None if value is None else 1000 * value, 1)


def table(labels, rows):
    return "\n".join(("| " + " | ".join(labels) + " |", "| " + " | ".join("---" for _ in labels) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)))


def interval(record):
    mean, lo, hi = (real(record, key) for key in ("mean", "lo95", "hi95"))
    return "—" if mean is None else f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def summarize(args):
    obs = cases_from_manifest(args.manifest)
    blocks = {case_id_of(row): row for row in obs}
    factors = {(row["slice"], row["effect"]): row for row in read_csv(args.summary / "factorial.csv")}
    boards = {(row["slice"], row["arm"]): row for row in read_csv(args.summary / "scoreboard.csv")}
    scores = read_csv(args.audit / "scores.csv")
    sampling = read_csv(args.summary / "samplers.csv")
    output = ["# 冻结比较的逐层统计", "",
              "合成数据使用材料相对 L2。暗室使用复场双留出相对误差。表中正的改善代表误差下降。先对同一材料或实物的条件求均值，再按对象等权。括号内为 20,000 次配对对象 bootstrap 的 95% 区间。", ""]
    terms = ("sampling_alone", "sampling_with_ap", "ap_from_air", "ap_after_sampling", "interaction", "joint_vs_soft")
    rows = []
    for group, label in GROUPS.items():
        values = [factors[(group, effect)] for effect in terms]
        count = values[0]
        rows.append([label, f"{count['n_units']} / {count['n_observations']}/{count['n_registered']}", *(interval(row) for row in values)])
    output += ["## 2×2 配对效应及相对 Soft-Visible CIE 的改善", "",
               table(["分组", "对象 / 观测", "A−B", "C−D", "A−C", "B−D", "交互", "Soft−D"], rows), ""]
    main = ("part1", "srap", "history", "austria", "fresnel_2001", "fresnel_2005_original", "fresnel_2005_balanced")
    rows = [[NAMES[key], *(f(real(boards[(group, key)], "mean")) for group in main)] for key in ARMS]
    output += ["## 十臂对象等权主误差", "", table(["方法", *(GROUPS[group] for group in main)], rows), ""]

    score_index = {(r["observation_id"], r["arm"]): r for r in scores}
    austria = []
    for case in (r for r in obs if r["group"] == "austria"):
        oid = case_id_of(case)
        a, b, c, d = [score_index.get((oid, arm), {}) for arm in FACTORIAL]
        plain = score_index.get((oid, "soft_cie"), {})
        austria.append([f"{case['frequency_hz']/1e6:.0f} MHz · εr={case['eps_r']:g}",
                        f"{case['aperture_deg']}° · {case['tx']}×{case['rx']}",
                        *(f(real(r, "relative_l2")) for r in (plain, a, b, c, d)),
                        f(real(plain, "held_native")), f(real(d, "held_native"))])
    output += ["## Austria 六条同模板回放", "",
               table(["物理条件", "孔径与端口", "Soft", "A", "B", "C", "D", "Soft 未见源", "D 未见源"], austria), ""]

    rows = []
    for group in GROUPS:
        if group.count(":") or group.startswith("fresnel"):
            values = [boards[(group, arm)] for arm in FACTORIAL]
            rows.append([GROUPS[group], *(f(real(row, "mean")) for row in values),
                         *(row["any_effective_ap"] for row in values[2:])])
    output += ["## 阵列与实测拆分下的四臂均值", "",
               table(["分组", "A", "B", "C", "D", "C 有非零 AP", "D 有非零 AP"], rows), ""]

    rows = []
    for arm in ARMS:
        group = [row for row in scores if row["arm"] == arm and row["status"] == "scored"]
        status = Counter(row["stop"] for row in group)
        rows.append([NAMES[arm], len(group), status["wall_budget"], f(med(real(row, "wall_s") for row in group), 2),
                     f(med(real(row, "cpu_s") for row in group), 2),
                     f(med(real(row, "steps") for row in group), 0), f(med(real(row, "paid_audits") for row in group), 0)])
    output += ["## 实付墙钟、CPU 与停机", "",
               table(["方法", "已评分", "到墙钟", "墙钟中位 s", "CPU 中位 s", "步数中位", "原波审核中位"], rows), ""]

    rows = []
    for key in ("part1", "srap", "history", "austria", "tm_bound", "fresnel"):
        representative = {row["observation_id"]: row for row in sampling if row["group"] == key and row["sampler"] == "osm"}
        active = [row for row in sampling if row["group"] == key]
        winners = {row["observation_id"] for row in active if row.get("qualified") == "True"}
        early = {row["observation_id"] for row in active if row.get("full_candidate_by_50ms") == "True"}
        end50 = sum(real(row, "initialization_wall_s") is not None and real(row, "initialization_wall_s") <= .05
                    and row["observation_id"] in winners for row in representative.values())
        rows.append([GROUPS.get(key, "2.5λ 闭壳"), len(representative), len(winners), len(early), end50,
                     milliseconds(real(row, "map_wall_s") for row in representative.values()),
                     milliseconds(real(row, "initialization_wall_s") for row in representative.values())])
    output += ["## 50 ms 的三个计时口径", "",
               table(["分组", "观测", "有验收种子", "50 ms 内有已验收候选", "50 ms 内完成且有合法初值",
                      "纯图中位 ms", "全起跳中位 ms"], rows), ""]

    rows = []
    for group in ("part1", "srap", "history", "tm_bound", "fresnel"):
        for method in ("osm", "dsm", "lsm", "focus"):
            subset = [r for r in sampling if r["group"] == group and r["sampler"] == method]
            rows.append([GROUPS.get(group, "2.5λ 闭壳"), method.upper(), len(subset),
                         sum(r.get("qualified") == "True" for r in subset),
                         f(med(real(r, "indicator_iou") for r in subset)), f(med(real(r, "indicator_ap") for r in subset)),
                         f(med(real(r, "indicator_cavity_iou") for r in subset)),
                         f(med(real(r, "aspect_ratio_to_target") for r in subset)),
                         f(med(real(r, "cavity_false_positive_fraction") for r in subset))])
    output += ["## 采样图拓扑能力", "",
               table(["组", "采样", "观测", "通过原波空气门", "支撑 IoU", "像素 AP", "空腔 IoU",
                      "相对各向拉伸中位", "腔误填比例中位"], rows), ""]

    for group in ("fresnel_2001", "fresnel_2005_original", "fresnel_2005_balanced"):
        rows = []
        for arm in ARMS:
            source = boards[(group, arm)]
            rows.append([NAMES[arm], f(real(source, "median_fit_relative")), f(real(source, "median_held_source_only")),
                         f(real(source, "median_held_receiver_only")), f(real(source, "median_case")),
                         f(real(source, "median_held_joint_physical")), f(real(source, "median_raw_held_double"))])
        output += [f"## {GROUPS[group]} 的拟合与留出误差中位数", "",
                   table(["臂", "拟合", "未见源", "未见收", "双留出", "严格双物理轴", "原末块双留出"], rows), ""]

    layout = {(r["era"], r["arm"]): r for r in read_csv(args.summary / "fresnel_layout_pairs.csv")}
    layout_columns = ("fresnel_2001", "fresnel_2005_balanced", "all")
    output += ["## 连续遮挡减交错的双留出误差", "",
               table(["臂", "2001 两配对", "2005 六配对", "五实物聚类"],
                     [[NAMES[arm], *(interval(layout[(group, arm)]) for group in layout_columns)] for arm in ARMS]), ""]

    for row in obs:
        if row["group"] != "tm_bound":
            continue
        oid = case_id_of(row)
        vertex = json.loads((args.audit / oid / "closed_shell.json").read_text())
        rows = []
        for score in scores:
            if score["observation_id"] != oid or score["status"] != "scored":
                continue
            rows.append([NAMES[score["arm"]], f(real(score, "init_selected_rel_sse") * .5, 5) if score.get("init_selected_rel_sse") else "—",
                         f(real(score, "phi"), 5), score.get("below_original_vertex", ""),
                         f(real(score, "relative_l2")), f(real(score, "original_strong_rms")), f(real(score, "original_cavity_rms")),
                         f(real(score, "held_double")), score.get("joint_material_gate", ""), score.get("joint_data_gate", "")])
        output += [f"## 闭壳 `{row['condition']}`", "",
                   f"独立回放的旧坏点目标为 {vertex['vertex_phi']:.10f}，所有内向坐标斜率范围为 "
                   f"[{vertex['vertex_signed_gradient_min']:.6g}, {vertex['vertex_signed_gradient_max']:.6g}]。", "",
                   table(["臂", "采样初值 Φ", "选点 Φ", "低于旧点", "相对 L2", "壳 RMS", "腔 RMS", "双留出",
                          "材料门", "物理门"], rows), ""]
    output += ["## 完整表格", "", "[逐案统计](results/audit/scores.csv) · [配对区间](results/summary/factorial.csv) · [同种子敏感性](results/summary/factorial_identical_seed.csv) · [四采样逐案](results/summary/samplers.csv) · [十臂汇总](results/summary/scoreboard.csv)", ""]
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.json")
    parser.add_argument("--audit", type=Path, default=HERE / "results/audit")
    parser.add_argument("--summary", type=Path, default=HERE / "results/summary")
    parser.add_argument("--out", type=Path, default=HERE / "TABLES_ZH.md")
    args = parser.parse_args()
    args.out.write_text(summarize(args), encoding="utf-8")


if __name__ == "__main__":
    main()
