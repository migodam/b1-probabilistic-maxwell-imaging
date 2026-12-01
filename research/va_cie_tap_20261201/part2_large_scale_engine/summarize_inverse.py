"""Build complete material-paired tables and same-scale continuation plots."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from cie_band import METHODS
from multiband_data import SCHEDULES, VIEWS, cases, load_offline


ROUTES = ("dense", "sparse")
NAMES = dict(zip(METHODS, ("Hard-CIE", "VL-Hard-CIE", "Soft-CIE", "VL-Soft-CIE",
                           "NIE", "DBIM"), strict=True))
PLOT_COLUMNS = (1, 2, 3, 4, 6, 8)
METRICS = ("rel_l2", "int_l2", "bg_l2", "iou", "held_source_common_rx_clean")
VIEWS_ORDER = tuple((scale, side) for scale, sides in VIEWS.items() for side in sides)


def data_rows(scores):
    rows = {}
    for source in scores:
        with source.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = row["case_id"], int(row["side"]), row["schedule"], row["method"]
                if key in rows:
                    raise ValueError(f"Duplicate inverse score {key}")
                rows[key] = row
    return rows


def stage_rows(scores, terminal):
    expected = {(case, side, route, method, frequency)
                for (case, side, route, method), row in terminal.items()
                for frequency in SCHEDULES[int(row["scale"])][route]}
    rows = {}
    for score in scores:
        with score.with_name("frequency_metrics.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                stem = (row["case_id"], int(row["reconstruction_side"]), row["schedule"], row["method"])
                key = (*stem, int(row["frequency"]))
                if key in rows or key not in expected:
                    raise ValueError(f"Duplicate or unexpected frequency score {key}")
                if int(row["scale"]) != int(terminal[stem]["scale"]):
                    raise ValueError(f"Mismatched terminal and frequency scores {key}")
                rows[key] = row
    if missing := expected - rows.keys():
        raise ValueError(f"{len(missing)} frequency scores are missing, first {min(missing)}")
    return rows


def num(row, field):
    value = row.get(field)
    return float(value) if value not in ("", None) else None


def flag(row, field):
    return row[field] == "True"


def med(rows, key):
    data = [v for r in rows if (v := num(r, key)) is not None]
    return median(data) if data else None


def formatted(value):
    return "—" if value is None else f"{value:.3f}"


def bootstrap(values, seed=2026120108):
    values = np.asarray(values)
    if not len(values):
        return None
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(values), size=(8000, len(values)))
    return dict(n=len(values), mean=float(values.mean()), median=float(np.median(values)),
                mean_bootstrap_95=np.quantile(values[sample].mean(1), [.025, .975]).tolist())


def paired(rows, ids, side, first, second):
    joined = [(rows[(case, side, *first)], rows[(case, side, *second)]) for case in ids]
    wins = sum(flag(a, "success") and not flag(b, "success") for a, b in joined)
    losses = sum(not flag(a, "success") and flag(b, "success") for a, b in joined)
    p_value = 1. if wins+losses == 0 else float(binomtest(wins, wins+losses, .5).pvalue)
    return dict(n=len(joined), additional=wins, lost=losses,
                success_rate_difference=(wins-losses)/len(joined), exact_mcnemar_p=p_value,
                deltas={metric: bootstrap([left-right for a, b in joined
                                          if (left := num(a, metric)) is not None
                                          and (right := num(b, metric)) is not None])
                        for metric in METRICS})


def holm(tests):
    result = {}
    largest = 0.
    for rank, (name, raw) in enumerate(sorted(tests.items(), key=lambda item: item[1]), start=1):
        largest = max(largest, min(1., (len(tests)-rank+1)*raw))
        result[name] = largest
    return result


def table(rows, subjects, output, *, cohort, views=VIEWS_ORDER):
    lines = ["## 6λ–8λ 多频反演逐视图结果", "",
             "高质量恢复同时要求全图 L2≤.50、目标内部 L2≤.50 和 IoU≥.70。"
             "盲复场取 16 个从未参加反演的发射方向和同接收阵列。每条轨迹只选已完成的"
             "原无损候选。1λ 公共恢复时间按相同费用计入每臂，真实物理只执行一次。", "",
             "|末频尺度|网格|接力|算法|过材料门|独立场通过原方程|全 L2|内 L2|背景 L2|IoU|盲场 L2|端到端秒|",
             "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    comparison_lines = ["", "## 跨频与虚拟吸收的配对比较", "",
                        "每视图按独立材料配对。稀疏路线的六次 VL 比较预先指定为主要检验，"
                        "用 Holm 校正。置信区间对同一批材料作 8,000 次配对重采样。", "",
                        "|末频|网格|比较|新增／丢失|恢复率差|全 L2 平均差及 95% 区间|IoU 平均差|原始 p|",
                        "|---:|---:|---|---:|---:|---:|---:|---:|"]
    metrics, tests, primary = {}, {}, {}
    for scale, side in views:
        ids = [item.id for item in subjects if item.scale == scale]
        if not ids:
            continue
        key = f"{scale}:{side}"
        metrics[key] = {}
        for route, method in product(ROUTES, METHODS):
            observations = [rows[(case, side, route, method)] for case in ids]
            recovered = sum(flag(r, "success") for r in observations)
            qualified = sum(flag(r, "heldout_qualified") for r in observations)
            numbers = [med(observations, field) for field in (*METRICS, "end_to_end_wall_seconds_before_json")]
            metrics[key][route+":"+method] = dict(success=recovered, qualified=qualified, n=len(ids),
                                                  median=dict(zip((*METRICS, "wall_seconds"), numbers)))
            lines.append(f"|{scale}λ|{side}²|{route}|{NAMES[method]}|{recovered}/{len(ids)}|{qualified}/{len(ids)}|"
                         + "|".join(formatted(x) for x in numbers) + "|")
        comparisons = [(f"{route}, {NAMES[lossy]} − {NAMES[bare]}", (route, lossy), (route, bare), route == "sparse")
                       for route in ROUTES for lossy, bare in
                       (("vl_hard_cie", "hard_cie"), ("vl_soft_cie", "soft_cie"))]
        comparisons.extend((f"{NAMES[m]}, 密 − 疏", ("dense", m), ("sparse", m), False) for m in METHODS)
        for label, first, second, is_primary in comparisons:
            result = paired(rows, ids, side, first, second)
            tests[key+" "+label] = result
            if is_primary:
                primary[key+" "+label] = result["exact_mcnemar_p"]
            delta = result["deltas"]["rel_l2"]
            iou = result["deltas"]["iou"]
            l2_interval = ("—" if delta is None else formatted(delta["mean"])+" ["+
                           ", ".join(formatted(q) for q in delta["mean_bootstrap_95"])+"]")
            comparison_lines.append(f"|{scale}λ|{side}²|{label}|{result['additional']}／{result['lost']}|"
                                    f"{100*result['success_rate_difference']:+.1f} 个百分点|"
                                    f"{l2_interval}|{formatted(iou['mean'] if iou else None)}|"
                                    f"{result['exact_mcnemar_p']:.4f}|")
    complete_views = set(views) == set(VIEWS_ORDER)
    adjusted = holm(primary) if complete_views else {}
    lines.extend(comparison_lines)
    if complete_views:
        lines.extend(["", "主要检验的 Holm 校正 p 值。", ""])
        lines.extend(f"- {label}，p={value:.4f}。" for label, value in adjusted.items())
    else:
        lines.extend(["", "本表覆盖已完全封存的视图。三个视图齐备后统一做主要检验的 Holm 校正。"])
    (output/"INVERSE_TABLES_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return dict(cohort=cohort, subjects=len(subjects), score_rows=len(rows), metrics=metrics,
                matched_comparisons=tests, sparse_VL_holm=adjusted)


def material_pass(row):
    whole, interior, iou = (num(row, field) for field in ("rel_l2", "int_l2", "iou"))
    return (row["status"] in ("selected", "shared_1lambda") and not flag(row, "air")
            and None not in (whole, interior, iou) and whole <= .50 and interior <= .50 and iou >= .70)


def summarize_boundaries(terminal, stages, subjects, output):
    """Trace paired material gates through the actual schedules and shape groups."""
    by_frequency, by_stratum = [], []
    for scale, side in VIEWS_ORDER:
        view_subjects = {item.id: item for item in subjects if item.scale == scale}
        for route, method in product(ROUTES, METHODS):
            ids = [case for case in view_subjects if (case, side, route, method) in terminal]
            if not ids:
                continue
            group = [terminal[(case, side, route, method)] for case in ids]
            for field, strata in (
                ("geometry", [(family, [i for i, row in enumerate(group) if row["family"] == family])
                              for family in sorted({row["family"] for row in group})]),
                ("exposure", [(exposure, [i for i, case in enumerate(ids) if view_subjects[case].cohort == exposure])
                              for exposure in sorted({view_subjects[case].cohort for case in ids})]),
                ("peak", [(f"[{lo},{hi}{']' if hi == 6 else ')'}",
                           [i for i, row in enumerate(group)
                            if (peak := num(row, "peak")) is not None
                            and lo <= peak and (peak < hi or (hi == 6 and peak == 6))])
                          for lo, hi in ((3, 4), (4, 5), (5, 6))]),
            ):
                for stratum, members in strata:
                    sample = [group[i] for i in members]
                    if not sample:
                        continue
                    by_stratum.append(dict(scale=scale, side=side, route=route, method=method, axis=field,
                                           stratum=stratum, n=len(sample),
                                           success=sum(flag(row, "success") for row in sample),
                                           heldout_qualified=sum(flag(row, "heldout_qualified") for row in sample),
                                           air=sum(flag(row, "air") for row in sample),
                                           median={m: med(sample, m) for m in METRICS},
                                           failing_cases=[row["case_id"] for row in sample if not flag(row, "success")]))
            previous = None
            for frequency in SCHEDULES[scale][route]:
                selected = [stages[(case, side, route, method, frequency)] for case in ids]
                passed = {case for case, row in zip(ids, selected, strict=True) if material_pass(row)}
                if frequency == scale:
                    assert passed == {row["case_id"] for row in group if flag(row, "success")}
                by_frequency.append(dict(scale=scale, side=side, route=route, method=method, frequency=frequency,
                                         n=len(ids), success=len(passed),
                                         entered=None if previous is None else len(passed-previous),
                                         exited=None if previous is None else len(previous-passed),
                                         nonair=sum(row["status"] in ("selected", "shared_1lambda") and
                                                    not flag(row, "air") for row in selected),
                                         median={m: med(selected, m) for m in (*METRICS[:4],
                                                                              "stage_wall_seconds")}))
                previous = passed

    lines = ["# 多频接力中的恢复与失败", "",
             "按同件材料的实际送审频点统计。粗格随频率变化，各段按该段面积平均参考计算材料误差。"
             "入门和出门按相邻两段的三项材料门计算，末段另有独立 16 发复场资格。"
             "同一末频的两个网格重复测量同一批材料。", "",
             "|末频／格|路线|算法|频点|材料达标|入门／出门|已选非空气|全 L2|内 L2|IoU|该段秒|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in by_frequency:
        m = row["median"]
        transitions = "—" if row["entered"] is None else f"{row['entered']}／{row['exited']}"
        lines.append(f"|{row['scale']}λ／{row['side']}²|{row['route']}|{NAMES[row['method']]}|"
                     f"{row['frequency']}λ|{row['success']}/{row['n']}|{transitions}|{row['nonair']}/{row['n']}|"
                     + "|".join(formatted(m[k]) for k in ("rel_l2", "int_l2", "iou", "stage_wall_seconds")) + "|")
    lines.extend(["", "## 末段的形状、对比度与曝光分层", "",
                  "分层行是样本内描述，单元内计数按独立物体。实测材料峰值按 [3,4)、[4,5)、[5,6] 分段。"
                  "χ=8、12、16 的极限证据来自固定材料的正伴随求解，见求解器表。", "",
                  "|末频／格|路线|算法|分层|材料达标|盲场资格|全 L2|内 L2|背景 L2|IoU|盲场 L2|",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in by_stratum:
        lines.append(f"|{row['scale']}λ／{row['side']}²|{row['route']}|{NAMES[row['method']]}|"
                     f"{row['axis']} {row['stratum']}|{row['success']}/{row['n']}|"
                     f"{row['heldout_qualified']}/{row['n']}|"
                     + "|".join(formatted(row["median"][m]) for m in METRICS) + "|")
    (output/"INVERSE_BOUNDARIES_ZH.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return dict(by_frequency=by_frequency, by_stratum=by_stratum)


def view_figure(run_root, dataset, item, side, output):
    truth = load_offline(dataset, item.id, side).material.reshape(side, side)
    used_frequencies = {f for route in ROUTES for f in SCHEDULES[item.scale][route]}
    columns = tuple(f for f in PLOT_COLUMNS if f in used_frequencies)
    fig, axes = plt.subplots(2*len(METHODS), len(columns)+1,
                             figsize=(11, 14.5), layout="constrained", squeeze=False)
    bars = ("Dense", "Sparse")
    cmap = "viridis"
    vmax = 6.
    rows_seen = 0
    for i, (route, method) in enumerate(product(ROUTES, METHODS)):
        stem = run_root/item.id/f"{side}sq"/route/method
        label = bars[ROUTES.index(route)]+"\n"+NAMES[method]
        for col, ax in enumerate(axes[i]):
            ax.set_xticks([])
            ax.set_yticks([])
            if col and columns[col-1] not in SCHEDULES[item.scale][route]:
                ax.set_visible(False)
        axes[i, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
        axes[i, 0].imshow(truth, vmin=0, vmax=vmax, cmap=cmap, interpolation="nearest")
        if not stem.with_suffix(".npz").exists():
            continue
        rows_seen += 1
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as images:
            for j, f in enumerate(columns, start=1):
                name = f"f{f}_material"
                if name in images:
                    values = images[name]
                    grid = int(values.size**.5)
                    axes[i, j].imshow(values.reshape(grid, grid), vmin=0, vmax=vmax,
                                     cmap=cmap, interpolation="nearest")
                elif axes[i, j].get_visible():
                    axes[i, j].text(.5, .5, "Unqualified", ha="center", va="center",
                                    transform=axes[i, j].transAxes, fontsize=7)
    if rows_seen == 0:
        plt.close(fig)
        return
    for column, label in enumerate(("Reference", *(str(f)+"λ" for f in columns))):
        title_axis = next((axis for axis in axes[:, column] if axis.get_visible()), None)
        if title_axis is not None:
            title_axis.set_title(label, fontsize=10)
    fig.suptitle(f"{item.id}  |  {side} × {side} inversion grid", fontsize=13)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=cmap),
                 ax=axes.ravel().tolist(), fraction=.022, label="Dielectric contrast χ",
                 extend="max")
    name = item.id+f"_{side}sq"
    for ext in (".pdf", ".png"):
        fig.savefig(output/(name+ext), dpi=220, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def prepare(run_roots, scores, dataset, output, *, cohort, plots, views=VIEWS_ORDER):
    selected_scales = {scale for scale, _ in views}
    subjects = tuple(item for item in cases(cohort) if item.scale in selected_scales)
    result = data_rows(scores)
    planned = {(item.id, side, path, method) for item in subjects for scale, side in views if item.scale == scale
               for path, method in product(ROUTES, METHODS)}
    if found := planned-set(result):
        raise ValueError(f"{len(found)}/{len(planned)} scored routes are missing, first {sorted(found)[0]}")
    if set(result)-planned:
        raise ValueError("Scores contain routes outside the nominated study")
    output.mkdir(parents=True, exist_ok=True)
    summary = table(result, subjects, output, cohort=cohort, views=views)
    summary["boundaries"] = summarize_boundaries(result, stage_rows(scores, result), subjects, output)
    names = []
    if plots:
        figures = output/"figures"/"reconstruction"
        figures.mkdir(parents=True, exist_ok=True)
        for item in subjects:
            for scale, side in views:
                if item.scale != scale:
                    continue
                root = next((p for p in run_roots if (p/item.id/f"{side}sq").is_dir()), None)
                if root is None:
                    raise ValueError(f"Missing material arrays for {item.id}, {side}")
                view_figure(root, dataset, item, side, figures)
                names.append(f"{item.id}_{side}sq")
    summary["montages"] = names
    (output/"INVERSE_SUMMARY.json").write_text(json.dumps(summary, indent=2)+"\n",encoding="utf-8")
    print(f"{len(result)} scored routes, {len(names)} montages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", default="main", choices=("main", "development", "fresh", "exposed"))
    parser.add_argument("--views", nargs="+", choices=tuple(f"{f}:{n}" for f,n in VIEWS_ORDER))
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    requested = set(args.views or tuple(f"{f}:{n}" for f,n in VIEWS_ORDER))
    selected = tuple((f, n) for f,n in VIEWS_ORDER if f"{f}:{n}" in requested)
    prepare(args.run_roots, args.scores, args.dataset, args.output,
            cohort=args.cohort, plots=args.plots, views=selected)
