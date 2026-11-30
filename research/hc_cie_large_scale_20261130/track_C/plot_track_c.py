"""Render Track C scientific figures from the complete sealed campaign."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, colors
from matplotlib.lines import Line2D
import numpy as np

from baseline_eval import SEAL_SCHEMA, _check_pair, _file_record, request_paths
from eval_inputs import (
    ARRAY_NAMES, AUSTRIA_IDS, FRESNEL_2001_IDS, FRESNEL_2005_BALANCED_IDS, FRESNEL_2005_IDS,
    RANDOM_IDS, RANDOM_PARENT, SUPPLEMENT_BUNDLE, load_public,
)


HERE = Path(__file__).resolve().parent
ARMS = ("soft_cie", "avl_repaired", "avl_cie_net", "iclm_vl", "vl_som_net", "unrolled_physics")
TIMED_ARMS = ARMS[:5]
LEARNED = ARMS[3:]
DEPTHS = dict(iclm_vl=3, vl_som_net=8, unrolled_physics=8)
LABELS = dict(soft_cie="Soft-CIE 900", avl_repaired="Stage 1 修订",
              avl_cie_net="旧 AVL-CIE-Net", iclm_vl="ICLM-VL",
              vl_som_net="VL-SOM-Net", unrolled_physics="展开物理")
COLOR = dict(zip(ARMS, ("#244A72", "#647383", "#AA7B27", "#9B3956", "#168675", "#725794"), strict=True))
MARKER = dict(zip(ARMS, ("s", "D", "v", "o", "^", "P"), strict=True))
FRESNEL_IDS = FRESNEL_2001_IDS + FRESNEL_2005_IDS + FRESNEL_2005_BALANCED_IDS
ARRAY_IDS = tuple(f"s2d_010__{a}" for a in ARRAY_NAMES) + (RANDOM_IDS[-1],)
ARRAY_LABELS = ("满环", "180° 弧", "120° 弧", "线发射 / 弧接收", "对侧线阵", "同侧线阵", "满环 / 随机缺测")
AUSTRIA_LABELS = ("εr 3.5 / 400 MHz / 180°", "εr 4 / 400 MHz",
                  "εr 4 / 400 MHz / 8 发", "εr 5.5 / 400 MHz",
                  "εr 7 / 400 MHz", "εr 3.5 / 600 MHz")
LAYER_GROUPS = {
    "R13 / R14 跨网格原测": ("r13_fresh_0006", "r14_new_0000"),
    "Austria εr 7": (AUSTRIA_IDS[4],),
    "SRAP s2d_010 七阵列": ARRAY_IDS,
    "Fresnel 2001 配平": FRESNEL_2001_IDS,
    "Fresnel 2005 原组": FRESNEL_2005_IDS,
    "Fresnel 2005 配平": FRESNEL_2005_BALANCED_IDS,
}
MATERIAL_NORM = colors.PowerNorm(gamma=.5, vmin=0, vmax=20)


def _style():
    cjk = ("PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Arial Unicode MS")
    have = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [x for x in cjk if x in have] + ["DejaVu Sans"],
        "font.size": 9, "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#A2A9B0", "xtick.color": "#293847", "ytick.color": "#293847",
        "text.color": "#152635", "axes.labelcolor": "#152635", "figure.facecolor": "white",
    })


def _read(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _index(rows, fields):
    indexed = {tuple(row[k] for k in fields): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate rows on {fields}")
    return indexed


def _number(row, key):
    value = float(row[key])
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {key} on {row.get('obs_key')}")
    return value


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=210, facecolor="white")
    temporary.replace(path)
    plt.close(fig)
    print(path, flush=True)


def _sealed(args):
    seal = json.loads(args.seal.read_text(encoding="utf-8"))
    desc = json.loads(args.manifest.read_text(encoding="utf-8"))["observations"]
    by_key = {row["obs_key"]: row for row in desc}
    frozen = _index(seal["files"], ("obs_key", "arm"))
    expected = {(key, arm) for key in by_key for arm in seal["arms"]}
    if (
        seal["schema"] != SEAL_SCHEMA or seal["public_manifest"] != _file_record(args.manifest)
        or len(by_key) != len(desc) or set(frozen) != expected or not set(ARMS) <= set(seal["arms"])
    ):
        raise ValueError("A complete original Track C prediction seal is required before plotting")
    for (key, arm), proof in frozen.items():
        _, current = _check_pair(args.predictions, key, arm, seal["backend"], by_key[key])
        if current != proof:
            raise ValueError(f"Unsealed plotted prediction: {key}/{arm}")
    return seal, by_key


def _panel(args, seal, case, key, arm):
    _, prediction = request_paths(args.predictions, key, arm, seal["backend"])
    with np.load(prediction, allow_pickle=False) as z:
        material = np.asarray(z["material"], dtype=float).reshape(case.shape)
    tol = 2e-6
    lo = 100*np.mean(material <= case.lower+tol)
    hi = 100*np.mean(material >= case.upper-tol)
    return material, (lo, hi)


def _recon_caption(score, box, measured):
    lo, hi = box
    if not measured:
        values = f"L2 {_number(score, 'rel_l2'):.3f}   背景 {_number(score, 'bg_l2'):.3f}"
        tail = f"IoU {_number(score, 'iou'):.2f}\n盒下/上 {lo:.0f}/{hi:.1f}%"
    elif score["obs_key"] in FRESNEL_2005_IDS:
        values = f"源 {_number(score, 'held_source_res'):.3f}   去互易 {_number(score, 'held_source_reciprocal_res'):.3f}"
        tail = f"盒下/上 {lo:.0f}/{hi:.1f}%"
    else:
        values = f"源 {_number(score, 'held_source_res'):.3f}   收 {_number(score, 'held_receiver_res'):.3f}"
        tail = f"盒下/上 {lo:.0f}/{hi:.1f}%"
    return values+"\n"+tail


def _material_montage(args, seal, scores, ids, labels, name, title, measured=False):
    if not measured:
        from campaign_inputs import load_truth
    methods = ARMS if measured else ("truth",) + ARMS
    nr, nc = len(ids), len(methods)
    row_height = 1.19 if measured else 1.36
    fig, axes = plt.subplots(nr, nc, figsize=(12.1, row_height*nr+1.28), squeeze=False)
    fig.suptitle(title, fontsize=16, fontweight="semibold", x=.16, y=.982, ha="left")
    for i, (key, row_title) in enumerate(zip(ids, labels, strict=True)):
        case = load_public(key, args.bundle)
        if case.measured != measured:
            raise ValueError(f"Wrong specimen type for the montage: {key}")
        unit = "mm" if measured else "λ" if key.startswith(("r13_", "r14_")) else "m"
        width = case.roi_L * (1000 if measured else 1)
        tax = f"{case.ns} 发 × {case.nr} 收\n{int(case.mask.sum())} 个输入复通道\n盒宽 {width:.3g} {unit}"
        for j, method in enumerate(methods):
            ax = axes[i, j]
            if method == "truth":
                material = load_truth(RANDOM_PARENT.get(key, key)).reshape(case.shape)
                label = "对比度真值"
                cap = ""
            else:
                material, box = _panel(args, seal, case, key, method)
                label = LABELS[method]
                cap = _recon_caption(scores[key, method], box, measured)
            image = ax.imshow(material, origin="lower", cmap="viridis", norm=MATERIAL_NORM,
                              interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(label, size=9.3, fontweight="semibold", pad=6)
            if j == 0:
                ax.text(-.12, .56, row_title+"\n"+tax, transform=ax.transAxes,
                        ha="right", va="center", linespacing=1.18, fontsize=8.1)
            if cap:
                ax.text(.5, -.035, cap, transform=ax.transAxes, ha="center", va="top",
                        linespacing=1.10, fontsize=7.4)
    top = 1-.76/fig.get_figheight()
    bottom = (.54 if measured else .68)/fig.get_figheight()
    fig.subplots_adjust(top=top, bottom=bottom, left=.204, right=.91, hspace=.54, wspace=.15)
    bar = fig.colorbar(image, cax=fig.add_axes([.926, .20, .014, .58]),
                       ticks=[0, 1, 2, 4, 8, 12, 20])
    bar.ax.set_ylabel("实对比度 χ", fontsize=9)
    foot = "同一 χ 色标 [0,20]，采用平方根色阶。盒下/上为材料处于其合法盒边界的像素比例。"
    if measured:
        foot += " 源、收分别为未见端口相对复场误差。"
    fig.text(.204, .14/fig.get_figheight(), foot, fontsize=8, color="#526270")
    _save(fig, args.output / (name+".png"))


def _fresnel_label(key):
    objects = (("FoamTwinDielTM", "Twin"), ("FoamDielIntTM", "Int"),
               ("FoamDielExtTM", "Ext"), ("twodielTM_8f", "Two Diel"), ("dielTM_dec8f", "Diel"))
    specimen = next(label for token, label in objects if token in key)
    freq = next(token for token in ("2GHz", "6GHz", "8GHz") if token in key).replace("GHz", " GHz")
    if "__" in key:
        layout = "连续" if key.endswith("__continuous") else "交错"
    else:
        layout = "原档 13 发" if key.endswith("_13tx") else "原档 6 发"
    return f"{specimen} · {freq}\n{layout}"


def _layer_inputs(args, seal):
    exact = _index(_read(args.layers), ("obs_key", "arm", "layer"))
    expected = {(key, arm, str(n)) for keys in LAYER_GROUPS.values() for key in keys for arm in LEARNED
                for n in range(DEPTHS[arm]+1)}
    if not expected <= exact.keys():
        raise ValueError(f"Missing exact original-frequency layer rows: {len(expected-exact.keys())}")
    values = {}
    for keys in LAYER_GROUPS.values():
        for key in keys:
            for arm in LEARNED:
                rp, pp = request_paths(args.predictions, key, arm, seal["backend"])
                fields = tuple(json.loads(rp.read_text(encoding="utf-8"))["trace_fields"])
                with np.load(pp, allow_pickle=False) as z:
                    trace = z["layer_trace"].astype(float)
                if trace.shape != (DEPTHS[arm]+1, len(fields)) or not np.isfinite(trace).all():
                    raise ValueError(f"Invalid auxiliary layer residual trace: {key}/{arm}")
                issues, original = 0, []
                for n in range(len(trace)):
                    row = exact[key, arm, str(n)]
                    issues += row["status"] != "qualified"
                    original.append((_number(row, "exact_relative_data"), _number(row, "max_state_relres"))
                                    if row["status"] == "qualified" else (np.nan, np.nan))
                values[key, arm] = {
                    "aux_data": trace[:, fields.index("aux_relative_data")],
                    "aux_state": trace[:, fields.index("original_state_over_incident")],
                    "exact_data": np.array(original)[:, 0], "exact_state": np.array(original)[:, 1],
                    "unqualified": issues,
                }
    return values


def _quantiles(values):
    columns = [v[np.isfinite(v)] for v in values.T]
    return np.array([np.percentile(col, (25, 50, 75)) if len(col) else [np.nan]*3 for col in columns]).T


def _layer_figure(args, values, prefix, title, ylabel, solid_label, dashed_label, scores=None):
    fig, axes = plt.subplots(3, 2, figsize=(10.7, 8.6), constrained_layout=True)
    fig.suptitle(title, fontsize=16, fontweight="semibold")
    for ax, (name, population) in zip(axes.flat, LAYER_GROUPS.items(), strict=True):
        failed = 0
        for arm in LEARNED:
            y = {}
            for mode in ("exact", "aux"):
                v = np.array([values[key, arm][f"{mode}_{prefix}"] for key in population])
                y[mode] = _quantiles(np.maximum(v, 1e-13))
            n = np.arange(DEPTHS[arm]+1)
            q1, median, q3 = y["exact"]
            c = COLOR[arm]
            ax.fill_between(n, q1, q3, color=c, alpha=.12, linewidth=0)
            ax.plot(n, median, color=c, marker="o", ms=3.5, linewidth=1.45)
            ax.plot(n, y["aux"][1], color=c, linewidth=1.25, linestyle=(0, (4, 2)))
            failed += sum(values[key, arm]["unqualified"] for key in population)
        if scores is not None:
            for base, line in zip(ARMS[:2], (":", "-."), strict=True):
                reference = float(np.median([_number(scores[key, base], "train_res") for key in population]))
                ax.axhline(max(reference, 1e-13), color=COLOR[base], linestyle=line, linewidth=1.15)
        qualifier = f" · 未达资格 {failed} 次" if failed else ""
        ax.set_title(f"{name} · {len(population)} 条观测"+qualifier, loc="left", fontsize=10)
        ax.set_yscale("log")
        ax.set_xticks(np.arange(9))
        ax.set_xlabel("展开层（0 为共同物理初值）")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.22)
    handles = [Line2D([0], [0], color=COLOR[m], label=LABELS[m], linewidth=2) for m in LEARNED]
    handles += [Line2D([0], [0], color="#394E60", label=solid_label, linewidth=1.5),
                Line2D([0], [0], color="#394E60", label=dashed_label, linewidth=1.5,
                       linestyle=(0, (4, 2)))]
    if scores is not None:
        handles.extend(Line2D([0], [0], color=COLOR[arm], label=LABELS[arm], linestyle=line)
                       for arm, line in zip(ARMS[:2], (":", "-."), strict=True))
    fig.legend(handles=handles, loc="outside lower center", frameon=False, ncol=4, fontsize=8.5)
    _save(fig, args.output / f"layer_{prefix}_residuals.png")


def _held(row, split):
    field = f"held_{split}_res"
    if split == "source" and row["obs_key"] in FRESNEL_2005_IDS:
        field = "held_source_reciprocal_res"
    return _number(row, field)


def _timing(args, scores):
    value = json.loads(args.timing.read_text(encoding="utf-8"))
    if value["schema"] != "track_c_fresnel_timing_v1" or set(value["arm_order"]) != set(TIMED_ARMS):
        raise ValueError("Pareto figure requires the repeated Fresnel timing campaign")
    by_case = defaultdict(dict)
    max_drift = 0.
    for row in value["records"]:
        key = row["obs_key"], row["arm"]
        repeat, wall = row["repeat"], _number(row, "wall_s")
        if repeat in by_case[key] or wall <= 0:
            raise ValueError(f"Invalid repeated timing record: {key}/{repeat}")
        by_case[key][repeat] = wall
        scored = scores[key]
        drift = abs(_number(row, "train_res") - _number(scored, "train_res"))
        max_drift = max(max_drift, drift)
        for field in ("selected_endpoint", "network_epoch"):
            if row.get(field) is not None and str(row[field]) != str(scored[field]):
                raise ValueError(f"Timed and sealed {field} differ on {key}/{repeat}")
    expected = {(k, a) for k in FRESNEL_IDS for a in TIMED_ARMS}
    repeats = set(by_case[next(iter(expected))])
    if set(by_case) != expected or len(repeats) < 2 or any(set(v) != repeats for v in by_case.values()):
        raise ValueError("Expected the same two or more measured repeats on 22 conditions and five methods")
    return {k: float(np.median(list(v.values()))) for k, v in by_case.items()}, value["device"], len(repeats), max_drift


def _equal_specimens(values, objects):
    series = defaultdict(list)
    for obj, value in zip(objects, values, strict=True):
        series[obj].append(value)
    return np.mean([np.mean(rows, axis=0) for rows in series.values()], axis=0)


def _frontier(points):
    kept, best = [], np.inf
    for x, y in sorted(map(tuple, points)):
        if y < best:
            kept.append((x, y))
            best = y
    return np.asarray(kept)


def _pareto(args, scores, times, device, repeats, max_drift):
    timing_fields = defaultdict(list)
    for row in _read(args.timing.parent / "timing_endpoint_equivalence.csv"):
        timing_fields[row["obs_key"], row["arm"]].append(row)

    def timed_error(key, arm, split):
        values = timing_fields[key, arm]
        if len(values) != repeats:
            raise ValueError(f"Missing exact timing replicate score: {key}/{arm}/{split}")
        return float(np.median([_held(r, split) for r in values]))

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.7))
    fig.subplots_adjust(left=.082, right=.98, bottom=.15, top=.9, hspace=.35, wspace=.18)
    fig.suptitle(f"Fresnel 复场速度–精度 · {device} · 每条件 {repeats} 次同场计时", fontsize=14, fontweight="semibold")
    for i, (split, keys) in enumerate((
        ("source", FRESNEL_IDS), ("receiver", FRESNEL_2001_IDS+FRESNEL_2005_BALANCED_IDS),
    )):
        a, b = axes[i]
        axis = "未见源" if split == "source" else "未见接收"
        a.set_title(f"{axis} · {len(keys)} 条观测 · 实测配对读数", loc="left")
        b.set_title(f"{axis} · 相对两条长物理的成对差", loc="left")
        a.set_xlabel("端到端墙钟中位数（秒）")
        a.set_ylabel("留出相对复场误差")
        b.set_xlabel("长物理墙钟 / 候选墙钟")
        b.set_ylabel("候选误差 − 长物理误差")
        a.set_xscale("log")
        b.set_xscale("log")
        specimen_ids = [scores[k, ARMS[0]]["material_unit"] for k in keys]
        if len(set(specimen_ids)) != 5:
            raise ValueError(f"Expected five equal-weighted Fresnel specimens for {split}")
        summaries = []
        for arm in TIMED_ARMS:
            points = [(times[k, arm], timed_error(k, arm, split)) for k in keys]
            ts, es = np.array(points).T
            a.scatter(ts, es, marker=MARKER[arm], color=COLOR[arm], s=19, alpha=.40, zorder=2)
            average = _equal_specimens(points, specimen_ids)
            a.scatter(*average, color=COLOR[arm], marker=MARKER[arm], s=94,
                      edgecolor="white", linewidth=1, zorder=4)
            summaries.append(average)
            if arm in TIMED_ARMS[:2]:
                continue
            for offset, baseline in enumerate(TIMED_ARMS[:2]):
                speed = [times[k, baseline]/times[k, arm] for k in keys]
                error = [timed_error(k, arm, split)-timed_error(k, baseline, split) for k in keys]
                color = dict(color=COLOR[arm]) if offset == 0 else dict(facecolor="none", edgecolor=COLOR[arm])
                b.scatter(speed, error, marker=MARKER[arm], s=28, linewidth=.8, alpha=.53, **color)
        front = _frontier(summaries)
        if len(front) > 1:
            a.plot(*front.T, color="#30445D", linestyle=(0, (4, 2)), linewidth=1.15, zorder=3)
        a.axhline(1., color="#8997A3", linewidth=.9, linestyle=":")
        b.axhline(0, color="#566473", linewidth=.9)
        b.axvline(5, color="#566473", linewidth=.9, linestyle=(0, (4, 2)))
        left, right = b.get_xlim()
        bottom, top = b.get_ylim()
        if 5 < right and bottom < 0:
            b.fill_between([max(5, left), right], bottom, min(0., top), color="#E3F3E9", zorder=0)
        b.set_xlim(left, right)
        b.set_ylim(bottom, top)
        for ax in (a, b):
            ax.grid(alpha=.17)
    handles = [Line2D([0], [0], linestyle="", marker=MARKER[m], color=COLOR[m], label=LABELS[m])
               for m in TIMED_ARMS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .054),
               ncol=5, frameon=False, fontsize=9)
    fig.text(.5, .022, "左大点为五件实物等权均值，连线为其 Pareto 前沿，横虚线为零散射预测。\n"
             f"右实心对 Soft-CIE，空心对 Stage 1。原六组源轴去互易。复计训练残差最大差 {max_drift:.2g}。",
             ha="center", fontsize=8.5, linespacing=1.18)
    _save(fig, args.output / "fresnel_speed_accuracy_pareto.png")


def _grid_figure(args, backend):
    from grid_transfer import PARENTS, _validate_all

    sealed = json.loads(args.grid_seal.read_text(encoding="utf-8"))
    config = SimpleNamespace(primary=args.manifest, directory=args.grid_bundle, arms=tuple(sealed["arms"]),
                             predictions24=args.predictions, predictions36=args.grid_predictions,
                             backend=backend)
    verified = _validate_all(config)
    if any(sealed.get(k) != v for k, v in verified.items()):
        raise ValueError("Paired grid comparison requires the complete secondary seal")
    rows = _index(_read(args.grid_scores), ("material_unit", "arm", "inverse_side"))
    n = len(PARENTS)
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.25), constrained_layout=True)
    fig.suptitle(f"同一带噪观测的双反演网格 · R13/R14 · {n} 件材料", fontsize=14, fontweight="semibold")
    for ax, (field, pretty) in zip(axes, (
        ("rel_l2", "各自原网格全图 L2"),
        ("bg_l2", "各自原网格背景 L2"),
        ("common12_rel_l2", "共同 12² 网格全图 L2"),
    ), strict=True):
        high = 0.
        for arm in sealed["arms"]:
            x, y = np.array([[_number(rows[k, arm, side], field) for side in ("24", "36")] for k in PARENTS]).T
            ax.scatter(x, y, color=COLOR[arm], marker=MARKER[arm], s=24, alpha=.54)
            ax.scatter(np.median(x), np.median(y), color=COLOR[arm], marker=MARKER[arm],
                       s=77, edgecolor="white", linewidth=.7)
            high = max(high, float(x.max()), float(y.max()))
        limit = high*1.04
        ax.plot([0, limit], [0, limit], color="#526270", alpha=.55, linestyle=(0, (4, 2)))
        ax.set(xlim=(0, limit), ylim=(0, limit), title=pretty, xlabel="24²", ylabel="36²")
        ax.set_aspect("equal")
        ax.grid(alpha=.15)
    handles = [Line2D([0], [0], linestyle="", marker=MARKER[m], color=COLOR[m], label=LABELS[m])
               for m in sealed["arms"]]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    _save(fig, args.output / "paired_inverse_grid.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE/"PUBLIC_MANIFEST.json")
    parser.add_argument("--bundle", type=Path, default=SUPPLEMENT_BUNDLE)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, default=HERE/"predictions_cuda")
    parser.add_argument("--scores", type=Path, default=HERE/"offline/scores.csv")
    parser.add_argument("--layers", type=Path, default=HERE/"offline/layers.csv")
    parser.add_argument("--timing", type=Path, default=HERE/"offline/time_fresnel.json")
    parser.add_argument("--output", type=Path, default=HERE/"figures")
    parser.add_argument("--grid-seal", type=Path)
    parser.add_argument("--grid-bundle", type=Path, default=HERE/"grid_transfer_public")
    parser.add_argument("--grid-predictions", type=Path)
    parser.add_argument("--grid-scores", type=Path, default=HERE/"offline/grid_scores.csv")
    args = parser.parse_args()
    if bool(args.grid_seal) != bool(args.grid_predictions):
        parser.error("Pair --grid-seal and --grid-predictions to render the grid figure")
    _style()
    seal, desc = _sealed(args)
    scores = _index(_read(args.scores), ("obs_key", "arm"))
    expected = {(k, a) for k in desc for a in ARMS}
    if not expected <= scores.keys() or any(scores[k]["backend"] != seal["backend"] for k in expected):
        raise ValueError("Offline scores must cover the sealed Track C arms and backend")
    traces = _layer_inputs(args, seal)
    times, device, repeats, drift = _timing(args, scores)
    _material_montage(args, seal, scores, ARRAY_IDS, ARRAY_LABELS, "srap_010_arrays",
                      "s2d_010 跨阵列复核 · 同一材料")
    _material_montage(args, seal, scores, AUSTRIA_IDS, AUSTRIA_LABELS, "austria_six",
                      "Austria · 同模板六条采集条件")
    for cohort, name, title in (
        (FRESNEL_2001_IDS, "fresnel_2001_balanced", "Fresnel 2001 · 四条配平采集"),
        (FRESNEL_2005_IDS, "fresnel_2005_original", "Fresnel 2005 · 六条原档采集"),
        (FRESNEL_2005_BALANCED_IDS, "fresnel_2005_balanced", "Fresnel 2005 · 十二条配平采集"),
    ):
        _material_montage(args, seal, scores, cohort, [_fresnel_label(k) for k in cohort],
                          name, title, measured=True)
    _layer_figure(args, traces, "data", "各层端口拟合 · 原 Maxwell 正演与辅助电流",
                  "相对训练复场残差", "原频正演中位及四分位带", "辅助电流中位", scores=scores)
    _layer_figure(args, traces, "state", "各层状态方程 · 数值资格与辅助缺口",
                  "各自归一化状态残差", "原频求解逐源最大值", "辅助缺口 / 入射范数")
    _pareto(args, scores, times, device, repeats, drift)
    if args.grid_seal:
        _grid_figure(args, seal["backend"])


if __name__ == "__main__":
    main()
