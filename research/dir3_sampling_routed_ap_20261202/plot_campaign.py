"""Render the frozen factorial, observed-port scores, and blind material galleries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from data import DATA
from run_campaign import HERE, case_id_of, cases_from_manifest


LABELS = {
    "soft_cie": "Soft-Visible CIE", "hard_cie": "Hard CIE", "nie": "NIE", "som": "SOM", "dbim": "DBIM",
    "air_pr_reset": "A · Air + PR reset", "init_pr_reset": "B · Sampling + PR reset",
    "air_ap": "C · Air + Routed AP", "init_ap": "D · Sampling + Routed AP", "init_no_ap": "Sampling + Soft CIE",
}
ARMS = tuple(LABELS)
MAIN_GROUPS = ("part1", "srap", "history", "fresnel_2001", "fresnel_2005")
MAIN_LABELS = ("Part 1", "SRAP", "Nov 20 replay", "Fresnel 2001", "Fresnel 2005")
COLORS = ("#267087", "#557f4f", "#a86f30", "#873f69", "#595193")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 155, "font.family": "DejaVu Sans",
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#263343", "text.color": "#172431", "axes.edgecolor": "#bec7cd"})


def rows_from(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def numeric(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else np.nan


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def factorial(results, out):
    rows = {(row["slice"], row["effect"]): row for row in rows_from(results / "factorial.csv")}
    terms = ("sampling_alone", "sampling_with_ap", "ap_from_air", "ap_after_sampling", "interaction", "joint_vs_soft")
    names = ("A − B  Sampling from air", "C − D  Sampling with AP", "A − C  AP from air", "B − D  AP after sampling",
             "B + C − A − D  Interaction", "Soft CIE − D  Combined")
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 4.7), sharey=True, layout="constrained")
    for ax, pairs, heading, xlabel in ((axes[0], range(3), "Cross-grid synthetic", "Paired reduction in material relative L2"),
                                      (axes[1], range(3, 5), "Microwave chamber", "Paired reduction in double-held field error")):
        levels = np.arange(len(terms))[::-1]
        for offset, index in zip(np.linspace(-.20, .20, len(pairs)), pairs, strict=True):
            group, label, color = MAIN_GROUPS[index], MAIN_LABELS[index], COLORS[index]
            block = [rows[(group, term)] for term in terms]
            mean = np.asarray([numeric(row, "mean") for row in block])
            lower = np.asarray([numeric(row, "lo95") for row in block])
            upper = np.asarray([numeric(row, "hi95") for row in block])
            ax.errorbar(mean, levels + offset, xerr=np.vstack((np.maximum(mean-lower, 0), np.maximum(upper-mean, 0))),
                        fmt="o", ms=4, color=color, capsize=2.5, label=label)
        ax.axvline(0., color="#77878c", lw=1, ls="--")
        ax.set(xlabel=xlabel, title=heading, ylim=(-.6, len(terms)-.4))
        ax.legend(loc="best", frameon=False)
        ax.grid(axis="x", color="#dce3e8", alpha=.75)
    axes[0].set_yticks(np.arange(len(terms))[::-1], names)
    fig.suptitle("Routed AP and Sampling-Init · matched effects with object-cluster 95% intervals", fontsize=13, fontweight="bold")
    save(fig, out / "factorial.png")


def seed_figures(results, out):
    rows = rows_from(results / "samplers.csv")
    groups = ("part1", "srap", "history", "austria", "tm_bound", "fresnel")
    samplers = ("osm", "dsm", "lsm", "focus")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1), layout="constrained")
    for index, name in enumerate(samplers):
        subset = [row for row in rows if row["sampler"] == name]
        center = np.arange(len(groups)) + (index - 1.5) * .18
        for ax, key, title in ((axes[0], "qualified", "Qualified seed"), (axes[1], "full_candidate_by_50ms", "Qualified within 50 ms"),
                               (axes[2], "indicator_iou", "Support overlap at 50% of peak")):
            values = []
            for group in groups:
                bin_rows = [row for row in subset if row["group"] == group]
                if key == "indicator_iou":
                    raw = [numeric(row, key) for row in bin_rows if row.get(key)]
                    value = np.median(raw) if raw else np.nan
                else:
                    value = sum(row[key] == "True" for row in bin_rows) / max(1, len(bin_rows))
                values.append(value)
            ax.bar(center, values, width=.17, color=COLORS[index], label=name.upper())
            ax.set_xticks(np.arange(len(groups)), ("Part 1", "SRAP", "Nov 20", "Austria", "Shell", "Fresnel"), rotation=24)
            ax.set(title=title, ylim=(0, 1))
            ax.grid(axis="y", color="#dce3e8", alpha=.5)
    axes[0].legend(ncol=2, frameon=False, loc="best")
    fig.suptitle("From sampling indicators to original-frequency amplitudes", fontweight="bold", fontsize=13)
    save(fig, out / "sampling.png")


def fresnel_scores(observations, scores, out):
    lookup = {(r["observation_id"], r["arm"]): r for r in scores}
    ids = [case_id_of(row) for row in observations if row["group"] == "fresnel"]
    labels = [name.replace("__dir3_recip_unique", "").replace("fresnel_2001_", "01 ").replace("Foam", "").replace("__", " · ")
              for name in ids]
    values = np.array([[numeric(lookup.get((case, arm), {}), "held_double") for arm in ARMS] for case in ids])
    valid = values[np.isfinite(values)]
    high = max(1.10, float(np.quantile(valid, .95))) if len(valid) else 1.1
    fig, ax = plt.subplots(figsize=(11, 7.9), layout="constrained")
    view = ax.imshow(values, cmap="cividis_r", vmin=0., vmax=high, aspect="auto", interpolation="nearest")
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.2f}" if np.isfinite(value) else "–", ha="center", va="center",
                    color="white" if np.isfinite(value) and value > high*.59 else "#172431", fontsize=7.4)
    ax.set_xticks(np.arange(len(ARMS)), [LABELS[a] for a in ARMS], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(ids)), labels, fontsize=7.5)
    ax.set(title="Fresnel double holdout · original complex-field relative error")
    fig.colorbar(view, ax=ax, shrink=.88, extend="max", label="Relative error")
    save(fig, out / "fresnel_double_holdout.png")


def read_result(sealed, oid, arm):
    file = sealed / oid / f"{arm}.json"
    if not file.exists():
        return None, {}
    rec = json.loads(file.read_text())
    if rec["status"] != "sealed":
        return None, {}
    with np.load(file.with_suffix(".npz"), allow_pickle=False) as store:
        payload = {key: store[key] for key in store.files}
    return rec["result"], payload


def raster(data, shape, norm, ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if data is not None:
        ax.imshow(data.reshape(shape), norm=norm, cmap="viridis", origin="lower", interpolation="nearest")


def gallery_case(case, data, scores, sealed, out, *, reference=False):
    oid = case_id_of(case)
    lookup = {row["arm"]: row for row in scores if row["observation_id"] == oid}
    shape = tuple(case["shape"])
    if reference:
        with np.load(data / "offline" / f"{oid}.npz", allow_pickle=False) as ref:
            truth = ref["material"]
        row = [("Reference material", truth, None)]
        top = float(max(1., min(float(case["bounds"][1]), 1.15 * truth.max())))
    else:
        row = []
        top = min(3.0, float(case["bounds"][1]))
    for arm in ARMS:
        result, arrays = read_result(sealed, oid, arm)
        material = None if result is None else arrays[result["selected_m"]["array"]]
        score = numeric(lookup.get(arm, {}), "relative_l2" if reference else "held_double")
        name = LABELS[arm] + (f"\nerror {score:.3f}" if np.isfinite(score) else "")
        if material is not None and material.max() > top + 1e-5:
            name += f" · max {material.max():.2g}"
        row.append((name, material, score))
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.5), layout="constrained")
    norm = Normalize(vmin=0, vmax=top, clip=True)
    for ax, (name, material, _) in zip(axes.ravel(), row):
        raster(material, shape, norm, ax)
        ax.set_title(name, fontsize=8.3, loc="center")
    for ax in axes.ravel()[len(row):]:
        ax.axis("off")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=axes, shrink=.7,
                 label="Real contrast χ (clipped at the shared colorbar maximum)")
    fig.suptitle(oid, fontsize=11, fontweight="bold")
    save(fig, out)


def shell(case, data, sealed, out):
    oid = case_id_of(case)
    result, arrays = read_result(sealed, oid, "init_pr_reset")
    if result is None:
        return
    with np.load(data / "offline" / f"{oid}.npz", allow_pickle=False) as ref:
        truth, bad = ref["material"], ref["certificate_vertex"]
    init = result["initializer"]
    names = ("osm", "dsm", "lsm", "focus")
    m = tuple(case["shape"])
    fig, axes = plt.subplots(2, 5, figsize=(10.8, 4.6), layout="constrained")
    physical_norm, normalized_norm = Normalize(0, 3), Normalize(0, 1)
    raster(truth, m, physical_norm, axes[0, 0])
    raster(bad, m, physical_norm, axes[1, 0])
    axes[0, 0].set_title("Reference shell")
    axes[1, 0].set_title("Historical wrong vertex")
    for index, name in enumerate(names, start=1):
        diag = init.get("indicator_maps", {}).get(name)
        graphic = arrays[diag["array"]] if diag is not None else None
        if graphic is not None and graphic.max() > 0:
            graphic = graphic / graphic.max()
        raster(graphic, m, normalized_norm, axes[0, index])
        axes[0, index].set_title(f"{name.upper()} indicator")
        calib = init.get("calibrated_m", {}).get(name)
        estimate = arrays[calib["array"]] if calib is not None else np.zeros_like(truth)
        raster(estimate, m, physical_norm, axes[1, index])
        suffix = f"Φ={.5 * init['calibrated_rel_sse'][name]:.3f}" if calib is not None else "Air retained"
        axes[1, index].set_title(suffix, fontsize=8)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=physical_norm, cmap="viridis"), ax=axes[1], shrink=.83, label="χ")
    fig.suptitle("2.5λ closed shell · " + case["condition"].replace("_", " "), fontweight="bold")
    save(fig, out)


def gallery_index(observations, directory):
    lines = ["# Fresnel 暗室双留出盲图", "",
             "全部 22 张图由封存材料生成。10 个方法在一张图内使用同一个实对比度色标 0–3，"
             "超出色标的峰值直接标在图上。标在每个方法下的误差来自原频双留出复场。实物材料图未参与算法或评分。", "",
             "![22 套测量的一致双留出误差矩阵](figures/fresnel_double_holdout.png)", "",
             "![连续与交错配平的源收端口角色](figures/fresnel_matched_masks.png)", "",
             "[报告](REPORT_DIR3_ZH.md) · [数据与互易折叠](DATA_CONTRACT_ZH.md) · [逐案数据](results/audit/scores.csv)", ""]
    groups = {"fresnel_2001": "2001 配平", "fresnel_2005_original": "2005 原组的双留出版本",
              "fresnel_2005_balanced": "2005 连续与交错配平"}
    for group, heading in groups.items():
        lines.extend((f"## {heading}", ""))
        for case in observations:
            if case.get("measured_group") != group:
                continue
            identifier = case_id_of(case)
            count = case["held_channels"]["double"]
            lines.extend((f"<details><summary><strong>{identifier}</strong> · {count} 条双留出端口</summary>",
                          f'<img alt="{identifier} 各臂盲图" src="figures/fresnel/{identifier}.png" loading="lazy">',
                          "</details>", ""))
    (directory / "FRESNEL_GALLERY_ZH.md").write_text("\n".join(lines), encoding="utf-8")


def split_example(data, out):
    colors = ("#f2f4f5", "#254f70", "#8b9cb5", "#ddaa70", "#af407d")
    folds = ("train_mask", "source_only", "receiver_only", "double")
    labels = ("Unassigned", "Fit", "Source only", "Receiver only", "Double held")
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 5), layout="constrained")
    for ax, condition in zip(axes, ("continuous", "interleaved"), strict=True):
        oid = f"fresnel_2005_FoamTwinDielTM_8GHz__{condition}"
        with np.load(data / "offline" / f"{oid}.npz", allow_pickle=False) as package:
            masks = [package[key] for key in folds]
        image = sum(code * mask.astype(int) for code, mask in enumerate(masks, 1))
        ax.imshow(image, origin="lower", aspect="auto", cmap=ListedColormap(colors), vmin=0, vmax=4,
                  interpolation="nearest")
        ax.set(xlabel="Source index", ylabel="Receiver index", title=condition.capitalize() +
               f" · {masks[0].sum()} fit and {masks[-1].sum()} double held")
    handles = [Patch(facecolor=color, label=label) for color, label in zip(colors, labels, strict=True)]
    fig.legend(handles=handles, ncols=len(labels), loc="outside lower center", frameon=False)
    fig.suptitle("Fresnel 2005 · same scoring edges and two training layouts", fontweight="bold")
    save(fig, out / "fresnel_matched_masks.png")


def route_scatter(source, out):
    if not source.is_file():
        return
    record = json.loads(source.read_text())
    lookup = {x["observation_id"]: x["group"] for x in record["included"]}
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for group, color in zip(("part1", "srap", "history", "austria", "fresnel"), COLORS, strict=True):
        data = []
        for oid, result in record["cases"].items():
            if lookup[oid] != group or result["status"] != "complete":
                continue
            values = result["routed_over_random_median"]
            x, y = values["propagation_per_current"], values["rescattered_return_per_current"]
            if x and y and x > 0 and y > 0:
                data.append((x, y))
        if data:
            ax.scatter(*np.asarray(data).T, alpha=.75, s=26, label=group.upper(), color=color)
    ax.axhline(1, c="#667681", ls="--", lw=.8)
    ax.axvline(1, c="#667681", ls="--", lw=.8)
    ax.set(xlabel="Internal propagation / random weak modes",
           ylabel="Multiscattered return / random weak modes",
           title="Same sealed material and receiver-mask group")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.grid(alpha=.25)
    ax.legend(frameon=False, loc="upper left")
    save(fig, out / "route_return.png")


def shell_menu(observations, data, menus, out):
    shell_cases = [row for row in observations if row["group"] == "tm_bound"]
    if len(shell_cases) != 2 or not (menus / "summary.json").is_file():
        return
    fig, axes = plt.subplots(2, 6, figsize=(12.5, 4.8), layout="constrained")
    norm = Normalize(0, 3)
    for row, case in zip(axes, shell_cases, strict=True):
        identifier = case_id_of(case)
        records = json.loads((menus / f"{identifier}.json").read_text())
        shape = tuple(case["shape"])
        with np.load(data / "offline" / f"{identifier}.npz", allow_pickle=False) as reference:
            raster(reference["material"], shape, norm, row[0])
            raster(reference["certificate_vertex"], shape, norm, row[1])
        row[0].set_title(f"Reference shell\nloss = {case['loss']:.2f}")
        row[1].set_title(f"Strict wrong vertex\nΦ = {records['vertex_phi']:.3f}")
        with np.load(menus / f"{identifier}.npz", allow_pickle=False) as archive:
            for axis, name in zip(row[2:], ("osm", "dsm", "lsm", "focus"), strict=True):
                best = min((trial for trial in records["proposals"] if trial["sampler"] == name),
                           key=lambda trial: trial["phi"])
                raster(archive[best["id"] + "_m"], shape, norm, axis)
                axis.set_title(f"{name.upper()} · Φ {best['phi']:.3f}\nCavity RMS {best['original_cavity_rms']:.3f}", fontsize=8.7)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=axes, shrink=.75, label="χ")
    fig.suptitle("2.5λ closed shell · lowest audited Φ from each frozen morphology", fontweight="bold")
    save(fig, out / "shell_menu.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.json")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--sealed", type=Path, default=HERE / "results/main")
    parser.add_argument("--scores", type=Path, default=HERE / "results/audit/scores.csv")
    parser.add_argument("--summary", type=Path, default=HERE / "results/summary")
    parser.add_argument("--route-audit", type=Path, default=HERE / "results/route_return_audit.json")
    parser.add_argument("--shell-menu", type=Path, default=HERE / "results/shell_menu_audit")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    manifest = cases_from_manifest(args.manifest)
    scores = rows_from(args.scores)
    factorial(args.summary, args.out)
    seed_figures(args.summary, args.out)
    fresnel_scores(manifest, scores, args.out)
    split_example(args.data, args.out)
    route_scatter(args.route_audit, args.out)
    shell_menu(manifest, args.data, args.shell_menu, args.out)
    examples = {"s2d_001__pw180_10x20", "s2d_001__pw120_10x20", "la180_double_rings_eps4p0",
                "va1_hold_007__arc12010", "va1_hold_007__half10", "va1_hold_000__full20"}
    for case in manifest:
        case_id = case_id_of(case)
        if case["group"] == "fresnel":
            gallery_case(case, args.data, scores, args.sealed, args.out / "fresnel" / f"{case_id}.png")
        elif case["group"] == "tm_bound" or case_id in examples:
            gallery_case(case, args.data, scores, args.sealed, args.out / "synthetic" / f"{case_id}.png", reference=True)
            if case["group"] == "tm_bound":
                shell(case, args.data, args.sealed, args.out / f"shell_{case['condition']}.png")
    gallery_index(manifest, args.out.parent)


if __name__ == "__main__":
    main()
