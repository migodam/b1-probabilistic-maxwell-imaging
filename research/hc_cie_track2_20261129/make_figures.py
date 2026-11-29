"""Render the paid trajectories and audited material maps on shared scales."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from solver import ARMS
from inputs_model import CLEAN, HERE, LEGACY, MEASURED, load, load_truth
from run_study import BASIN_ARMS, BASIN_CASES, LONG_STEPS, MEASURED_ARMS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
from scipy import linalg as la

COLORS = dict(zip(ARMS, ("#6b7280", "#d48b22", "#2f5ba6", "#9270ac",
                         "#16877d", "#65a043", "#c23b4a", "#171c29")))
STYLES = dict(zip(ARMS, (":", "-.", "--", ":", "--", "-.", "-", "-")))
LABEL = dict(zip(ARMS, ("Native Dual", "NFFT-SOM-CIE", "Soft-Visible Dual", "F0 shared hard",
                        "F1 real", "F1-PC", "D1 complex β", "D2 virtual loss")))
SHORT = dict(zip(ARMS, ("Native", "NFFT", "Soft", "F0", "F1", "F1-PC", "D1", "D2")))

CASE_LABEL = {
    LEGACY: "Austria 180°, 150² → 32², 10% noise", CLEAN: "Austria 180°, exact 32², no noise",
    "austria_eps4_400MHz": "Austria εr=4 · 400 MHz",
    "austria_eps3p5_600MHz": "Austria εr=3.5 · 600 MHz",
    "austria_eps7_400MHz": "Austria εr=7 · 400 MHz",
    "austria_eps5p5_400MHz": "Austria εr=5.5 · 400 MHz",
    "austria_eps4_400MHz_sparse8tx": "Austria εr=4 · 8 illuminations",
    "new_double_rings": "Archived strong double rings",
    **{m: m.replace("TM_", " · ").replace("GHz_", " GHz · ").replace("tx", " tx")
       for m in MEASURED},
}


def read_table(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def title(case):
    return CASE_LABEL.get(case, case.replace("r13_fresh_", "R13 "))


def style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(color="#a1a8b2", alpha=.24, linewidth=.6)


def line(ax, arm, x, y, **kwargs):
    ax.plot(x, y, color=COLORS[arm], linestyle=STYLES[arm], label=LABEL[arm],
            linewidth=1.85 if arm in ("f1", "d1", "d2") else 1.35, **kwargs)


def finish(fig, output, name):
    fig.savefig(output / (name + ".png"), dpi=160, facecolor="white")
    plt.close(fig)


def long_plots(results, output, suite, periods):
    checkpoints = read_table(results / f"{suite}_checkpoints.csv")
    path = np.load(results / f"{suite}_trajectories.npz", allow_pickle=False)
    for case, suffix in ((LEGACY, "noisy"), (CLEAN, "clean")):
        fig, axes = plt.subplots(5, len(periods), figsize=(5.3 * len(periods), 13.3),
                                 layout="constrained", squeeze=False)
        for c, N in enumerate(periods):
            axes[0, c].set_title(f"{N:,} updates per stage", fontweight="semibold")
            for arm in ARMS:
                pre = f"{case}__{arm}__zero__{N}"
                traj = path[pre + "__material_metrics"]
                parsed = [r for r in checkpoints if r["case"] == case and r["arm"] == arm
                          and int(r["steps_per_stage"]) == N]
                its = np.asarray([int(r["step"]) for r in parsed])
                for j in range(3):
                    line(axes[j, c], arm, np.arange(len(traj)), traj[:, j])
                line(axes[3, c], arm, its, [float(r["physical_relative_error"]) for r in parsed])
                line(axes[4, c], arm, its, [float(r["incumbent_relative_L2"]) for r in parsed])
            for row in range(len(axes)):
                ax = axes[row, c]
                ax.set_xlim(0, N * 3)
                for mark in (N, N * 2):
                    ax.axvline(mark, color="#64748b", alpha=.35, linewidth=.8)
                style(ax)
                if row in (0, 1, 4):
                    ax.axhline(.5, color="#8993a1", linestyle=":", linewidth=.8)
                if row == 2:
                    ax.axhline(.7, color="#8993a1", linestyle=":", linewidth=.8)
                    ax.set_ylim(0, 1)
            axes[-1, c].set_xlabel("Total current/material updates")
        for i, y in enumerate(("All-cell relative L2", "Interior relative L2", "IoU",
                               "Original-Maxwell train residual", "Incumbent material L2")):
            axes[i, 0].set_ylabel(y)
        fig.suptitle(title(case), fontsize=15, fontweight="semibold")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", frameon=False,
                   ncols=min(len(ARMS), 4 if len(periods) == 1 else len(ARMS)))
        finish(fig, output, f"{suite}_trajectory_{suffix}")
    path.close()


def first_stage_plot(results, output):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.9), layout="constrained", sharex=True)
    with np.load(results / "long_trajectories.npz", allow_pickle=False) as data:
        for col, case in enumerate((LEGACY, CLEAN)):
            stem = f"{case}__soft__zero__1500"
            m = data[stem + "__material_metrics"][:1501, 0]
            energy = data[stem + "__steps"][:1500, 7]
            minimum = int(np.argmin(m[1:])) + 1
            axes[0, col].set_title("Cross-grid, 10% noise" if col == 0 else "Same grid, noiseless")
            for row, (x, values, color) in enumerate((
                (np.arange(1501), m, "#bf3e55"), (np.arange(1, 1501), energy, "#25687f")
            )):
                ax = axes[row, col]
                ax.plot(x, values, linewidth=1.85, color=color)
                ax.axvline(minimum, c="#59667c", lw=1, ls="--")
                y = values[minimum] if row == 0 else values[minimum - 1]
                ax.scatter([minimum, 1500], [y, values[-1]], color=color, zorder=3, s=20)
                style(ax)
            axes[1, col].set_xlabel("Updates within the first stage")
    axes[0, 0].set_ylabel("Material relative L2")
    axes[1, 0].set_ylabel("Shared CIE energy")
    fig.suptitle("Soft-Visible Dual · first stage with fixed βj = βm = 6", fontweight="bold")
    finish(fig, output, "soft_first_stage_witness")


def grid_image(ax, case, material, max_chi, axes_labels=False):
    grid = case.centers.reshape(case.shape + (2,))
    m = material.reshape(case.shape)
    if abs(grid[1, 0, 0] - grid[0, 0, 0]) > abs(grid[1, 0, 1] - grid[0, 0, 1]):
        m = m.T
    x, y = case.centers.T
    extent = [x.min() - case.dx / 2, x.max() + case.dx / 2,
              y.min() - case.dx / 2, y.max() + case.dx / 2]
    im = ax.imshow(m, extent=extent, origin="lower", norm=PowerNorm(.58, vmin=0, vmax=max_chi),
                   cmap="magma", interpolation="nearest")
    if not axes_labels:
        ax.set_xticks([])
        ax.set_yticks([])
    return im


def selected_material(runs, case, arm, steps=500):
    with np.load(runs / f"{case}__{arm}__zero__{steps}.npz", allow_pickle=False) as data:
        return data["material"]


def long_maps(results, output, runs, suite, periods):
    scores = read_table(results / f"{suite}_scores.csv")
    reduce = ("native", "nfft", "soft", "f1", "f1_pc", "d1", "d2")
    for case_id, suffix in ((LEGACY, "noisy"), (CLEAN, "clean")):
        case = load(case_id)
        truth = load_truth(case_id)
        fig, axes = plt.subplots(len(periods), len(reduce) + 1, figsize=(15.8, 2.8 * len(periods)),
                                 squeeze=False, layout="constrained")
        for i, N in enumerate(periods):
            rows = [r for r in scores if r["case"] == case_id and r["view"] == "nominal"
                    and int(r["steps_per_stage"]) == N]
            lookup = {r["arm"]: r for r in rows}
            images = [truth] + [selected_material(runs, case_id, arm, N) for arm in reduce]
            max_chi = max(float(m.max()) for m in images)
            for j, m in enumerate(images):
                im = grid_image(axes[i, j], case, m, max_chi)
                if i == 0:
                    axes[i, j].set_title("Reference" if j == 0 else SHORT[reduce[j - 1]], fontsize=10)
                if j:
                    row = lookup[reduce[j - 1]]
                    axes[i, j].set_xlabel(f"L2 {float(row['relative_L2']):.3f}   IoU {float(row['IoU']):.3f}", fontsize=8)
                else:
                    axes[i, j].set_ylabel(f"{N:,} / stage")
            fig.colorbar(im, ax=list(axes[i, :]), shrink=.78, label="χ")
        fig.suptitle(title(case_id) + " · paid selection by original-Maxwell objective", fontsize=13)
        finish(fig, output, f"{suite}_maps_{suffix}")


def basin_plots(results, output, runs):
    rows = read_table(results / "basin_success_rates.csv")
    rates = {(r["case"], r["arm"], r["view"]): r for r in rows}
    channels = ("nominal", "equal_CPU", "equal_FFT")
    fig, axes = plt.subplots(1, len(channels), figsize=(16.2, 5.3), layout="constrained", sharey=True)
    for ax, view in zip(axes, channels):
        image = np.array([[int(rates[(c, a, view)]["successes"]) for a in BASIN_ARMS] for c in BASIN_CASES])
        im = ax.imshow(image, cmap="GnBu", vmin=0, vmax=10, aspect="auto")
        for i, case in enumerate(BASIN_CASES):
            for j, arm in enumerate(BASIN_ARMS):
                item = rates[(case, arm, view)]
                num = int(item["successes"])
                ax.text(j, i, f"{num}/{item['tested']}", ha="center", va="center",
                        color="white" if num > 5 else "#202f43", fontsize=10)
        ax.set_xticks(range(len(BASIN_ARMS)), [SHORT[a] for a in BASIN_ARMS])
        ax.set_yticks(range(len(BASIN_CASES)), [title(c) for c in BASIN_CASES])
        ax.set_title({"nominal": "Equal updates", "equal_CPU": "Equal paid CPU", "equal_FFT": "Equal paid FFT"}[view])
    fig.suptitle("Joint material recovery across the same ten starting points", fontsize=15, fontweight="semibold")
    fig.colorbar(im, ax=list(axes), shrink=.8, label="Starts satisfying all three thresholds")
    finish(fig, output, "basin_success_rates")
    gallery("basin", BASIN_CASES, BASIN_ARMS, results, output, runs)


def gallery(suite, cases, arms, results, output, runs, case_reader=load, truth_reader=load_truth):
    rows = read_table(results / f"{suite}_scores.csv")
    lookup = {(r["case"], r["arm"]): r for r in rows
              if r["view"] == "nominal" and r["initial"] == "zero"}
    measured = suite == "measured"
    ncols = len(arms) if measured else len(arms) + 1
    fig, axes = plt.subplots(len(cases), ncols, figsize=(2.04 * ncols, 1.98 * len(cases)),
                             squeeze=False, layout="constrained")
    for i, case_id in enumerate(cases):
        case = case_reader(case_id)
        predictions = [selected_material(runs, case_id, arm) for arm in arms]
        images = predictions if measured else [truth_reader(case_id)] + predictions
        max_chi = case.upper if measured else max(float(m.max()) for m in images)
        for j, m in enumerate(images):
            ax = axes[i, j]
            im = grid_image(ax, case, m, max_chi)
            if j == 0:
                ax.set_ylabel(title(case_id), rotation=0, ha="right", va="center", fontsize=8)
            if j or measured:
                arm = arms[j if measured else j - 1]
                if i == 0:
                    ax.set_title(SHORT[arm], fontsize=10)
                r = lookup[case_id, arm]
                if measured:
                    err = float(r["heldout_relative_complex_L2"])
                    ax.set_xlabel(f"Held-source L2 {err:.3f}", fontsize=8)
                else:
                    ax.set_xlabel(f"L2 {float(r['relative_L2']):.3f}   IoU {float(r['IoU']):.3f}", fontsize=7.5)
            elif i == 0:
                ax.set_title("Reference")
        if not measured:
            fig.colorbar(im, ax=list(axes[i, :]), shrink=.75, label="χ")
    if measured:
        fig.colorbar(im, ax=list(axes.ravel()), shrink=.75, label="χ")
    fig.suptitle("Fresnel 2005 · blind material maps" if measured else "Zero-start reconstructions",
                 fontsize=14, fontweight="semibold")
    finish(fig, output, f"{suite}_maps")


def joint_state_plot(output, rows):
    """PCA on equally scaled material and auxiliary-current checkpoint blocks."""
    panels = len(rows)
    fig, axes = plt.subplots(1, panels, figsize=(6 * panels, 5.05), squeeze=False, layout="constrained")
    for ax, (case_id, steps, directory, arms) in zip(axes.ravel(), rows):
        Js, Ms, info = [], [], []
        for arm in arms:
            file = directory / f"{case_id}__{arm}__zero__{steps}.npz"
            with np.load(file, allow_pickle=False) as data:
                mats = data["materials"]
                current = data["aux_checkpoints"].reshape(len(mats), -1)
            info.append((arm, len(mats)))
            Js.append(current)
            Ms.append(mats)
        current = np.concatenate(Js)
        material = np.concatenate(Ms)
        cm = material - material.mean(axis=0)
        cj = current - current.mean(axis=0)
        gm = cm @ cm.T
        gj = (cj @ cj.conj().T).real
        gram = gm / np.trace(gm) + gj / np.trace(gj)
        values, vectors = la.eigh(gram)
        xy = vectors[:, -1:-3:-1] * np.sqrt(np.maximum(values[-1:-3:-1], 0))
        cursor = 0
        for arm, length in info:
            seg = xy[cursor:cursor + length]
            line(ax, arm, seg[:, 0], seg[:, 1], alpha=.95)
            ax.scatter(seg[0, 0], seg[0, 1], marker="o", facecolors="white", edgecolors=COLORS[arm], zorder=3, s=30)
            stages = np.linspace(0, length - 1, 4, dtype=int)[1:-1]
            ax.scatter(seg[stages, 0], seg[stages, 1], marker="D", color=COLORS[arm], zorder=3, s=22)
            ax.scatter(seg[-1, 0], seg[-1, 1], marker="x", color=COLORS[arm], zorder=3, s=35)
            cursor += length
        explained = values[-2:].sum() / values.sum()
        ax.set_title(f"{title(case_id)}\n{steps:,} per stage · two components {explained:.1%}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        style(ax)
    fig.suptitle("Auxiliary current and material trajectory · start ○, stage boundaries ◆, end ×")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
    finish(fig, output, "state_trajectories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("all", "long", "long500", "basin", "measured"))
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.figures.mkdir(exist_ok=True, parents=True)
    results = args.results
    runs = results / "runs"
    if args.suite in ("all", "long", "long500"):
        suite = "long500" if args.suite == "long500" else "long"
        periods = (500,) if suite == "long500" else LONG_STEPS
        long_plots(results, args.figures, suite, periods)
        long_maps(results, args.figures, runs, suite, periods)
        if suite == "long":
            first_stage_plot(results, args.figures)
    if args.suite in ("all", "basin"):
        basin_plots(results, args.figures, runs)
    if args.suite in ("all", "measured"):
        gallery("measured", MEASURED, MEASURED_ARMS, results, args.figures, runs)


if __name__ == "__main__":
    main()
