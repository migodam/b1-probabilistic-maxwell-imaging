"""Rebuild the analytic basin and same-scale material figures from receipts."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from basin_irwri_run import ARMS


TITLES = {"dbim": "DBIM"}
TITLES.update({key: f"{'IR-WRI + TV' if tv else 'IR-WRI'}  λ={value:g}"
               for key, parameters in ARMS.items() if parameters
               for value, tv in (parameters,)})
PANEL_ORDER = ("dbim", "irwri_l0.1", "irwri_l1", "irwri_l10",
               None, "tv_l0.1", "tv_l1", "tv_l10")
STATUS_COLORS = ["#f8f8f8", "#21685f", "#824c90", "#a5472b", "#ccd6df"]


def plot_basin(folder, rows, starts, truth, label, clock):
    contrast = starts[:, 0, 0]
    step = contrast[1] - contrast[0]
    edge = (-step / 2, contrast[-1] + step / 2, -step / 2, contrast[-1] + step / 2)
    cmap = ListedColormap(STATUS_COLORS)
    norm = BoundaryNorm(np.arange(6) - .5, len(STATUS_COLORS))
    fig, axes = plt.subplots(2, 4, sharex=True, sharey=True, figsize=(13.5, 8.0))
    for p, a in zip(PANEL_ORDER, axes.ravel()):
        if p is None:
            a.axis("off")
            continue
        classification = np.zeros(starts.shape[:2])
        for row in rows:
            if row["arm"] == p:
                classification[int(row["i"]), int(row["j"])] = int(row[f"{clock}_2_class"])
        count = int(np.count_nonzero(classification == 1))
        a.imshow(classification.T, origin="lower", extent=edge, cmap=cmap, norm=norm,
                 interpolation="nearest")
        a.scatter(*truth, s=44, linewidth=.9, facecolors="none", edgecolors="#222934")
        a.set_title(f"{TITLES[p]}   {count}/169", fontsize=12)
        a.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        a.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        a.spines[["top", "right"]].set_visible(False)
    for a in axes[1, 1:]:
        a.set_xlabel("Initial inner contrast")
    for a in axes[:, 0][:1]:
        a.set_ylabel("Initial outer contrast")
    label_handles = [Patch(facecolor=color, edgecolor="#606060", label=name)
                     for color, name in zip(STATUS_COLORS, ("No completed audit", "Strict recovery",
                         "Port pass, material fail", "Stable wrong material", "Other unqualified"))]
    fig.legend(handles=label_handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(.5, .014))
    title_clock = "wall clock" if clock == "wall" else "process CPU"
    fig.suptitle(f"{label} · Original-physics basin at 200 ms {title_clock}", fontsize=19, y=.974)
    fig.text(.5, .916, "13 × 13 shared starts · up to 200 updates · circle marks truth",
             ha="center", color="#444d59")
    fig.subplots_adjust(left=.075, right=.975, top=.875, bottom=.115, wspace=.26, hspace=.30)
    fig.savefig(folder / f"basin_{clock}.png", dpi=170)
    plt.close(fig)


def plot_tradeoff(folder, rows, label):
    fig, axes = plt.subplots(2, 4, sharex=True, sharey=True, figsize=(13, 6.8))
    for p, a in zip(PANEL_ORDER, axes.ravel()):
        if p is None:
            a.axis("off")
            continue
        pairs = [(float(r["wall_2_matrel"]), float(r["continuum_mismatch"]), r["truth_seed"] == "True")
                 for r in rows if r["arm"] == p]
        x, y, truth = np.array(pairs).T
        x, y = np.maximum(x, 1e-12), np.maximum(y, 1e-12)
        a.scatter(x[truth == 0], y[truth == 0], s=13, alpha=.4, color="#174c6b",
                  linewidths=0)
        a.scatter(x[truth == 1], y[truth == 1], s=19, color="#a5472b", marker="D")
        a.set(xscale="log", yscale="log")
        a.axvline(1e-5, color="#8d4d3d", linestyle="--", linewidth=.8)
        a.axhline(1e-7, color="#8d4d3d", linestyle="--", linewidth=.8)
        a.set_title(TITLES[p])
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{label} · Selected materials and independent continuum port errors", fontsize=16)
    fig.text(.5, .031, "Volume-weighted relative material L2", ha="center")
    fig.text(.035, .5, "Relative continuum port mismatch", va="center", rotation=90)
    fig.subplots_adjust(left=.09, right=.985, top=.875, bottom=.12, wspace=.24, hspace=.35)
    fig.savefig(folder / "audit_tradeoff.png", dpi=170)
    plt.close(fig)


def plot_examples(folder, rows, starts, truth, upper, label):
    nearest = np.linalg.norm(starts - truth, axis=-1)
    nearest[nearest == 0] = np.inf
    examples = (np.unravel_index(nearest.argmin(), nearest.shape), (9, 3))
    order = ("truth", "dbim", *list(ARMS)[1:])
    fig, axes = plt.subplots(2, len(order), figsize=(15.1, 4.7))
    x = np.linspace(-.8, .8, 240)
    x, y = np.meshgrid(x, x)
    radius = np.hypot(x, y)
    if label == "Slab":
        inner, outer = (x >= -.605) & (x < .125), (x >= .125) & (x <= .605)
    else:
        inner, outer = radius < .42, (radius >= .42) & (radius <= .70)
    norm = Normalize(0, upper.max())
    for index, (i, j) in enumerate(examples):
        for arm, a in zip(order, axes[index]):
            if arm == "truth":
                selected = truth
                a.set_title("Truth")
            else:
                row = next(r for r in rows if r["arm"] == arm and int(r["i"]) == i
                           and int(r["j"]) == j)
                selected = np.array([float(row["wall_2_core"]), float(row["wall_2_shell"])])
                a.set_title(TITLES[arm], fontsize=9.3)
            m = np.zeros_like(radius)
            m[inner] = selected[0]
            m[outer] = selected[1]
            picture = a.imshow(m, origin="lower", norm=norm, cmap="viridis", interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            a.set_xlabel(f"({selected[0]:.3f}, {selected[1]:.3f})", fontsize=9)
        q = starts[i, j]
        axes[index, 0].set_ylabel(f"Start\n({q[0]:.3f}, {q[1]:.3f})", fontsize=9)
    colorbar = fig.add_axes([.94, .21, .012, .61])
    fig.colorbar(picture, cax=colorbar, orientation="vertical", label="Contrast χ")
    fig.suptitle(f"{label} · Materials selected after 200 ms", fontsize=16, y=.98)
    fig.subplots_adjust(left=.065, right=.922, top=.87, bottom=.06, hspace=.43, wspace=.18)
    fig.savefig(folder / "material_examples.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?",
                        default=Path(__file__).resolve().parent / "basin")
    parser.add_argument("--case", choices=("all", "slab", "cylinder"), default="all")
    args = parser.parse_args()
    for name in ("slab", "cylinder"):
        if args.case not in ("all", name):
            continue
        folder = args.root / name
        with (folder / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        with np.load(folder / "starts.npz") as arrays:
            starts, truth, upper = (arrays[key] for key in ("starts", "truth", "upper"))
        for clock in ("wall", "cpu"):
            plot_basin(folder, rows, starts, truth, name.capitalize(), clock)
        plot_tradeoff(folder, rows, name.capitalize())
        plot_examples(folder, rows, starts, truth, upper, name.capitalize())


if __name__ == "__main__":
    main()
