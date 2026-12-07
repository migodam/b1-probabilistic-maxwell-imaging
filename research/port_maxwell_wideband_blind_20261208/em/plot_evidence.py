"""Publication plots of physically matched control and sealed 3D material slices."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2


def matching(data, dest):
    rows = [r for r in data["cases"] if r["extra_series_loss"] == r["extra_series_reactance"] == 0]
    ports = [r["reference"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained")
    for group,label,color in (("cross","Cross-polarized","#046b68"),("co","Co-polarized","#75429a")):
        axes[0].plot(ports,[r[group]["finest_omission_sigma"] for r in rows],".-", color=color, label=label)
        axes[1].plot(ports,[r[group]["grid_sigma"] for r in rows],".-", color=color, label=label)
    axes[0].axhline(10,color="#c26532", linestyle="--", label="10 σ discrimination")
    axes[1].axhline(.25,color="#c26532", linestyle="--", label="0.25 σ mesh gate")
    axes[0].set(ylabel="Feedback omission / complex RMS", title="Strong finite-port PEC control")
    axes[1].set(ylabel="Successive meshes / complex RMS",
                title=f"{data['coarse_n']}³ → {data['fine_n']}³ Galerkin grids")
    for ax in axes:
        ax.set_xlabel("Reference ratio via passive impedance transformation")
        ax.set_xscale("log")
        ax.grid(alpha=.17)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(dest,dpi=190)
    plt.close(fig)


def slices(path, dest):
    arms = ("truth","full","drop_feedback","drop_cross","co_only")
    labels = ("Truth","Full vector","Without feedback","Without cross increment","Co-polar data only")
    with np.load(path) as src:
        g, center = src["grid"], src["center"]
        a = np.stack([src["iso_"+arm] for arm in arms])
        b = np.stack([src["xy_"+arm] for arm in arms])
    middle = len(g)//2
    near_upper = np.argmin(abs(g + center[2] - .29))
    top = float(max(a.max(), 1))
    cross = float(max(abs(b).max(), .1))
    fig, axes = plt.subplots(4, len(arms), figsize=(9.3, 7.2), layout="constrained")
    cuts = (a[:,middle,:,:], a[:,:,middle,:], a[:,:,:,near_upper], b[:,:,:,near_upper])
    traces = (f"x={center[0]+g[middle]:.3f}",f"y={center[1]+g[middle]:.3f}",
              f"z={center[2]+g[near_upper]:.3f}",r"$\Re\chi_{xy}$ at the same z")
    for row, data in enumerate(cuts):
        for col, label in enumerate(labels):
            ax = axes[row,col]
            image = ax.imshow(data[col].T,origin="lower",
                              cmap="viridis" if row < 3 else "RdBu_r",
                              vmin=0 if row < 3 else -cross,vmax=top if row < 3 else cross)
            ax.set(xticks=[],yticks=[])
            if row == 0: ax.set_title(label,fontsize=9)
            if col == 0: ax.set_ylabel(traces[row],fontsize=9)
        if row in (2,3):
            fig.colorbar(image, ax=axes[row], shrink=.78, label="Mean real contrast" if row==2 else "Real cross contrast")
    fig.savefig(dest,dpi=190)
    plt.close(fig)


def cohort(path, dest):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    arms = ("full", "drop_feedback", "drop_cross", "co_only")
    labels = ("Full", "No feedback", "No cross increment", "Co-polar only")
    ids = sorted({row["observation_id"] for row in rows})
    colors = ("#206582", "#b65424", "#80649d", "#429174", "#a27315", "#96466e")
    by_id = {(row["observation_id"], row["arm"]): row for row in rows}
    panels = (("rel_l2", "Continuous tensor relative error", None), ("volume_iou", "Volume IoU", None),
              ("h1_common_sigma", "H1 RMS / noise", 4), ("h2_common_sigma", "H2 RMS / noise", 36))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, (key, title, count) in zip(axes.flat, panels, strict=True):
        for position, case in enumerate(ids):
            values = [float(by_id[case, arm][key]) for arm in arms]
            ax.plot(range(len(arms)), values, "o-", lw=1.15, ms=4, color=colors[position % len(colors)],
                    label=case.rsplit("_", 1)[-1])
        if count is not None:
            ax.axhline(np.sqrt(chi2.ppf(.975, 2*count)/(2*count)), color=".34", linestyle="--", lw=1)
            ax.set_yscale("log")
        ax.set(xticks=range(len(arms)), xticklabels=labels, title=title)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", color=".91")
    axes[0,0].legend(title="Case", fontsize=8, ncol=3)
    fig.savefig(dest, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["matching","slices","cohort"])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.kind == "matching":
        matching(json.loads(args.source.read_text()), args.destination)
    elif args.kind == "slices":
        slices(args.source, args.destination)
    else:
        cohort(args.source, args.destination)
