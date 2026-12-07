"""Publication plots of physically matched control and sealed 3D material slices."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["matching","slices"])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.kind == "matching":
        matching(json.loads(args.source.read_text()), args.destination)
    else:
        slices(args.source, args.destination)
