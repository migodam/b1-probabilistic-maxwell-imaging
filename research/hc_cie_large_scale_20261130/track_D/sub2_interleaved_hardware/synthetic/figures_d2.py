"""Render paper-size 2D array, Ewald, material and paired-effect panels."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from acquire import HERE, LAYOUTS, LONG_OBJECTS, NOISE_PERCENT
from invert import METHODS, endpoint_path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm
import numpy as np

LABEL = dict(continuous="Continuous", interleaved="Interleaved", coprime="Coprime steps",
             asymmetric="Dual radius", random="Random split")
COLORS = dict(zip(LAYOUTS, ("#777777", "#007C80", "#7F54AA", "#DB7200", "#486CB1"), strict=True))
METHOD_NAME = {"soft":"Soft-Visible CIE", "nie":"NIE"}
plt.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix", "font.size":10,
                     "axes.spines.top":False, "axes.spines.right":False, "pdf.fonttype":42})


def save(fig, folder, key):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{key}.{ext}", dpi=270 if ext == "png" else 150,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def geometry_figure(geometry, output):
    freq = geometry["bands"]["6"]
    fig, axes = plt.subplots(2, 5, figsize=(12.9, 4.9), layout="constrained")
    for j, name in enumerate(LAYOUTS):
        row = freq[name]
        tx, rx = np.asarray(row["tx_m"])*100, np.asarray(row["rx_m"])*100
        ax = axes[0, j]
        ax.add_patch(Rectangle((-100/15, -100/15), 200/15, 200/15, fill=False, lw=.8, ec="#888888"))
        ax.scatter(*tx.T, label="Tx", s=24, c="#D96331", marker="^")
        ax.scatter(*rx.T, label="Rx", s=21, c="#007C80", marker="o")
        if j == 0:
            ax.legend(loc="lower left", frameon=False, ncol=2, fontsize=8, handletextpad=.2)
        ax.set_title(LABEL[name], color=COLORS[name], fontsize=12)
        ax.set(xlim=(-32,32), ylim=(-9,33), xlabel="x (cm)", aspect="equal")
        if j == 0:
            ax.set_ylabel("y (cm)")
        else:
            ax.set_yticklabels([])
        ax = axes[1, j]
        q, boxes, step = [np.array(row[name]) for name in ("q","bins","step")]
        for b in boxes:
            corner = (b-.5)*step
            ax.add_patch(Rectangle(corner, *step, facecolor=COLORS[name], alpha=.20, ec="none"))
        ax.scatter(*q.T, c=COLORS[name], s=8, linewidth=0)
        ax.set(xlim=(-275,275), ylim=(-25,280), aspect="equal", xlabel=r"$q_x$ (rad/m)")
        ax.set_title(f"{row['occupied']} occupied cells / {row['M']} pairs", fontsize=10)
        if j == 0:
            ax.set_ylabel(r"$q_y$ (rad/m)")
        else:
            ax.set_yticklabels([])
    save(fig, output, "ewald_and_layouts_6GHz")

    fig, axes = plt.subplots(1, 3, figsize=(10.9, 3.25), sharey=True, layout="constrained")
    for (f, band), ax in zip(geometry["bands"].items(), axes, strict=True):
        for name in LAYOUTS:
            ys = band[name]["born_singular_values"]
            ax.semilogy(np.arange(1, len(ys)+1), ys, color=COLORS[name], lw=1.5, label=LABEL[name])
        ax.set(xlabel="Real task mode", title=f"{f} GHz", xticks=[1, 5, 10, 15, 20, 25])
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Whitened Born singular value")
    axes[-1].legend(loc="upper right", fontsize=8, frameon=False)
    save(fig, output, "near_field_born_three_bands")


def parse_values(out):
    with (out/"METRICS.csv").open(newline="") as handle:
        data = list(csv.DictReader(handle))
    return {(x["id"], x["method"], int(x["cap"]), x["version"]):x for x in data}


def images(out, folder, scores, method, cases, key, contrast="3", noise=10, cap=100, version="raw"):
    fig, axes = plt.subplots(len(cases), 6, figsize=(11.7, 2.12*len(cases)), squeeze=False, layout="constrained")
    images_plotted = []
    vmax = min(8, float(contrast.replace("p", ".")))
    extent = (-100/15,100/15,-100/15,100/15)
    for i, case in enumerate(cases):
        with np.load(out / "offline" / f"{case}__chi{contrast}.npz") as data:
            truth = data["m"].reshape(32,32)
        ax = axes[i,0]
        artist = ax.imshow(truth, extent=extent, origin="lower", cmap="magma", vmin=0, vmax=vmax)
        images_plotted.append(artist)
        ax.set_ylabel(f"{case.replace('_', ' ')}\ny (cm)")
        if not i:
            ax.set_title("Reference")
        for j, layout in enumerate(LAYOUTS, 1):
            uid = f"{case}__chi{contrast}__{layout}__n{noise:02}"
            if version == "raw":
                path, field = endpoint_path(out, uid, method, cap), "material"
            else:
                path, field = out / f"fields_{cap}" / method / f"{uid}.npz", "light_material"
            with np.load(path) as data:
                m = data[field].reshape(32,32)
            ax = axes[i,j]
            ax.imshow(m, extent=extent, origin="lower", cmap="magma", vmin=0, vmax=vmax)
            row = scores[uid, method, cap, version]
            ax.set_title(LABEL[layout] if i == 0 else "", color=COLORS[layout])
            ax.text(.02, .03, f"L2 {float(row['l2']):.2f}  \nIoU {float(row['iou']):.2f}  ",
                    transform=ax.transAxes, va="bottom", color="white", fontsize=8,
                    bbox={"facecolor":"black", "alpha":.57, "edgecolor":"none", "pad":1.0})
        for j, ax in enumerate(axes[i]):
            ax.set_xticks([-6, 0, 6], labels=None if i == len(cases)-1 else ["", "", ""])
            ax.set_yticks([-6, 0, 6], labels=None if j == 0 else ["", "", ""])
            if i == len(cases)-1:
                ax.set_xlabel("x (cm)")
            for side in ax.spines.values():
                side.set_visible(False)
    fig.colorbar(images_plotted[0], ax=axes.ravel().tolist(), label=r"Contrast $\chi=\epsilon_r-1$", extend="max",
                 aspect=40)
    fig.suptitle(f"{METHOD_NAME[method]} · 6 GHz · noise {noise}% · {version}, {cap} updates per stage at most")
    save(fig, folder, key)


def effects(out, folder):
    pairs = json.loads((out/"PAIRED.json").read_text())
    table = {(x["method"], x["pair"], x["subset"], x["metric"]):x["relative"]["median"]*100 for x in pairs
             if x["family"] == "srap" and x["cap"] == 100 and x["version"] == "raw"}
    for metric in ("l2", "inside", "heldout_clean"):
        fig, axes = plt.subplots(2, 4, figsize=(9.7, 4.65), sharex=True, sharey=True, layout="constrained")
        matrices = [np.array([[table[method, f"{layout}_vs_continuous", f"chi_{chi}_noise_{noise}", metric]
                               for noise in NOISE_PERCENT] for chi in ("2p5", "3", "6")])
                    for method in METHODS for layout in LAYOUTS[1:]]
        vmax = max(15., max(abs(x).max() for x in matrices))
        for i, (values, ax) in enumerate(zip(matrices, axes.ravel(), strict=True)):
            im = ax.imshow(values, cmap="RdBu", norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax), aspect="auto")
            method, layout = METHODS[i//4], LAYOUTS[i%4+1]
            if i < 4:
                ax.set_title(LABEL[layout])
            if i % 4 == 0:
                ax.set_ylabel(f"{METHOD_NAME[method]}\nPeak contrast")
            if i >= 4:
                ax.set_xlabel("Noise (%)")
            ax.set_xticks(range(4), labels=NOISE_PERCENT)
            ax.set_yticks(range(3), labels=("2.5", "3", "6"))
            for (y,x), value in np.ndenumerate(values):
                ax.text(x, y, f"{value:+.0f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(value)>.6*vmax else "black")
        fig.colorbar(im, ax=axes.ravel().tolist(), label="Paired improvement vs continuous (%)")
        fig.suptitle({"l2":"Material relative L2", "inside":"Target-interior relative L2",
                      "heldout_clean":"Independent complex field residual"}[metric])
        save(fig, folder, f"paired_noise_contrast_{metric}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE / "run")
    cli.add_argument("--figures", type=Path, default=HERE / "figures")
    cli.add_argument("--geometry-only", action="store_true")
    args = cli.parse_args()
    data = json.loads((args.output / "GEOMETRY.json").read_text())
    geometry_figure(data, args.figures)
    if args.geometry_only:
        return
    scores = parse_values(args.output)
    for method in METHODS:
        images(args.output, args.figures, scores, method, LONG_OBJECTS, f"blind_{method}_short_all_layouts")
        images(args.output, args.figures, scores, method, LONG_OBJECTS, f"blind_{method}_long_all_layouts", cap=500)
    effects(args.output, args.figures)


if __name__ == "__main__":
    main()
