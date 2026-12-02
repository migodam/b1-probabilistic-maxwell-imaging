"""Same-scale material panels and measurement-to-image diagnostics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from common_dir5 import HERE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "phaseless_csi": "#4976a4", "phaseless_dbim": "#433981", "phaseless_hard_cie": "#788f62",
    "phaseless_som": "#308882", "phaseless_soft_cie": "#bb4e33", "phaseless_soft_cie_amplitude": "#d89741",
    "reference_dbim": "#16526a", "reference2_dbim": "#94679b", "coherent_dbim": "#22313b",
    "one_nominal": "#9a9ca1", "one_offdiag": "#28897d", "two_50": "#4277aa",
    "two_15": "#b24c38", "three": "#9669a4", "one_oracle": "#202733",
}
NAMES = {
    "phaseless_csi": "CSI", "phaseless_dbim": "DBIM", "phaseless_hard_cie": "Hard CIE", "phaseless_som": "SOM",
    "phaseless_soft_cie": "Soft CIE", "phaseless_soft_cie_amplitude": "Lifted Soft", "reference_dbim": "3 powers",
    "reference2_dbim": "2 powers", "coherent_dbim": "Coherent DBIM", "one_nominal": "Nominal drift",
    "one_offdiag": "Off diagonal", "two_50": "Open + 50 Ω", "two_15": "Open + 15 Ω",
    "three": "Three states", "one_oracle": "Known drift",
}
PAPER = "#f7f8fa"
DARK = "#172938"


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_field(path, key):
    with np.load(path, allow_pickle=False) as data:
        return data[key]


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
                         "axes.facecolor": PAPER, "text.color": DARK,
                         "axes.labelcolor": DARK, "axes.edgecolor": "#a6adb8",
                         "grid.color": "#dde2e8", "grid.linewidth": 0.75,
                         "xtick.color": DARK, "ytick.color": DARK})


def save_image(destination, fig):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=155)
    plt.close(fig)


def material_panel(rows, columns, title, subtitle, out, high=7.0):
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(1.65 * len(columns) + .9, 1.5 * len(rows) + 1.45),
                             squeeze=False)
    fig.subplots_adjust(left=.095, right=.933, top=1 - 1.0 / fig.get_figheight(), bottom=.04, wspace=.04, hspace=.20)
    fig.text(.095, .981, title, fontsize=17, va="top", fontweight="bold")
    fig.text(.095, .975 - .27 / fig.get_figheight(), subtitle, fontsize=10, va="top", color="#4c626d")
    for row_index, (label, entries) in enumerate(rows):
        for col_index, (chi, score) in enumerate(entries):
            axis = axes[row_index, col_index]
            image = axis.imshow(chi, vmin=0, vmax=high, origin="lower", cmap="magma", interpolation="nearest")
            axis.set(xticks=[], yticks=[])
            for frame in axis.spines.values():
                frame.set_linewidth(.4)
            if row_index == 0:
                axis.set_title(columns[col_index], fontsize=9.1, pad=5, weight="bold")
            if col_index == 0:
                axis.set_ylabel(label, rotation=0, labelpad=7, va="center", ha="right", fontsize=8.2)
            if score:
                excess = np.mean(chi > high)
                note = f"L2 {float(score['l2']):.2f}   IoU {float(score['iou']):.2f}"
                if excess >= .01:
                    note += f"   ↑{100 * excess:.0f}%"
                axis.text(.5, -.063, note, ha="center", va="top", fontsize=7, transform=axis.transAxes)
    cax = fig.add_axes([.953, .24, .008, .5])
    fig.colorbar(image, cax=cax, label="Electric contrast χ")
    save_image(out, fig)


def synth_tiles(root):
    ledger = records(root / "synthetic_results/scores.csv")
    index = {(row["case"], row["mode"], row["arm"]): row for row in ledger}
    case_list = json.loads((root / "SYNTH_MANIFEST.json").read_text())["observations"]
    def name(row):
        if row["group"] == "fresh16":
            return f"{row['case'][-2:]}\n{row['occupied_diameter_lambda']:.2f} λ"
        extra = {"half": "half", "sparse": "sparse"}.get(row["aperture"], "full")
        return f"εr {row['eps']:g}\n{row['frequency']/1e6:g} MHz\n{extra}"
    groups = (("austria", case_list[:6]), ("fresh_00_07", case_list[6:14]), ("fresh_08_15", case_list[14:]))
    methods = ("phaseless_csi", "phaseless_dbim", "phaseless_hard_cie", "phaseless_som", "phaseless_soft_cie",
               "phaseless_soft_cie_amplitude", "reference2_dbim", "reference_dbim", "coherent_dbim")
    for group, group_cases in groups:
        for mode in ("total", "scattered"):
            gallery = []
            for case in group_cases:
                case_id = case["case"]
                material = load_field(root / "offline_synth" / f"{case_id}.npz", "material")
                entries = [(material, None)]
                for arm in methods:
                    branch = {"reference2_dbim": f"reference2_{mode}", "reference_dbim": f"reference_{mode}",
                              "coherent_dbim": "coherent"}.get(arm, mode)
                    score = index[case_id, branch, arm]
                    entries.append((load_field(root / score["path"], "chi"), score))
                gallery.append((name(case), entries))
            material_panel(gallery, ["Physical truth", *(NAMES[arm] for arm in methods)],
                           f"{'Austria replay' if group == 'austria' else 'Independent strong targets'}  /  {mode} power",
                           "Common contrast scale 0–7.  ↑ gives the fraction of pixels above the color scale.",
                           root / "figures" / f"{group}_{mode}.png")


def reference_figure(root):
    reference = [r for r in records(root / "synthetic_results/reference_power.csv") if r["group"] == "fresh16"]
    point = records(root / "synthetic_results/point_reference.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    ax = axes[0]
    fields = ("noisy_coherent_scatter", "three_power_scatter", "two_power_scatter")
    labels = ("Coherent", "3 powers", "2 powers")
    for index, mode in enumerate(("total", "scattered")):
        group = [row for row in reference if row["mode"] == mode]
        for i, key in enumerate(fields):
            values = [float(row[key]) for row in group]
            pos = i + index * .23 - .115
            ax.scatter(np.full(len(values), pos) + np.linspace(-.065, .065, len(values)), values,
                       s=16, alpha=.62, c=("#3a7296", "#b9513d")[index], label=mode if i == 0 else None)
            ax.plot([pos-.085, pos+.085], [np.median(values)]*2, c=DARK, linewidth=2.1)
    ax.set(title="Receive injection at equal target dwell", ylabel="Relative complex scattering error",
           xticks=np.arange(len(labels)), xticklabels=labels, ylim=(0, None))
    ax.grid(axis="y")
    ax.legend(frameon=False, title="Power contract")
    ax = axes[1]
    for i, fixture in enumerate(("near", "far")):
        rows = [row for row in point if row["fixture"] == fixture]
        x = np.asarray([float(row["reference_field_change"]) for row in rows])
        y = np.asarray([float(row["assumed_additive_complex_error"]) for row in rows])
        ax.scatter(x, y, color=("#b9513d", "#3a7296")[i], label=f"Fixture at {float(rows[0]['fixture_radius_wavelengths']):g} λ",
                   s=31, alpha=.8)
    ax.set(title="A point scatterer changes the target field", xlabel="Relative reference change due to target",
           ylabel="Complex error from additive-reference formula", xlim=(0, None), ylim=(0, None))
    ax.grid()
    ax.legend(frameon=False)
    save_image(root / "figures/reference_condition.png", fig)


def rf_figures(root):
    summary = records(root / "rf_results/summary.csv")
    stats = ("antenna_recovery_offdiag_over_target", "inside_l2", "probe_scatter_complex")
    labels = ("Off-diagonal error / target response", "Material interior relative L2", "Held-out complex target field")
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 8), sharex=True, sharey="row", layout="constrained")
    for col, count in enumerate((8, 16, 24)):
        for row, (key, label) in enumerate(zip(stats, labels, strict=True)):
            ax = axes[row, col]
            for arm in ("one_nominal", "one_offdiag", "two_50", "two_15", "three", "one_oracle"):
                sub = [r for r in summary if r["arm"] == arm and r["count"] == str(count)]
                ax.plot([int(r["noise_percent"]) for r in sub], [float(r[key]) for r in sub], marker="o", ms=3.5,
                        lw=1.7, color=COLORS[arm], label=NAMES[arm])
            if row == 0:
                ax.set_title(f"{count} addressed feeds", fontweight="bold")
                ax.set_yscale("symlog", linthresh=.025)
            if col == 0:
                ax.set_ylabel(label, fontsize=9)
            if row == 2:
                ax.set_xticks([0, 1, 3])
                ax.set_xlabel("Nominal wave noise (%)")
            if row > 0:
                ax.axhline(1, color="#6b7681", lw=.9, ls=":")
            ax.grid()
    handles, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lab, loc="outside upper center", frameon=False, ncols=6, fontsize=9)
    save_image(root / "figures/rf_load_recovery.png", fig)
    rows = records(root / "rf_results/scores.csv")
    subset = [r for r in rows if (r["array_ports"], r["noise_percent"]) == ("24", "1")]
    index = {(r["object"], r["arm"]): r for r in subset}
    objects = sorted(set(row["object"] for row in subset))
    arms = ("one_nominal", "one_offdiag", "two_50", "two_15", "three", "one_oracle")
    for begin in range(0, len(objects), 6):
        gallery = []
        for obj in objects[begin:begin+6]:
            truth = load_field(root / "rf_inputs/offline" / f"dir5_rf_{obj}__r24.npz", "chi")
            entries = [(truth, None)]
            for arm in arms:
                row = index[obj, arm]
                entries.append((load_field(root / row["array"], "material"), row))
            gallery.append((obj, entries))
        material_panel(gallery, ["Physical truth", *(NAMES[arm] for arm in arms)],
                       "SRAP  /  24 feeds and 1% nominal wave noise",
                       "Common contrast scale 0–7.  ↑ gives the fraction of pixels above the color scale.",
                       root / "figures" / f"rf_materials_{begin+1:02d}_{min(begin+6,len(objects)):02d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--part", choices=("synthetic", "rf", "reference", "all"), default="all")
    args = parser.parse_args()
    style()
    if args.part in ("synthetic", "all"):
        synth_tiles(args.root)
    if args.part in ("reference", "all"):
        reference_figure(args.root)
    if args.part in ("rf", "all"):
        rf_figures(args.root)


if __name__ == "__main__":
    main()
