"""Publication plots for the frozen phase scan and the 216-voxel tangent."""

import csv
import os
from pathlib import Path

from phase_sweep import AMPS, EVIDENCE, HERE, METHODS, OLD, OUT, ROOT, _job_path

os.environ.setdefault("MPLCONFIGDIR", str(OUT.parent / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


WINDOW_STYLE = {"closed75": ("Closed PEC · 75 dB", "#155782"),
                "near75": ("Open near field · 75 dB", "#b75d18"),
                "near80": ("Open near field · 80 dB", "#167667")}
MODE_TITLE = {"full": "Full 12-port", "switch": "4 + 8 ports, 20 codes", "static": "Fixed 4-port"}
GEOMETRY_TITLE = {"closed_modal": "Closed PEC", "near": "Open near field"}
METHOD_TITLE = {METHODS[0]: "Known upstream plane", METHODS[1]: "Native 5+1 upstream plane"}
SPACE_COLORS = ("#184e74", "#72b4ab", "#e5ad63")
SPACES = ("detectable", "weak", "null")

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelcolor": "#263440", "axes.edgecolor": "#68757e",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "#394750", "ytick.color": "#394750", "grid.color": "#dbe2e6",
    "pdf.fonttype": 42, "savefig.facecolor": "white", "svg.fonttype": "none",
})


def read_csv(file):
    with (EVIDENCE / file).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(figure, name):
    directory = HERE / "figures"
    directory.mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        figure.savefig(directory / f"{name}.{suffix}", dpi=240)
    plt.close(figure)


def phase_figure():
    rows = read_csv("phase_q_sensitivity.csv")
    wave = read_csv("phase_wave_sensitivity_summary.csv")
    brackets = read_csv("phase_boundaries_measured.csv")
    fig, axes = plt.subplots(3, 2, figsize=(11.3, 9.5), sharex=True, sharey="row")
    metrics = ("rel_l2", "iou", "total_mismatch_over_thermal")
    for ci, method in enumerate(METHODS):
        axes[0, ci].set_title(METHOD_TITLE[method], loc="left", pad=8)
        for ri, key in enumerate(metrics):
            ax = axes[ri, ci]
            ax.grid(axis="y", linewidth=.8, zorder=0)
            if ri == 0:
                ax.axhspan(.42, .45, color="#dcebcf", alpha=.5, zorder=0)
                for gate in (.45, .50):
                    ax.axhline(gate, color="#77817a", ls=":", lw=1, zorder=1)
                if ci == 1:
                    for gate in (.45, .50):
                        ax.text(3.07, gate, f"{gate:.2f}", fontsize=8, va="center", color="#526052")
            for window, (_, color) in WINDOW_STYLE.items():
                for amp in AMPS:
                    pool = wave if ri == 2 else rows
                    phase_field = "phase_degree" if ri == 2 else "phase_bound_deg"
                    amp_field = "amplitude_bound" if ri == 2 else "amplitude_bound_frac"
                    points = sorted((row for row in pool if row["window"] == window
                                     and row["method"] == method and float(row[amp_field]) == amp),
                                    key=lambda row: float(row[phase_field]))
                    theta = [float(row[phase_field]) for row in points]
                    median = [float(row[key+"_median"]) for row in points]
                    if amp > 0:
                        ax.fill_between(theta, [float(row[key+"_q1"]) for row in points],
                                        [float(row[key+"_q3"]) for row in points], color=color, alpha=.12)
                    ax.plot(theta, median, color=color, marker="o" if amp > 0 else None,
                            linestyle="-" if amp > 0 else "--", alpha=1. if amp > 0 else .8,
                            markersize=3.4, linewidth=1.8 if amp > 0 else 1.1)
            if ri == 0:
                window = "closed75" if ci == 0 else "near80"
                for row in brackets:
                    if (row["test"], row["window"], row["method"], float(row["amplitude_bound_frac"])) != (
                            "Rel_L2_gate", window, method, .005):
                        continue
                    edge = [float(row["bracket_lo_deg"]), float(row["bracket_hi_deg"])]
                    gate = float(row["threshold_rell2"])
                    ax.plot(edge, [gate, gate], color=WINDOW_STYLE[window][1], marker="|",
                            markersize=8, markeredgewidth=1.5, linewidth=2.2)
            ax.set_xlim(-.08, 3.17)
            ax.set_xticks([0, .25, .5, 1, 1.5, 2, 3], ["0", "0.25", "0.5", "1", "1.5", "2", "3"])
    for ax, label in zip(axes[:, 0], ("Material Rel-L2", "Volume IoU", "Instrument mismatch / thermal RMS")):
        ax.set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlabel("Switch phase-characterization bound (degrees)")
    axes[-1, 0].set_ylim(bottom=0)
    fig.suptitle("How switch phase affects material recovery and instrument waves",
                 x=.09, y=.972, ha="left", fontsize=18, fontweight="bold")
    fig.text(.09, .935, "Six paired 3D targets · 3.00 GHz · 20 codes · 2 Ω · 1 dB one-way loss",
             color="#52616b")
    handles = [Line2D([0], [0], lw=2, color=color, label=label)
               for label, color in WINDOW_STYLE.values()]
    handles += [Line2D([0], [0], lw=1.6, color="#4c5660", label="±0.5% amplitude, IQR shown"),
                Line2D([0], [0], lw=1.4, ls="--", color="#4c5660", label="Phase only")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.083, .912), frameon=False,
               ncol=3, fontsize=9, columnspacing=1.6)
    fig.subplots_adjust(left=.09, right=.95, top=.812, bottom=.085, wspace=.12, hspace=.24)
    fig.text(.09, .025, "Dots mark the seven main fits. Short bars mark refined gates for closed 75 Oracle "
             "and open 80 Native.", color="#52616b", fontsize=8.7)
    save(fig, "phase_q_sensitivity")


def spectra_figure(rows):
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.8), sharex=True, sharey=True)
    for gi, (geometry, geometry_title) in enumerate(GEOMETRY_TITLE.items()):
        for mi, (mode, mode_title) in enumerate(MODE_TITLE.items()):
            ax = axes[gi, mi]
            selected = [r for r in rows if (r["geometry"], r["mode"]) == (geometry, mode)]
            r_alg = int(selected[0]["rank_algebraic_estimate"])
            values = []
            background = None
            for row in selected:
                with np.load(ROOT / row["raw_array_path"], allow_pickle=False) as archive:
                    singular = archive["singular_values_raw"][:r_alg]
                if row["anchor"] == "truth":
                    values.append(singular)
                elif row["target_index"] == "0":
                    background = singular
            n = np.arange(1, r_alg + 1)
            ax.axvspan(r_alg+.5, 216.5, color="#e9ecee")
            ax.axhline(float(selected[0]["detectable_singular_cutoff"]), color="#ab542a", ls="--", lw=1.25)
            for line in values:
                ax.semilogy(n, line, color="#72a8bc", linewidth=.75, alpha=.62)
            ax.semilogy(n, np.median(values, axis=0), color="#125574", linewidth=2.1)
            ax.semilogy(n, background, color="#35444e", linewidth=1.3, linestyle=":")
            ax.text((r_alg+216)/2, 1.7e-11, f"{216-r_alg}\nzero dirs.",
                    va="center", ha="center", fontsize=8.1, color="#495963")
            if gi == 0:
                ax.set_title(mode_title, loc="left", pad=7)
            if mi == 0:
                ax.set_ylabel(geometry_title)
            if gi == 1:
                ax.set_xlabel("Ordered material direction")
            ax.set_xticks([1, 50, 100, 156, 216])
            ax.set_xlim(1, 216.5)
            ax.grid(axis="y", color="#dce1e4", linewidth=.7)
    axes[0, 0].set_ylim(3e-13, 1.6)
    fig.supylabel("Singular value (power wave / contrast)", x=.016, fontsize=10)
    fig.suptitle("Single-frequency material sensitivity at 3.00 GHz",
                 x=.075, y=.965, ha="left", fontsize=17, fontweight="bold")
    handles = [
        Line2D([0], [0], color="#125574", lw=2, label="Six truth anchors, median"),
        Line2D([0], [0], color="#72a8bc", lw=1, label="Individual truth anchors"),
        Line2D([0], [0], color="#35444e", ls=":", lw=1.3, label="Empty anchor (session 01)"),
        Line2D([0], [0], color="#ab542a", ls="--", lw=1.3, label="70 dB thermal threshold"),
        Patch(color="#e9ecee", label="Algebraic kernel"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.069, .905), ncol=3, frameon=False)
    fig.subplots_adjust(left=.103, right=.98, top=.765, bottom=.105, wspace=.11, hspace=.17)
    save(fig, "jacobian_spectrum")


def projection_figure(rows):
    fig, axes = plt.subplots(2, 3, figsize=(12.1, 6.4), sharex=True, sharey=True)
    for gi, (geometry, geometry_title) in enumerate(GEOMETRY_TITLE.items()):
        for mi, (mode, mode_title) in enumerate(MODE_TITLE.items()):
            ax = axes[gi, mi]
            selected = sorted((r for r in rows if (r["geometry"], r["mode"], r["anchor"])
                               == (geometry, mode, "truth")), key=lambda r: int(r["target_index"]))
            position = np.arange(6)
            bottom_truth = np.zeros(6)
            bottom_error = np.zeros(6)
            for space, color in zip(SPACES, SPACE_COLORS):
                truth = np.array([float(r[f"truth_{space}_fraction"])*100 for r in selected])
                error = np.array([float(r[f"error_{space}_pct_total"]) for r in selected])
                ax.bar(position-.177, truth, width=.32, bottom=bottom_truth, color=color, lw=.3)
                ax.bar(position+.177, error, width=.32, bottom=bottom_error, color=color, lw=.4,
                       hatch="////", edgecolor="white")
                bottom_truth += truth
                bottom_error += error
            ax.set_xlim(-.53, 5.53)
            ax.set_ylim(0, 100.2)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xticks(position, [f"{i+1:02d}" for i in position])
            ax.grid(axis="y", linewidth=.65, zorder=0)
            if mi == 0:
                ax.set_ylabel(f"{geometry_title}\nEnergy fraction (%)")
            if gi == 0:
                ax.set_title(mode_title, loc="left", pad=7)
            if gi == 1:
                ax.set_xlabel("Independent material")
    fig.suptitle("Where target contrast and reconstruction error lie",
                 x=.075, y=.962, ha="left", fontsize=17, fontweight="bold")
    fig.text(.075, .914, "Tangent at the true material · stored 70 dB reconstructions",
             color="#52616b")
    handles = [Patch(color=c, label=l) for c, l in zip(SPACE_COLORS,
               ("Thermally detectable", "Weak nonzero", "Exact kernel"))]
    handles += [Patch(facecolor="#7e8d97", label="Left bar: target"),
                Patch(facecolor="#7e8d97", edgecolor="white", hatch="////", label="Right bar: error")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.068, .884), ncol=5,
               frameon=False, fontsize=9)
    fig.subplots_adjust(top=.765, left=.075, bottom=.105, right=.975, wspace=.12, hspace=.225)
    save(fig, "jacobian_projection")


def material_slices():
    rows = read_csv("phase_q_sensitivity_objects.csv")
    data = [r for r in rows if r["window"] == "closed75" and float(r["amplitude_bound_frac"]) == .005]
    endpoints = {(int(r["index"]), r["method"], float(r["phase_bound_deg"])): r for r in data}
    transition = lambda i: (float(endpoints[i, METHODS[1], 2.]["rel_l2"])
                            - float(endpoints[i, METHODS[1], 0.]["rel_l2"]))
    order = sorted(range(6), key=transition)
    selected = (order[0], order[-1])
    fig = plt.figure(figsize=(10.3, 9.8))
    blocks = fig.add_gridspec(2, 1, left=.08, right=.9, bottom=.065, top=.833, hspace=.26)
    with np.load(OLD / "closed_modal" / "sealed.npz", allow_pickle=False) as archive:
        truth = archive["truth"]
    specs = [(METHODS[0], 0.), (METHODS[0], 2.), (METHODS[1], 0.), (METHODS[1], 2.)]
    title = ("Truth", "Oracle 0°", "Oracle 2°", "Native 0°", "Native 2°")
    for block, index in enumerate(selected):
        grid = blocks[block].subgridspec(3, 5, hspace=.28, wspace=.15)
        materials = [truth[index]]
        for method, theta in specs:
            file = _job_path(OUT, ("closed75", theta, .005, method, index))
            with np.load(file, allow_pickle=False) as fit:
                materials.append(fit["x"].reshape(6, 6, 6))
        for cut, label in enumerate(("YZ", "XZ", "XY")):
            section = int(np.argmax(np.sum(truth[index], axis=tuple(i for i in range(3) if i != cut))))
            for column, material in enumerate(materials):
                ax = fig.add_subplot(grid[cut, column])
                frame = ax.imshow(np.take(material, section, axis=cut).T, vmin=0, vmax=4, cmap="magma",
                                  origin="lower", interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                for edge in ax.spines.values():
                    edge.set_visible(False)
                if column == 0:
                    ax.set_ylabel(f"{label} · {section+1}", fontsize=8.5, rotation=90)
                if cut == 0:
                    line = title[column]
                    if column > 0:
                        method, phase = specs[column-1]
                        result = endpoints[index, method, phase]
                        line += f"\nRel-L2 {float(result['rel_l2']):.3f}"
                    ax.set_title(line, fontsize=9.5, pad=2)
        native_waves = f"{transition(index):+.3f}"
        fig.text(.076, blocks[block].get_position(fig).y1 + .044,
                 f"Material {index+1:02d} · Native paired Rel-L2 change {native_waves}",
                 fontsize=10, fontweight="bold")
    fig.suptitle("Closed PEC: the smallest and largest phase penalties",
                 x=.076, y=.967, ha="left", fontsize=16, fontweight="bold")
    fig.text(.076, .929, "75 dB · ±0.5% amplitude bound · shared 0–4 contrast scale",
             fontsize=9, color="#52616b")
    legend = fig.add_axes((.929, .19, .013, .53))
    fig.colorbar(frame, cax=legend, label="Real contrast")
    save(fig, "phase_material_slices")


def main():
    rows = read_csv("jacobian_nullspace_decomp.csv")
    spectra_figure(rows)
    projection_figure(rows)
    if (EVIDENCE / "phase_q_sensitivity.csv").is_file():
        phase_figure()
        material_slices()


if __name__ == "__main__":
    main()
