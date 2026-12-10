"""Render figures from the exported V7 tables and 3D arrays."""

import argparse
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / ".artifacts" / HERE.name / "matplotlib"
os.environ.setdefault("MPLCONFIGDIR", str(CACHE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

COLORS = ("#087d70", "#aa551d", "#1b58a4", "#78458f")
MARKERS = ("o", "s", "D", "^")
METRICS = (
    ("rel_l2", "Material Rel-L2", "↓"),
    ("iou", "Support IoU", "↑"),
    ("h1_clean_norm", "H1 relative error", "↓"),
    ("h2_modulated_rel_l2", "H2 relative modulation error", "↓"),
)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows, field):
    return np.array([float(row[field]) for row in rows])


def first_echo(rows):
    return 20 * np.log10(values(rows, "first_return_rms"))


def design_legend(selection):
    designs = [(row["id"], label) for row, label in zip(
        selection["baselines"], ("V6.1 open", "V6.1 closed"))]
    for index, row in enumerate(selection["candidates"]):
        boundary = row["geometry"]["boundary"]
        role = row["role"]
        label = "V7 same cavity, original loads" if role == "same_fixture_original_loads" else f"V7 {boundary}"
        if index and label == designs[-1][1]:
            label += " (second)"
        designs.append((row["id"], label))
    return [(key, label, color, marker)
            for (key, label), color, marker in zip(designs, COLORS, MARKERS)]


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight", pad_inches=.09)
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


def panel(ax, index, title):
    ax.set_title(f"{chr(97 + index)}  {title}", loc="left", fontweight="semibold", pad=8)
    ax.grid(color="#dbe3e9", linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#37445a", width=.6)


def legend(designs, numbers=False, linestyle=""):
    return [
        Line2D([0], [0], linestyle=linestyle, marker=marker, color=color,
               label=f"{index + 1}  {label}" if numbers else label)
        for index, (_, label, color, marker) in enumerate(designs)
    ]


def frontier(x, y):
    order = np.lexsort((-y, -x))
    best = -np.inf
    keep = []
    for k in order:
        if y[k] > best:
            keep.append(k)
            best = y[k]
    return np.asarray(keep[::-1], int)


def plot_pareto(rows, designs, output):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.6), sharex=True)
    fig.subplots_adjust(left=.1, right=.98, bottom=.16, top=.88, hspace=.34, wspace=.29)
    fig.suptitle("First-return echo and material information", x=.10, y=.974,
                 ha="left", fontsize=17, fontweight="semibold")
    fig.text(.10, .927, "3.00 GHz · 4 active / 8 parasitic ports · 20 codes · 12 s", color="#52647c")
    ids = {row["id"]: index for index, row in enumerate(rows)}
    x = first_echo(rows)
    colors = ["#8cb4ae" if row["boundary"] == "open" else "#abb7c9" for row in rows]
    for index, ax in enumerate(axes.flat):
        snr = (70, 80)[index % 2]
        metric, label = ("phi", "Information Φ (nats)") if index < 2 else ("rank", "Effective material rank")
        y = values(rows, f"switch_{snr}_{metric}")
        panel(ax, index, f"{snr} dB")
        keep = frontier(x, y)
        ax.plot(x[keep], y[keep], color="#33435c", lw=1.2, ls="--", zorder=2)
        ax.scatter(x, y, s=16, c=colors, alpha=.61, linewidths=0, zorder=3)
        for key, _, color, marker in designs:
            k = ids[key]
            ax.scatter(x[k], y[k], c=color, s=69, marker=marker, zorder=5, edgecolor="white", linewidth=.9)
        ax.set_ylabel(label)
        if index >= 2:
            ax.set_xlabel("First-return echo (dB)")
    handles = legend(designs) + [Line2D([0], [0], color="#33435c", ls="--", label="Pareto frontier")]
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(.53, .012))
    save(fig, output, "pareto_echo_information")


def plot_q_window(rows, selection, output):
    original = [row for row in rows if row["aspect"] == "v61" and row["layout"] == "legacy"]
    series = [
        ("V6.1 geometry, matching retuned", "#35618d", "o",
         [row for row in original if row["load_design"] == "fixed"]),
        ("V6.1 geometry, matching fixed", "#a45128", "s",
         [row for row in original if row["load_design"] == "fixed_archived_foster"]),
    ]
    closed = next((row for row in selection["candidates"] if row["geometry"]["boundary"] == "closed"), None)
    if closed:
        chosen = next(row for row in rows if row["id"] == closed["id"])
        if (chosen["aspect"], chosen["layout"]) != ("v61", "legacy"):
            series.append(("V7 closed, original loads", "#167c70", "^", [
                row for row in rows if row["boundary"] == "closed" and row["aspect"] == chosen["aspect"]
                and row["layout"] == chosen["layout"] and row["load_design"] == "fixed"]))
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.3), sharex=True)
    fig.subplots_adjust(left=.08, right=.985, top=.79, bottom=.30, wspace=.36)
    fig.suptitle("Damping scan under fixed and retuned matching", x=.08, y=.96,
                 ha="left", fontsize=16, fontweight="semibold")
    q_values = [15, 30, 50, 80, 120, 150, 250]
    for index, ax in enumerate(axes):
        panel(ax, index, ("First-return echo", "Information Φ", "Effective material rank")[index])
        ax.set_xscale("log")
        ax.set_xlim(13, 286)
        ax.set_xticks(q_values, [str(q) for q in q_values], fontsize=8.0, rotation=35, ha="right")
        ax.minorticks_off()
        ax.set_xlabel("Intrinsic Q at 3.00 GHz")
        ax.set_ylabel(("Echo (dB)", "Φ (nats)", "Directions")[index])
        for _, color, marker, points in series:
            points = sorted(points, key=lambda row: float(row["q_control"]))
            q = values(points, "q_control")
            if index == 0:
                ax.plot(q, first_echo(points), c=color, marker=marker, lw=1.5, ms=4)
            else:
                for snr, style in ((70, "-"), (80, "--")):
                    metric = "phi" if index == 1 else "rank"
                    ax.plot(q, values(points, f"switch_{snr}_{metric}"), color=color,
                            marker=marker, ls=style, lw=1.5, ms=4)
    handles = [Line2D([0], [0], color=color, marker=marker, label=label)
               for label, color, marker, _ in series]
    handles += [Line2D([0], [0], color="#566478", ls=style, label=f"{snr} dB")
                for snr, style in ((70, "-"), (80, "--"))]
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(.54, .023))
    save(fig, output, "damping_window")


def group_values(rows, designs, metric, snr, phase=None):
    data = {(row["design_id"], row["object"]): float(row[metric])
            for row in rows if int(row["snr_db"]) == snr
            and (phase is None or float(row["phase_deg"]) == phase)}
    objects = sorted({obj for _, obj in data})
    return np.asarray([[data[key, obj] for obj in objects] for key, *_ in designs])


def plot_imaging(rows, designs, output):
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.7))
    fig.subplots_adjust(left=.06, right=.985, top=.81, bottom=.17, hspace=.54, wspace=.32)
    fig.suptitle("Single-step 3D imaging on six paired targets", x=.06, y=.965,
                 ha="left", fontsize=17, fontweight="semibold")
    fig.text(.06, .91, "Gray lines pair each target across designs. Large markers show the median.",
             color="#52647c")
    xpos = np.arange(len(designs))
    for index, ax in enumerate(axes.flat):
        snr = (70, 80)[index // 4]
        metric, label, goal = METRICS[index % 4]
        panel(ax, index, f"{snr} dB · {label} {goal}")
        data = group_values(rows, designs, metric, snr)
        for row in data.T:
            ax.plot(xpos, row, color="#a5b0bf", alpha=.75, linewidth=.64)
        for i, (_, _, color, marker) in enumerate(designs):
            ax.scatter(np.repeat(i, data.shape[1]), data[i], c=color, s=12, alpha=.68, zorder=3)
            ax.scatter(i, np.median(data[i]), c=color, marker=marker,
                       s=55, edgecolor="white", linewidth=.85, zorder=4)
        ax.set_xlim(-.4, len(designs)-.6)
        ax.set_xticks(xpos, [str(i+1) for i in xpos])
        if metric == "iou":
            ax.set_ylim(0, 1)
        if metric.startswith("h"):
            if np.all(data > 0) and data.max() / data.min() > 12:
                ax.set_yscale("log")
            if data.min() <= 1 <= data.max():
                ax.axhline(1, c="#76869b", lw=.65, ls=":")
    fig.legend(handles=legend(designs, numbers=True), loc="lower center", ncols=2,
               frameon=False, bbox_to_anchor=(.53, .016))
    save(fig, output, "imaging_70_80")


def plot_phase(rows, designs, output):
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.5), sharex=True)
    fig.subplots_adjust(left=.06, right=.985, top=.81, bottom=.18, hspace=.48, wspace=.34)
    fig.suptitle("75 dB switching-phase stress", x=.06, y=.96, ha="left",
                 fontsize=17, fontweight="semibold")
    fig.text(.06, .905, "Paired noise at every phase level. Lines show medians and shading spans the middle 50% of targets.",
             color="#52647c")
    degrees = [-2, -1, 0, 1, 2]
    for column, (metric, label, goal) in enumerate(METRICS):
        by_phase = np.stack([group_values(rows, designs, metric, 75, phase) for phase in degrees])
        for level, data in enumerate((by_phase, by_phase - by_phase[2])):
            ax = axes[level, column]
            panel(ax, level * 4 + column, f"{label} {goal}" if level == 0 else f"Δ {label} from 0°")
            for i, (_, _, color, marker) in enumerate(designs):
                median = np.median(data[:, i, :], axis=1)
                low, high = np.quantile(data[:, i, :], [.25, .75], axis=1)
                ax.plot(degrees, median, color=color, lw=1.42, marker=marker, ms=4, ls="--" if i == 4 else "-",
                        markeredgecolor="white", markeredgewidth=.45)
                ax.fill_between(degrees, low, high, color=color, alpha=.105, linewidth=0)
            ax.set_xticks(degrees)
            if level:
                ax.axhline(0, color="#78889a", linewidth=.6)
                ax.set_xlabel("Signed phase scale (°)")
            elif metric.startswith("h") and np.all(data > 0) and data.max() / data.min() > 12:
                ax.set_yscale("log")
    handles = legend(designs, linestyle="-")
    if len(designs) == 5:
        handles[-1].set_linestyle("--")
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(.53, .012))
    save(fig, output, "phase_robustness_75")


def slices(volume):
    index = volume.shape[0] // 2
    return [volume[index].T, volume[:, index, :].T, volume[:, :, index].T]


def plot_slices(evidence, designs, output):
    with np.load(evidence / "reconstruction_maps.npz", allow_pickle=False) as archive:
        design_ids = archive["design_ids"].tolist()
        truth, recon = archive["truth"], archive["x"]
        cases = list(zip(archive["snr_db"], archive["phase_deg"]))
        names = archive["objects"].tolist()
    with PdfPages(output / "three_plane_reconstructions.pdf") as pdf:
        for snr in (70, 80):
            condition = cases.index((snr, 0))
            matrices = [truth, *[recon[design_ids.index(key), condition] for key, *_ in designs]]
            labels = ["Reference", *[label for _, label, *_ in designs]]
            fig, axes = plt.subplots(len(truth), 3 * len(matrices), figsize=(14, 7.8))
            fig.subplots_adjust(left=.09, bottom=.125, right=.985, top=.82, wspace=.08, hspace=.15)
            fig.suptitle(f"{snr} dB · Central slices in three planes", x=.09, ha="left",
                         y=.968, fontsize=17, fontweight="semibold")
            for target, row in enumerate(axes):
                row[0].text(-.1, .5, names[target].split("_")[-1], ha="right", va="center",
                            transform=row[0].transAxes, fontsize=9, color="#43546a")
                for column, material in enumerate(matrices):
                    for dim, image in enumerate(slices(material[target])):
                        ax = row[column * 3 + dim]
                        im = ax.imshow(image, origin="lower", vmin=0, vmax=4, cmap="viridis",
                                       interpolation="nearest")
                        ax.set_axis_off()
                        if target == 0:
                            ax.set_title(("yz", "xz", "xy")[dim], fontsize=8, color="#52647c")
                            if dim == 1:
                                ax.text(.5, 1.73, labels[column], transform=ax.transAxes, ha="center",
                                        va="center", fontsize=10, fontweight="semibold")
            cax = fig.add_axes([.29, .065, .43, .016])
            fig.colorbar(im, cax=cax, orientation="horizontal", label="Permittivity contrast")
            pdf.savefig(fig, bbox_inches="tight", pad_inches=.09)
            fig.savefig(output / f"three_plane_reconstructions_{snr}.png", dpi=220,
                        bbox_inches="tight", pad_inches=.09)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    parser.add_argument("--empty-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2, "pdf.fonttype": 42,
        "text.color": "#25334b", "axes.labelcolor": "#25334b",
        "axes.edgecolor": "#adbdcd", "figure.facecolor": "white",
    })
    evidence = args.evidence
    selection = json.loads((evidence / "selected_candidates.json").read_text())
    designs = design_legend(selection)
    records = read_rows(evidence / "pareto_echo_vs_logdet.csv")
    plot_pareto(records, designs, args.output)
    plot_q_window(records, selection, args.output)
    if not args.empty_only:
        plot_imaging(read_rows(evidence / "optimal_cavity_3d_scores.csv"), designs, args.output)
        phase_rows = read_rows(evidence / "phase_robustness_comparison.csv")
        control_path = evidence / "mid_q_phase_control.csv"
        phase_designs = designs.copy()
        if control_path.is_file():
            control_rows = read_rows(control_path)
            phase_rows += control_rows
            phase_designs.append((control_rows[0]["design_id"], "Crowded Q=80 (stress control)",
                                  "#565458", "v"))
        plot_phase(phase_rows, phase_designs, args.output)
        plot_slices(evidence, designs, args.output)


if __name__ == "__main__":
    main()
