"""Plot the paired same-time circuit and same-machine solver measurements."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter


HERE = Path(__file__).resolve().parent
COLORS = {"navy": "#153547", "gray": "#62747b", "blue": "#12678b",
          "orange": "#a94e1e", "teal": "#007867", "rule": "#bfccd0"}
SWITCH_MS = (0, 5, 20)
BUDGETS = (1, 2, 4, 16)
R3_SERIES = (
    ("ab", "historical_ab", "A/B · pointwise", COLORS["gray"], ":", "o"),
    ("ab", "tracked_ab", "A/B · tracked", COLORS["gray"], "--", "x"),
    ("ab", "band_gls", "A/B · band GLS", COLORS["navy"], "-", "s"),
    ("resistance68p1", "local_gls", "+68.1 Ω · local GLS", COLORS["orange"], "--", "^"),
    ("resistance68p1", "band_gls", "+68.1 Ω · band GLS", COLORS["orange"], "-", "^"),
    ("cap0p5", "local_gls", "+0.5 pF · local GLS", COLORS["teal"], "--", "D"),
    ("cap0p5", "band_gls", "+0.5 pF · band GLS", COLORS["teal"], "-", "D"),
)
A_METHODS = (
    ("naive_wall_median_ms", "Per-code VGF", COLORS["gray"], ":", "o"),
    ("woodbury_wall_median_ms", "Woodbury, loaded fields", COLORS["orange"], "-", "s"),
    ("port_maxwell_wall_median_ms", "Port–Maxwell Schur", COLORS["blue"], "-", "D"),
    ("fused_wall_median_ms", "Woodbury, fused Jacobian", COLORS["teal"], "--", "^"),
)
A_RATIOS = (
    ("pm_vs_woodbury", "Field Woodbury / Port–Maxwell", COLORS["orange"], "-", "s"),
    ("pm_vs_fused", "Fused Woodbury / Port–Maxwell", COLORS["teal"], "--", "^"),
)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def figure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": COLORS["rule"],
        "text.color": COLORS["navy"],
        "axes.labelcolor": COLORS["navy"],
        "xtick.color": COLORS["navy"],
        "ytick.color": COLORS["navy"],
        "grid.color": "#dce4e7",
        "grid.linewidth": .65,
        "pdf.fonttype": 42,
    })


def save(figure, directory, stem):
    for extension in ("png", "pdf"):
        figure.savefig(directory / f"{stem}.{extension}", dpi=280, facecolor="white")
    plt.close(figure)


def plot_r3(rows, directory):
    lookup = {
        (r["scope"], int(float(r["switch_ms"])), int(float(r["ports"])),
         r["arm"], r["method"], int(float(r["triple_budget_multiplier"]))): r
        for r in rows
    }
    for scope, title, stem in (
        ("series_only", "Regime III · equal series-scan time (2 vs 3 states)", "r3_equal_time_series"),
        ("full_5plus_series", "Regime III · equal full-scan time (7 vs 8 states)", "r3_equal_time_full"),
    ):
        figure, axes = plt.subplots(2, 3, figsize=(11.8, 6.6), sharey=True)
        handles = []
        for i, ports in enumerate((2, 4)):
            for j, switch in enumerate(SWITCH_MS):
                axis = axes[i, j]
                for arm, method, label, color, style, marker in R3_SERIES:
                    curve = [lookup[scope, switch, ports, arm, method, b] for b in BUDGETS]
                    seconds = np.array([float(r["charged_total_ms"]) / 1000. for r in curve])
                    q_error = [float(r["worst_delta_q_pct"]) for r in curve]
                    line, = axis.plot(seconds, q_error, label=label, color=color, linestyle=style,
                                      marker=marker, linewidth=1.45, markersize=4.3,
                                      markerfacecolor=color if style == "-" else "white")
                    if i == j == 0:
                        handles.append(line)
                axis.axhline(5, color="#ad6b45", linewidth=.8, linestyle=(0, (5, 4)), alpha=.7)
                axis.set_title(f"{ports} ports · {switch} ms/state", loc="left")
                axis.set_xscale("log")
                axis.set_yscale("log")
                axis.set_xticks(seconds, [f"{t:.2f}" if t < 10 else f"{t:.1f}" for t in seconds])
                axis.xaxis.set_minor_formatter(NullFormatter())
                axis.xaxis.set_minor_locator(FixedLocator([]))
                axis.set_yticks([.3, 1, 2, 5, 10, 25], ["0.3", "1", "2", "5", "10", "25"])
                axis.set_ylim(.25, max(30, 1.15 * max(float(r["worst_delta_q_pct"]) for r in rows)))
                axis.grid(axis="y")
                axis.set_axisbelow(True)
                axis.tick_params(length=2.5)
                if i == 1:
                    axis.set_xlabel("Charged scan time (s)")
                if j == 0:
                    axis.set_ylabel("Worst bare-q ΔY error (%)")
        figure.suptitle(title, x=.074, y=.969, ha="left", fontsize=16, weight="bold")
        figure.text(.074, .917,
                    "Three DUTs per port count · A/B pointwise and tracked coincide · horizontal rule at 5%",
                    fontsize=9.5, color=COLORS["gray"])
        figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(.071, .034),
                      ncols=4, frameon=False, columnspacing=1.6, borderaxespad=0.)
        figure.subplots_adjust(left=.076, right=.98, top=.87, bottom=.171, hspace=.43, wspace=.18)
        save(figure, directory, stem)


def plot_timing(rows, directory):
    figure, axes = plt.subplots(2, 3, figsize=(11.8, 6.3), sharey="row")
    method_handles, ratio_handles = [], []
    ratios = [float(row[field]) for row in rows for field, *_ in A_RATIOS]
    for j, (fixture, label) in enumerate((
        ("closed_modal", "Closed modal PEC · 216 cells"),
        ("vector", "3D single PEC · 216 cells"),
        ("te", "2D TE · 324 cells"),
    )):
        group = sorted((r for r in rows if r["fixture"] == fixture),
                       key=lambda r: int(r["patterns"]))
        codes = [int(r["patterns"]) for r in group]
        axes[0, j].set_title(label, loc="left")
        for i, (measures, handles) in enumerate(((A_METHODS, method_handles),
                                                  (A_RATIOS, ratio_handles))):
            axis = axes[i, j]
            for field, name, color, style, marker in measures:
                line, = axis.plot(codes, [float(r[field]) for r in group],
                                  label=name, color=color, linestyle=style,
                                  marker=marker, linewidth=1.55, markersize=4.9,
                                  markerfacecolor=color if style == "-" else "white")
                if j == 0:
                    handles.append(line)
            axis.set_xticks(codes)
            if i == 0:
                axis.set_yscale("log")
                axis.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]))
                axis.yaxis.set_minor_locator(FixedLocator([]))
                axis.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            else:
                axis.set_ylim(.93 * min(1., *ratios), 1.06 * max(1., *ratios))
                axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
            axis.grid(axis="y")
            axis.set_axisbelow(True)
            axis.tick_params(length=2.5)
        axes[1, j].axhline(1, linewidth=.85, color=COLORS["blue"], alpha=.6)
        axes[1, j].set_xlabel("Number of switch patterns, K")
    axes[0, 0].set_ylabel("Median wall time per material step (ms)")
    axes[1, 0].set_ylabel("Port–Maxwell speedup vs shared LU (×)")
    figure.suptitle("One material step, all complex waves and Jacobians",
                    x=.075, y=.968, ha="left", fontsize=16, weight="bold")
    figure.text(.075, .917, "Four active ports · eight single-thread repeats on Apple M4 · concurrent workloads",
                fontsize=9.5, color=COLORS["gray"])
    figure.legend(handles=method_handles, loc="lower left", bbox_to_anchor=(.072, .484),
                  ncols=4, frameon=False, columnspacing=1.6, borderaxespad=0.)
    figure.legend(handles=ratio_handles, loc="lower left", bbox_to_anchor=(.072, .039),
                  ncols=2, frameon=False, columnspacing=1.6, borderaxespad=0.)
    figure.subplots_adjust(left=.076, right=.98, top=.861, bottom=.151, hspace=.55, wspace=.18)
    save(figure, directory, "timing_woodbury_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    parser.add_argument("--study", choices=("a", "b", "all"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    figure_style()
    if args.study in ("a", "all"):
        plot_timing(read_rows(args.evidence / "timing_woodbury_comparison.csv"), args.output)
    if args.study in ("b", "all"):
        plot_r3(read_rows(args.evidence / "r3_equal_total_time.csv"), args.output)


if __name__ == "__main__":
    main()
