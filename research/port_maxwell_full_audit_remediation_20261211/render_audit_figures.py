"""Render supplementary RF stress, cavity averaging and rank figures from audit tables."""

import argparse
import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORE = HERE.parents[1] / ".artifacts" / HERE.name
os.environ.setdefault("MPLCONFIGDIR", str(STORE / "mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np

INK = "#1E293B"
SLATE = "#64748B"
BLUE = "#0B5CAD"
TEAL = "#087F73"
ORANGE = "#BF6606"
PURPLE = "#7651A2"
RED = "#AE4C3B"
GRID = "#CBD5E1"


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "stix", "font.size": 8,
                         "axes.labelsize": 8.2, "axes.titlesize": 8.5, "axes.titleweight": "bold",
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": SLATE, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "axes.linewidth": .65})


def read(name):
    with (HERE / "evidence" / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, stem):
    for extension in ("pdf", "png"):
        target = HERE / "figures" / f"{stem}.{extension}"
        fig.savefig(target, facecolor="white")
    plt.close(fig)


def grid(axis):
    axis.grid(axis="y", color=GRID, linewidth=.55, alpha=.82, linestyle=(0, (3, 3)))
    axis.tick_params(axis="both", length=2.6, width=.6)


def percent_log(axis, ticks):
    axis.set_yscale("log")
    axis.yaxis.set_major_locator(FixedLocator(ticks))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.yaxis.set_minor_formatter(NullFormatter())


def scaling_figure():
    rows = read("c_array_summary")
    figure, axes = plt.subplots(1, 2, figsize=(7.16, 3.60))
    figure.subplots_adjust(left=.105, right=.976, bottom=.245, top=.79, wspace=.29)
    figure.text(.105, .952, "A second diagonal load reduces 425 MHz calibration error", weight="bold", fontsize=9.5)
    figure.text(.105, .889, "Circuit stress test · equal six-unit dwell budget · 15 paired networks per port count", color=SLATE)
    size, frequency = [4., 16., 64.], [.425, 1., 3., 6.]
    specs = ((1, "paired_archive", SLATE, "o", "5+1 · original switch model"),
             (2, "paired_archive", PURPLE, "s", "6+1 · original switch model"),
             (1, "finite_characterized", ORANGE, "o", "5+1 · finite switch"),
             (2, "finite_characterized", BLUE, "s", "6+1 · finite switch"))
    for axis, xs, label in zip(axes, (size, frequency), ("n", "frequency_ghz")):
        for k, case, color, marker, legend in specs:
            sub = [row for row in rows if row["range"] == "wide" and int(row["diag_states"]) == k and row["model"] == case and
                   ((label == "n" and float(row["frequency_ghz"]) == .425) or (label != "n" and row["n"] == "64"))]
            sub.sort(key=lambda row: float(row[label]))
            y = np.array([float(row["diff_y_pct_median"]) for row in sub])
            tail = [float(row["diff_y_pct_p95"]) for row in sub]
            x = np.arange(len(xs), dtype=float)
            offset = -.035 if case == "paired_archive" else .035
            axis.plot(x + offset, y, marker=marker, label=legend,
                      linestyle="--" if case == "paired_archive" else "-", linewidth=1.55, markersize=4.2,
                      markerfacecolor="white" if case == "paired_archive" else color, color=color)
            if case == "finite_characterized":
                axis.vlines(x + offset, y, tail, lw=.65, color=color, alpha=.62)
        axis.set_xlim(-.22, len(xs)-.78)
        axis.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
        axis.set_ylabel("Median differential admittance error (%)")
        grid(axis)
    axes[0].set(title="(a) 425 MHz with matched resistor range", xlabel="Physical ports", ylim=(.4, 27))
    percent_log(axes[0], [.5, 1, 2, 5, 10, 20])
    axes[1].set(title="(b) 64 ports across frequency", xlabel="Frequency (GHz)", ylim=(2, 13500))
    percent_log(axes[1], [3, 10, 100, 1000, 10000])
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.53, .012),
                  ncols=2, frameon=False, columnspacing=2.5, handlelength=2.5)
    save(figure, "c_array_scaling")


def c2_figure():
    rows = read("c_c2_summary")
    figure, axes = plt.subplots(1, 2, figsize=(7.16, 3.8), gridspec_kw={"width_ratios": (1.3, 1)})
    figure.subplots_adjust(left=.282, right=.974, bottom=.16, top=.78, wspace=.51)
    figure.text(.074, .953, "Absolute, differential and loaded-wave errors diverge", weight="bold", fontsize=9.5)
    figure.text(.074, .894, "C2 archive phasors · 4 ports · 1–6 GHz · 3 DUTs × 11 tones × 3 noise draws", color=SLATE)
    specs = (("ideal", "parent_frobenius", "Original objective"),
             ("ideal", "iid_characterized", "Independent-entry fit"),
             ("ideal", "iid_fixed_blank_chart", "Fixed background map"),
             ("finite_switch", "iid_characterized", "Characterized switches"),
             ("contact_drift", "iid_stale_board", "Stale switch model"),
             ("contact_drift", "iid_characterized", "Updated switch model"))
    selected = [next(row for row in rows if (row["board"], row["method"]) == (board, method)) for board, method, _ in specs]
    labels = [label for _, _, label in specs]
    positions = np.arange(len(selected))[::-1]
    axis = axes[0]
    for key, color, marker, label, shift in (("absolute_s_pct", TEAL, "o", "Absolute S", .07),
                                                  ("differential_s_pct", BLUE, "s", "Differential S", -.07)):
        axis.scatter([float(r[key + "_median"]) for r in selected], positions + shift, color=color, marker=marker,
                     s=25, label=label, linewidths=.5, zorder=4)
    axes[1].scatter([float(r["holdout_new_pct_median"]) for r in selected], positions, color=PURPLE, marker="D",
                    s=25, linewidth=.5, zorder=4)
    for axis, label in zip(axes, ("(a) De-embedded DUT", "(b) New external load")):
        axis.set(xscale="log", ylim=(-.6, len(positions)-.4), xlabel="Median relative error (%)", title=label)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.tick_params(axis="x", which="minor", length=0)
        grid(axis)
    axes[0].set_xlim(1, 24)
    axes[0].xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
    axes[1].set_xlim(.24, .69)
    axes[1].xaxis.set_major_locator(FixedLocator([.3, .4, .5, .6]))
    axes[0].set_yticks(positions, labels)
    axes[1].set_yticks(positions, [""] * len(positions))
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncols=2, frameon=False,
                   columnspacing=.95, handletextpad=.3)
    save(figure, "c_c2_error_decomposition")


def averaging_figure(canonical=False):
    stem = "e_closed75_phasor" if canonical else "e_closed75"
    summaries = {r["case"]: r for r in read(stem + "_summary")}
    figure, axes = plt.subplots(1, 2, figsize=(7.16, 3.70 if canonical else 3.56))
    figure.subplots_adjust(left=.097, bottom=.239 if canonical else .205, right=.976, top=.786, wspace=.32)
    figure.text(.097, .947, "More background averaging separates noise from switch mismatch", fontsize=9.5, weight="bold")
    phase = "Consistent RF/Maxwell phasors" if canonical else "Historical phasor replay"
    figure.text(.097, .88, f"{phase} · 75 dB closed PEC cavity · six targets · 4 ports, 20 codes", color=SLATE)
    modes = (("paired_", BLUE, "o", "Exact switch model"), ("switch_error_", ORANGE, "s", "±2° phase, ±0.5% amplitude"))
    positions = np.arange(4)
    for axis, field, title, xlabel in ((axes[0], "rel_l2", "(a) Material estimation", "Five-anchor integration"),
                                      (axes[1], "h2_noisy_rms_over_sigma", "(b) Independent frequency", "Five-anchor integration")):
        for prefix, color, marker, label in modes:
            subset = [summaries[prefix + str(m)] for m in (1, 4, 16, "inf")]
            y, q1, q3 = [[float(r[f"{field}_{stat}"]) for r in subset] for stat in ("median", "q25", "q75")]
            axis.fill_between(positions, q1, q3, alpha=.11, color=color)
            axis.plot(positions, y, color=color, marker=marker, linewidth=1.8, markersize=4.4, label=label)
        axis.scatter(1, float(summaries["fixed12_4"][field + "_median"]), marker="D", label="4× under fixed 12 s",
                     facecolor="white", edgecolor=PURPLE, linewidth=1.2, s=38, zorder=6)
        axis.set_xticks(positions, ["1×", "4×", "16×", "Noise-free"])
        axis.set_xlim(-.2, 3.23)
        axis.set(xlabel=xlabel, title=title)
        grid(axis)
    axes[0].axhline(.42, color=SLATE, linewidth=.8, linestyle=(0, (3, 2)))
    axes[0].set_ylabel("Material relative $L_2$")
    axes[0].set_ylim(.25, max(.78, 1.08 * max(float(summaries[prefix + str(m)]["rel_l2_q75"]) for prefix, *_ in modes for m in (1, 4, 16, "inf"))))
    averaged = float(summaries["paired_16"]["rel_l2_median"])
    axes[0].annotate(f"{averaged:.3f}", xy=(2, averaged), xytext=(2.21, .305),
                     color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=.65))
    if canonical:
        fine = {r["case"]: r for r in read("e_fine_material_summary") if r["family"] == "closed75_phasor"}
        axes[0].plot(positions, [float(fine[f"paired_{m}"]["fine_rel_l2_median"]) for m in (1, 4, 16, "inf")],
                     label="Exact model, 12³ material score", color=TEAL, linestyle=(0, (3, 2)),
                     marker="^", markersize=4.2, linewidth=1.4, zorder=8)
    axes[1].set_ylabel(r"Held-out H2 RMS / $\sigma$")
    axes[1].set_ylim(1.8, max(17.5, 1.08 * max(float(summaries[prefix + str(m)]["h2_noisy_rms_over_sigma_q75"])
                                             for prefix, *_ in modes for m in (1, 4, 16, "inf"))))
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.53, .012),
                  frameon=False, ncols=2 if canonical else 3, columnspacing=1.1)
    save(figure, stem + "_anchor_averaging")


def rank_figure():
    data = [r for r in read("f_rank_rescore") if (r["n_active"], r["k"], r["Ron"], r["one_way_loss_db"], r["anchor"]) ==
            ("4", "15", "2.0", "1.0", "development")]
    figure, axes = plt.subplots(1, 2, figsize=(7.16, 3.65))
    figure.subplots_adjust(left=.105, right=.973, bottom=.208, top=.782, wspace=.36)
    figure.text(.105, .948, "A stronger cavity echo can carry fewer material directions", fontsize=9.5, weight="bold")
    figure.text(.105, .889, "Synthetic 3.00 GHz · 4 active ports, 15 codes · 2 Ω switches, 1 dB one-way loss", color=SLATE)
    fixtures = (("weak", "Single PEC", SLATE, "s"), ("dual", "Open dual-band", ORANGE, "^"),
                ("near", "Open near field", TEAL, "D"), ("closed_modal", "Closed dual-band", BLUE, "o"))
    for geometry, label, color, marker in fixtures:
        points = sorted([r for r in data if r["fixture"] == geometry], key=lambda r: int(r["snr"]))
        snr, actual, approximated, low, high = [[float(r[key]) for r in points] for key in (
            "snr", "exact_rank", "truncated_rank", "rank_lower", "rank_upper")]
        axes[0].plot(snr, actual, color=color, linewidth=1.5, marker=marker, markersize=4.6, label=label)
        axes[0].scatter(snr, approximated, color="white", edgecolor=color, s=7, linewidth=.55, zorder=6)
        if not np.array_equal(low, high):
            axes[0].fill_between(snr, low, high, color=color, alpha=.11)
        subset = next(r for r in points if r["snr"] == "80")
        echo = float(subset["first_return_wave_db"])
        rank = float(subset["exact_rank"])
        axes[1].scatter(echo, rank, s=44, color=color, marker=marker, zorder=4)
        adjustment = {"weak": (6, -15), "dual": (-28, -16), "near": (-31, 9), "closed_modal": (-58, -18)}
        axes[1].annotate(label, xy=(echo, rank), xytext=adjustment[geometry], textcoords="offset points", color=color, fontsize=7.5)
    axes[0].set(title="(a) Detectable rank and 64-return forecast", xlabel="Reference SNR (dB)", ylabel="Detectable material directions",
                ylim=(31, 93), xlim=(64, 86), xticks=(65, 70, 75, 80, 85))
    axes[1].set(title="(b) Echo and detectable rank at 80 dB", xlabel="First-return wave RMS (dB)",
                ylabel="Detectable material directions", ylim=(38, 96), xlim=(-44, -21))
    for axis in axes:
        grid(axis)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.54, .012),
                  ncols=4, frameon=False, columnspacing=1.25, handlelength=1.4)
    save(figure, "f_rank_and_echo_corrected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", metavar="FIGURE")
    args = parser.parse_args()
    style()
    choices = {"scaling": scaling_figure, "c2": c2_figure, "averaging": averaging_figure,
               "phasor-averaging": lambda: averaging_figure(canonical=True), "rank": rank_figure}
    for figure in args.figures or choices:
        if figure not in choices:
            parser.error(f"Unknown figure '{figure}'. Select from {', '.join(choices)}.")
        choices[figure]()
