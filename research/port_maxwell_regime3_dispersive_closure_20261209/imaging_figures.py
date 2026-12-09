"""Render capacitor and contact-drift engineering curves from sealed scores."""

import argparse
import csv
from pathlib import Path

from imaging_model import EVIDENCE
from imaging_score import CURVE_METRICS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np


NOISE_LABEL = {"pcb": r"Receiver RMS $10^{-4}$", "low": r"Receiver RMS $10^{-5}$"}
COLORS = ("#245797", "#a44917", "#00765d", "#885298")
MARKERS = ("o", "s", "^", "D")


def conditions(source):
    with (source / "imaging_conditions.csv").open(newline="", encoding="utf-8") as data:
        return list(csv.DictReader(data))


def curve(rows, noise, method, family, variable):
    values = [item for item in rows if item["noise"] == noise and item["method"] == method
              and item["family"] in (family, "zero") and int(item["count"]) == 6]
    return sorted(values, key=lambda item: float(item[variable]))


def fmt(number):
    return f"{number:g}"


def _style(ax):
    ax.grid(axis="y", color="#dadee5", linewidth=.7, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#9aa4af")
    ax.tick_params(color="#9aa4af", labelsize=9)


def _degradation(ax, r, xlabel, variable, extra=None):
    idx = np.arange(len(r))
    for (key, label), color, marker in zip(CURVE_METRICS.items(), COLORS, MARKERS, strict=True):
        values = [float(row[f"max_degrade_{key}_pct"]) for row in r]
        ax.plot(idx, values, marker=marker, markersize=4.2, linewidth=1.55, color=color, label=label)
    if extra is not None:
        ax.plot(idx, [float(row["worst_pct"]) for row in extra], linewidth=1.2, linestyle="--", color="#101828",
                label="Uncharacterized C, worst of four")
    ax.axhline(2, color="#aa4f00", linestyle=":", linewidth=1.25, alpha=.88, label="2% gate")
    ax.axhline(5, color="#aa4f00", linestyle="--", linewidth=1.1, alpha=.88, label="5% gate")
    ax.set_yscale("symlog", linthresh=5, linscale=.85)
    ax.yaxis.set_major_locator(FixedLocator([-10, 0, 2, 5, 10, 30, 100, 300, 1000, 3000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: fmt(y)))
    ax.set_xticks(idx, [fmt(float(row[variable])) for row in r])
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("Worst paired degradation (%)", fontsize=10)
    _style(ax)


def plot_cap(rows, path):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), layout="constrained")
    for i, noise in enumerate(("pcb", "low")):
        shown = curve(rows, noise, "coupon", "cap", "cap_ff")
        counterfactual = curve(rows, noise, "nominal", "cap", "cap_ff")
        ax = axes[i, 0]
        keys = ("max_load_hold_max_pct", "max_p_5p1_fixed_den_max_pct", "max_p_closedloop_fixed_den_max_pct")
        labels = ("Load migration at withheld termination", "Withheld p wave, 5+1 direct", "Withheld p wave, 3D DBIM")
        idx = np.arange(len(shown))
        for key, label, c, m in zip(keys, labels, COLORS[:3], MARKERS[:3], strict=True):
            ax.plot(idx, [float(row[key]) for row in shown], color=c, marker=m, markersize=4.4, linewidth=1.55,
                    label=label)
        ax.set_xticks(idx, [fmt(float(row["cap_ff"])) for row in shown])
        ax.set_xlabel("Characterized static bypass (fF)", fontsize=9)
        ax.set_ylabel("Worst relative error (%)", fontsize=10)
        ax.set_title(f"{NOISE_LABEL[noise]}  ·  Circuit and independent p-wave error", loc="left", fontsize=11)
        _style(ax)
        right = axes[i, 1]
        _degradation(right, shown, "Characterized static bypass (fF)", "cap_ff", counterfactual)
        right.set_title(f"{NOISE_LABEL[noise]}  ·  Material and independent q-wave error", loc="left", fontsize=11)
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False)
    axes[0, 1].legend(loc="upper left", ncols=2, fontsize=7.25, frameon=False)
    fig.suptitle("Static PCB bypass propagated through 2-port Native 5+1 and 3D Maxwell DBIM\n"
                 "Six paired objects  •  4.00 GHz board  •  IoU uses percentage points when its baseline is zero",
                 fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=210, facecolor="white")
    plt.close(fig)


def plot_drift(rows, path):
    fig, axes = plt.subplots(2, 3, figsize=(15.7, 8.2), layout="constrained")
    for i, noise in enumerate(("pcb", "low")):
        pure = curve(rows, noise, "nominal", "pure", "drift_pct")
        parent = curve(rows, noise, "nominal", "parent", "drift_pct")
        ax = axes[i, 0]
        idx = np.arange(len(pure))
        noise_power = 1e-4 if noise == "pcb" else 1e-5
        for arr, c, m, label in ((pure, COLORS[0], MARKERS[0], "Contact only"),
                                 (parent, COLORS[1], MARKERS[1], "Contact + resistors + repeatability")):
            r = [float(item["max_blank_fit_max_rms"]) / noise_power for item in arr]
            ax.plot(idx, r, color=c, marker=m, markersize=4.4, linewidth=1.55, label=label)
        ax.set_xticks(idx, [fmt(float(row["drift_pct"])) for row in pure])
        ax.set_xlabel("Positive component drift (%)", fontsize=9)
        ax.set_ylabel("Max blank raw RMS / receiver RMS", fontsize=10)
        ax.set_title(f"{NOISE_LABEL[noise]}  ·  Five-state calibration", loc="left", fontsize=11)
        _style(ax)
        for j, shown, text in ((1, pure, "Contact only"), (2, parent, "Contact + resistors + repeatability")):
            _degradation(axes[i, j], shown, "Positive component drift (%)", "drift_pct")
            axes[i, j].set_title(f"{NOISE_LABEL[noise]}  ·  {text}", loc="left", fontsize=10)
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False)
    axes[0, 1].legend(loc="upper left", ncols=2, fontsize=8, frameon=False)
    fig.suptitle("Contact drift propagated through 2-port Native 5+1 and 3D Maxwell DBIM\n"
                 "Six paired objects  •  4.00 GHz board  •  IoU uses percentage points when its baseline is zero",
                 fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    rows = conditions(args.evidence)
    plot_cap(rows, args.evidence / "imaging_capacitance.png")
    plot_drift(rows, args.evidence / "imaging_drift.png")
