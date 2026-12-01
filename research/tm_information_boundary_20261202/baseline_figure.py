"""Plot a sealed current-vs-physical gap and the projected-noise paired cohort."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .baseline_sweep import DEFAULT_OUTPUT
from .baseline_anchor import CASES

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
import numpy as np


METHODS = dict(som="SOM", csi="CSI", hard_cie="Hard-CIE", soft_cie="Soft-CIE")
COLORS = dict(som="#2F73AC", csi="#17866E", hard_cie="#6D479B", soft_cie="#B9502C")
APERTURE_COLORS = {360: "#3B6FA2", 180: "#B9502C", 90: "#17866E"}


def gap_panel(ax, results):
    case = "tm01__d2p5__a180__n25"
    for key, label in METHODS.items():
        meta = json.loads((results / "main" / case / f"{key}.json").read_text())
        scale = meta["selected_radius_ratio"] / meta["selected_rel_res"]
        current = [e for e in meta["history"] if e["event"] == "current_iteration"]
        audits = [
            e for e in meta["history"]
            if e["event"] == "physical_audit" and e["within_cpu_budget"] and e["step"] > 0
        ]
        ax.plot(
            [e["step"] for e in current],
            [e["auxiliary_port_rel_res"] * scale for e in current],
            color=COLORS[key], label=label, linewidth=1.7,
        )
        ax.scatter(
            [e["step"] for e in audits],
            [e["rel_res"] * scale for e in audits],
            color=COLORS[key], marker="o", facecolors="none", s=21,
        )
    ax.axhline(1, color="#555", linewidth=1, linestyle="--")
    ax.set_xlabel("Native material update")
    ax.set_ylabel("Port residual / noise radius")
    ax.set_yscale("log")
    ax.set_title("Closed shell · 2.5λ · 180° · 25%")
    ax.set_yticks((.8, 1, 2, 3, 4), minor=False)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.28), fontsize=8, ncols=4, frameon=False)
    ax.text(.16, .28, "Lines show auxiliary ports.\nOpen circles show original VIE solves.",
            transform=ax.transAxes, va="bottom", fontsize=8)


def noise_panel(ax, results):
    with (results / "dpcs_noise.csv").open() as stream:
        pairs = [row for row in csv.DictReader(stream) if row["soft_cie_noise_removed_fraction"]]
    with (results / "baseline_diagnostics.csv").open() as stream:
        residuals = {
            (row["obs_id"], row["arm"]): float(row["selected_rel_res"])
            for row in csv.DictReader(stream) if row["mode"] == "main"
        }
    for aperture, color in APERTURE_COLORS.items():
        group = [row for row in pairs if int(row["aperture"]) == aperture]
        if not group:
            continue
        x = np.array([float(row["soft_cie_noise_removed_fraction"]) for row in group])
        hard = np.array([residuals[row["obs_id"], "hard_cie"] for row in group])
        soft = np.array([residuals[row["obs_id"], "soft_cie"] for row in group])
        ax.scatter(x, 100 * (hard - soft) / hard, color=color, s=25, alpha=.8, label=f"{aperture}°")
    ax.axhline(0, color="#777", linewidth=.8)
    ax.axvline(0, color="#777", linewidth=.8)
    ax.set_xlabel("Soft-CIE drift opposing noise / initial projected noise")
    ax.set_ylabel("Soft-CIE reduction in original residual (%)")
    ax.set_title(f"DPCS noise direction · 25% · {len(pairs)} paired views")
    ax.legend(loc="best", fontsize=8, frameon=False)


def anchor_figure(results):
    if not (results / "hard_cie_clean_anchor.csv").is_file():
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, layout="constrained")
    for ax, case in zip(axes.ravel(), CASES, strict=True):
        for key, label, color in (
            ("main", "Noisy current lock", "#6D479B"),
            ("clean_anchor", "Clean current lock", "#17866E"),
        ):
            meta = json.loads((results / key / case / "hard_cie.json").read_text())
            scale = meta["selected_radius_ratio"] / meta["selected_rel_res"]
            trace = [r for r in meta["history"] if r["event"] == "current_iteration"]
            audits = [
                r for r in meta["history"] if r["event"] == "physical_audit"
                and r["within_cpu_budget"] and r["step"] > 0
            ]
            ax.plot(
                [r["step"] for r in trace], [r["auxiliary_port_rel_res"] * scale for r in trace],
                color=color, linewidth=1.5, label=label,
            )
            ax.scatter(
                [r["step"] for r in audits], [r["rel_res"] * scale for r in audits],
                facecolors="none", edgecolors=color, marker="o" if key == "main" else "s", s=24,
            )
        ax.axhline(1, color="#666", linewidth=.8, linestyle="--")
        ax.set_yscale("log")
        ax.set_yticks((.6, 1, 2, 4), minor=False)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        _, size, aperture, _ = case.split("__")
        ax.set_title(f"{size[1]}λ · {aperture[1:]}°")
    axes[0, 0].legend(fontsize=8, loc="center right", frameon=False)
    fig.suptitle("Hard-CIE · closed shell · 25% noise\nLines show auxiliary ports. Open markers show original VIE solves.")
    fig.supxlabel("Native material update")
    fig.supylabel("Noisy port residual / noise radius")
    fig.savefig(results / "hard_cie_clean_anchor.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 4.6), layout="constrained")
    gap_panel(left, args.results)
    noise_panel(right, args.results)
    fig.savefig(args.results / "baseline_mechanisms.png", dpi=170)
    print(args.results / "baseline_mechanisms.png")
    plt.close(fig)
    anchor_figure(args.results)


if __name__ == "__main__":
    main()
