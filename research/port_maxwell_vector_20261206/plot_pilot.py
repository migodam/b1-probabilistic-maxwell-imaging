"""Recreate the paired TE and three-dimensional cavity summary figure."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
TE_COLOR = "#166c83"
TM_COLOR = "#a13d36"
SOLID = "#253347"
POINT = "#536a9b"
FEEDBACK = "#a87d18"


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def main():
    te = read("pilot_te_summary.json")
    cavity = read("pilot_data/cavity_summary.json")
    selected = sorted(
        (r for r in te["paired_odd_comparisons"] if r["eps_r"] == 5),
        key=lambda r: r["a_lambda"],
    )
    lengths = [r["a_lambda"] for r in selected]
    signed = [r for r in cavity["records"] if r["variant"] == "parity" and r["anisotropy"] != 0]
    refinements = read("pilot_data/cavity_refinement.json")["records"]
    layouts = ["parity_ellipsoid", "parity_split", "parity_sheet"]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), layout="constrained")
    ax = axes[0]
    ax.set_title("Rotation-odd scattering", fontweight="bold")
    ax.axhline(0.5, color=SOLID, alpha=0.6, linestyle=":", label="TE static limit")
    ax.plot(lengths, [r["fine_odd_te_abs"] for r in selected], "o-", color=TE_COLOR,
            label="TE vector probe")
    ax.plot(lengths, [r["fine_odd_tm_abs"] for r in selected], "s-", color=TM_COLOR,
            label="TM matched angles")
    ax.set(xlabel=r"Ellipse long semiaxis $a/\lambda$", ylabel="Normalized odd magnitude", xticks=lengths)
    ax.legend(loc="center right", frameon=False)

    ax = axes[1]
    ax.set_title("Cavity fits on two dual-fed sites", fontweight="bold")
    ax.axline((0, 0), slope=1, color=SOLID, alpha=0.35, linestyle=":")
    arms = ("full", "point", "no_feedback")
    markers = ("o", "s", "^")
    colors = (TE_COLOR, POINT, FEEDBACK)
    labels = ("Finite aperture", "Calibrated point", "Feedback omitted")
    for arm, marker, color, label in zip(arms, markers, colors, labels):
        ax.scatter([r["anisotropy"] for r in signed],
                   [r["fits"][arm]["parameter"] for r in signed],
                   marker=marker, color=color, facecolors="none", linewidths=1.4, s=51, label=label)
    ax.set(xlabel=r"Reference $\varepsilon_{xy}$", ylabel=r"Fit $\varepsilon_{xy}$",
           xlim=(-0.94, 0.94), ylim=(-0.94, 0.94), xticks=(-0.8, 0, 0.8))
    ax.legend(loc="upper left", frameon=False)

    ax = axes[2]
    ax.set_title("48 vs. 40 grid precision", fontweight="bold")
    x = np.arange(len(layouts))
    width = 0.24
    for index, (key, label, color) in enumerate((
        ("high_native_vs_original", "Each empty impedance", POINT),
        ("high_shared_background_vs_original", "Shared empty impedance", TE_COLOR),
    )):
        values = [next(r[key]["noise_rms_units"] for r in refinements
                       if r["layout"] == layout and r["anisotropy"] > 0) for layout in layouts]
        ax.bar(x + width * (index - 0.5), values, width, color=color, label=label)
    ax.axhline(0.25, color=TM_COLOR, linestyle="--", label="Frozen precision gate")
    ax.set(xticks=x, xticklabels=["Ellipsoid", "Split", "Sheet"],
           ylabel="Complex-wave RMS / noise RMS", ylim=(0, 4.35))
    ax.legend(loc="upper left", frameon=False)

    for panel in axes:
        panel.spines[["right", "top"]].set_visible(False)
        panel.grid(axis="y", alpha=0.19)
        panel.set_axisbelow(True)
    fig.savefig(HERE / "pilot_polarization_summary.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
