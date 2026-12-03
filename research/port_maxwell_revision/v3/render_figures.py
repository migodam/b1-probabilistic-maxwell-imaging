"""Render the differential measurement diagram and 425 MHz numerical limits."""
from __future__ import annotations

import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.text import Text
import numpy as np

INK, MUTED, BLUE, GREEN = "#142a43", "#435870", "#0b5cad", "#0d776d"
EDGE, ICE, SEA = "#c0cfdf", "#eef5ff", "#eaf6f2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": EDGE,
    "xtick.color": MUTED, "ytick.color": MUTED,
})


def export(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < -0.5 or box.y0 < -0.5 or box.x1 > fig.bbox.x1 + 0.5 or box.y1 > fig.bbox.y1 + 0.5:
            raise ValueError(f"{name}: clipped label {text.get_text()!r}")
    output = BASE / "figures" / name
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=600)
    plt.close(fig)


def arrow(ax, start, stop, color=BLUE):
    ax.add_patch(FancyArrowPatch(
        start, stop, arrowstyle="-|>", color=color, linewidth=1.0,
        mutation_scale=9, shrinkA=0, shrinkB=0, zorder=3,
    ))


def card(ax, x, y, width, title, math, face=ICE, color=BLUE):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, .56, boxstyle="round,pad=.025,rounding_size=.075",
        linewidth=.78, facecolor=face, edgecolor=EDGE,
    ))
    ax.text(x+width/2, y+.385, title, ha="center", va="center", fontsize=8.0, weight="bold")
    ax.text(x+width/2, y+.152, math, ha="center", va="center", fontsize=9.3, color=color)


def observation():
    fig = plt.figure(figsize=(7.16, 3.72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 7.16), ylim=(0, 3.72), frameon=False)
    ax.set_axis_off()

    def box(x, y, w, h, fill, border=EDGE, *, shadow=False):
        if shadow:
            ax.add_patch(FancyBboxPatch(
                (x+.026, y-.021), w, h, boxstyle="round,pad=.025,rounding_size=.085",
                linewidth=0, facecolor="#d9e3ec", alpha=.61,
            ))
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=.025,rounding_size=.085",
            linewidth=.75, facecolor=fill, edgecolor=border,
        ))

    def txt(x, y, content, **style):
        options = dict(ha="center", va="center", fontsize=8.0)
        options.update(style)
        ax.text(x, y, content, **options)

    def block(x, y, w, h, title, equation, *, fill="white", color=BLUE):
        box(x, y, w, h, fill, shadow=True)
        txt(x+w/2, y+h*.69, title, weight="bold")
        txt(x+w/2, y+h*.29, equation, color=color, fontsize=9.3)

    box(.15, 2.43, 6.86, 1.14, "#f6f8fb", EDGE)
    box(.15, .17, 6.86, 2.07, "#f0f6fc", "#a6c2dc")
    txt(.32, 3.40, "(a) One calibration map, two measurement tasks", ha="left", fontsize=9.4, weight="bold")
    txt(.32, 2.06, "(b) Material inversion with the background map held fixed", ha="left", fontsize=9.4, weight="bold")

    block(.34, 2.63, 1.73, .49, "Five background shunts", r"$\{Y_k,W_{b,k}\}_{k=0}^{4}$")
    block(2.44, 2.63, 1.39, .49, "Background GLS", r"$\widehat N_b$", fill=ICE)
    arrow(ax, (2.10, 2.87), (2.41, 2.87))
    ax.plot([3.85,4.09,4.09], [2.87,2.87,3.075], color=BLUE, lw=.95)
    ax.plot([4.09,4.09], [2.87,2.672], color=BLUE, lw=.95)
    arrow(ax, (4.09, 3.075), (4.28, 3.075))
    arrow(ax, (4.09, 2.672), (4.28, 2.672))
    for y, label, relation, fill in [
        (2.93, "Add a series state", r"$M,\ Z$", "#ffffff"),
        (2.53, "One target scan in OFF", r"$\Delta U$", "#e7f1fb"),
    ]:
        box(4.31, y, 2.44, .285, fill, "#b6ccdf")
        txt(4.45, y+.143, label, ha="left", weight="bold")
        txt(6.53, y+.142, relation, ha="right", fontsize=9.3, color=BLUE)

    txt(1.17, 1.77, "Inputs at the board plane", weight="bold", color=MUTED)
    txt(3.60, 1.77, "Field and wave equations", weight="bold", color=MUTED)
    txt(6.10, 1.77, r"Update material $X$", weight="bold", color=MUTED)

    block(.34, 1.26, 1.66, .39, "Background field model", r"$U_b,\ B,\ G_{\rm oc},\ C$", color=GREEN)
    block(.34, .77, 1.66, .39, "Fixed background map", r"$\widehat N_b$", fill=ICE)
    block(.34, .30, 1.66, .35, "Measured target waves", r"$W_t$ in OFF")

    block(2.23, 1.26, 2.75, .39, "Voltage-driven admittance", r"$\Delta U(X)=S_{\rm rx}(I-XG_V)^{-1}X B_V$", color=GREEN)
    block(2.23, .77, 2.75, .39, "Predicted target waves", r"$\widehat W_t=\Phi_{\widehat N_b}(\Delta U)$")
    box(2.23, .30, 2.75, .35, "#deedf9", "#98bad5")
    txt(3.60, .475, r"Wave residual  $r_t-K_{tb}r_b$", weight="bold", fontsize=8.1)
    arrow(ax, (3.60, 1.23), (3.60, 1.185), GREEN)
    arrow(ax, (3.60, .745), (3.60, .675))
    for y, color in [(1.455, GREEN), (.965, BLUE), (.475, BLUE)]:
        arrow(ax, (2.025, y), (2.202, y), color)

    ax.plot([5.006,5.21,5.21], [.475,.475,1.444], lw=.87, color=BLUE)
    for i, title in enumerate(["DBIM–GN", "TSOM / FFT-TSOM", "Shifted-state solver"]):
        y = 1.32-.31*i
        box(5.44, y, 1.34, .244, "white", "#b6ccdf")
        txt(6.11, y+.12, title, fontsize=7.5)
        arrow(ax, (5.21, y+.122), (5.41, y+.122))
    txt(6.11, .389, "Optional learned start", color=MUTED, fontsize=7.5)
    export(fig, "differential_observation")

def operating_range():
    source = BASE / "ws4_envelope_and_audit" / "ws4_n64_scaling_and_envelope.json"
    grid = json.loads(source.read_text())["loss_and_envelope"]["envelope_grid"]
    matrices = [
        grid["med_dU_pct_5p1_baseline_eq_budget"],
        grid["med_dU_pct_6p1_grid_wideR_opt_eq_budget"],
    ]
    cmap = ListedColormap(["#cdebe4", "#fde5b2", "#834441"])
    norm = BoundaryNorm([0, 5, 20, 10000], cmap.N)
    fig = plt.figure(figsize=(7.16, 3.34))
    positions = [(0.095, .27, .395, .60), (.562, .27, .395, .60)]
    titles = ["(a) 5+1 with one diagonal state", "(b) 6+1 with two diagonal states"]
    for data, pos, title in zip(matrices, positions, titles):
        ax = fig.add_axes(pos)
        values = np.asarray(data, dtype=float)
        ax.pcolormesh(np.arange(6)-.5, np.arange(6)-.5, values,
                      cmap=cmap, norm=norm, edgecolors="white", linewidth=.95)
        ax.set(xticks=np.arange(5), yticks=np.arange(5),
               xticklabels=[str(-z) for z in grid["snrs_db"]], yticklabels=grid["ns"],
               xlim=(-.5, 4.5), ylim=(4.5, -.5))
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc="left", weight="bold", fontsize=8.5, pad=7)
        ax.set_xlabel(r"Reference noise $20\log_{10}\sigma_{\rm ref}$ (dB)")
        for (i,j), value in np.ndenumerate(values):
            display = f"{value:.0f}" if value >= 100 else (f"{value:.1f}" if value >= 1 else f"{value:.2f}")
            ax.text(j, i, display, color=("white" if value >= 20 else INK),
                    ha="center", va="center", fontsize=8.0)
    fig.axes[0].set_ylabel("Number of ports")
    legend = [
        Patch(facecolor=c, edgecolor="none", label=t)
        for c, t in zip(cmap.colors, ["Below 5%", "5% to below 20%", "20% and above"])
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.51, .035),
               ncols=3, frameon=False, title="Median differential-admittance error (%)")
    export(fig, "operating_range")


if __name__ == "__main__":
    observation()
    operating_range()
