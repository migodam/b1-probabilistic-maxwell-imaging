"""Render paired 425 MHz and material errors from the two saved comparisons."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = TemporaryDirectory(prefix=".paired-figure-", dir=HERE)
for cached in (ROOT / ".matplotlib").glob("fontlist-*.json"):
    shutil.copyfile(cached, Path(CACHE.name) / cached.name)
os.environ["MPLCONFIGDIR"] = CACHE.name

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np

INK = "#142A43"
MUTED = "#435870"
GRID = "#DAE4F0"
RULE = "#BACADB"
ICE = "#EFF5FD"
BLUE = "#0B5CAD"
AMBER = "#BF6509"
PURPLE = "#7352C1"
BRICK = "#C84B31"
SLATE = "#64748B"
ORIGINAL = ROOT.parent / "report_revision" / "background" / "results" / "factorial" / "results.json"
COMPACT = HERE / "compact_results" / "comparison.json"

PAIR_COLORS = {
    "point": (AMBER, "s", -.092, "Point fields"),
    "full": (BLUE, "o", .092, "Finite apertures"),
}
COMPACT_ROWS = (
    ("full_port", "Full port", BLUE),
    ("point", "Point fields", AMBER),
    ("reference_point", "Reference point", PURPLE),
    ("without_feedback", "No feedback", BRICK),
    ("without_pec_propagation", r"No reflected $G$", SLATE),
)


def load(path):
    return json.loads(path.read_text())["rows"]


def axis_style(ax, direction):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.spines[["left", "bottom"]].set_linewidth(.65)
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, linewidth=.65, linestyle=(0, (2.1, 2.1)))
    ax.tick_params(length=3.1, width=.65, pad=3)


def position(fig, x, w):
    return fig.add_axes([x / 7.16, .225, w / 7.16, .60])


def draw_pairs(axis, rows, metric, mult, title, ylabel, ticks, ymax):
    keys = sorted({r["scenario_id"] for r in rows if r["mode"] == "fresh_full"})
    if len(keys) != 4:
        raise ValueError("Expected four paired original materials.")
    match = {(r["mode"], r["scenario_id"]): r for r in rows}
    axis.axvspan(.68, 1.39, color=ICE, zorder=0)
    instance_offset = np.linspace(-.062, .062, len(keys))
    for model, (color, marker, offset, _) in PAIR_COLORS.items():
        earlier = np.array([match[("stale_" + model, key)][metric] for key in keys]) * mult
        current = np.array([match[("fresh_" + model, key)][metric] for key in keys]) * mult
        for prior_y, live_y, shift in zip(earlier, current, instance_offset, strict=True):
            x = np.array([0, 1]) + offset + shift
            axis.plot(x, [prior_y, live_y], color=color, lw=.75, alpha=.43, zorder=2)
            axis.plot(x, [prior_y, live_y], color=color, lw=0, marker=marker,
                      ms=3.6, mec="white", mew=.35, mfc=color, zorder=4)
        med = np.r_[np.median(earlier), np.median(current)]
        for stage in range(2):
            x = stage + offset
            axis.plot([x-.086, x+.086], [med[stage]]*2, color="white", lw=2.5,
                      solid_capstyle="round", zorder=2.7)
            axis.plot([x-.081, x+.081], [med[stage]]*2, color=color, lw=1.25,
                      solid_capstyle="round", zorder=3)
    axis.set(xlabel="", ylabel=ylabel, xlim=(-.33, 1.38), ylim=(0, ymax))
    axis.set_xticks([0, 1], ["Earlier", "Current"])
    axis.set_yticks(ticks)
    axis.set_title(title, loc="left", fontsize=8.9, weight="bold", pad=8.)
    axis_style(axis, "y")


def draw_compact(axis, rows):
    for i, (model, label, color) in enumerate(COMPACT_ROWS):
        y = len(COMPACT_ROWS)-1-i
        chosen = sorted((r for r in rows if r["model"] == model), key=lambda r: r["case"])
        expected = 2 if model == "without_pec_propagation" else 4
        if len(chosen) != expected or not all(r["status"] == "finite_prediction" for r in chosen):
            raise ValueError(f"Unexpected number of compact observations for {model}.")
        values = np.array([100*r["held_wave_relative_clean"] for r in chosen])
        axis.hlines(y, values.min(), values.max(), color=color, alpha=.40, lw=1.05, zorder=2)
        for j, state in enumerate(("open", "pec")):
            xs = [100*r["held_wave_relative_clean"] for r in chosen if r["boundary"] == state]
            if not xs:
                continue
            offsets = np.array([-.09, .09]) if len(xs) == 2 else np.zeros(len(xs))
            axis.plot(xs, y+offsets+(j*2-1)*.156, ls="", marker="o", ms=3.9,
                      mec=color, mfc=color if j else "white", mew=.75, zorder=4)
        med = np.median(values)
        axis.plot([med, med], [y-.095, y+.095], color=color, lw=1.3, zorder=5)
    axis.set_yticks(np.arange(len(COMPACT_ROWS)),
                    [v[1] for v in COMPACT_ROWS][::-1])
    axis.set_xticks([0, 40, 80, 120])
    axis.set(xlim=(-4, 141), ylim=(-.54, 4.53), xlabel="425 MHz held-out error (%)")
    axis.set_title("(c) Compact array", loc="left", fontsize=8.9, weight="bold", pad=8.)
    axis_style(axis, "x")
    axis.tick_params(axis="y", length=0, pad=4)


def check_text(figure):
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes = []
    for item in figure.findobj(Text):
        if not item.get_visible() or not item.get_text().strip():
            continue
        extent = item.get_window_extent(renderer)
        if (extent.x0 < -.5 or extent.x1 > figure.bbox.x1+.5
                or extent.y0 < -.5 or extent.y1 > figure.bbox.y1+.5):
            raise ValueError(f"Text outside the page: {item.get_text()}")
        for previous, other in boxes:
            iw = min(extent.x1, other.x1)-max(extent.x0, other.x0)
            ih = min(extent.y1, other.y1)-max(extent.y0, other.y0)
            if iw > 1.75 and ih > 1.75:
                raise ValueError(f"Text intersection: {previous!r} and {item.get_text()!r}")
        boxes.append((item.get_text(), extent))


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8., "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 180.,
        "axes.titlecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "savefig.facecolor": "white",
    })
    earlier_current, compact = load(ORIGINAL), load(COMPACT)
    figure = plt.figure(figsize=(7.16, 2.77))
    draw_pairs(position(figure, .54, 1.55), earlier_current,
               "holdout_raw_increment_relative_clean", 100.,
               "(a) Wave prediction", "425 MHz held-out error (%)", [0, 15, 30, 45, 60], 61)
    draw_pairs(position(figure, 2.69, 1.43), earlier_current,
               "material_l2_relative", 1.,
               "(b) Material error", r"Material relative $L_2$", [0, .2, .4, .6, .8], .83)
    draw_compact(position(figure, 5.40, 1.58), compact)
    original_keys = [Line2D([0], [0], color=c, marker=m, lw=1.,
                            markersize=4.1, label=l)
                     for c, m, _, l in PAIR_COLORS.values()]
    figure.legend(handles=original_keys, loc="upper center", bbox_to_anchor=(.325, .985),
                  frameon=False, ncol=2, borderaxespad=0., handlelength=1.6, columnspacing=1.2)
    compact_keys = [Line2D([0], [0], color=MUTED, marker="o", ls="", mfc=fill,
                           markersize=4.2, label=name)
                    for fill, name in (("white", "Open"), (MUTED, "PEC"))]
    figure.legend(handles=compact_keys, loc="upper center", bbox_to_anchor=(.846, .985),
                  frameon=False, ncol=2, borderaxespad=0., handlelength=.9, columnspacing=1.1)
    figure.text(.321, .080, "Calibration measurements", ha="center", va="center", color=MUTED, fontsize=7.6)
    check_text(figure)
    destination = ROOT / "figures" / "calibration_and_port_models"
    figure.savefig(destination.with_suffix(".pdf"))
    figure.savefig(destination.with_suffix(".png"), dpi=600)
    plt.close(figure)


if __name__ == "__main__":
    main()
