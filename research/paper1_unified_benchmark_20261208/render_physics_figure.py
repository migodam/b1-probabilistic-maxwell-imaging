"""Draw the physical-model contrasts and archived three-section illustration."""

import csv
import json
import os

from reference_inventory import HERE, OUT, ROOT, VECTOR_CASES, VECTOR_DIR, archive_dict

os.environ["MPLCONFIGDIR"] = str(OUT/"matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from matplotlib.text import Text
import numpy as np


INK, MUTED, RULE, GRID = "#14273D", "#4A5B70", "#A4B3C4", "#DDE6F1"
BLUE, TEAL, PURPLE, GOLD, SLATE = "#0B5CAD", "#0F9D8A", "#7C3AED", "#D97706", "#64748B"


def style(axis, grid):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(RULE)
    axis.spines[["left", "bottom"]].set_linewidth(.67)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID, linestyle=(0, (2, 2.3)), linewidth=.62)


def tm_factors():
    source = ROOT/".artifacts/port_maxwell_20261203/report_revision/background/results/factorial/results.json"
    rows = json.loads(source.read_text())["rows"]
    lookup = {(row["mode"], row["scenario_id"]): row["holdout_raw_increment_relative_clean"] for row in rows}
    materials = sorted({item[1] for item in lookup if item[0] == "stale_full"})
    cal = [50 * sum(lookup[f"stale_{model}", m]-lookup[f"fresh_{model}", m] for model in ("full", "point"))
           for m in materials]
    aperture = [50 * sum(lookup[f"{when}_point", m]-lookup[f"{when}_full", m] for when in ("stale", "fresh"))
                for m in materials]
    return cal, aperture


def draw_tm(axis):
    cal, aperture = tm_factors()
    for y, x, color in ((1, cal, BLUE), (0, aperture, TEAL)):
        delta = np.linspace(-.12, .12, len(x))
        axis.scatter(x, y+delta, s=17, color=color, alpha=.86, ec="white", lw=.42, zorder=5)
        center = float(np.median(x))
        axis.scatter([center], [y], s=32, marker="D", lw=1.1, ec=color, fc="white", zorder=6)
        axis.annotate(f"{center:.2f} pp", (center, y), xytext=(5, 12), textcoords="offset points",
                      ha="left", color=color, weight="bold")
    axis.axvline(0, color=SLATE, ls=(0, (4, 3)), lw=.8)
    axis.set(xlim=(-5, 61), ylim=(-.38, 1.56), xlabel="Reduction in 425 MHz wave error (pp)")
    axis.set_yticks([0, 1], ["Finite\napertures", "New\ncalibration"])
    axis.set_xticks([0, 15, 30, 45, 60]); axis.tick_params(axis="y", length=0)
    style(axis, "x")


def read_forward(name):
    with (OUT/"forward"/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def h2_points():
    te = read_forward("te_fixed.csv")
    vector = read_forward("vector_fixed.csv") + read_forward("vector_point_paired.csv")

    def selected(rows, key):
        portion = [r for r in rows if r["block"].startswith("H2") and r["group"] == "cross" and r["model"] == key]
        if len(portion) != 6:
            raise ValueError(f"Expected six independent materials for {key}, got {len(portion)}")
        return np.array([float(r["rms_sigma"]) for r in portion]), np.array([
            float(r["refinement_sigma"]) if r["refinement_sigma"] else 0 for r in portion])

    return (
        (selected(te, "Point dipoles"), selected(te, "No port feedback"), selected(te, "No direct longitudinal term")),
        (selected(vector, "Point dipoles, paired discrepancy"), selected(vector, "No port feedback"),
         selected(vector, "No cross-polarized increment")),
    )


def draw_fixed_material(axis):
    sources = h2_points()
    axis.axhspan(.01, 1., fc="#EFF6FF", zorder=0)
    axis.axhline(1., color=SLATE, ls=(0, (4, 3)), lw=.85)
    for sets, offset, marker, color in zip(sources, (-.14, .14), ("o", "s"), (TEAL, BLUE), strict=True):
        for x, (values, refinement) in enumerate(sets):
            for value, error, jitter in zip(values, refinement, np.linspace(-.05, .05, len(values)), strict=True):
                axis.scatter(x+offset+jitter, value, s=12, marker=marker, fc=color if error <= .25 else "white",
                             ec=color, lw=.55, zorder=4, alpha=.72)
            stable = values[refinement <= .25]
            if len(stable):
                m = np.median(stable)
                axis.plot([x+offset-.065, x+offset+.065], [m, m], color=INK, lw=1.35, zorder=5)
    axis.set(yscale="log", ylim=(.026, 54.), xlim=(-.40, 2.41))
    axis.set_xticks(range(3), ["Point\ndipoles", "No port\nfeedback", "Omit vector\nterm"])
    axis.tick_params(axis="x", length=0)
    axis.set_ylabel(r"Cross-polarized H2 bias / $\sigma$")
    axis.yaxis.set_major_locator(FixedLocator([.03, .1, .3, 1, 3, 10, 30]))
    axis.yaxis.set_major_formatter(FixedFormatter(["0.03", "0.1", "0.3", "1", "3", "10", "30"]))
    axis.yaxis.set_minor_locator(NullLocator())
    handles = [Line2D([], [], ls="none", color=color, marker=marker, ms=4, label=text)
               for color, marker, text in ((TEAL, "o", "2D TE"), (BLUE, "s", "3D single PEC"))]
    axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(.01, 1), frameon=False, ncols=1,
                columnspacing=.55, handletextpad=.38, handlelength=.65, labelspacing=.25, borderpad=.25)
    style(axis, "y")


def draw_gallery(fig):
    sample = VECTOR_CASES[0]
    key = f"{sample}__R2__native_five"
    full = OUT/"scores"/f"{key}__full__dbim.npz"
    omitted = OUT/"scores"/f"{key}__drop_feedback__dbim.npz"
    if full.is_file() and omitted.is_file():
        p, q = archive_dict(full), archive_dict(omitted)
        if not (np.array_equal(p["truth"], q["truth"]) and np.array_equal(p["relative_axis"], q["relative_axis"])):
            raise ValueError("The two 3D candidates use different scoring volumes")
        fields = {"grid":p["relative_axis"], "center":p["center"], "iso_truth":p["truth"],
                  "iso_full":p["material"], "iso_drop_feedback":q["material"]}
        heading = "(c) Three sections through a 3D reconstruction under shared drift"
    else:
        fields = archive_dict(VECTOR_DIR/"scores"/sample/f"{sample}__fields.npz")
        heading = "(c) Three sections through the known-network 3D reconstruction"
    truth = fields["iso_truth"]
    keys = ("iso_truth", "iso_full", "iso_drop_feedback")
    grid, center = fields["grid"], fields["center"]
    h = grid[1] - grid[0]
    extent = [grid[0]-h/2, grid[-1]+h/2]
    weights = np.maximum(truth-.5, 0.)
    centroid = [int(np.rint(np.average(proj, weights=weights))) for proj in np.indices(truth.shape)]
    card = FancyBboxPatch((.061,.070), .914,.574, boxstyle="round,pad=.012,rounding_size=.016",
                          transform=fig.transFigure, fc="#F6F9FD", ec="#ECF1F7", lw=.55, zorder=-3)
    fig.add_artist(card)
    fig.text(.08, .621, heading, weight="bold", fontsize=9.1)
    for col, (key, title, color) in enumerate(zip(keys, ("Ground truth", "Full Port–Maxwell", "No port feedback"),
                                                  (INK, BLUE, PURPLE), strict=True)):
        x = .222 + .203*col
        fig.text(x+.087, .573, title, color=color, weight="bold", ha="center", fontsize=8.)
        for row, (normal, other0, other1, label) in enumerate(((2, 0, 1, "$xy$"), (1, 0, 2, "$xz$"), (0, 1, 2, "$yz$"))):
            z = centroid[normal]
            axis = fig.add_axes([x, .414-.158*row, .174, .144])
            view = np.take(fields[key], z, axis=normal).T
            extent_view = np.r_[np.asarray(extent) + center[other0], np.asarray(extent) + center[other1]]
            shown = axis.imshow(view, origin="lower", cmap="cividis", extent=extent_view,
                                vmin=0, vmax=7, interpolation="nearest")
            axis.set_axis_off()
            if col == 0:
                fig.text(.173, .487-.158*row, label+" plane", ha="right", va="center", color=MUTED, fontsize=8.)
                if row == 2:
                    xmin, xmax, ymin, ymax = extent_view
                    start = xmin+.024
                    axis.plot([start,start+.10], [ymin+.025]*2, color="white", lw=1.2, solid_capstyle="butt")
                    axis.text(start+.051, ymin+.041, r"$0.1\lambda_0$", color="white", ha="center", fontsize=7.5)
    cax = fig.add_axes([.894, .135, .016, .35])
    cb = fig.colorbar(shown, cax=cax, ticks=[0, 1, 3, 5, 7])
    cb.outline.set_edgecolor(RULE)
    cb.set_label(r"Mean contrast $\mathrm{tr}(\chi)/3$", fontsize=8.0, labelpad=5)


def verify_bounds(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in fig.findobj(Text):
        if item.get_visible() and item.get_text().strip():
            x0, y0, x1, y1 = item.get_window_extent(renderer).extents
            if x0 < -.5 or y0 < -.5 or x1 > fig.bbox.x1+.5 or y1 > fig.bbox.y1+.5:
                raise ValueError(f"Text outside figure extent: {item.get_text()}")


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7.8, "text.color":INK,
                         "mathtext.fontset":"stix", "pdf.fonttype":42, "ps.fonttype":42,
                         "figure.dpi":170, "axes.labelcolor":INK, "xtick.color":MUTED, "ytick.color":MUTED,
                         "xtick.labelsize":7.5, "ytick.labelsize":7.5, "legend.fontsize":7.5})
    fig = plt.figure(figsize=(7.16, 6.10), facecolor="white")
    fig.text(.075,.970,"(a) Calibration and aperture in 2D TM",weight="bold",fontsize=9.1)
    fig.text(.530,.970,"(b) Model bias at the new frequency",weight="bold",fontsize=9.1)
    draw_tm(fig.add_axes([.178,.746,.276,.167]))
    draw_fixed_material(fig.add_axes([.609,.746,.343,.179]))
    draw_gallery(fig)
    verify_bounds(fig)
    base = HERE/"figures/fig2_physical_model"
    base.parent.mkdir(exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"), facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
