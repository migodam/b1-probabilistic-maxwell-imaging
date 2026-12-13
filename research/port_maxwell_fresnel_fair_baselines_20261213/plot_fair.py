"""Draw the replacement V8 Fresnel figures from the scored endpoint seals."""

import argparse
from pathlib import Path

from matplotlib import use

use("Agg")

from matplotlib import patheffects, pyplot as plt, ticker
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

from score_fair import HERE, ROOT, RERUN_TARGETS, TARGETS, read_json, read_npz, require
from fresnel_geometry_score import FRAMES, _inside


INK = "#172439"
SECONDARY = "#526277"
GRID = "#D4DAE0"
ARCHIVE_BG = "#F4F7F8"
COLORS = {"cie": "#8555A0", "tsom": "#416CAC", "cg": "#D77B26",
          "dbim_direct": "#267486", "dbim_continuation": "#29855A"}
METHOD_LABELS = {
    "cie": "FFT-CIE-I", "tsom": "FFT-TSOM", "cg": "C–B CG",
    "dbim_direct": "DBIM–LM\n24³", "dbim_continuation": "DBIM–LM\n12³→24³",
}
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.3, "axes.spines.top": False,
         "axes.spines.right": False, "axes.linewidth": .6, "text.color": INK,
         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"}
CMAP = "viridis"
EPSILON_NORM = Normalize(1., 4.)
FIGURE_WIDTH = 7.16
BOX = (-80., 80.)


def save_figure(fig, path, title):
    fig.savefig(path, metadata={"Title": title})
    plt.close(fig)


def field_pair(ax, position, row, color):
    xs = (position - .052, position + .052)
    values = (100 * row["tp24_rel_l2"], 100 * row["tp48_rel_l2"])
    ax.plot(xs, values, color=color, linewidth=.95, zorder=2)
    ax.plot(xs[0], values[0], "o", color=color, ms=3.6, zorder=3)
    ax.plot(xs[1], values[1], "s", mfc="white", mec=color, mew=.9, ms=3.7, zorder=3)


def endpoint_rows(scores, target, method, x):
    if method.startswith("dbim"):
        return ((x, scores["archive", target, method, "archive210"]),)
    return ((x - .19, scores["replay", target, method, "budget210"]),
            (x + .19, scores["replay", target, method, "terminal"]))


def heldout_figure(scores, path):
    title = "Fresnel 3D | Held-out prediction at two run lengths"
    fig, axes = plt.subplots(2, 2, figsize=(FIGURE_WIDTH, 4.12), sharex="col")
    fig.subplots_adjust(left=.118, right=.991, top=.80, bottom=.181, wspace=.255, hspace=.34)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=.974)
    methods = tuple(METHOD_LABELS)
    all_values = [100 * point[name] for target in RERUN_TARGETS
                  for i, method in enumerate(methods)
                  for _, point in endpoint_rows(scores, target, method, i)
                  for name in ("tp24_rel_l2", "tp48_rel_l2")]
    lower = max(0, 10 * np.floor((min(100, *all_values) - 6) / 10))
    upper = max(110, 10 * np.ceil((max(100, *all_values) + 6) / 10))
    for col, target in enumerate(RERUN_TARGETS):
        wave_ax, shape_ax = axes[:, col]
        wave_ax.set_title(TARGETS[target], fontsize=10, fontweight="bold", pad=6)
        wave_ax.axhline(100, linestyle=(0, (3, 2)), lw=.7, color=SECONDARY, zorder=1)
        wave_ax.set_ylim(lower, upper)
        wave_ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
        shape_ax.set(ylim=(0, 1.02), yticks=(0, .25, .50, .75, 1.))
        shape_ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        if col == 0:
            wave_ax.set_ylabel("Held-out TP relative $L_2$ (%)")
            shape_ax.set_ylabel("Nominal volume IoU")
        else:
            wave_ax.tick_params(labelleft=False)
            shape_ax.tick_params(labelleft=False)
        for ax in (wave_ax, shape_ax):
            ax.axvspan(2.52, 4.51, fc=ARCHIVE_BG, ec="none", zorder=0)
            ax.grid(axis="y", lw=.42, color=GRID, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(length=2.9, width=.6, labelsize=7.6)
            ax.set_xlim(-.51, 4.51)
        shape_ax.set_xticks(range(len(methods)), list(METHOD_LABELS.values()), fontsize=7.5)
        for i, method in enumerate(methods):
            color = COLORS[method]
            for position, row in endpoint_rows(scores, target, method, i):
                field_pair(wave_ax, position, row, color)
                iou = row["volume_iou"]
                shape_ax.vlines(position, 0, iou, color=color, linewidth=1.13)
                shape_ax.plot(position, iou, "o", color=color, ms=3.6, clip_on=False)
    marks = [
        Line2D([], [], marker="o", color=SECONDARY, ls="none", ms=4, label="24³ forward"),
        Line2D([], [], marker="s", markerfacecolor="white", color=SECONDARY, ls="none", ms=4,
               label="48³ forward"),
        Line2D([], [], color=SECONDARY, ls=(0, (3, 2)), lw=.75, label="Zero-scattering prediction"),
    ]
    fig.legend(handles=marks, loc="upper center", bbox_to_anchor=(.54, .91), frameon=False,
               ncol=3, fontsize=8.05, columnspacing=1.7)
    fig.text(.116, .044, "Reruns: left = ≤210 s checkpoint, right = terminal estimate. Shaded columns: archived DBIM–LM.\n"
             "Both forward grids use the same 24³ material. Scoring uses the measured TP fields at 7.50–8.00 GHz.",
             fontsize=7.5, linespacing=1.29)
    save_figure(fig, path, title)


def slice_image(ax, target, axis, fixed, material):
    plane_edges = np.linspace(*BOX, 25 if material is not None else 97)
    if material is None:
        u = (plane_edges[:-1] + plane_edges[1:]) / 2
        coordinates = [u[:, None], u[None, :]]
        coordinates.insert(axis, fixed)
        values = 1 + (FRAMES[target]["epsilon"] - 1) * _inside(target, *coordinates, "figure")
    else:
        index = np.searchsorted(plane_edges, fixed, side="right") - 1
        values = 1 + np.take(material, int(index), axis=axis)
    ax.pcolormesh(plane_edges, plane_edges, values.T, cmap=CMAP, norm=EPSILON_NORM,
                  edgecolors="face", linewidth=.20, antialiased=False, rasterized=False)
    u = np.linspace(*BOX, 481)
    coords = [u[:, None], u[None, :]]
    coords.insert(axis, fixed)
    occupied = _inside(target, *coords, "figure")
    if occupied.any() and not occupied.all():
        outline = ax.contour(u, u, occupied.T.astype(float), levels=[.5], colors="#FCFCFC",
                             linewidths=.59, linestyles=[(0, (2.7, 2.3))])
        outline.set_path_effects([patheffects.Stroke(linewidth=.97, foreground="#182437"),
                                  patheffects.Normal()])
    ax.set(xlim=BOX, ylim=BOX, aspect="equal")
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color("#8492A5")
        side.set_linewidth(.45)
    ax.set_xticks((-60, 0, 60))
    ax.set_yticks((-60, 0, 60))
    ax.tick_params(length=1.85, width=.42, pad=1.2, labelsize=7.5)


def estimate_for_view(scores, target, method, endpoint):
    origin = "archive" if endpoint == "archive210" else "replay"
    chosen = scores[origin, target, method, endpoint]
    return read_npz(ROOT / chosen["material_path"])["material"][0]


def reconstruction_figure(scores, path):
    title = "Fresnel 3D | Orthogonal sections of recovered permittivity"
    fig = plt.figure(figsize=(FIGURE_WIDTH, 8.30))
    columns = fig.add_gridspec(8, 7, left=.135, right=.927, top=.901, bottom=.086,
                               wspace=.10, hspace=.15,
                               width_ratios=(1., 1., 1., .186, 1., 1., 1.))
    fig.suptitle(title, fontsize=13.7, fontweight="bold", y=.982)
    section_rows = ((None, None, "Published\nnominal"),
                    ("cie", "budget210", "FFT-CIE-I\n≤210 s"),
                    ("cie", "terminal", "FFT-CIE-I\nTerminal"),
                    ("tsom", "budget210", "FFT-TSOM\n≤210 s"),
                    ("tsom", "terminal", "FFT-TSOM\nTerminal"),
                    ("cg", "budget210", "C–B CG\n≤210 s"),
                    ("cg", "terminal", "C–B CG\nTerminal"),
                    ("dbim_continuation", "archive210", "DBIM–LM\n12³→24³"))
    coordinates = "xyz"
    for block, identifier in enumerate(RERUN_TARGETS):
        target = TARGETS[identifier]
        for row, (method, endpoint, label) in enumerate(section_rows):
            material = None if method is None else estimate_for_view(scores, identifier, method, endpoint)
            for axis, fixed in enumerate(FRAMES[target]["slices_mm"]):
                ax = fig.add_subplot(columns[row, 4 * block + axis])
                slice_image(ax, target, axis, fixed, material)
                horizontal = ("y", "x", "x")[axis]
                if row == 0:
                    plane = ("$" + coordinates[axis] + f"$ = {fixed:g} mm").replace("-", "−")
                    ax.set_title(plane, pad=4, fontsize=7.5)
                    if axis == 1:
                        box = ax.get_position()
                        fig.text((box.x0 + box.x1) / 2, .943, target, ha="center", fontsize=10, fontweight="bold")
                if row == len(section_rows) - 1:
                    ax.set_xlabel("$" + horizontal + "$ (mm)", fontsize=7.5, labelpad=1)
                else:
                    ax.tick_params(labelbottom=False)
                if axis == 0 and block == 0:
                    box = ax.get_position()
                    fig.text(.091, (box.y0 + box.y1) / 2, label,
                             ha="right", va="center", fontsize=7.5, linespacing=1.11)
                else:
                    ax.tick_params(labelleft=False)
    bar_ax = fig.add_axes([.949, .187, .014, .603])
    color = fig.colorbar(plt.cm.ScalarMappable(norm=EPSILON_NORM, cmap=CMAP), cax=bar_ax,
                        ticks=(1, 2, 3, 4), extend="max")
    color.solids.set_edgecolor("face")
    color.solids.set_rasterized(False)
    color.outline.set_linewidth(.55)
    bar_ax.tick_params(length=2, width=.6, labelsize=7.5, pad=2)
    color.set_label(r"$\mathrm{Re}\,\epsilon_r$", fontsize=7.6, labelpad=1)
    fig.text(.055, .013, "Dashed contours indicate the published geometry. All images show 24³ materials.\n"
             "The DBIM–LM row uses archived continuation. The planes show (y,z), (x,z), and (x,y) over ±80 mm.",
             fontsize=7.5, va="bottom", linespacing=1.27)
    save_figure(fig, path, title)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorecard", type=Path, default=HERE / "evidence/scorecard.json")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    scorecard = read_json(args.scorecard)
    require(not scorecard["archive_only"], "Replacement figures require the sealed fair reruns.")
    rows = scorecard["scores"]
    scores = {(row["source"], row["target_id"], row["method"], row["endpoint"]): row for row in rows}
    require(len(scores) == len(rows), "Scorecard has duplicate endpoints.")
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        heldout_figure(scores, args.out / "fig8_fresnel_fair_heldout.pdf")
        reconstruction_figure(scores, args.out / "fig9_fresnel_fair_slices.pdf")
    print(f"Rendered two Fresnel vector PDFs in {args.out}")


if __name__ == "__main__":
    main()
