"""Render the frozen cross-sections, thresholded 3-D figures and robustness curves."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from score import ARMS, BUDGETS, FIGURE_SNR, PRIMARY_THRESHOLD, SNRS, TARGETS, THRESHOLDS


TARGET_NAMES = {
    "four_cubes": "Four Cubes",
    "eccentric_core_shell": "Eccentric Core–Shell",
    "hollow_cube": "Hollow Cube",
    "two_cubes": "Two Cubes",
    "crossed_bars": "Crossed Bars",
    "graded_shell": "Graded Shell",
}
METHOD_NAMES = {
    "truth": "Fine-grid truth",
    "ideal_full_array": "Ideal full array",
    "pm_one_stage": "One-stage PM",
    "vvna_passive_cov": "Passive + covariance VVNA",
    "vvna_free_unweighted": "Free unweighted VVNA",
    "fixed_na": "Fixed NA",
}
PICTURE_METHODS = ("truth", "ideal_full_array", "pm_one_stage", "vvna_passive_cov", "fixed_na")
SLICE_TARGETS = ("four_cubes", "eccentric_core_shell", "hollow_cube", "crossed_bars")
METHOD_COLORS = {
    "truth": "#2e615c",
    "ideal_full_array": "#283d55",
    "pm_one_stage": "#a32b25",
    "vvna_passive_cov": "#0473a3",
    "vvna_free_unweighted": "#79722a",
    "fixed_na": "#71627e",
}
METHOD_MARKERS = {
    "ideal_full_array": "s", "pm_one_stage": "o", "vvna_passive_cov": "^",
    "vvna_free_unweighted": "v", "fixed_na": "D",
}
SLICE_NAMES = ("YZ", "XZ", "XY")
INK = "#1b2830"
SECONDARY = "#43535e"
GRID = "#dce2e4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": SECONDARY,
    "xtick.color": SECONDARY,
    "ytick.color": SECONDARY,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def save(figure, directory, name):
    figure.savefig(directory / f"{name}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.12)
    figure.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(figure)


def title(figure, heading, detail):
    figure.text(0.03, 0.977, heading, ha="left", va="top", fontsize=19, fontweight="bold")
    figure.text(0.03, 0.93, detail, ha="left", va="top", fontsize=9.5, color=SECONDARY)


def grid_label(materials):
    fields = materials[TARGETS[0]]
    fine = fields["truth"].shape[0]
    inverse = fields["fixed_na"].shape[0]
    return f"{fine}³ reference · {inverse}³ inverse grid"


def picture_heading(figure, row_axes, line_y):
    for method, axes in zip(PICTURE_METHODS, row_axes):
        first, last = axes[0].get_position(), axes[-1].get_position()
        x = (first.x0 + last.x1) / 2
        label = METHOD_NAMES[method].replace(" + covariance ", " + covariance\n")
        figure.text(x, line_y, label, ha="center", va="bottom", fontsize=9, fontweight="bold",
                    color=METHOD_COLORS[method], linespacing=1.12)


def plane_indices(truth, size, target):
    """Use central planes except when a cut misses most disconnected features."""
    factors = tuple(fine // coarse for fine, coarse in zip(truth.shape, size))
    indices = []
    for axis, (coarse, factor) in enumerate(zip(size, factors)):
        center = coarse // 2
        if target in {"four_cubes", "crossed_bars"}:
            other_axes = tuple(i for i in range(3) if i != axis)
            area = np.sum(truth >= PRIMARY_THRESHOLD, axis=other_axes)
            candidates = area[np.arange(coarse) * factor + factor // 2]
            if candidates[center] < 0.5 * candidates.max():
                nearest = np.flatnonzero(candidates >= 0.9 * candidates.max())
                center = nearest[np.argmin(np.abs(nearest - center))]
        indices.append((center * factor + factor // 2, center))
    return indices


def slices_grid(directory, materials):
    figure = plt.figure(figsize=(14.6, 6.6))
    title(figure, "Orthogonal cross-sections of 3-D reconstructions",
          f"{FIGURE_SNR} dB · Full compute budget · {grid_label(materials)} · Shared contrast scale")
    grid = figure.add_gridspec(len(SLICE_TARGETS), len(PICTURE_METHODS),
                              left=0.112, right=0.987, top=0.79, bottom=0.145, wspace=0.13, hspace=0.22)
    maximum = max(np.max(materials[target]["truth"]) for target in SLICE_TARGETS)
    plotted_maximum = max(np.max(materials[target][method]) for target in SLICE_TARGETS for method in PICTURE_METHODS)
    norm = Normalize(vmin=0, vmax=maximum)
    top_axes = []
    for row, target in enumerate(SLICE_TARGETS):
        fields = materials[target]
        indices = plane_indices(fields["truth"], fields["fixed_na"].shape, target)
        for col, method in enumerate(PICTURE_METHODS):
            group = grid[row, col].subgridspec(1, 3, wspace=0.04)
            method_axes = []
            for axis, (fine_index, coarse_index) in enumerate(indices):
                panel = figure.add_subplot(group[0, axis])
                cut = np.take(fields[method], fine_index if method == "truth" else coarse_index, axis=axis)
                horizontal = np.linspace(-0.5, 0.5, cut.shape[0] + 1)
                vertical = np.linspace(-0.5, 0.5, cut.shape[1] + 1)
                panel.pcolormesh(horizontal, vertical, cut.T, cmap="cividis", norm=norm,
                                 shading="flat", edgecolors="face", linewidth=0.32, antialiased=False)
                panel.set_facecolor(plt.get_cmap("cividis")(0))
                panel.set_aspect("equal")
                panel.set_xticks([])
                panel.set_yticks([])
                for spine in panel.spines.values():
                    spine.set_visible(False)
                if row == 0:
                    panel.set_title(SLICE_NAMES[axis], color=SECONDARY, fontsize=7.5, pad=3)
                method_axes.append(panel)
            if row == 0:
                top_axes.append(method_axes)
            if col == 0:
                first = method_axes[0].get_position()
                name = TARGET_NAMES[target].replace("Eccentric ", "Eccentric\n")
                figure.text(0.03, (first.y0 + first.y1) / 2, name, ha="left", va="center",
                            fontsize=9.2, fontweight="bold", linespacing=1.1)
    picture_heading(figure, top_axes, 0.835)
    colorbar_axes = figure.add_axes([0.365, 0.088, 0.30, 0.017])
    extend = "max" if plotted_maximum > maximum else "neither"
    colorbar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="cividis"), cax=colorbar_axes,
                               orientation="horizontal", extend=extend)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    colorbar.set_label(r"Real contrast $\Delta\epsilon_r$", fontsize=8, labelpad=1)
    colorbar.ax.tick_params(labelsize=7, length=2.5)
    colorbar.outline.set_visible(False)
    figure.text(0.03, 0.020,
                "Each target uses the same three planes in every column. A plane is offset when a center cut misses most of the cubes or bars.",
                ha="left", fontsize=8, color=SECONDARY)
    save(figure, directory, "highres_3d_slices_grid")


def boundary_faces(support):
    """Return the exact exposed faces of the piecewise-constant voxel support."""
    extended = np.pad(support, 1)
    corners = np.array(((0, 0), (0, 1), (1, 1), (1, 0)))
    shape = np.array(support.shape)
    faces, lighting = [], []
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        offsets = np.zeros((4, 3), dtype=float)
        offsets[:, others] = corners
        for direction in (-1, 1):
            selection = [slice(1, -1)] * 3
            selection[axis] = slice(0, -2) if direction < 0 else slice(2, None)
            indices = np.argwhere(support & ~extended[tuple(selection)])
            vertices = indices[:, None, :] + offsets[None, :, :]
            if direction > 0:
                vertices[:, :, axis] += 1
            else:
                vertices = vertices[:, ::-1, :]
            faces.append(vertices / shape - 0.5)
            strength = 0.70 + direction * (0.09, -0.14, 0.21)[axis]
            lighting.extend([strength] * len(indices))
    return np.concatenate(faces), np.array(lighting)


def threshold_surface(panel, values, threshold, color, opacity, cutaway):
    support = values >= threshold
    if cutaway:
        nx, ny, nz = support.shape
        support[nx // 2:, :ny // 2, nz // 2:] = False
    faces, lighting = boundary_faces(support)
    if not faces.size:
        return False
    base = np.array(to_rgb(color))
    shaded = 1 - (1 - base[None, :]) * lighting[:, None]
    colors = np.column_stack((shaded, np.full(len(faces), opacity)))
    artist = Poly3DCollection(faces, facecolors=colors, edgecolors="none", linewidths=0)
    panel.add_collection3d(artist)
    return True


def voxel_artist(panel, values, method, cutaway, show_core):
    opacity = 0.50 if show_core else 0.76
    visible = threshold_surface(panel, values, PRIMARY_THRESHOLD, METHOD_COLORS[method], opacity, cutaway)
    if show_core:
        threshold_surface(panel, values, 3.0, "#99571a", 0.87, cutaway)
    if not visible:
        panel.text2D(0.5, 0.46, "Empty support", transform=panel.transAxes, ha="center", va="center",
                     color=SECONDARY, fontsize=7)
    panel.view_init(elev=25, azim=-51)
    panel.set(xlim=(-0.5, 0.5), ylim=(-0.5, 0.5), zlim=(-0.5, 0.5))
    panel.set_box_aspect((1, 1, 1), zoom=1.05)
    panel.set_axis_off()


def isosurfaces(directory, materials):
    figure = plt.figure(figsize=(11.6, 12.2))
    title(figure, "3-D contrast isosurfaces and cutaways",
          f"{FIGURE_SNR} dB · Full compute budget · {grid_label(materials)} · Contrast ≥ {PRIMARY_THRESHOLD:.2f}")
    grid = figure.add_gridspec(len(TARGETS), len(PICTURE_METHODS), left=0.115, right=0.989,
                              top=0.862, bottom=0.052, wspace=0.05, hspace=-0.01)
    cutaway_targets = {"eccentric_core_shell", "hollow_cube", "graded_shell"}
    top_axes = []
    for row, target in enumerate(TARGETS):
        for col, method in enumerate(PICTURE_METHODS):
            panel = figure.add_subplot(grid[row, col], projection="3d")
            voxel_artist(panel, materials[target][method], method, target in cutaway_targets,
                         target == "eccentric_core_shell")
            if row == 0:
                top_axes.append([panel])
            if col == 0:
                midpoint = (panel.get_position().y0 + panel.get_position().y1) / 2
                name = TARGET_NAMES[target].replace("Eccentric ", "Eccentric\n")
                figure.text(0.03, midpoint + 0.007, name, ha="left", va="center", fontsize=9,
                            fontweight="bold", linespacing=1.1)
                if target in cutaway_targets:
                    figure.text(0.03, midpoint - 0.019, "Cutaway", ha="left", va="center",
                                fontsize=7.5, color=SECONDARY)
    picture_heading(figure, top_axes, 0.877)
    figure.text(0.03, 0.024,
                "Cutaways remove the camera-facing octant. Amber shows contrast ≥ 3.00 inside the eccentric core–shell row.",
                ha="left", fontsize=8, color=SECONDARY)
    save(figure, directory, "highres_3d_isosurface")


def finite_median(values):
    samples = np.asarray(values, dtype=float)
    finite = samples[np.isfinite(samples)]
    return float(np.median(finite)) if finite.size else np.nan


def style_chart(panel, heading, xlabel, ylabel):
    panel.set_title(heading, loc="left", fontweight="bold", fontsize=11, pad=9)
    panel.set(xlabel=xlabel, ylabel=ylabel)
    panel.set_axisbelow(True)
    panel.grid(axis="y", color=GRID, linewidth=0.7)
    panel.spines[["right", "top"]].set_visible(False)
    panel.spines[["left", "bottom"]].set_color("#aeb9bd")
    panel.tick_params(length=3, width=0.6, labelsize=8)


def method_line(panel, method, budget, xs, ys):
    return panel.plot(xs, ys, color=METHOD_COLORS[method], marker=METHOD_MARKERS[method],
                      markersize=4.5, linewidth=1.45 if budget == "full" else 1.05,
                      linestyle="-" if budget == "full" else "--", alpha=1 if budget == "full" else 0.68,
                      markerfacecolor=METHOD_COLORS[method] if budget == "full" else "white")[0]


def snr_iou(directory, rows):
    figure, panels = plt.subplots(2, 3, figsize=(13.2, 7.7))
    figure.subplots_adjust(left=0.09, right=0.98, top=0.805, bottom=0.15, wspace=0.37, hspace=0.54)
    title(figure, "Noise and threshold sensitivity across five methods",
          "Each point is a median across six paired targets. Both compute budgets use the same observation at each SNR.")
    groups = {
        (method, budget, snr): [row for row in rows if (row["method"], row["budget"], row["snr_db"]) == (method, budget, snr)]
        for method in ARMS for budget in BUDGETS for snr in SNRS
    }
    for column, (metric, heading, label) in enumerate((
        ("rel_l2", "Continuous material error", "Relative L2"),
        ("h1_sigma", "Held-out H1 waves", "RMS in noise units"),
        ("h2_sigma", "Held-out H2 waves", "RMS in noise units"),
    )):
        panel = panels[0, column]
        values = []
        for method in ARMS:
            for budget in BUDGETS:
                y = [finite_median([row[metric] for row in groups[method, budget, snr]]) for snr in SNRS]
                method_line(panel, method, budget, SNRS, y)
                values.extend(y)
        style_chart(panel, heading, "Observation SNR (dB)", label)
        panel.set_xticks(SNRS)
        if metric.startswith("h"):
            panel.axhline(1, linewidth=0.85, color="#858e91", zorder=0)
            panel.annotate("1 noise unit", xy=(0.975, 1), xycoords=("axes fraction", "data"), xytext=(0, 2),
                           textcoords="offset points", ha="right", va="bottom", fontsize=7, color=SECONDARY)
            largest = np.nanmax([1, *values])
            smallest = np.nanmin([1, *values])
            if smallest > 0 and largest / smallest > 6:
                panel.set_yscale("log")
        else:
            panel.yaxis.set_major_locator(MaxNLocator(nbins=5))

    for column, snr in enumerate(SNRS):
        panel = panels[1, column]
        for method in ARMS:
            for budget in BUDGETS:
                y = [finite_median([row[f"iou_{round(100 * level):02d}"] for row in groups[method, budget, snr]])
                     for level in THRESHOLDS]
                method_line(panel, method, budget, THRESHOLDS, y)
        style_chart(panel, f"Support at {snr} dB", "Absolute contrast threshold", "Intersection over union")
        panel.set(xticks=(0.20, 0.30, 0.40, 0.50), ylim=(-0.025, 1.025), yticks=(0, 0.25, 0.5, 0.75, 1))

    methods = [Line2D([0], [0], label=METHOD_NAMES[method], color=METHOD_COLORS[method],
                      marker=METHOD_MARKERS[method], linewidth=1.5, markersize=4.5)
               for method in PICTURE_METHODS[1:] + ("vvna_free_unweighted",)]
    budgets = [Line2D([0], [0], label="Full budget", color=SECONDARY, linewidth=1.45),
               Line2D([0], [0], label="Fast budget", color=SECONDARY, linewidth=1.05, linestyle="--")]
    figure.legend(handles=methods + budgets, loc="upper left", bbox_to_anchor=(0.026, 0.887), ncol=7,
                  frameon=False, fontsize=8, borderaxespad=0, columnspacing=1.4, handletextpad=0.6)
    figure.text(0.03, 0.041,
                "Held-out complex RMS is divided by the complex noise scale. Support IoU compares thresholded volumes on the fine grid.",
                ha="left", fontsize=8, color=SECONDARY)
    save(figure, directory, "highres_snr_and_iou_stability")


def render(directory: Path, materials, rows):
    directory.mkdir(parents=True, exist_ok=True)
    slices_grid(directory, materials)
    isosurfaces(directory, materials)
    snr_iou(directory, rows)
