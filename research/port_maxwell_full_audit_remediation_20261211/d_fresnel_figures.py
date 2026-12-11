"""Vector figures for the Fresnel audit. All material slices share physical units."""

from matplotlib import use
use("Agg")

from matplotlib import pyplot as plt, ticker
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch
import numpy as np

from d_fresnel_audit import GROUPS, HERE, TARGETS, _inside, expand_material, main_entries, raw_target, read_material
from fresnel_geometry_score import FRAMES


COLORS = {"cie": "#8555A0", "chaumet": "#D77B26", "dbim": "#267486", "dbim_continuation": "#29855A"}
POS_NAMES = {"pose_air": "Shifted, air start", "pose_radial_grid": "Shifted, radial starts",
             "pose_resolved_bootstrap": "Shifted, 4 GHz start and FP64 defect repair"}
PLOT_DIR = HERE / "figures"
EPS_NORM = Normalize(1, 4)
CMAP = "viridis"
TYPEFACES = {"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
             "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
             "savefig.facecolor": "white", "axes.labelcolor": "#172439",
             "text.color": "#172439", "axes.titlesize": 10}


def save_figure(fig, slug):
    fig.savefig(PLOT_DIR / f"d_fresnel_{slug}.pdf", metadata={"Title": fig._suptitle.get_text()})
    fig.savefig(PLOT_DIR / f"d_fresnel_{slug}.png", dpi=600, pil_kwargs={"optimize": True})
    plt.close(fig)


def slice_mesh(ax, target, axis, fixed, contrast, center_z, outline_center_z, limits):
    dimension_names = "xyz"
    horizontal, vertical = [j for j in range(3) if j != axis]
    if contrast is None:
        n = 100
        box_edges = [np.linspace(*limits[j], n + 1) for j in range(3)]
    else:
        n = contrast.shape[0]
        box_edges = [np.linspace(-80., 80., n + 1) for _ in range(3)]
        box_edges[2] += center_z

    h_edges, v_edges = box_edges[horizontal], box_edges[vertical]
    if contrast is None:
        u, v = (h_edges[1:] + h_edges[:-1]) / 2, (v_edges[1:] + v_edges[:-1]) / 2
        points = [u[:, None], v[None, :]]
        points.insert(axis, fixed)
        points[2] = points[2] - outline_center_z
        plotted = 1 + (FRAMES[target]["epsilon"] - 1) * _inside(target, *points, "figure")
    else:
        slicer = int(np.searchsorted(box_edges[axis], fixed + 1e-9, side="right") - 1)
        plotted = 1 + np.take(contrast, slicer, axis=axis)
    ax.pcolormesh(h_edges, v_edges, plotted.T, cmap=CMAP, norm=EPS_NORM, shading="flat",
                  edgecolors="face", linewidth=.12, antialiased=False)
    outline_x, outline_y = (np.linspace(*limits[j], 401) for j in (horizontal, vertical))
    points = [outline_x[:, None], outline_y[None, :]]
    points.insert(axis, fixed)
    points[2] = points[2] - outline_center_z
    occupancy = _inside(target, *points, "figure")
    if occupancy.any() and not occupancy.all():
        ax.contour(outline_x, outline_y, occupancy.T.astype(float), levels=(.5,),
                   colors=("#FFFFFF",), linewidths=.6, linestyles="--")
    ax.set(xlim=limits[horizontal], ylim=limits[vertical], aspect="equal")
    ax.spines[["top", "right", "bottom", "left"]].set_visible(True)
    ax.spines[["top", "right", "bottom", "left"]].set_color("#B7BFCA")
    ax.tick_params(length=2, labelsize=7)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(40))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(40))
    return dimension_names[horizontal], dimension_names[vertical]


def slices_grid(target, rows, slug, heading, footer, *, pose=False):
    rows = list(rows)
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.02, 1.55 * len(rows) + .8), squeeze=False)
    fig.subplots_adjust(left=.253, right=.883, top=.915, bottom=.083, wspace=.13, hspace=.13)
    fig.suptitle(heading, fontsize=15, fontweight="bold", y=.972)
    limits = ((-80, 80), (-80, 80), (-80, 120) if pose else (-80, 80))
    last = len(rows) - 1
    for r, (label, contrast, offset, reference, planes) in enumerate(rows):
        for c, ax in enumerate(axes[r]):
            dim_h, dim_v = slice_mesh(ax, target, c, planes[c], contrast, offset, reference, limits)
            if r == 0:
                ax.set_title(f"{'xyz'[c]} = {planes[c]:g} mm", pad=4)
            if pose and c == 2:
                ax.text(.97, .03, f"z = {planes[c]:g} mm", transform=ax.transAxes,
                        ha="right", va="bottom", color="white", fontsize=6.5)
            if r == last:
                ax.set_xlabel(f"{dim_h} (mm)", labelpad=1)
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(f"{dim_v} (mm)", labelpad=1)
                pos = ax.get_position()
                fig.text(.188, (pos.y0 + pos.y1) / 2, label,
                         ha="right", va="center", fontsize=7.8, linespacing=1.25)
            else:
                ax.set_yticklabels([])
    bar_ax = fig.add_axes([.909, .18, .018, .66])
    color = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=EPS_NORM), cax=bar_ax,
                        ticks=[1, 2, 3, 4], extend="max")
    color.set_label("Real relative permittivity", fontsize=8)
    color.solids.set_rasterized(False)
    color.solids.set_edgecolor("face")
    color.ax.tick_params(labelsize=7)
    fig.text(.04, .018, footer, fontsize=7.25, linespacing=1.23, va="bottom")
    save_figure(fig, slug)


def target_slices(target, material):
    planes = FRAMES[target]["slices_mm"]
    rows = [
        ("Published nominal\ngeometry", None, 0., 0., planes),
        ("3D FFT-CIE-I\n24³ estimate", material["cie"], 0., 0., planes),
        ("3D FFT-CIE-I\n48³ readout grid", expand_material(material["cie"]), 0., 0., planes),
        ("Chaumet–Belkebir CG\n24³ estimate", material["chaumet"], 0., 0., planes),
        ("Chaumet–Belkebir CG\n48³ readout grid", expand_material(material["chaumet"]), 0., 0., planes),
        ("DBIM–LM continuation\n24³ estimate", material["dbim_continuation"], 0., 0., planes),
    ]
    slices_grid(target, rows, target.lower() + "_slices", f"{target} | Fresnel 3D measured data",
                "Dashed contour marks published nominal geometry. Every 48³ image is the same 24³ material\n"
                "on the forward readout grid, with each voxel subdivided into eight.")


def cylinder_slices(material):
    center = (0., 0., 0.)
    offset = (0., 0., 36.75)
    rows = [("Nominal reference\ncentered", None, 0., 0., center),
            ("Centered DBIM–LM\nwith continuation", material["dbim_continuation"], 0., 0., center),
            ("Same nominal object\nshifted +36.75 mm", None, 36.75, 36.75, offset),
            ("Shifted DBIM–LM\nair start", material["pose_air"], 36.75, 36.75, offset),
            ("Shifted DBIM–LM\nradial starts", material["pose_radial_grid"], 36.75, 36.75, offset),
            ("Shifted DBIM–LM\n4 GHz start\nand residual repair", material["pose_resolved_bootstrap"], 36.75, 36.75, offset)]
    slices_grid("Cylinder", rows, "cylinder_pose_slices", "Cylinder | Effective height and reconstruction",
                "Coordinates are in the scanner frame. Dashed outlines use each row’s fixed evaluation geometry.\n"
                "The three shifted estimates are post-exposure fits. All estimates are 24³.", pose=True)


def result_comparison(summary):
    fig, axes = plt.subplots(2, 3, figsize=(7.02, 4.6), sharex=True)
    fig.subplots_adjust(left=.11, right=.986, bottom=.175, top=.805, wspace=.18, hspace=.43)
    fig.suptitle("Fresnel 3D | Out-of-band cross-polarized prediction", fontsize=13.6, fontweight="bold", y=.97)
    methods = ("cie", "chaumet", "dbim", "dbim_continuation")
    xs = np.arange(len(methods))
    for c, target in enumerate(TARGETS.values()):
        held = {entry["arm"]: entry for entry in summary if entry["view"] == "iop_processed" and entry["target"] == target}
        raw = {entry["arm"]: entry for entry in summary if entry["view"] == "raw_difference" and entry["target"] == target}
        for row, ax in enumerate(axes[:, c]):
            if row == 0:
                ax.set_title(target, fontweight="bold", pad=5)
                ax.axhline(100, linestyle="--", lw=.8, color="#617083", zorder=0)
                ax.set(ylim=(45, 114), yticks=(50, 75, 100))
                if c == 0:
                    ax.set_ylabel("Complex relative $L_2$ (%)")
                for x, method in zip(xs, methods, strict=True):
                    coarse, fine = held[method]["out_tp_rel_l2"] * 100, held[method]["fine_out_tp_rel_l2"] * 100
                    ax.plot([x-.12, x+.12], [coarse, fine], color=COLORS[method], lw=1.1)
                    ax.plot(x-.12, coarse, "o", color=COLORS[method], ms=4.3)
                    ax.plot(x+.12, fine, "s", mec=COLORS[method], mfc="white", ms=4.4)
                    if method in raw:
                        ax.plot(x, raw[method]["out_tp_rel_l2"] * 100, "x", color=COLORS[method], ms=5.2)
            else:
                ax.set(ylim=(0, .8), yticks=(0, .25, .5, .75))
                if c == 0:
                    ax.set_ylabel("Nominal volume IoU")
                for x, method in zip(xs, methods, strict=True):
                    ax.vlines(x, 0, held[method]["iou_volume"], color=COLORS[method], lw=1.6)
                    ax.plot(x, held[method]["iou_volume"], "o", color=COLORS[method], ms=4.3)
                    if method in raw:
                        ax.plot(x, raw[method]["iou_volume"], "x", color=COLORS[method], ms=5.2)
            if c > 0:
                ax.tick_params(labelleft=False)
            ax.set(xlim=(-.45, 3.45), xticks=xs, xticklabels=["CIE-I", "C–B CG", "DBIM", "DBIM+C"])
            ax.tick_params(axis="x", labelsize=7)
            ax.grid(axis="y", lw=.45, alpha=.28)
    items = [plt.Line2D([], [], marker="o", color="#526277", linestyle="none", label="Official, 24³"),
             plt.Line2D([], [], marker="s", mec="#526277", mfc="white", color="#526277", linestyle="none",
                        label="Official, 48³ forward"),
             plt.Line2D([], [], marker="x", color="#526277", linestyle="none", label="Raw difference, 24³")]
    fig.legend(handles=items, loc="upper center", bbox_to_anchor=(.5, .908), ncol=3, frameon=False, fontsize=8)
    fig.text(.075, .04, "The dashed line marks the zero-field baseline at 7.50–8.00 GHz. DBIM+C uses low-frequency continuation.\n"
             "Each target is one physical object. The three frequencies and two observation versions are paired.", fontsize=7.45)
    save_figure(fig, "heldout_comparison")


def masks_figure(root):
    label = "Cylinder"
    raw = raw_target(root, label)
    frequencies = np.arange(3000, 8001, 250)
    groups = ["unused", "fit_pp", "cross_only", "in_pp", "in_tp", "out_pp", "out_tp", "saturated"]
    code = {g: i for i, g in enumerate(groups)}
    palette = ("#E8EAEE", "#25746D", "#E7A43A", "#B7C5E7", "#6383CE", "#BDADF0", "#7755B7", "#202733")
    color = ListedColormap(palette)
    norm = BoundaryNorm(np.arange(-.5, len(groups)+.5, 1), color.N)
    fig = plt.figure(figsize=(7.02, 4))
    gs = fig.add_gridspec(2, 2, height_ratios=[.52, 1.6], left=.108, bottom=.22, top=.82,
                          right=.97, hspace=.55, wspace=.27)
    ax = fig.add_subplot(gs[0, :])
    f_design = np.empty((2, len(frequencies)), dtype=int)
    for j, frequency in enumerate(frequencies):
        for p in (0, 1):
            use = (raw["keys"][:, 0] == frequency) & (raw["keys"][:, 4] == p)
            nominal_group = next(group for group in GROUPS[:-1] if np.any(raw["group"][use] == group))
            f_design[p, j] = code[nominal_group]
    ax.pcolormesh(np.arange(len(frequencies) + 1), np.arange(3), f_design[::-1], cmap=color, norm=norm,
                  edgecolor="white", linewidth=.5)
    ax.set(xticks=np.arange(.5, len(frequencies), 2), xticklabels=[f"{f / 1000:g}" for f in frequencies[::2]],
           yticks=[.5, 1.5], yticklabels=["TP", "PP"], xlabel="Frequency (GHz)")
    ax.tick_params(length=0, labelsize=8)
    cols = ("Source direction index", "Receiver azimuth")
    for p, pol in enumerate(("PP", "TP")):
        ax = fig.add_subplot(gs[1, p])
        labels = raw["keys"]
        take = (labels[:, 0] == 4000) & (labels[:, 4] == p)
        positions = labels[take]
        tx = (positions[:, 1] // 40) * 9 + (positions[:, 2] - 30) // 15
        rx = positions[:, 3] // 10
        matrix = np.zeros((81, 36), dtype=int)
        matrix[tx, rx] = [code[g] for g in raw["group"][take]]
        ax.pcolormesh(np.arange(37) * 10 - 5, np.arange(82) - .5, matrix, cmap=color, norm=norm,
                      edgecolors="face", linewidth=.12, antialiased=False)
        ax.set_title(f"{label} | 4.00 GHz {pol}", fontsize=9, pad=4)
        ax.set(xticks=[0, 90, 180, 270, 350], xlabel=cols[1] + " (°)", ylabel=cols[0] if not p else "",
               yticks=(0, 27, 54, 80))
        ax.tick_params(labelsize=7, length=2)
    legend = [Patch(facecolor=c, label=t) for c, t in zip(palette,
              ("Unused / absent", "Fit PP", "Same-band TP", "5.25 GHz PP", "5.25 GHz TP",
               "Out-of-band PP", "Out-of-band TP", "PP saturation"), strict=True)]
    fig.legend(handles=legend, ncol=4, loc="lower center", bbox_to_anchor=(.515, .015), frameon=False,
               fontsize=7, columnspacing=1.2, handletextpad=.4)
    fig.suptitle("Fresnel 3D | Fit and held-out acquisition masks", fontsize=14, fontweight="bold", y=.964)
    fig.text(.11, .87, "81 transmitter directions; 27 recorded receivers per direction from 36 possible azimuths.", fontsize=8.1)
    save_figure(fig, "masks")


def cylinder_diagnostic(heights, nominal, summary):
    official = heights["Cylinder/iop_processed"]
    raw = heights["Cylinder/raw_difference"]
    fig, axes = plt.subplots(1, 3, figsize=(9.65, 3.28))
    fig.subplots_adjust(left=.083, right=.987, bottom=.21, top=.775, wspace=.37)
    fig.suptitle("Cylinder | Pose diagnosis and held-out prediction",
                 fontweight="bold", fontsize=15, y=.952)
    ax = axes[0]
    for trace, style, tag in ((official, "-", "Official"), (raw, "--", "Raw difference")):
        ax.plot(trace["sweep_height_mm"], np.array(trace["sweep_pair_rel"]) * 100, ls=style,
                color="#267486", lw=1.35, label=tag)
    ax.axvline(official["height_mm"], color="#C3611A", lw=1.)
    ax.set(title="Fit-only mirror-phase sweep", xlabel="Effective height (mm)", ylabel="4–5 GHz pair error (%)")
    ax.legend(frameon=False, loc="lower left", fontsize=7)
    ax.text(38.5, 10, "+36.75", fontsize=7.5, color="#A94E17")

    ax = axes[1]
    for n, mark, line in ((24, "o", "--"), (48, "s", "-")):
        for pose, color in (("centered", "#67758A"), ("shifted", "#C3611A")):
            selected = sorted((entry for entry in nominal if entry["forward_grid_equivalent"] == n
                               and entry["axis"] == "x" and entry["pose"] == pose), key=lambda entry: entry["frequency_MHz"])
            if selected:
                ax.plot([entry["frequency_MHz"]/1000 for entry in selected],
                        [entry["relative_l2"]*100 for entry in selected], color=color, marker=mark, ms=3.,
                        linestyle=line, lw=1, label=f"{n}³, {pose}")
    ax.set(title="Known-cylinder forward test", xlabel="Frequency (GHz)", ylabel="PP complex relative $L_2$ (%)")
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)

    ax = axes[2]
    cylinder = {r["arm"]: r for r in summary if r["view"] == "iop_processed" and r["target"] == "Cylinder"}
    markers = ("o", "^", "D", "s")
    labels = ("Centered continuation", "Shifted, air", "Shifted, radial", "Shifted, 4 GHz + repair")
    ax.axhline(100, ls="--", color="#67758A", lw=.78)
    for arm, marker, label in zip(("dbim_continuation", *POS_NAMES), markers, labels, strict=True):
        row = cylinder[arm]
        ax.scatter(row["iou_volume"], row["out_tp_rel_l2"] * 100, s=32, marker=marker,
                   c="#267486" if arm == "dbim_continuation" else "#C3611A", label=label)
    ax.set(title="Unknown-material replays", xlabel="Nominal volume IoU", ylabel="Out-of-band TP error (%)",
           ylim=(94, 173))
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    for ax in axes:
        ax.grid(alpha=.24, lw=.5)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    fig.text(.082, .055, "The mirror method used 4–5 GHz. The forward test uses known material and dimensions. The shifted fits followed the original scoring.",
             fontsize=7.3)
    save_figure(fig, "cylinder_diagnostic")


def render(root, summary, heights, nominal):
    plt.rcParams.update(TYPEFACES)
    PLOT_DIR.mkdir(exist_ok=True)
    official = {(TARGETS[target], arm): read_material(folder) for view, target, arm, folder in main_entries(root)
                if view == "iop_processed"}
    for target in TARGETS.values():
        target_slices(target, {arm: material for (name, arm), material in official.items() if name == target})
    cylinder_slices({arm: material for (name, arm), material in official.items() if name == "Cylinder"})
    result_comparison(summary)
    masks_figure(root)
    cylinder_diagnostic(heights, nominal, summary)
