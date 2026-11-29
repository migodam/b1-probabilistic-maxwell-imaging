"""Render post-seal Track 3 scientific plates from saved scores and materials."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("B0", "B1", "B2", "B3")
ARM_COLORS = ("#6b788c", "#007c91", "#cf654f", "#403570")
ARM_MARKERS = ("o", "s", "^", "D")
GEOMETRIES = {
    "half180": "180° arc",
    "arc120": "120° arc",
    "line_opposite": "Opposite lines",
    "offset_txrx": "Offset arcs",
}
SOURCE_COUNTS = (10, 18, 24, 36)
PAIRS = (("B0", "B1", "Representation · B1 vs B0"),
         ("B1", "B2", "Persistent lock · B2 vs B1"),
         ("B1", "B3", "Coarse lock · B3 vs B1"))
LAYOUTS = {"rx180": "Rx holdout", "txrx180": "Tx + Rx holdout"}
MATERIAL_LIMIT = 6.0
MATERIAL_STYLE = dict(cmap="viridis", norm=Normalize(0, MATERIAL_LIMIT), interpolation="nearest")


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": "#273545",
        "axes.labelcolor": "#273545",
        "axes.titlecolor": "#17273b",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bbc3ce",
        "axes.labelsize": 9,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "xtick.color": "#5a6676",
        "ytick.color": "#5a6676",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "savefig.dpi": 220,
        "pdf.fonttype": 42,
    })


def read_scores(path):
    with (path / "scores.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def metric(record, key):
    value = record.get(key)
    if value is None or value == "":
        return np.nan
    return float(value)


def save(fig, out, name):
    for suffix in (".png", ".pdf"):
        fig.savefig(out / (name + suffix), facecolor="white")
    plt.close(fig)


def title(fig, heading, deck):
    height = fig.get_figheight()
    fig.text(.065, 1 - .23 / height, heading, fontsize=17, fontweight="bold", va="top")
    fig.text(.065, 1 - .57 / height, deck, fontsize=8.8, color="#536274", va="top")


def source_axis(axis, bottom):
    axis.set_xticks(SOURCE_COUNTS)
    axis.set_xlim(8, 38)
    axis.tick_params(labelbottom=bottom, length=3)
    if bottom:
        axis.set_xlabel("Transmitting sources, $s$")
    axis.grid(axis="y", color="#e9edf3", linewidth=.85)
    axis.set_axisbelow(True)


def summarize(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.median(finite)) if finite.size else np.nan


def family(row):
    case = row["case"]
    return row.get("family") or ("Austria" if case.startswith("austria") else row["object_id"])


def plot_gains(scores, out, selection):
    selected = [row for row in scores if row["domain"] == "synthetic"
                and row["selection"] == selection and row["initial"] == "zero"]
    by_case = defaultdict(dict)
    for row in selected:
        by_case[row["case"]][row["arm"]] = row
    paired = defaultdict(list)
    for arms in by_case.values():
        for contrast, (reference, candidate, _) in enumerate(PAIRS):
            if not {reference, candidate}.issubset(arms):
                continue
            a, b = arms[reference], arms[candidate]
            cell = (contrast, b["geometry"], int(b["source_count"]), family(b))
            paired[cell].append((metric(a, "material_l2") - metric(b, "material_l2"),
                                 metric(b, "half_iou") - metric(a, "half_iou")))
    if not paired:
        return False
    fig, axes = plt.subplots(3, 2, figsize=(10.7, 8.6), sharex=True, sharey="col")
    fig.subplots_adjust(left=.11, right=.965, bottom=.115, top=.817, wspace=.33, hspace=.52)
    scoring = {"selected": "Training-selected candidate", "equal_cpu": "Matched CPU prefix"}[selection]
    title(fig, "Material recovery across source counts",
          f"{scoring}, zero start. Markers show medians across independent shape groups.")
    legend = []
    active = sorted({key[3] for key in paired})
    counts = []
    for row, (_, _, contrast) in enumerate(PAIRS):
        for column, label in enumerate(("Relative L2 improvement", "Half-peak IoU improvement")):
            axis = axes[row, column]
            axis.axhline(0, color="#919da9", linewidth=1, zorder=1)
            axis.set_title(label + "  |  " + contrast, pad=7, loc="left", fontsize=8.7)
            source_axis(axis, row == 2)
            axis.set_ylabel("Percentage points")
            for gi, geometry in enumerate(GEOMETRIES):
                values = []
                for ns in SOURCE_COUNTS:
                    group = [summarize([d[column] for d in paired[(row, geometry, ns, f)]]) for f in active]
                    counts.append(np.isfinite(group).sum())
                    values.append(100 * summarize(group))
                line, = axis.plot(SOURCE_COUNTS, values, color=ARM_COLORS[gi], marker=ARM_MARKERS[gi],
                                  linewidth=1.7, markersize=5, label=GEOMETRIES[geometry])
                if row == 0 and column == 0:
                    legend.append(line)
    displayed = [c for c in counts if c > 0]
    fig.legend(handles=legend, ncol=4, loc="upper center", bbox_to_anchor=(.535, .881), fontsize=8.4)
    text = "Positive = improvement. Austria’s three contrasts are summarized within one shape group."
    if displayed:
        low, high = min(displayed), max(displayed)
        total = str(low) if low == high else f"{low}–{high}"
        text += f"  Shape groups per available point  {total}."
    fig.text(.107, .038, text, fontsize=8, color="#536274")
    suffix = "" if selection == "selected" else f"_{selection}"
    save(fig, out, f"synthetic_paired_gains{suffix}")
    return True


def plot_constraints(scale_rows, out):
    grouped = defaultdict(list)
    for entry in scale_rows:
        if entry.get("domain") != "synthetic":
            continue
        audit = entry.get("audit", entry)
        case = entry.get("case", "")
        geometry = entry.get("geometry") or case.rsplit("__", 2)[-2]
        ns = audit["source_count"]
        radii = audit["rows"]
        for record in radii:
            grouped[geometry, record["mf"], ns].append(record)
    if not grouped:
        return False
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.98, bottom=.135, top=.775, wspace=.17, hspace=.36)
    title(fig, "Reciprocity constraints across source counts",
          "Constraint rank divided by current-space dimension at the two locked Fourier radii.")
    fractions = (
        ("naive_equation_fraction", "Nominal row fraction", "#6b788c", "--", "x"),
        ("full_fraction", "Full represented space", "#007c91", "-", "o"),
        ("union_dark_fraction", "Receiver-dark space", "#a04c5b", "-", "s"),
    )
    legend = []
    for row, mf in enumerate((3, 5)):
        for col, geometry in enumerate(GEOMETRIES):
            axis = axes[row, col]
            source_axis(axis, row == 1)
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if row == 0:
                axis.set_title(GEOMETRIES[geometry])
            if col == 0:
                axis.set_ylabel(f"$m_f={mf}$  ·  fraction")
            for key, label, color, linestyle, marker in fractions:
                xs, ys = [], []
                for ns in SOURCE_COUNTS:
                    operands = grouped[geometry, mf, ns]
                    values = sorted({round(record[key], 13) for record in operands if record.get(key) is not None})
                    if values:
                        xs.append(ns)
                        ys.append(summarize(values))
                line, = axis.plot(xs, ys, color=color, linestyle=linestyle, marker=marker,
                                  linewidth=1.5, markersize=4.2, label=label)
                if row == 0 and col == 0:
                    legend.append(line)
    fig.legend(handles=legend, ncol=3, loc="upper center", bbox_to_anchor=(.53, .864), fontsize=8.5)
    fig.text(.085, .04, "Nominal fraction uses Fourier modes alone. Realized fractions use numerical rank and each displayed space’s actual dimension.",
             fontsize=8, color="#536274")
    save(fig, out, "constraint_fraction")
    return True


def plot_scale_vs_gain(scores, scale_rows, out):
    by_case = defaultdict(dict)
    for row in scores:
        if row["domain"] == "synthetic" and row["selection"] == "selected" and row["initial"] == "zero":
            by_case[row["case"]][row["arm"]] = row
    effects = defaultdict(list)
    for arms in by_case.values():
        if "B1" not in arms:
            continue
        for arm in ("B2", "B3"):
            if arm not in arms:
                continue
            x, y = arms["B1"], arms[arm]
            key = (x["geometry"], int(x["source_count"]), arm, family(x))
            effects[key].append((metric(x, "material_l2") - metric(y, "material_l2"),
                                 metric(y, "half_iou") - metric(x, "half_iou")))
    if not effects:
        return False
    fractions = defaultdict(set)
    for entry in scale_rows:
        if entry["domain"] == "synthetic":
            coarse = next(r for r in entry["rows"] if r["mf"] == 3)
            fractions[entry["geometry"], entry["source_count"]].add(
                round(100 * coarse["union_dark_fraction"], 9))
    families = sorted({k[-1] for k in effects})
    fig, ax = plt.subplots(2, 4, figsize=(11.6, 5.8), sharey="row", sharex="col")
    fig.subplots_adjust(left=.085, right=.98, bottom=.175, top=.78, hspace=.28, wspace=.18)
    title(fig, "Does a larger constrained fraction improve recovery?",
          "Paired gains in the same representation, after the frozen 480 updates and training-only selection.")
    handles = []
    for col, geometry in enumerate(GEOMETRIES):
        x = [summarize(list(fractions[geometry, s])) for s in SOURCE_COUNTS]
        for row, label in enumerate(("Relative L2 gain", "Half-peak IoU gain")):
            axis = ax[row, col]
            axis.axhline(0, color="#919da9", linewidth=1, zorder=1)
            axis.grid(axis="y", color="#e9edf3", linewidth=.85)
            axis.set_axisbelow(True)
            axis.set_xlim(9.5, 31.5)
            axis.set_xticks(x, [f"{s}\n{fraction:.0f}%" for s, fraction in zip(SOURCE_COUNTS, x, strict=True)])
            axis.tick_params(labelbottom=row == 1)
            if row == 0:
                axis.set_title(GEOMETRIES[geometry])
            if col == 0:
                axis.set_ylabel(label + " (pp)")
            for i, arm in enumerate(("B2", "B3"), 2):
                y = [100 * summarize([summarize([v[row] for v in effects[geometry, s, arm, f]])
                                      for f in families]) for s in SOURCE_COUNTS]
                line, = axis.plot(x, y, color=ARM_COLORS[i], marker=ARM_MARKERS[i],
                                  linewidth=1.7, markersize=5, label=f"{arm} vs B1")
                if row == col == 0:
                    handles.append(line)
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(.535, .866))
    fig.text(.085, .043, "Horizontal labels give source count and constrained receiver-dark fraction at $m_f=3$."
             " Positive values are improvements. Medians weight the seven shapes equally.",
             fontsize=8, color="#536274")
    save(fig, out, "scale_vs_imaging_gain")
    return True


def plot_basin(scores, out):
    selected = [r for r in scores if r["domain"] == "synthetic"
                and r["selection"] == "selected" and r["geometry"] in ("half180", "offset_txrx")
                and r["source_count"] in ("24", "36")
                and not r["case"].startswith(("austria_eps3", "austria_eps5"))]
    records = defaultdict(list)
    for row in selected:
        records[row["geometry"], row["source_count"], row["case"], row["arm"]].append(row)
    if not any(len(group) == 5 for group in records.values()):
        return False
    positions = [(g, str(s)) for g in ("half180", "offset_txrx") for s in (24, 36)]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.9))
    fig.subplots_adjust(left=.09, right=.96, bottom=.18, top=.72, wspace=.3)
    title(fig, "Sensitivity to five material starts",
          "Up to seven shape families per cell. Both summaries use complete five-start groups.")
    arrays = []
    for index, arm in enumerate(ARMS):
        xpos = np.arange(len(positions)) + (index - 1.5) * .16
        robust, spreads, start_counts = [], [], []
        for geometry, ns in positions:
            groups = [items for (g, s, _, a), items in records.items()
                      if (g, s, a) == (geometry, ns, arm)
                      and len({r["initial"] for r in items}) == 5
                      and all(np.isfinite(metric(r, "material_l2")) and np.isfinite(metric(r, "half_iou")) for r in items)]
            robust.append(sum(all(metric(r, "material_l2") <= .60 and metric(r, "half_iou") >= .55
                                  for r in group) for group in groups))
            spreads.append(summarize([np.ptp([metric(r, "material_l2") for r in group]) for group in groups]))
            start_counts.append(len(groups))
        arrays.append(start_counts)
        axes[0].bar(xpos, robust, .14, color=ARM_COLORS[index], label=arm)
        for x, count, completed in zip(xpos, robust, start_counts, strict=True):
            if completed:
                axes[0].text(x, count + .10, str(count), ha="center", va="bottom", fontsize=7,
                             color=ARM_COLORS[index])
        axes[1].plot(xpos, 100 * np.array(spreads), linestyle="none", marker=ARM_MARKERS[index],
                     color=ARM_COLORS[index], markersize=6)
    axes[0].set_title("Shapes passing the gate from all five starts")
    axes[1].set_title("Median within-shape relative L2 range")
    axes[0].set_ylim(0, 7.5)
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("Number of shapes")
    axes[1].set_ylabel("Percentage points")
    for axis in axes:
        axis.set_xticks(range(len(positions)), [f"{GEOMETRIES[g]}\n$s={s}$" for g, s in positions])
        axis.grid(axis="y", color="#e9edf3", linewidth=.85)
        axis.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(.53, .842))
    fig.text(.09, .035, f"Gate  L2 ≤ 0.60 and IoU ≥ 0.55.  Complete shape groups per location and arm  {min(map(min, arrays))}–{max(map(max, arrays))}.",
             fontsize=8, color="#536274")
    save(fig, out, "initialization_basins")
    return True


def find_material(runs, record):
    case, initial, arm = (record[key] for key in ("case", "initial", "arm"))
    path = runs / record["domain"] / f"{case}__{initial}__{arm}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as bundle:
        selected = bundle["material"]
    side = int(np.sqrt(selected.size))
    if side * side != selected.size:
        raise ValueError(f"Material in {path} does not match a square grid.")
    return selected.reshape(side, side)


def panel_map(axis, material, width, show_x, show_y, vmax=MATERIAL_LIMIT):
    if material is None:
        axis.text(.5, .5, "Unavailable", ha="center", va="center", color="#5a6676", transform=axis.transAxes)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_aspect("equal")
        return
    half = width / 2
    image_style = dict(MATERIAL_STYLE, norm=Normalize(0, vmax))
    axis.imshow(material, **image_style, origin="lower", extent=(-half, half, -half, half))
    ticks = [-half, 0, half]
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.tick_params(length=2, pad=2, labelbottom=show_x, labelleft=show_y, labelsize=6.2)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#7a8796")
        spine.set_linewidth(.5)
    count = (material > vmax + 16 * np.finfo(float).eps * vmax).sum()
    if count:
        axis.text(.96, .06, f"{100 * count / material.size:.1f}% clipped", fontsize=6, color="white",
                  ha="right", va="bottom", transform=axis.transAxes,
                  bbox=dict(boxstyle="round,pad=.22", facecolor="#222331", edgecolor="none", alpha=.77))


def add_colorbar(fig, ax, ticks=(0, 2, 4, 6), label=r"Contrast $\chi=\varepsilon_r-1$"):
    mapping = plt.cm.ScalarMappable(cmap=MATERIAL_STYLE["cmap"], norm=Normalize(0, ticks[-1]))
    cb = fig.colorbar(mapping, cax=ax, ticks=ticks)
    if label:
        cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)


MEASURED = (
    ("fresnel_2005", "Fresnel 2005 · three dielectric configurations", 20, (
        ("FoamTwinDielTM", "Twin", 8),
        ("FoamDielIntTM", "Int", 6),
        ("FoamDielExtTM", "Ext", 6),
    )),
    ("fresnel_2001", "Fresnel 2001 · off-center dielectric cylinder", 16, (
        ("dielTM_dec8f", "Cylinder", 2),
    )),
    ("manitoba_eigor2010", "Manitoba · two dielectric targets", 14, (
        ("polyethylene_e", "Polyethylene E", 3.5),
        ("nylon_large", "Nylon cylinder", 3.5),
    )),
)
PORT_LABELS = ("Train", "New Rx", "New Tx")
PORT_KEYS = ("train_residual", "holdout_rx_residual", "holdout_tx_residual")


def ports_axis(axis, entries, xmax, last):
    axis.set_yticks(range(3), PORT_LABELS)
    axis.set_ylim(2.55, -.55)
    axis.set_xlim(0, xmax)
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.tick_params(length=2, labelbottom=last, labelsize=7)
    axis.grid(axis="x", color="#e9edf3", linewidth=.8)
    axis.set_axisbelow(True)
    for row, key in enumerate(PORT_KEYS):
        present = False
        for index, (arm, item) in enumerate(zip(ARMS, entries, strict=True)):
            value = metric(item, key) if item else np.nan
            if np.isfinite(value):
                axis.plot(value, row + (index - 1.5)*.14, marker=ARM_MARKERS[index],
                          color=ARM_COLORS[index], markersize=4.6, linestyle="none")
                present = True
        if not present:
            axis.text(.035, row, "—", color="#7e8997", va="center", fontsize=8,
                      transform=axis.get_yaxis_transform())
    if last:
        axis.set_xlabel("Relative complex-field error")


def plot_measured(scores, runs, out):
    indexed = {(r["case"], r["arm"]): r for r in scores if r["domain"] == "measured"
               and r["initial"] == "zero" and r["selection"] == "selected"}
    written = 0
    for prefix, heading, width, targets in MEASURED:
        groups, count = [], len(targets) * len(LAYOUTS)
        for target, label, frequency in targets:
            layouts = []
            for layout in LAYOUTS:
                case = f"{prefix}_{target}_{frequency:g}GHz__{layout}"
                entries = [indexed.get((case, arm)) for arm in ARMS]
                fields = [find_material(runs, item) if item else None for item in entries]
                layouts.append((layout, entries, fields))
            # One linear zero-based scale across all arms and both views of a specimen.
            # Round only the colorbar ceiling upward to a labeled tick, preserving peaks.
            maximum = max([0.1] + [float(field.max()) for _, _, fields in layouts
                                   for field in fields if field is not None])
            ticks = MaxNLocator(nbins=4, steps=(1, 2, 2.5, 4, 5, 10)).tick_values(0, maximum)
            groups.append((label, frequency, ticks, layouts))
        field_values = [metric(item, key) for _, _, _, layouts in groups
                        for _, items, _ in layouts for item in items if item for key in PORT_KEYS]
        if not field_values:
            continue
        height = 1.65 * count + 1.66
        fig = plt.figure(figsize=(12.6, height))
        fig.text(.057, 1 - .26 / height, heading, fontsize=16, fontweight="bold", va="top")
        fig.text(.057, 1 - .66 / height, "Common soft-visible objective and training-only selection. No pixelwise measured reference.",
                 fontsize=8.8, color="#536274", va="top")
        gs = fig.add_gridspec(count, 6, width_ratios=(1, 1, 1, 1, .10, 2.65), left=.148, right=.962,
                              top=1 - 1.15 / height, bottom=.61 / height, wspace=.55, hspace=.27)
        xmax = max([.1] + [value for value in field_values if np.isfinite(value)]) * 1.08
        arm_labels = ("● B0", "■ B1", "▲ B2", "◆ B3")
        for group, (label, frequency, ticks, layouts) in enumerate(groups):
            first_row = group * len(LAYOUTS)
            last_row = first_row + len(LAYOUTS)
            for row, (layout, entries, fields) in enumerate(layouts, start=first_row):
                for col, field in enumerate(fields):
                    ax = fig.add_subplot(gs[row, col])
                    panel_map(ax, field, width, row == count-1, col == 0, vmax=ticks[-1])
                    if row == 0:
                        ax.set_title(arm_labels[col], color=ARM_COLORS[col])
                    if col == 0:
                        y = (ax.get_position().y0 + ax.get_position().y1) / 2
                        fig.text(.057, y, f"{label}\n{frequency:g} GHz\n{LAYOUTS[layout]}",
                                 va="center", fontsize=7.8, fontweight="bold")
                ax = fig.add_subplot(gs[row, 5])
                ports_axis(ax, entries, xmax, row == count-1)
                if row == 0:
                    ax.set_title("Physical port prediction", loc="left")
            legend = gs[first_row:last_row, 4].subgridspec(3, 1, height_ratios=(.35, 1, .35))
            cax = fig.add_subplot(legend[1, 0])
            add_colorbar(fig, cax, ticks=ticks, label="")
            cax.yaxis.set_ticks_position("left")
        fig.text(.057, .125 / height,
                 "Coordinates in cm. Contrast χ = εᵣ − 1, shared by each target’s two layouts.  —  Unavailable port group.",
                 fontsize=8, color="#536274")
        save(fig, out, f"measured_{prefix}")
        written += 1
    return written


def synthetic_label(case):
    target = case.split("__", maxsplit=1)[0]
    if target.startswith("austria_eps"):
        return "Austria\nεr = " + target.removeprefix("austria_eps").replace("p", ".")
    return target.upper()


def plot_synthetic_materials(scores, runs, data, out):
    indexed = defaultdict(dict)
    for record in scores:
        if record["domain"] == "synthetic" and record["selection"] == "selected" and record["initial"] == "zero":
            indexed[record["case"]][record["arm"]] = record
    written = 0
    # Show every contrast and shape for each displayed array/source setting.
    for geometry, ns in (("half180", 24), ("half180", 36), ("offset_txrx", 36)):
        cases = sorted(case for case in indexed if case.endswith(f"__{geometry}__s{ns}"))
        if not cases:
            continue
        height = 1.30 * len(cases) + 1.6
        fig = plt.figure(figsize=(8.2, height))
        fig.text(.065, 1 - .25 / height, f"Material maps · {GEOMETRIES[geometry]} · {ns} sources",
                 fontsize=14, fontweight="bold", va="top")
        fig.text(.065, 1 - .60 / height, "Fixed 2 m ROI, area-averaged reference, zero initial material.",
                 fontsize=8, color="#536274", va="top")
        gs = fig.add_gridspec(len(cases), 5, left=.175, right=.905, top=1-.99/height, bottom=.48/height,
                              wspace=.31, hspace=.24)
        for i, case in enumerate(cases):
            with np.load(data / "synthetic" / "eval" / f"{case}.npz", allow_pickle=False) as record:
                truth = record["truth"]
            for j, label in enumerate(("Reference", *ARMS)):
                axis = fig.add_subplot(gs[i, j])
                if j == 0:
                    field = truth.reshape(32, 32)
                else:
                    scores_for_arm = indexed[case].get(label)
                    field = find_material(runs, scores_for_arm) if scores_for_arm else None
                panel_map(axis, field, 2., i == len(cases)-1, j == 0)
                if i == 0:
                    axis.set_title(label, color=ARM_COLORS[j-1] if j else "#17273b")
                if j == 0:
                    y = (axis.get_position().y0 + axis.get_position().y1) / 2
                    fig.text(.065, y, synthetic_label(case), va="center", fontsize=7.7, fontweight="bold")
        cax = fig.add_axes((.924, .50/height, .015, 1.4/height))
        add_colorbar(fig, cax)
        fig.text(.065, .12 / height,
                 "Coordinates in meters. Values above χ = 6 share the top color. Numeric peaks are in scores.csv.",
                 fontsize=7.4, color="#536274")
        save(fig, out, f"synthetic_materials_{geometry}_s{ns}")
        written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--scale-audits", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    options = parser.parse_args()
    rows = read_scores(options.scores)
    audit = json.loads(options.scale_audits.read_text())
    options.out.mkdir(parents=True, exist_ok=True)
    style()
    n_constraint = plot_constraints(audit.values(), options.out)
    n_gains = sum(plot_gains(rows, options.out, selection) for selection in ("selected", "equal_cpu"))
    n_joint = plot_scale_vs_gain(rows, audit.values(), options.out)
    n_basin = plot_basin(rows, options.out)
    n_measured = plot_measured(rows, options.runs, options.out)
    n_materials = plot_synthetic_materials(rows, options.runs, options.data, options.out)
    print(f"Figure pairs written  constraint={int(n_constraint)} gains={int(n_gains)} joint={int(n_joint)} "
          f"basin={int(n_basin)} measured={n_measured} synthetic_materials={n_materials}")


if __name__ == "__main__":
    main()
