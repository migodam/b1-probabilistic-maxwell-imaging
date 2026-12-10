"""Render the benchmark's default-arm figures from sealed-fit, scored evidence."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
import numpy as np


STUDY = Path(__file__).resolve().parent
MATERIAL_SHAPE = (6, 6, 6)
MATERIAL_THRESHOLD = 0.35  # Frozen parent scoring threshold.
CASE_SNRS = {"closed_modal": (65, 70, 75, 80, 85), "near": (70, 75, 80)}
GEOMETRIES = {"closed_modal": "High-Q closed cavity", "near": "Low-Q open cavity"}
METHODS = {
    "fixed_4p": ("#666b75", "x", ":"),
    "vvna_free": ("#3868aa", "o", "-"),
    "vvna_passive": ("#99630d", "^", "--"),
    "vvna_cov": ("#83468f", "v", "-."),
    "vvna_passive_cov": ("#087e79", "s", "-"),
    "pm_one_stage": ("#c34b38", "D", "-"),
    "ideal_12p_ref": ("#a0a4aa", "P", ":"),
}
FOCUS = ("pm_one_stage", "vvna_passive_cov")
METRICS = {
    "l2": ("Material relative L2 ↓", False),
    "iou": ("Material IoU ↑", True),
    "h1_rms_sigma": ("Held-out ports H1 RMS / σ ↓", False),
    "h2_rms_sigma": ("Held-out frequency H2 RMS / σ ↓", False),
}
HARDWARE = "4 active + 8 passive ports · 20 codes · 2 Ω switch resistance · 1 dB one-way loss"


def read_anchors(path):
    """Index the eight 2 Ω, 1 dB cells and require six paired objects per arm."""
    anchors = {(g, snr): {} for g, snrs in CASE_SNRS.items() for snr in snrs}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            method = row["method"]
            if method not in METHODS or row["variant"] != "default":
                continue
            cell = row["geometry"], int(float(row["snr"]))
            if cell not in anchors or float(row["ron"]) != 2 or float(row["loss"]) != 1:
                continue
            index = int(row["object_index"])
            key = index, method
            if key in anchors[cell]:
                raise ValueError(f"Duplicate default-arm score in {cell}: {key}")
            for metric in METRICS:
                row[metric] = float(row[metric])
                if not np.isfinite(row[metric]):
                    raise ValueError(f"Nonfinite {metric} in {cell}: {key}")
            anchors[cell][key] = row

    object_ids = None
    for cell, records in anchors.items():
        if object_ids is None:
            object_ids = {index: row["object_id"] for (index, _), row in records.items()}
            if len(object_ids) != 6 or len(set(object_ids.values())) != 6:
                raise ValueError(f"Expected six distinct independent objects in {cell}")
        expected = {(index, method) for index in object_ids for method in METHODS}
        if records.keys() != expected:
            raise ValueError(f"Unpaired default-arm scores in {cell}: {records.keys() ^ expected}")
        for (index, _), row in records.items():
            if row["object_id"] != object_ids[index]:
                raise ValueError(f"Object #{index} changed identity in {cell}")
    return anchors, dict(sorted(object_ids.items()))


def save(figure, destination, name):
    for extension in ("png", "pdf"):
        figure.savefig(destination / f"{name}.{extension}", dpi=180)
    plt.close(figure)


def metric_panels(title, detail, size):
    figure, axes = plt.subplots(2, 2, figsize=size, layout="constrained")
    figure.suptitle(f"{title}\n{detail}", fontsize=15, linespacing=1.55)
    for axis, (label, _) in zip(axes.flat, METRICS.values()):
        axis.set_ylabel(label)
        axis.set_axisbelow(True)
        axis.grid(axis="y", linewidth=0.65, alpha=0.18)
    return figure, axes.flat


def snr_curves(anchors, object_ids, geometry, destination):
    snrs = CASE_SNRS[geometry]
    figure, axes = metric_panels(
        f"{GEOMETRIES[geometry]} · six paired objects",
        f"{HARDWARE}\nMedian and interquartile range (whiskers offset for legibility)",
        (12.7, 7.8),
    )
    for axis, metric in zip(axes, METRICS):
        for offset, (method, (color, marker, linestyle)) in zip(np.linspace(-.66, .66, len(METHODS)),
                                                               METHODS.items()):
            groups = [[anchors[geometry, snr][index, method][metric] for index in object_ids] for snr in snrs]
            lower, median, upper = np.percentile(groups, [25, 50, 75], axis=1)
            axis.errorbar(np.asarray(snrs) + offset, median, yerr=[median - lower, upper - median],
                          color=color, marker=marker, linestyle=linestyle, label=method,
                          linewidth=1.7 if method in FOCUS else 1.25, markersize=5,
                          elinewidth=.8, capsize=2, alpha=.96, zorder=3 if method in FOCUS else 2)
        axis.set(xticks=snrs, xlabel="Reference SNR (dB)", xlim=(snrs[0] - 2, snrs[-1] + 2))
        if metric in ("h1_rms_sigma", "h2_rms_sigma"):
            axis.set_yscale("log")
            axis.yaxis.set_major_locator(LogLocator(subs=(1, 2, 4, 6)))
            axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axis.yaxis.set_minor_locator(NullLocator())
            axis.set_ylabel(METRICS[metric][0] + " (log scale)")
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    save(figure, destination, f"snr_{geometry}")


def compact_object_ids(object_ids):
    """Place a repeated ID prefix in the figure note rather than every tick."""
    prefix = next(iter(object_ids.values())).rsplit("_", maxsplit=1)[0] + "_"
    if all(identifier.startswith(prefix) for identifier in object_ids.values()):
        return [identifier.removeprefix(prefix) for identifier in object_ids.values()], f"Object ID prefix: {prefix}"
    return list(object_ids.values()), "Object ID"


def core_bars(anchors, object_ids, destination):
    records = anchors["closed_modal", 70]
    ticks, axis_label = compact_object_ids(object_ids)
    figure, axes = metric_panels(
        "High-Q closed cavity · 70 dB · six paired objects", HARDWARE, (13.8, 8),
    )
    x = np.arange(len(object_ids))
    width = 0.115
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * width
    for axis, (metric, (_, higher)) in zip(axes, METRICS.items()):
        for offset, (method, (color, _, _)) in zip(offsets, METHODS.items()):
            values = [records[index, method][metric] for index in object_ids]
            axis.bar(x + offset, values, width=width * .92, color=color, label=method)
        delta = np.array([records[index, FOCUS[0]][metric] - records[index, FOCUS[1]][metric]
                          for index in object_ids])
        signed = delta if higher else -delta
        wins, losses = np.count_nonzero(signed > 0), np.count_nonzero(signed < 0)
        axis.set_title(f"Port–Maxwell vs passive + covariance: {wins} wins, {len(signed) - wins - losses} ties, "
                       f"{losses} losses", fontsize=10, loc="left")
        axis.set(xticks=x, xticklabels=ticks, xlabel=axis_label)
        if higher:
            axis.set_ylim(0, 1.02)
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    save(figure, destination, "core_70db_objects")


def stage_diagnostics(path, object_ids, destination):
    methods = ("vvna_free", "vvna_passive", "vvna_cov", "vvna_passive_cov")
    stage1 = methods[:2]
    with path.open(encoding="utf-8", newline="") as handle:
        records = {(int(row["object_index"]), row["method"]): row for row in csv.DictReader(handle)
                   if row["geometry"] == "closed_modal" and float(row["snr"]) == 70
                   and float(row["ron"]) == 2 and float(row["loss"]) == 1
                   and row["variant"] == "default" and row["method"] in methods}
    for index, identifier in object_ids.items():
        for method in methods:
            if records[index, method]["object_id"] != identifier:
                raise ValueError(f"Diagnostic object #{index} disagrees with scored evidence")

    ticks, axis_label = compact_object_ids(object_ids)
    figure, axes = plt.subplots(2, 2, figsize=(12.7, 7.9), layout="constrained")
    figure.suptitle("Stage 1 network recovery and Stage 2 transfer · closed cavity at 70 dB\n"
                    f"{HARDWARE}", fontsize=15, linespacing=1.55)
    panels = (
        ("sigma_max", "Stage 1 largest singular value", "Passivity boundary", 1, stage1),
        ("rel_full_s", "Stage 1 relative error in full S", None, None, stage1),
        ("stage1_rank", "Stage 1 retained Fisher rank", None, None, stage1),
        ("rel_s_transfer_amplification", "Stage 2 / Stage 1 relative error in full S", "Equal errors", 1, methods),
    )
    x = np.arange(len(object_ids))
    for axis, (field, title, reference, level, shown) in zip(axes.flat, panels):
        for offset, method in zip(np.linspace(-.18, .18, len(shown)), shown):
            color, marker, _ = METHODS[method]
            values = [float(records[index, method][field]) for index in object_ids]
            axis.plot(x + offset, values, linestyle="none", marker=marker, color=color, label=method)
        if level is not None:
            axis.axhline(level, color="#475569", linestyle=":", linewidth=1, label=reference)
            axis.legend(frameon=False, fontsize=8, loc="best")
        if field == "rel_s_transfer_amplification":
            axis.set_yscale("log")
            title += " (log scale)"
        axis.set(title=title, xticks=x, xticklabels=ticks, xlabel=axis_label)
        axis.set_axisbelow(True)
        axis.grid(axis="y", linewidth=.65, alpha=.18)
    save(figure, destination, "stage_diagnostics_70db")


def choose_slices(anchors, object_ids):
    """Take the largest material win in each direction at 70 dB if present.

    Look for a missing direction in the other closed anchors, then open anchors.
    If a method wins nowhere, show its closest contest and label it accordingly.
    """
    def differences(geometry, snrs):
        return [(anchors[geometry, snr][index, FOCUS[1]]["l2"]
                 - anchors[geometry, snr][index, FOCUS[0]]["l2"], geometry, snr, index)
                for snr in snrs for index in object_ids]

    core = differences("closed_modal", (70,))
    closed = differences("closed_modal", CASE_SNRS["closed_modal"])
    open_cavity = differences("near", CASE_SNRS["near"])

    def select(direction):
        for group in (core, closed, closed + open_cavity):
            selected = max(group, key=lambda row: direction * row[0])
            if direction * selected[0] > 0:
                break
        return selected

    best_pm, best_cov = select(1), select(-1)
    return (
        ("pm", best_pm[1:], "Port–Maxwell material win" if best_pm[0] > 0 else "Closest to a Port–Maxwell win"),
        ("passive_cov", best_cov[1:],
         "Passive + covariance material win" if best_cov[0] < 0 else "Closest to a passive + covariance win"),
    )


def material_slices(anchors, object_ids, predictions, destination):
    methods = ("truth", "vvna_free", "vvna_passive", "vvna_cov", "vvna_passive_cov", "pm_one_stage")
    planes = ((2, "x–y"), (1, "x–z"), (0, "y–z"))
    with np.load(predictions, allow_pickle=False) as arrays:
        for name, (geometry, snr, index), interpretation in choose_slices(anchors, object_ids):
            rows = anchors[geometry, snr]
            fields = {"truth": arrays[f"{geometry}__truth__{index}"].reshape(MATERIAL_SHAPE)}
            for method in methods[1:]:
                row = rows[index, method]
                key = f"{geometry}__{row['condition']}__{index}__{method}__default"
                fields[method] = arrays[key].reshape(MATERIAL_SHAPE)
            inside = np.argwhere(fields["truth"] >= MATERIAL_THRESHOLD)
            cuts = np.rint(inside.mean(axis=0)).astype(int)
            figure, axes = plt.subplots(3, len(methods), figsize=(12.8, 7.4), layout="constrained")
            figure.suptitle(f"{interpretation} · {object_ids[index]}\n"
                            f"{GEOMETRIES[geometry]} · {snr} dB · 2 Ω · 1 dB one-way loss", fontsize=15)
            for rr, (normal, plane) in enumerate(planes):
                for cc, method in enumerate(methods):
                    axis = axes[rr, cc]
                    image = axis.imshow(np.take(fields[method], cuts[normal], axis=normal).T, origin="lower",
                                        cmap="magma", vmin=0, vmax=4, interpolation="nearest")
                    axis.set(xticks=[], yticks=[])
                    if cc == 0:
                        axis.set_ylabel(f"{plane}\n{'xyz'[normal]} index {cuts[normal]} (0–5)")
                    if rr == 0:
                        if method == "truth":
                            axis.set_title("Ground truth", fontsize=11)
                        else:
                            row = rows[index, method]
                            axis.set_title(f"{method}\nL2 {row['l2']:.3f} · IoU {row['iou']:.3f}", fontsize=11)
            figure.colorbar(image, ax=axes, shrink=.85, pad=.015, label="Material contrast X")
            save(figure, destination, f"slices_{name}")
            print(f"slices_{name}: {object_ids[index]}, {geometry}, {snr} dB, {interpretation}")


def likelihood_profiles(path, anchors, object_ids, destination):
    examples = [cell for _, cell, _ in choose_slices(anchors, object_ids)]
    groups = {(geometry, snr, index, method): [] for geometry, snr, index in examples for method in FOCUS}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["geometry"], int(float(row["snr"])), int(row["index"]), row["direction"]
            if (key in groups and float(row["ron"]) == 2 and float(row["loss"]) == 1
                    and row["profile_point"] == "requested" and float(row["t_evaluated"]) >= 0):
                groups[key].append(row)

    series = (
        ("raw_sse", "Exact loaded-wave SSE", "#213b59", "o", "-"),
        ("fisher_centered_sse", "Centered Fisher quadratic", "#087e79", "s", "--"),
        ("fisher_with_score_sse", "Fisher + retained linear score", "#99630d", "^", "-."),
        ("raw_exact_second_order_sse", "Exact local second order", "#83468f", "v", ":"),
    )
    figure, axes = plt.subplots(len(examples), len(FOCUS), figsize=(12.4, 7.8), layout="constrained")
    figure.suptitle("Raw-wave likelihood along two network-matrix chords\n"
                    "From the passive Stage 1 estimate (0) to each recovered material endpoint (1)",
                    fontsize=15)
    violation_handle = None
    for panels, (geometry, snr, index) in zip(axes, examples):
        for axis, method in zip(panels, FOCUS):
            rows = sorted(groups[geometry, snr, index, method], key=lambda row: float(row["t_evaluated"]))
            if [float(row["t_evaluated"]) for row in rows] != [0, .1, .5, 1]:
                raise ValueError(f"Incomplete chord in profile evidence: {geometry}, {snr}, {index}, {method}")
            x = [float(row["t_evaluated"]) for row in rows]
            for field, label, color, marker, style in series:
                axis.plot(x, [float(row[field]) - float(row["center_sse"]) for row in rows],
                          style, marker=marker, color=color, markersize=4, linewidth=1.4, label=label)
            infeasible = [row for row in rows if row["feasible"] != "True"]
            if infeasible:
                violation_handle = axis.scatter([float(row["t_evaluated"]) for row in infeasible],
                                                [float(row["raw_sse_delta"]) for row in infeasible],
                                                marker="x", color="#c34b38", zorder=5)
            endpoint = rows[-1]
            centered_error = float(endpoint["centered_fisher_error"])
            scored_error = float(endpoint["retained_score_fisher_error"])
            axis.text(.02, .95, f"Endpoint SSE error (exact − predicted)\n"
                      f"Centered {centered_error:+.2f} · with score {scored_error:+.2f}",
                      transform=axis.transAxes, va="top", fontsize=8.5, color="#36475c")
            axis.axhline(0, linewidth=.6, color="#8b9aab")
            axis.set(xticks=x, xlabel="Chord fraction", ylabel="Change in whitened raw-wave SSE")
            axis.set_title(f"{object_ids[index]} · {GEOMETRIES[geometry]} · {snr} dB\nEndpoint: {method}",
                           loc="left", fontsize=10)
            axis.set_axisbelow(True)
            axis.grid(axis="y", linewidth=.65, alpha=.18)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if violation_handle is not None:
        handles.append(violation_handle)
        labels.append("Outside passive region")
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    save(figure, destination, "likelihood_chords")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=STUDY / "evidence" / "scores.csv")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--stage-diagnostics", type=Path, help="Override stage1_objects.csv beside --scores")
    parser.add_argument("--profiles", type=Path, help="Override likelihood_profiles.csv beside --scores")
    parser.add_argument("--output", type=Path, default=STUDY / "figures")
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42})
    anchors, object_ids = read_anchors(args.scores)
    args.output.mkdir(parents=True, exist_ok=True)
    for geometry in CASE_SNRS:
        snr_curves(anchors, object_ids, geometry, args.output)
    core_bars(anchors, object_ids, args.output)
    material_slices(anchors, object_ids, args.predictions, args.output)
    diagnostics = args.stage_diagnostics or args.scores.with_name("stage1_objects.csv")
    if args.stage_diagnostics or diagnostics.exists():
        stage_diagnostics(diagnostics, object_ids, args.output)
    profiles = args.profiles or args.scores.with_name("likelihood_profiles.csv")
    if args.profiles or profiles.exists():
        likelihood_profiles(profiles, anchors, object_ids, args.output)


if __name__ == "__main__":
    main()
