"""Score sealed observations after fitting and render matched material panels.

Raw scores use one complex sample per reciprocal entry, except H1's
nonoverlapping station/source block. Holdout normalization uses clean target
minus empty-fixture waves. Thresholded areas/volumes use wavelength units.
"""

import argparse
import csv
from functools import lru_cache
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

from acquire import HERE, rms, save_npz
from design import FREQUENCY, HARDWARE_SNR, H2_FREQUENCY, K_VALUES, MAIN_RON, MAIN_SNR
from fit import fit_schedule
from forward import build
from network import cable, load, passive_indices, upper, z_to_s


KINDS = ("te", "3d")
MATERIAL_THRESHOLD = 0.35
SCORED_METRICS = ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "pred_volume", "truth_volume", "h1_clean_rms",
                  "h1_clean_norm", "h1_noisy_rms", "h1_noisy_norm", "h2_clean_rms", "h2_clean_norm",
                  "h2_noisy_rms", "h2_noisy_norm", "train_raw_rms", "train_before_noise_rms",
                  "cable_log_amplitude_rms", "cable_phase_degree_rms", "seconds", "virtual_rank",
                  "virtual_informed_rank", "virtual_s_rel", "virtual_delta_s_rel", "virtual_delta_aa_rel",
                  "virtual_delta_ab_rel", "virtual_delta_bb_rel", "virtual_raw_rms")


def relative(error, reference):
    return float(np.linalg.norm(error) / max(np.linalg.norm(reference), 1e-30))


def material_metrics(x, truth, cell_volume):
    inside = truth >= MATERIAL_THRESHOLD
    predicted = x >= MATERIAL_THRESHOLD
    union = np.count_nonzero(inside | predicted)
    return {
        "rel_l2": relative(x - truth, truth),
        "iou": np.count_nonzero(inside & predicted) / union if union else 1.,
        "inside_rel_l2": relative(x[inside] - truth[inside], truth[inside]),
        "bg_rms": rms(x[~inside]),
        "pred_volume": float(np.count_nonzero(predicted) * cell_volume),
        "truth_volume": float(np.count_nonzero(inside) * cell_volume),
        "volume_ratio": np.count_nonzero(predicted) / max(1, np.count_nonzero(inside)),
    }


def holdout_metrics(label, predicted, sealed, index, triangle=False):
    measure = upper if triangle else np.asarray
    clean = measure(sealed[f"{label}_clean"][index])
    raw = measure(sealed[f"{label}_raw"][index])
    empty = measure(sealed[f"{label}_empty"])
    wave = measure(predicted)
    clean_error = rms(wave - clean)
    noisy_error = rms(wave - raw)
    contrast = rms(clean - empty)
    scale = max(contrast, 1e-30)
    return {
        f"{label}_clean_rms": clean_error,
        f"{label}_noisy_rms": noisy_error,
        f"{label}_contrast_rms": contrast,
        f"{label}_clean_norm": clean_error / scale,
        f"{label}_noisy_norm": noisy_error / scale,
        f"{label}_observed_noise_rms": rms(raw - clean),
    }


def block_metrics(label, predicted, truth, blank, active=None):
    delta = predicted - truth
    contrast = truth - blank
    result = {
        f"{label}_s_rel": relative(delta, truth),
        f"{label}_delta_s_rel": relative(delta, contrast),
    }
    if active is not None:
        passive = passive_indices(len(truth), active)
        for block, rows, cols in (("aa", active, active), ("ab", active, passive), ("bb", passive, passive)):
            selector = np.ix_(rows, cols)
            result[f"{label}_{block}_rel"] = relative(delta[selector], truth[selector])
            result[f"{label}_delta_{block}_rel"] = relative(delta[selector], contrast[selector])
    return result


class Holdouts:
    def __init__(self, kind, coarse, sealed):
        self.h1 = build(kind, FREQUENCY, fine=coarse, holdout=True)
        self.h2 = build(kind, H2_FREQUENCY, fine=coarse)
        self.h1_offset = sealed["z_h1_empty"] - self.h1.forward(np.zeros(self.h1.shape))[0]
        self.h2_offset = sealed["z_h2_empty"] - self.h2.forward(np.zeros(self.h2.shape))[0]
        self.h1_indices = tuple(sealed["h1_obs_indices"])
        self.h2_active = sealed["h2_active"]
        self.h2_gamma = sealed["h2_gamma"]

    @lru_cache(maxsize=192)
    def predict(self, x_bytes):
        x = np.frombuffer(x_bytes, dtype=np.float64)
        z_h1, _ = self.h1.forward(x)
        z_h2, _ = self.h2.forward(x)
        h1 = z_to_s(z_h1 + self.h1_offset)[0][self.h1_indices]
        h2 = load(z_to_s(z_h2 + self.h2_offset)[0], self.h2_active, self.h2_gamma)[0]
        return h1, h2


def target_waves(legal, sealed, condition, settings, index, active, truth_scattering):
    if settings["type"] == "full":
        return truth_scattering[None]
    if f"{condition}_before_noise" in sealed:
        return sealed[f"{condition}_before_noise"][index]
    nominal, _ = load(truth_scattering, active, legal[f"{condition}_gamma"])
    return cable(nominal, sealed[f"p{len(active)}_cable"][index])


def score_one(kind, condition, method, index, fit, legal, sealed, settings, holdouts, s_empty, cell_volume):
    truth = sealed["truth"][index]
    x = np.asarray(fit["x"], dtype=np.float64).reshape(truth.shape)
    h1, h2 = holdouts.predict(x.tobytes())
    receipt = json.loads(str(fit["receipt"].item()))
    grid = settings["grid"]
    n_active = settings["n_active"]
    active = None if settings["type"] == "full" else legal[f"p{n_active}_active"]
    truth_scattering = sealed["s_train_clean" if grid == "fine" else "s_same_clean"][index]
    target = upper(legal[f"{condition}_raw"][index])
    before_noise = upper(target_waves(legal, sealed, condition, settings, index, active, truth_scattering))
    predicted = upper(fit["prediction"])
    row = {
        "kind": kind, "condition": condition, "method": method, "object_index": index,
        "object_id": str(legal["objects"][index]), "specimen": str(sealed["names"][index]),
        "grid": grid, "type": settings["type"], "p": n_active, "k": settings["k"],
        "ron": settings.get("ron"), "loss": settings.get("loss"), "snr": settings["snr"],
        "tolerance": settings.get("tolerance"), "regime": 1 if method in ("stale", "full_vna") else 2,
        "thermal_sigma": settings["thermal_sigma"], "model_sigma": settings["model_sigma"],
        "fit_sigma": receipt["fit_sigma"], "blank_sigma": settings["blank_sigma"],
        "train_raw_rms": rms(predicted - target), "train_before_noise_rms": rms(predicted - before_noise),
        "train_observed_noise_rms": rms(target - before_noise),
        "train_raw_weighted_sse": receipt["data_sse"], "seconds": receipt["seconds"],
        "nfev": receipt["nfev"], "fit_success": receipt["success"], "stop": receipt["stop"],
    }
    row.update({key: settings[key] for key in ("time_s", "blank_s", "switch_s", "source_s", "dwell_s",
                                               "target_integration_s")})
    row["empty_offset_fit"] = grid == "fine" and method != "uncorrected"
    row["model_sigma_used"] = 0. if method == "uncorrected" else settings["model_sigma"]
    if active is not None:
        log_error = fit["log_d"] - sealed[f"p{n_active}_cable"][index]
        row["cable_log_amplitude_rms"] = rms(log_error.real)
        row["cable_phase_degree_rms"] = rms(np.rad2deg(np.angle(np.exp(1j * log_error.imag))))
    if f"{condition}_blank_tolerance_rms" in sealed:
        row["blank_tolerance_rms"] = float(sealed[f"{condition}_blank_tolerance_rms"][index])
    row.update(material_metrics(x, truth, cell_volume))
    row.update(holdout_metrics("h1", h1, sealed, index))
    row.update(holdout_metrics("h2", h2, sealed, index, triangle=True))
    row.update(block_metrics("fit", fit["S"], truth_scattering, s_empty[grid], active))
    if "virtual_S" in fit:
        stage1 = receipt["stage1"]
        row.update(block_metrics("virtual", fit["virtual_S"], truth_scattering, s_empty[grid], active))
        row.update(virtual_rank=stage1["rank"], virtual_informed_rank=stage1["informed_rank_vs_prior"],
                   virtual_size=stage1["parameter_count"], virtual_seconds=stage1["seconds"],
                   virtual_nfev=stage1["nfev"], virtual_success=stage1["success"], virtual_stop=stage1["stop"],
                   virtual_raw_rms=rms(upper(fit["virtual_prediction"]) - target),
                   virtual_before_noise_rms=rms(upper(fit["virtual_prediction"]) - before_noise))
    return row, (x, h1, h2)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as contents:
        return {key: contents[key] for key in contents.files}


def score_kind(kind, evidence, work, output, partial):
    legal = read_arrays(evidence / f"legal_{kind}.npz")
    sealed = read_arrays(evidence / f"sealed_{kind}.npz")
    metadata = json.loads((evidence / f"acquisition_{kind}.json").read_text())
    contract = json.loads((evidence / f"fit_contract_{kind}.json").read_text())
    if any(metadata[key] != value for key, value in contract.items()):
        raise ValueError(f"{kind}: acquisition metadata differs from the frozen fitting contract")
    schedule = list(fit_schedule(contract))
    paths = {key: work / kind / f"{key[0]}__{key[1]}__{key[2]:02d}.npz" for key in schedule}
    missing = [key for key, path in paths.items() if not path.is_file()]
    if missing and not partial:
        raise FileNotFoundError(f"{kind}: {len(missing)}/{len(schedule)} checkpoints pending; first is {missing[0]}")
    holdouts = Holdouts(kind, metadata["coarse"], sealed)
    s_empty = {grid: z_to_s(legal[f"z_empty_{name}"])[0] for grid, name in (("fine", "fine"), ("same", "coarse"))}
    cell_volume = float(np.prod([abs(np.mean(np.diff(axis))) for axis in legal["axes"]]))
    rows = []
    predictions = []
    for (condition, method, index), path in paths.items():
        if path.is_file():
            fit = read_arrays(path)
            row, prediction = score_one(kind, condition, method, index, fit, legal, sealed,
                                        metadata["conditions"][condition], holdouts, s_empty, cell_volume)
            rows.append(row)
            predictions.append(prediction)
    if rows:
        x, h1, h2 = (np.stack(arrays) for arrays in zip(*predictions))
        arrays = {key: np.asarray([row[key] for row in rows]) for key in ("object_index", "condition", "method")}
        arrays.update(x=x, h1_pred=h1, h2_pred=h2, axes=legal["axes"], specimens=sealed["names"],
                      objects=legal["objects"], **{key: sealed[key] for key in (
                          "truth", "truth_fine", "fine_axes", "h1_clean", "h1_raw", "h1_empty", "h1_obs_indices",
                          "h2_clean", "h2_raw", "h2_empty", "h2_active", "h2_gamma",
                      )})
        save_npz(output / f"predictions_{kind}.npz", arrays)
    Holdouts.predict.cache_clear()
    print(f"{kind}: scored {len(rows)}/{len(schedule)} checkpoint files", flush=True)
    return rows


def near_gate(row, reference):
    return {
        "rel_ratio_ok": row["rel_l2"] <= 1.25 * reference["rel_l2"],
        "rel_abs_gap_ok": abs(row["rel_l2"] - reference["rel_l2"]) <= 0.10,
        "iou_gap_ok": row["iou"] >= reference["iou"] - 0.10,
        "h1_gap_ok": row["h1_clean_norm"] <= reference["h1_clean_norm"] + 0.15,
        "h2_gap_ok": row["h2_clean_norm"] <= reference["h2_clean_norm"] + 0.15,
    }


def reference_useful(row):
    return row["rel_l2"] <= 0.65 and row["iou"] >= 0.45


def pair_scores(rows):
    lookup = {(row["kind"], row["condition"], row["method"], row["object_index"]): row for row in rows}
    pairs = []
    deltas = ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "h1_clean_norm", "h2_clean_norm", "seconds")
    for row in rows:
        kind, condition, method, index = (row[key] for key in ("kind", "condition", "method", "object_index"))
        if row["type"] == "full":
            continue
        ref_condition = "full_matched" if row["grid"] == "same" else f"full_s{row['snr']}"
        reference = lookup.get((kind, ref_condition, "full_vna", index))
        pair = {key: row[key] for key in ("kind", "condition", "method", "object_index", "object_id", "p", "k", "snr")}
        if reference is not None:
            gate = near_gate(row, reference)
            pair.update(gate, near_full=all(gate.values()), full_useful=reference_useful(reference),
                        full_condition=ref_condition, rel_l2_ratio_full=row["rel_l2"] / max(reference["rel_l2"], 1e-30))
            pair.update({f"{key}_minus_full": row[key] - reference[key] for key in deltas})
        # Only this subset has the paired static acquisition at the same SNR and grid.
        static_condition = f"p{row['p']}_static"
        if row["grid"] == "fine" and row["snr"] == MAIN_SNR and condition != static_condition:
            baseline = lookup.get((kind, static_condition, "static", index))
            if baseline is not None:
                pair.update(static_condition=static_condition, beats_static_rel=row["rel_l2"] < baseline["rel_l2"],
                            beats_static_iou=row["iou"] > baseline["iou"],
                            rel_l2_ratio_static=row["rel_l2"] / max(baseline["rel_l2"], 1e-30))
                pair.update({f"{key}_minus_static": row[key] - baseline[key] for key in deltas})
        if len(pair) > 8:
            pairs.append(pair)
    return pairs


def grouped(rows, columns):
    groups = {}
    for row in rows:
        key = tuple(row[column] for column in columns)
        groups.setdefault(key, []).append(row)
    return groups


def medians(rows, metrics):
    return {f"median_{metric}": float(np.median(values)) for metric in metrics
            if (values := [row[metric] for row in rows if metric in row and row[metric] is not None])}


def summarize(rows, pairs, metadata_by_kind):
    grouping = ("kind", "condition", "method")
    runs = grouped(rows, grouping)
    pairing = grouped(pairs, grouping)
    summaries = []
    for key, group in runs.items():
        kind, condition, method = key
        settings = metadata_by_kind[kind]["conditions"][condition]
        summary = dict(zip(grouping, key), p=settings["n_active"], k=settings["k"], snr=settings["snr"],
                       ron=settings.get("ron"), loss=settings.get("loss"), grid=settings["grid"], completed=len(group),
                       fit_successes=sum(row["fit_success"] for row in group), total_seconds=sum(row["seconds"] for row in group))
        summary.update({key: group[0][key] for key in ("tolerance", "regime", "dwell_s", "blank_s", "thermal_sigma",
                                                       "model_sigma_used", "fit_sigma")})
        summary.update(medians(group, SCORED_METRICS))
        if method == "full_vna":
            ref = group
            paired = []
        else:
            full = "full_matched" if settings["grid"] == "same" else f"full_s{settings['snr']}"
            ref = runs.get((kind, full, "full_vna"), [])
            paired = pairing.get(key, [])
        count_useful = sum(reference_useful(row) for row in ref)
        with_full = [row for row in paired if "near_full" in row]
        with_static = [row for row in paired if "beats_static_rel" in row]
        count_near = sum(row["near_full"] for row in with_full)
        summary.update(full_count=len(ref), full_useful=count_useful,
                       full_reference_status=("INCOMPLETE" if len(ref) < 6 else "USEFUL" if count_useful >= 4 else "INSUFFICIENT"),
                       paired_full=len(with_full), near_full=count_near, paired_static=len(with_static),
                       wins_static_rel=sum(row["beats_static_rel"] for row in with_static),
                       wins_static_iou=sum(row["beats_static_iou"] for row in with_static))
        if method != "full_vna":
            summary["paired_gate_status"] = (
                "INCOMPLETE" if len(with_full) < 6 else "REFERENCE_INSUFFICIENT" if count_useful < 4
                else "PASS" if count_near >= 4 else "FAIL"
            )
        full_metrics = ("rel_l2", "iou", "h1_clean_norm", "h2_clean_norm")
        summary.update({f"full_{key}": value for key, value in medians(ref, full_metrics).items()})
        pair_metrics = ("rel_l2_ratio_full", "rel_l2_minus_full", "iou_minus_full", "h1_clean_norm_minus_full",
                        "h2_clean_norm_minus_full", "rel_l2_ratio_static", "rel_l2_minus_static", "iou_minus_static",
                        "h1_clean_norm_minus_static", "h2_clean_norm_minus_static")
        summary.update(medians(paired, pair_metrics))
        summaries.append(summary)
    return summaries


def save_csv(path, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _extent(axis):
    step = np.mean(np.diff(axis))
    return float(axis[0] - step / 2), float(axis[-1] + step / 2)


def _centroid_indices(truth):
    weights = truth / truth.sum()
    indexes = np.indices(truth.shape).reshape(truth.ndim, -1)
    return tuple(np.rint(indexes @ weights.ravel()).astype(int))


def _draw_reconstructions(kind, predicted, rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    columns = (
        ("", "", "Truth"), (f"full_s{MAIN_SNR}", "full_vna", "Ideal full VNA"),
        ("p2_static", "static", "2-port static"), ("p2_k30", "native", "2-port native"),
        ("p2_k30", "virtual", "2-port virtual VNA"), ("p4_static", "static", "4-port static"),
        ("p4_k30", "native", "4-port native"), ("p4_k30", "virtual", "4-port virtual VNA"),
    )
    fields = {(condition, method, int(index)): x for condition, method, index, x in zip(
        predicted["condition"], predicted["method"], predicted["object_index"], predicted["x"],
    )}
    metrics = {(row["condition"], row["method"], row["object_index"]): row for row in rows if row["kind"] == kind}
    truth = predicted["truth"]
    grid_axes = predicted["axes"]
    volume = kind == "3d"
    figure = plt.figure(figsize=(23, 10) if volume else (17, 13), layout="constrained", facecolor="#ffffff")
    figure.get_layout_engine().set(w_pad=.03, h_pad=.02, wspace=.07, hspace=.04)
    layout = figure.add_gridspec(len(truth), len(columns) + 1, width_ratios=[1] * len(columns) + [.075])
    norm = Normalize(0, 4)
    cmap = "cividis"
    planes = ((0, 1, 2, "xy"), (0, 2, 1, "xz"), (1, 2, 0, "yz"))
    for index, truth_field in enumerate(truth):
        specimen = str(predicted["specimens"][index]).replace("_", " ")
        centroid = _centroid_indices(truth_field) if volume else None
        for column, (condition, method, title) in enumerate(columns):
            key = condition, method, index
            field = truth_field if column == 0 else fields.get(key)
            host = figure.add_subplot(layout[index, column])
            host.set_axis_off()
            if index == 0:
                host.set_title(title, fontsize=11, fontweight="bold", pad=2)
            if column == 0:
                host.text(.50, .0, f"{index + 1:02}  {specimen}", transform=host.transAxes,
                          ha="center", va="bottom", fontsize=9.5)
            elif key in metrics:
                row = metrics[key]
                host.text(.50, .0, f"{row['rel_l2']:.2f} / {row['iou']:.2f}", transform=host.transAxes,
                          ha="center", va="bottom", fontsize=9.5, color="#354354")
            if field is None:
                host.text(.5, .53, "Pending", transform=host.transAxes, ha="center", color="#687987")
                continue
            if volume:
                for plane, (horizontal, vertical, cut, name) in enumerate(planes):
                    image = host.inset_axes((.021 + plane * .325, .22, .308, .59))
                    image.imshow(np.take(field, centroid[cut], axis=cut).T, origin="lower", cmap=cmap, norm=norm,
                                 extent=(*_extent(grid_axes[horizontal]), *_extent(grid_axes[vertical])),
                                 interpolation="nearest")
                    image.set_axis_off()
                    if index == 0:
                        host.text(.167 + plane * .325, .80, name, transform=host.transAxes,
                                  ha="center", va="bottom", fontsize=8, color="#354354")
            else:
                image = host.inset_axes((.04, .13, .92, .80))
                image.imshow(field, origin="lower", cmap=cmap, norm=norm,
                             extent=(*_extent(grid_axes[1]), *_extent(grid_axes[0])), interpolation="nearest")
                image.set_axis_off()
    colorbar = figure.add_subplot(layout[:, -1])
    figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=colorbar, label="Dielectric contrast χ",
                    ticks=[0, 1, 2, 3, 4])
    dimension = "3D PEC half-space" if volume else "2D TE cavity"
    maps = "Slices through the truth-weighted centroid, shared across methods" if volume else "Coarse-grid material maps"
    figure.suptitle(f"{dimension}  |  Loaded arms use K = 30 and $R_{{on}}$ = {MAIN_RON:g} Ω  |  SNR = {MAIN_SNR} dB\n"
                    f"{maps}  •  Labels give whole-field relative L2 / IoU", fontsize=15, fontweight="bold")
    figure.savefig(destination, dpi=200, facecolor="white")
    plt.close(figure)


def _draw_hardware(hardware, summaries, destination):
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from matplotlib.colors import BoundaryNorm
    from matplotlib.patches import Rectangle

    lookup = {(row["kind"], row["loss"], row["p"], row["ron"], row["snr"]): row for row in hardware}
    reference = {(row["kind"], row["snr"]): row for row in summaries
                 if row["method"] == "full_vna" and row["grid"] == "fine"}
    figure, axes = plt.subplots(2, 3, figsize=(14.3, 6.9), layout="constrained", facecolor="white")
    colormap = colormaps["YlGnBu"].resampled(7).with_extremes(bad="#edf0f2")
    norm = BoundaryNorm(np.arange(-.5, 7.5, 1), colormap.N)
    rows = ((2, 2), (2, 5), (4, 2), (4, 5))
    for y, kind in enumerate(KINDS):
        for x, loss in enumerate((0, 3, 6)):
            ax = axes[y, x]
            matrix = np.full((len(rows), len(HARDWARE_SNR)), np.nan)
            for row_index, (ports, ron) in enumerate(rows):
                for column_index, snr in enumerate(HARDWARE_SNR):
                    cell = lookup.get((kind, loss, ports, ron, snr))
                    if cell is None or cell["paired_full"] == 0:
                        continue
                    count = cell["near_full"]
                    matrix[row_index, column_index] = count
                    color = "white" if count >= 4 else "#162633"
                    ax.text(column_index, row_index, f"{count}/{cell['paired_full']}", ha="center", va="center",
                            fontsize=10, color=color, fontweight="bold")
                    if cell["paired_gate_status"] == "PASS":
                        border = Rectangle((column_index - .48, row_index - .48), .96, .96, linewidth=2,
                                           edgecolor="#cc7000", facecolor="none")
                        ax.add_patch(border)
            mesh = ax.imshow(matrix, cmap=colormap, norm=norm, aspect="auto")
            ax.set_title(f"{'2D TE' if kind == 'te' else '3D PEC'}  |  Extra loss {loss} dB", fontsize=12,
                         fontweight="bold", loc="left")
            xlabels = []
            for snr in HARDWARE_SNR:
                ref = reference.get((kind, snr))
                quality = f"{ref['full_useful']}/{ref['full_count']}" if ref else "—"
                xlabels.append(f"{snr}\n{quality}")
            ax.set_xticks(range(len(HARDWARE_SNR)), xlabels, fontsize=9)
            ax.set_yticks(range(len(rows)), [f"{ports} ports, {ron} Ω" for ports, ron in rows], fontsize=9)
            ax.tick_params(length=0)
            ax.set_xlabel("SNR (dB)  /  useful full-VNA objects", fontsize=9, labelpad=5)
            ax.spines[:].set_visible(False)
    figure.colorbar(mesh, ax=axes, ticks=range(7), shrink=.79, label="Objects meeting all relative gates")
    figure.suptitle("Near-full imaging by switch loss and noise\n"
                    "Orange outlines require four passing pairs and a useful full-VNA reference", fontsize=15,
                    fontweight="bold")
    figure.savefig(destination, dpi=200, facecolor="white")
    plt.close(figure)


def run(kinds, evidence, work, output, figures, *, partial=False, make_figures=True):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    metadata = {}
    with threadpool_limits(limits=1):
        for kind in kinds:
            rows.extend(score_kind(kind, evidence, work, output, partial))
            metadata[kind] = json.loads((evidence / f"acquisition_{kind}.json").read_text())
    pairs = pair_scores(rows)
    summaries = summarize(rows, pairs, metadata)
    budget_conditions = {f"full_s{MAIN_SNR}", "p2_static", "p4_static"}
    budget_conditions.update(f"p{ports}_k{count}" for ports in (2, 4) for count in K_VALUES)
    budget = [row for row in summaries if row["condition"] in budget_conditions]
    hardware = [row for row in summaries if row["condition"].startswith(("p2_r", "p4_r"))]
    for name, table in (("objects", rows), ("pairs", pairs), ("conditions", summaries),
                        ("budget", budget), ("hardware", hardware)):
        if table:
            save_csv(output / f"scored_{name}.csv", table)
    if make_figures:
        import matplotlib

        matplotlib.use("Agg")
        figures.mkdir(parents=True, exist_ok=True)
        for kind in kinds:
            if any(row["kind"] == kind and row["condition"] == "p4_k30" for row in rows):
                prediction = read_arrays(output / f"predictions_{kind}.npz")
                _draw_reconstructions(kind, prediction, rows, figures / f"reconstructions_{kind}.png")
        if hardware:
            _draw_hardware(hardware, summaries, figures / "hardware_boundary.png")
    return rows, pairs, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=[*KINDS, "all"], default="all")
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--work", type=Path, default=HERE.parents[1] / ".artifacts" / HERE.name / "checkpoints_frozen")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--partial", action="store_true", help="score the checkpoint files already written")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    kinds = KINDS if args.kind == "all" else (args.kind,)
    output = args.output or (args.work.parent / "offline_partial" if args.partial else HERE / "evidence")
    figures = args.figures or (output / "figures" if args.partial else HERE / "figures")
    run(kinds, args.evidence, args.work, output, figures, partial=args.partial, make_figures=not args.no_figures)


if __name__ == "__main__":
    main()
