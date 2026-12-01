"""Check if public multistatic subspaces preserve shape before choosing a material amplitude."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter, process_time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from large_data import _atomic_json, _atomic_npz, load_offline, load_online


def indicator(basis, singular, probes, floor):
    power = np.abs(basis.conj().T @ probes) ** 2
    norm = np.sum(np.abs(probes) ** 2, axis=0)
    attenuation = 1. - floor / np.maximum(singular, floor)
    denominator = (1. - attenuation @ power / norm).clip(floor / singular[0], 1.)
    return (floor / singular[0]) / denominator


def observed_maps(band, roi):
    rows = band.mask[:, 0]
    if not np.any(rows) or not np.all(band.mask == rows[:, None]):
        raise ValueError("The support probe requires common observed receiver rows")
    Y, B, S = band.Y[rows], band.B[roi], band.S[rows][:, roi]
    U, singular, Vh = np.linalg.svd(Y, full_matrices=False)
    floor = min(singular[0], band.noise_sigma * sum(np.sqrt(Y.shape)))
    if floor <= 0:
        raise ValueError("The support probe requires a declared nonzero noise scale")
    left = indicator(U, singular, S, floor)
    right = indicator(Vh.conj().T, singular, B.conj().T, floor)
    products = (Y @ B.conj().T) * S.conj()
    bp = np.abs(products.sum(axis=0)) / (np.linalg.norm(B, axis=1) * np.linalg.norm(S, axis=0))
    maps = {}
    for label, values in (("bp", bp), ("rx", left), ("tx", right), ("both", np.sqrt(left * right))):
        maps[label] = np.zeros(roi.size, np.float64)
        maps[label][roi] = values / np.max(values)
    receipt = dict(noise_edge=float(floor), singular_values=singular.tolist(),
                   retained=int(np.count_nonzero(singular > floor)), shape=list(Y.shape))
    return maps, receipt


def support_score(values, truth):
    order = np.argsort(-values, kind="stable")
    indicator = truth[order]
    positives = int(indicator.sum())
    recovered = np.cumsum(indicator)
    admitted = np.arange(1, truth.size + 1)
    precision = recovered / admitted
    overlap = int(indicator[:positives].sum())
    sorted_values = values[order]
    attainable = np.r_[sorted_values[1:] < sorted_values[:-1], True]
    optimistic_iou = np.max((recovered / (admitted + positives - recovered))[attainable])
    auc = (rankdata(values)[truth].sum() - positives * (positives + 1) / 2) / (
        positives * (truth.size - positives))
    return dict(average_precision=float(precision[indicator].mean()), roc_auc=float(auc),
                area_matched_iou=overlap / (2*positives - overlap),
                maximum_monotone_iou=float(optimistic_iou),
                area_fraction=positives / truth.size)


def run(args):
    online = {}
    for spec in args.case:
        case, side = spec.rsplit(":", 1)
        if not case.startswith("large_development_"):
            raise ValueError("Use only independently generated development shapes")
        begin, cpu = perf_counter(), process_time()
        scan = load_online(args.data, case, int(side), low_arm="compliant")
        low, low_meta = observed_maps(scan.low, scan.roi_mask)
        high, high_meta = observed_maps(scan.high, scan.roi_mask)
        merged = {}
        for key in ("bp", "both"):
            combined = np.sqrt(low[key] * high[key])
            merged[key] = combined / np.max(combined)
        maps = dict(low=low, high=high, paired=merged)
        meta = dict(low=low_meta, high=high_meta, wall_s=perf_counter() - begin,
                    cpu_s=process_time() - cpu)
        online[case] = scan, maps, meta
        _atomic_npz(args.out / f"{case}.npz", **{
            band+"_"+key: array for band, maps_in_band in maps.items()
            for key, array in maps_in_band.items()})

    # The amplitudes below describe normalized indicators. Truth is opened for this scoring only.
    scores = {}
    panels = (("low", "bp"), ("high", "bp"), ("low", "both"), ("high", "both"), ("paired", "both"))
    figure, axes = plt.subplots(len(online), 1 + len(panels), figsize=(13., 2.3*len(online)),
                                squeeze=False, layout="constrained")
    for (case, (scan, maps, meta)), row in zip(online.items(), axes, strict=True):
        truth = load_offline(args.data, case, scan.side).material
        support = truth > .5 * np.max(truth)
        roi = scan.roi_mask
        metrics = {band: {key: support_score(arr[roi], support[roi]) for key, arr in items.items()}
                   for band, items in maps.items()}
        scores[case] = dict(metrics=metrics, truth_relative_threshold=.5, **meta)
        row[0].imshow(support.reshape(scan.side, scan.side), cmap="gray", vmin=0., vmax=1., origin="lower")
        row[0].set_title(f"{scan.scale} wavelengths\nReference support")
        for axis, (band, key) in zip(row[1:], panels, strict=True):
            image = axis.imshow(maps[band][key].reshape(scan.side, scan.side), origin="lower",
                                vmin=0., vmax=1., cmap="magma")
            label = "BP" if key == "bp" else "Both port subspaces"
            ap = metrics[band][key]["average_precision"]
            axis.set_title(f"{band.capitalize()} · {label}\nAP {ap:.2f}", fontsize=9)
        for axis in row:
            axis.set_axis_off()
        print(case, {f"{band}_{key}": round(metrics[band][key]["average_precision"], 4)
                     for band, key in panels}, flush=True)
    figure.colorbar(image, ax=axes[:, 1:].ravel().tolist(), shrink=.75, label="Normalized support indicator")
    for extension in ("png", "pdf"):
        figure.savefig(args.out/f"port_support.{extension}", dpi=260)
    plt.close(figure)
    _atomic_json(args.out/"SUPPORT_SCORES.json", scores)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True, help="development case ID and side")
    run(parser.parse_args())
