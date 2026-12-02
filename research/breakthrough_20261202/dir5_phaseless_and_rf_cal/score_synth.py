"""Seal synthetic predictions before opening truth and independently score dense TM."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from common_dir5 import HERE, limit_threads, relerr, save_npz, write_csv, write_json

limit_threads()

import numpy as np
from scipy.linalg import solve

NATIVE = ("phaseless_csi", "phaseless_dbim", "phaseless_hard_cie", "phaseless_som",
          "phaseless_soft_cie", "phaseless_soft_cie_amplitude")
SYNTH_ARMS = {"total": NATIVE, "scattered": NATIVE, "coherent": ("coherent_dbim",),
              "reference_total": ("reference_dbim",), "reference_scattered": ("reference_dbim",),
              "reference2_total": ("reference2_dbim",), "reference2_scattered": ("reference2_dbim",)}
MAT_SCORES = ("l2", "inside_l2", "background_l2", "iou", "material_peak", "inside_amplitude_ratio")
RECEIVE_SCORES = ("complex", "amplitude", "power", "phase_rmse_deg", "phase_coverage")


def dense_current(material, incident, kernel):
    """Independently solve the total-field form on nonzero material support."""
    side = material.shape[0]
    contrast = material.ravel()
    selected = np.flatnonzero(contrast)
    x = contrast[selected]
    y, ix = np.divmod(selected, side)
    green = kernel[y[:, None] - y + side - 1, ix[:, None] - ix + side - 1]
    rhs = incident[selected]
    if len(x):
        system = np.eye(len(x), dtype=complex) - green * x
        efield = solve(system, rhs, check_finite=False, assume_a="gen")
        currents = x[:, None] * efield
        residual = relerr(efield - green @ currents, rhs)
    else:
        efield = rhs.copy()
        currents = rhs.copy()
        residual = 0.0
    return selected, efield, currents, residual


def material_metrics(predicted, true):
    support = true > 0
    norm = max(np.linalg.norm(true), 1e-30)
    error = predicted - true
    threshold = true.max() / 2
    mask, true_mask = predicted >= threshold, true >= threshold
    return dict(l2=float(np.linalg.norm(error) / norm),
                inside_l2=float(np.linalg.norm(error[support]) / norm),
                background_l2=float(np.linalg.norm(error[~support]) / norm),
                iou=float(np.count_nonzero(mask & true_mask) / np.count_nonzero(mask | true_mask)),
                material_peak=float(predicted.max()),
                inside_amplitude_ratio=float(np.vdot(predicted[support], true[support]).real / norm**2))


def field_metrics(predicted, true, prefix):
    floor = .01 * abs(true).max()
    energetic = abs(true) > floor
    defined = energetic & (abs(predicted) > floor)
    phase = np.angle(predicted[defined] * true[defined].conj())
    weights = abs(true[defined]) ** 2
    rmse = np.sqrt(np.average(phase ** 2, weights=weights)) * 180 / np.pi if np.any(weights) else None
    return {f"{prefix}_{name}": val for name, val in zip(RECEIVE_SCORES, (
        relerr(predicted, true), relerr(abs(predicted), abs(true)),
        relerr(abs(predicted)**2, abs(true)**2), float(rmse) if rmse is not None else None,
        float(np.count_nonzero(defined) / max(1, np.count_nonzero(energetic))),
    ), strict=True)}


def seal(root, online):
    manifest = json.loads((root / "SYNTH_MANIFEST.json").read_text())
    expected, missing = [], []
    for info in manifest["observations"]:
        case = info["case"]
        for mode, arms in SYNTH_ARMS.items():
            for arm in arms:
                target = online / f"synthetic_{mode}" / case / f"{arm}.npz"
                receipt = target.with_suffix(".json")
                if not target.is_file() or not receipt.is_file():
                    missing.append(str(target))
                    continue
                with np.load(target, allow_pickle=False) as f:
                    chi = f["chi"]
                    if chi.shape != (32, 32) or not np.isfinite(chi).all() or chi.min() < 0 or chi.max() > 20:
                        raise ValueError(f"Invalid sealed material {target}")
                    if f["f0_scattered"].shape != (info["tx_fit"], info["rx_fit"]):
                        raise ValueError(f"Invalid fit layout in {target}")
                r = json.loads(receipt.read_text())
                if r["max_original_equation_relative_residual"] > 1e-8:
                    raise ValueError(f"Unqualified original field {receipt}")
                expected.append(dict(mode=mode, group=info["group"], case=case, arm=arm,
                                     path=str(target.relative_to(root)), receipt=str(receipt.relative_to(root)),
                                     selected_iteration=r["selection"]["iteration"],
                                     selected_cpu=r["selection"]["cpu_seconds"],
                                     stop=r["stop"]))
    if missing:
        raise RuntimeError(f"Synthetic freeze incomplete: {len(missing)} missing, first {missing[:4]}")
    write_json(root / "SYNTH_PREDICTION_SEAL.json", dict(count=len(expected), dtype="float64/complex128",
                                                      predictions=expected))
    return expected


def score_one(job):
    root, spec = job
    predict = root / spec["path"]
    case = spec["case"]
    with np.load(predict, allow_pickle=False) as data:
        chi = data["chi"]
        train_replay = data["f0_scattered"]
    r = json.loads((root / spec["receipt"]).read_text())
    with np.load(root / "offline_synth" / f"{case}.npz", allow_pickle=False) as src:
        selected, _, currents, residual = dense_current(chi, src["incident"], src["kernel"])
        pred_scattered = src["ports"][:, selected] @ currents
        scatter, observed, incoming = src["scatter_clean"], src["scatter_observed"], src["e_rx"]
        fit = np.ix_(src["rx_train"], src["tx_train"])
        fit_defect = relerr(pred_scattered[fit].T, train_replay)
        if residual > 1e-10 or fit_defect > 2e-10:
            raise ValueError(f"{predict}: direct independent state {residual} replay {fit_defect}")
        materials = material_metrics(chi, src["material"])
        total = pred_scattered + incoming
        scores = dict(fitting_scattered_complex=relerr(pred_scattered[fit], scatter[fit]),
                      fitting_scattered_power=relerr(abs(pred_scattered[fit])**2, abs(observed[fit])**2),
                      fitting_total_power=relerr(abs(total[fit])**2, abs((observed + incoming)[fit])**2))
        held = {split: src[f"{split}_holdout"] for split in ("source", "receiver")}
        for split, mask in held.items():
            scores.update(field_metrics(pred_scattered[mask], scatter[mask], f"{split}_scatter"))
            scores.update(field_metrics(total[mask], (scatter + incoming)[mask], f"{split}_total"))
            scores[f"{split}_channels"] = int(mask.sum())
            scores[f"{split}_zero_total_complex"] = relerr(incoming[mask], (scatter + incoming)[mask])
        save_npz(root / "synthetic_results/heldout" / spec["mode"] / case / f"{spec['arm']}.npz",
                 scattering=pred_scattered, total=total, **held)
    return dict(spec, **materials, **scores, independent_state_residual=residual,
                fit_prediction_defect=fit_defect, total_cpu_s=r["runner_cpu_seconds"],
                total_wall_s=r["runner_wall_seconds"], objective=r["selection"]["selection_objective"],
                original_online_residual=r["max_original_equation_relative_residual"],
                **{f"count_{key}": value for key, value in r["counts"].items()})


def grouped(rows):
    keys = list(MAT_SCORES) + [f"{split}_{family}_{axis}" for split in ("source", "receiver")
                              for family in ("scatter", "total") for axis in RECEIVE_SCORES]
    keys += ["total_cpu_s", "total_wall_s", "selected_cpu", "selected_iteration",
             "count_fft_transforms", "count_lu_factorizations", "fitting_total_power",
             "fitting_scattered_power"]
    output = []
    for group in ("austria", "fresh16"):
        for mode, arms in SYNTH_ARMS.items():
            for arm in arms:
                subset = [r for r in rows if (r["group"], r["mode"], r["arm"]) == (group, mode, arm)]
                columns = {key: [r[key] for r in subset if r.get(key) is not None] for key in keys}
                loss = {key: float(np.median(column)) if column else None for key, column in columns.items()}
                output.append(dict(group=group, mode=mode, arm=arm, n=len(subset), **loss,
                                   stop_counts=dict(Counter(r["stop"] for r in subset))))
    return output


def paired(rows):
    from scipy.stats import binomtest

    refarm = "phaseless_soft_cie"
    pairs = []
    for group in ("austria", "fresh16"):
        for mode in ("total", "scattered"):
            base = {r["case"]: r for r in rows if (r["group"], r["mode"], r["arm"]) == (group, mode, refarm)}
            for competitor in (arm for arm in NATIVE if arm != refarm):
                other = {r["case"]: r for r in rows if (r["group"], r["mode"], r["arm"]) == (group, mode, competitor)}
                for key in ("l2", "inside_l2", "source_scatter_complex", "receiver_scatter_complex"):
                    gaps = np.array([base[case][key] - other[case][key] for case in base])
                    wins = int(np.count_nonzero(gaps < -1e-10))
                    defeats = int(np.count_nonzero(gaps > 1e-10))
                    p = (float(binomtest(wins, wins + defeats, .5, alternative="greater").pvalue)
                         if group == "fresh16" and wins + defeats else None)
                    pairs.append(dict(group=group, mode=mode, tested=refarm, competitor=competitor,
                                      metric=key, median_tested_minus_other=float(np.median(gaps)),
                                      wins=wins, defeats=defeats, ties=len(gaps)-wins-defeats,
                                      descriptive_sign_p=p))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--online", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    rows = seal(args.root, args.online or args.root / "5a_online")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = list(pool.map(score_one, ((args.root, row) for row in rows)))
    dest = args.root / "synthetic_results"
    write_csv(dest / "scores.csv", scores)
    write_csv(dest / "summary.csv", grouped(scores))
    write_csv(dest / "paired_soft_vs_baselines.csv", paired(scores))
    write_json(dest / "verification.json", dict(
        independently_replayed=len(scores), maximum_fit_relative_defect=max(row["fit_prediction_defect"] for row in scores),
        max_state_relative_residual=max(row["independent_state_residual"] for row in scores),
        independent_materials=16, historical_templates=1, tool="separate dense total-field active-support LU",
    ))


if __name__ == "__main__":
    main()
