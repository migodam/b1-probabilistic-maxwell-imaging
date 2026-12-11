"""Evaluate sealed 3-D predictions against offline reference volumes and raw waves."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from contract import BUDGETS, DEFAULT_ARTIFACTS, FIT_FREQS, METHODS, PORT_COUNT, SNRS, TARGETS


ARMS = METHODS
THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
PRIMARY_THRESHOLD = 0.30
FIGURE_SNR = 70
HERE = Path(__file__).resolve().parent


def verified_predictions(artifact_dir, targets=TARGETS, snrs=SNRS):
    receipt_path = artifact_dir / "sealed_predictions.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("complete") is not True or not isinstance(receipt.get("files"), list):
        raise ValueError(f"A complete prediction seal is required: {receipt_path}")
    listed = set(receipt["files"])
    expected = {
        (target, snr, arm): f"predictions/{target}_{snr}_{arm}.npz"
        for target, snr, arm in product(targets, snrs, ARMS)
    }
    missing = set(expected.values()) - listed
    if missing:
        raise ValueError(f"Prediction seal omits {len(missing)} expected files: {sorted(missing)}")
    paths = {key: artifact_dir / item for key, item in expected.items()}
    absent = [str(path) for path in paths.values() if not path.is_file()]
    if absent:
        raise FileNotFoundError(f"Sealed prediction files are absent: {absent}")
    return paths


def rel_l2(estimate, reference):
    size = np.linalg.norm(reference.ravel())
    return float(np.linalg.norm((estimate - reference).ravel()) / size) if size else np.nan


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def rms(values):
    return float(np.linalg.norm(values.ravel()) / np.sqrt(values.size)) if values.size else np.nan


def material_reference(projected, fine):
    coarse = projected.shape
    if projected.ndim != 3 or fine.ndim != 3 or not np.isfinite(fine).all() or not np.isfinite(projected).all():
        raise ValueError("Expected finite 3-D fine and projected reference materials")
    factors = tuple(f // c for f, c in zip(fine.shape, coarse))
    if any(factor < 1 or c * factor != f for c, f, factor in zip(coarse, fine.shape, factors)):
        raise ValueError(f"The fine grid {fine.shape} does not tile the inverse grid {coarse}")
    tile_shape = tuple(size for pair in zip(coarse, factors) for size in pair)
    fine_occupancy = (fine > 0).reshape(tile_shape)
    interior = fine_occupancy.all(axis=(1, 3, 5))
    background = ~fine_occupancy.any(axis=(1, 3, 5))
    return factors, interior, background


def material_metrics(estimate, projected, fine, reference):
    if estimate.shape != projected.shape or not np.isrealobj(estimate):
        raise ValueError(f"Expected real material array of shape {projected.shape}, found {estimate.shape}")
    if not np.isfinite(estimate).all():
        raise ValueError("A saved reconstruction contains non-finite contrast")
    factors, interior, background = reference
    fine_estimate = estimate
    for axis, factor in enumerate(factors):
        fine_estimate = fine_estimate.repeat(factor, axis=axis)

    support = ~background
    result = {
        "rel_l2": rel_l2(estimate, projected),
        "fine_rel_l2": rel_l2(fine_estimate, fine),
        "target_interior_rel_l2": rel_l2(estimate[interior], projected[interior]),
        "target_support_rel_l2": rel_l2(estimate[support], projected[support]),
        "background_rms": rms(estimate[background] - projected[background]),
        "interior_voxels": int(interior.sum()),
        "background_voxels": int(background.sum()),
    }
    for threshold in THRESHOLDS:
        index = f"{round(100 * threshold):02d}"
        reference_support = fine >= threshold
        recovered_support = fine_estimate >= threshold
        result[f"iou_{index}"] = ratio(
            np.count_nonzero(reference_support & recovered_support),
            np.count_nonzero(reference_support | recovered_support),
        )
        result[f"volume_ratio_{index}"] = ratio(recovered_support.sum(), reference_support.sum())
    result["volume_ratio"] = result[f"volume_ratio_{round(100 * PRIMARY_THRESHOLD):02d}"]
    return result


def upper_triangle(values):
    if values.ndim < 2 or values.shape[-2] != values.shape[-1]:
        raise ValueError(f"Expected square H2 matrices, found {values.shape}")
    row, column = np.triu_indices(values.shape[-1])
    return values[..., row, column]


def wave_metrics(group, estimate, measured, clean, blank, sigma_real):
    if len({array.shape for array in (estimate, measured, clean, blank)}) != 1:
        raise ValueError(f"{group}: prediction, measured, clean and blank wave shapes differ")
    if group == "h2":
        estimate, measured, clean, blank = map(upper_triangle, (estimate, measured, clean, blank))
    if not all(np.isfinite(array).all() for array in (estimate, measured, clean, blank)):
        raise ValueError(f"{group}: expected finite held-out waves")
    if not np.isfinite(sigma_real) or sigma_real <= 0:
        raise ValueError(f"{group}: expected positive finite noise scale")
    sigma_complex = np.sqrt(2) * sigma_real
    return {
        f"{group}_sigma": rms(estimate - measured) / sigma_complex,
        f"{group}_clean_sigma": rms(estimate - clean) / sigma_complex,
        f"{group}_blank_sigma": rms(blank - measured) / sigma_complex,
        f"{group}_noise_realization_sigma": rms(measured - clean) / sigma_complex,
        f"{group}_contrast_relative": rel_l2(estimate - blank, measured - blank),
        f"{group}_clean_contrast_relative": rel_l2(estimate - blank, clean - blank),
        f"{group}_count": estimate.size,
        f"{group}_sigma_real_component": sigma_real,
    }


def budget_item(prediction, name, budget_index):
    series = prediction[name]
    if series.ndim == 0 or series.shape[0] != len(BUDGETS):
        raise ValueError(f"{name}: expected a leading fast/full axis, found {series.shape}")
    return series[budget_index]


def optional_diagnostics(prediction, budget_index):
    prefixes = ("training_", "fit_", "fitted_", "raw_", "network_", "cov_", "cv_", "stage_", "sparam_",
                "cpu_", "compute_", "optimizer_", "audit_", "hold_", "inversion_", "prediction_", "stage1_",
                "mps_", "solve_", "extension_")
    names = {"train_coded_wave_sigma", "charged_seconds", "fixture_shared_setup_seconds", "total_mvp",
             "acquisition_seconds", "solve_state_residual_max", "solver_status", "optimality",
             "stopping_optimality", "continuation_accepted", "final_eval", "nfev", "batch_mvp", "device"}
    result = {}
    for field in prediction.files:
        if field == "training_wave_sigma" or (field not in names and not field.startswith(prefixes)):
            continue
        values = prediction[field]
        if values.shape == (len(BUDGETS),):
            value = values[budget_index]
        elif values.ndim == 0:
            value = values
        else:
            continue
        if value.dtype.kind in "biufUS":
            result[field] = value.item()
    return result


def score(predictions, artifact_dir, targets=TARGETS, snrs=SNRS):
    rows = []
    materials = {}
    for target in targets:
        with np.load(artifact_dir / "vault" / f"{target}.npz", allow_pickle=False) as truth:
            fine = truth["x_fine"]
            projected = truth["x_projected"]
            reference = material_reference(projected, fine)
            clean_s = (upper_triangle(truth["fine_s"][:len(FIT_FREQS), :PORT_COUNT, :PORT_COUNT])
                       if "fine_s" in truth else None)
            materials[target] = {"truth": fine}
            for snr, arm in product(snrs, ARMS):
                with np.load(predictions[target, snr, arm], allow_pickle=False) as prediction:
                    for budget_index, budget in enumerate(BUDGETS):
                        estimate = budget_item(prediction, "x", budget_index)
                        row = {"target": target, "snr_db": snr, "method": arm, "budget": budget}
                        row.update(material_metrics(estimate, projected, fine, reference))
                        for group in ("h1", "h2"):
                            row.update(wave_metrics(
                                group, budget_item(prediction, group, budget_index), truth[f"{group}_{snr}"],
                                truth[f"{group}_clean"], truth[f"{group}_blank"],
                                float(truth[f"{group}_sigma_{snr}"].item()),
                            ))
                        for name in ("seconds", "iterations", "stop", "mvp", "objective", "training_wave_sigma"):
                            row[name] = budget_item(prediction, name, budget_index).item()
                        if clean_s is not None and "s_fit" in prediction:
                            estimate_s = upper_triangle(budget_item(prediction, "s_fit", budget_index))
                            row["fitted_s_rel_l2"] = rel_l2(estimate_s, clean_s)
                        row.update(optional_diagnostics(prediction, budget_index))
                        rows.append(row)
                        if snr == FIGURE_SNR and budget == "full":
                            materials[target][arm] = estimate
    return rows, materials


def stage_diagnostics(artifact_dir):
    """Audit the fitted network and its raw residual before the second stage."""
    stage_dir = artifact_dir / "stage1"
    if not stage_dir.is_dir():
        return []
    rows = []
    with np.load(artifact_dir / "legal" / "design.npz", allow_pickle=False) as design:
        blank = upper_triangle(design["background_s"])
    for target in TARGETS:
        with np.load(artifact_dir / "vault" / f"{target}.npz", allow_pickle=False) as truth:
            clean = upper_triangle(truth["fine_s"][:len(FIT_FREQS), :PORT_COUNT, :PORT_COUNT])
            coded_clean = truth["coded_clean"]
        for snr, (short, arm) in product(SNRS, (("free", "vvna_free_unweighted"), ("passive", "vvna_passive_cov"))):
            prefix = stage_dir / f"{target}_{snr}_{short}"
            if not prefix.with_suffix(".npz").is_file() or not prefix.with_suffix(".json").is_file():
                continue
            phases = json.loads(prefix.with_suffix(".json").read_text())
            with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as fitted:
                estimate = upper_triangle(fitted["scattering"])
            for i, frequency in enumerate(FIT_FREQS):
                phase = phases["frequencies"][i]
                count = upper_triangle(coded_clean[i]).size
                rows.append({
                    "target": target, "snr_db": snr, "method": arm, "frequency_ghz": frequency,
                    "s_rel_l2": rel_l2(estimate[i], clean[i]),
                    "s_coarse_empty_referenced_rel_l2": rel_l2(estimate[i] - blank[i], clean[i] - blank[i]),
                    "raw_training_sigma": np.sqrt(phase["data_sse"] / (2 * count)),
                    "raw_complex_sample_count": count,
                    "blank_ridge": phase["lambda"], "s_spectral_norm": phase["sigma_max"],
                    "network_rank": phase["rank"], "network_evaluations": phase["nfev"],
                    "network_seconds": phase["seconds"], "network_cpu_seconds": phase["cpu_seconds"],
                    "network_stop": phase["stop"], "network_success": phase["success"],
                    "cv_object_wall_seconds_allocated": phases["cv_wall_s_allocated"],
                    "gauge_wave_relative_error": phase["gauge_wave_relative_error"],
                })
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--snrs", nargs="+", type=int, choices=SNRS, default=SNRS)
    args = parser.parse_args()

    predictions = verified_predictions(args.artifacts, snrs=args.snrs)
    rows, materials = score(predictions, args.artifacts, snrs=args.snrs)
    evidence_dir = args.output / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    write_csv(evidence_dir / "highres_3d_scores.csv", rows)
    print(f"Scored {len(rows)} paired condition rows from {len(materials)} reference materials", flush=True)
    network_rows = stage_diagnostics(args.artifacts)
    if network_rows:
        write_csv(evidence_dir / "highres_3d_network_stage.csv", network_rows)
        print(f"Audited {len(network_rows)} Virtual VNA network-stage fits", flush=True)

    if tuple(args.snrs) == SNRS:
        from figures import render
        render(args.output / "figures", materials, rows)
    elif FIGURE_SNR in args.snrs:
        from figures import slices_grid, isosurfaces

        destination = args.output / "figures"
        destination.mkdir(parents=True, exist_ok=True)
        slices_grid(destination, materials)
        isosurfaces(destination, materials)


if __name__ == "__main__":
    main()
