"""Offline cross-grid, structural, and local-likelihood controls after a full seal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from acquire import rotate_z
from contract import (
    ACTIVE, DEFAULT_ARTIFACTS, FIT_FREQS, FREQUENCIES, METHODS, SNRS, TARGETS,
    acquisition_times, coded, held_probe_response, load_states, take_upper,
)
from physics import Fixture
from reconstruct import regularizer
from score import THRESHOLDS, rms, verified_predictions, write_csv


def support_floor(fine, estimate, threshold):
    n = estimate.shape[0]
    truth = fine >= threshold
    grid = estimate >= threshold
    true_count = truth.reshape(n, 2, n, 2, n, 2).sum(axis=(1, 3, 5))
    def counts(mask):
        overlap = np.sum(mask * true_count)
        union = truth.sum() + 8 * mask.sum() - overlap
        return overlap, union
    i, u = counts(grid)
    change_volume = np.where(grid, -8, 8)
    change_intersection = np.where(grid, -true_count, true_count)
    next_iou = (i + change_intersection) / (u + change_volume - change_intersection)
    return float(i/u), float(np.max(np.abs(next_iou - i/u)))


def best_coarse_iou(fine, threshold):
    """An exact upper bound when each inverse cell has one label for eight fine cells."""
    n = fine.shape[0] // 2
    occupancy = (fine >= threshold).reshape(n, 2, n, 2, n, 2).sum(axis=(1, 3, 5))
    intersections = np.cumsum(np.sort(occupancy.ravel())[::-1])
    candidates = intersections / (occupancy.sum() + 8 * np.arange(1, n**3 + 1) - intersections)
    return float(candidates.max())


def physical_floor(root, target):
    with np.load(root / "legal" / "design.npz") as design:
        codes, gamma, n = design["codes"], design["gamma"], int(design["n"])
    with np.load(root / "vault" / f"{target}.npz") as z:
        truth = dict(z)
    nf, rows, masks, fine = len(FIT_FREQS), [], [], truth["x_fine"]
    projection = truth["x_projected"]
    lifted = projection.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    fine_material_floor = float(np.linalg.norm((fine - lifted).ravel()) / np.linalg.norm(fine.ravel()))
    for threshold in THRESHOLDS:
        iou, sensitivity = support_floor(fine, projection, threshold)
        masks.append({"target": target, "threshold": threshold, "projection_fine_iou": iou,
                      "exact_best_representable_iou": best_coarse_iou(fine, threshold),
                      "fine_relative_l2_representation_floor": fine_material_floor,
                      "coarse_single_voxel_max_iou_shift_at_projection": sensitivity})
    for fi, f in enumerate(FREQUENCIES):
        model = Fixture(n, f, held=True)
        s, _, _, residual = model.evaluate(projection.ravel())
        blank, ds, _, _ = model.evaluate(np.zeros(n**3), jac=True)
        born = blank + np.tensordot(ds, projection.ravel(), axes=(-1, 0))
        reference, actual_gamma = truth["fine_s"][fi], load_states(codes, f, truth["tolerance"])
        if fi < nf:
            fixtures = dict.fromkeys(("training", "h1", "ideal_train", "fixed_train"),
                                     (gamma[fi], actual_gamma))
        else:
            fixtures = {"h2": (gamma[fi], actual_gamma)}
        for view, (nom, actual) in fixtures.items():
            if view == "h1":
                response = held_probe_response
            elif view == "ideal_train":
                response = lambda v, g: take_upper(v[:16, :16])
            elif view == "fixed_train":
                response = lambda v, g: take_upper(v[np.ix_(ACTIVE, ACTIVE)])
            else:
                response = lambda v, g: take_upper(coded(v[:16, :16], g))
            coarse, first_order = response(s, nom), response(born, nom)
            fine_nominal, fine_actual = response(reference, nom), response(reference, actual)
            blank_actual, blank_nominal = response(blank, actual), response(blank, nom)
            magnitude = max(rms(fine_actual - blank_actual), 1e-30)
            for snr in SNRS:
                mode = {"ideal_train": "ideal", "fixed_train": "fixed"}.get(view, "coded")
                sigma = np.sqrt(2) * acquisition_times(snr)[mode]["thermal_sigma"]
                proj = rms(coarse - fine_actual)
                rows.append({
                    "target": target, "view": view, "frequency_ghz": f, "snr_db": snr,
                    "material_signal_sigma": magnitude/sigma,
                    "material_signal_snr_db": float(20*np.log10(magnitude/sigma)),
                    "projected_truth_relative_wave_error": proj/magnitude,
                    "projected_truth_noise_units": proj/sigma,
                    "grid_only_relative_wave_error": rms(coarse-fine_nominal)/magnitude,
                    "switch_only_relative_wave_error": rms(fine_nominal-fine_actual)/magnitude,
                    "born_vs_nonlinear_over_coarse_material_signal": (
                        rms(first_order-coarse)/max(rms(coarse-blank_nominal), 1e-30)),
                    "original_vie_residual": residual,
                })
    return rows, masks


def structures(predictions, root, snrs=SNRS):
    results = []
    for target in TARGETS:
        with np.load(root / "vault" / f"{target}.npz") as v:
            fine, projected = v["x_fine"], v["x_projected"]
        n = len(fine)
        unit = (np.arange(n) + .5 - n/2) * 1.25/n
        p = np.stack(np.meshgrid(unit, unit, unit, indexing="ij"), -1)
        high_cut = 2.95
        core = fine > 3.9
        jacket = (1.42 <= fine) & (fine < 1.55)
        q = rotate_z(p - [-.013, .021, -.017], .17)
        hollow = np.all(abs(q) < [.245, .240, .263], axis=-1)
        q2 = rotate_z(p - [-.024, .021, -.025], .31)
        bubble = np.sum(((q2 - [.101, -.034, .032])/[.154,.181,.133])**2, axis=-1) < 1
        fine_labels, count = label(fine >= .30)
        fine_component_sizes = np.bincount(fine_labels.ravel())[1:]
        ref_components = int(np.sum(fine_component_sizes >= 8))
        items = [("fine_truth", np.empty(0), fine, "", "reference"),
                 ("projected_truth", projected, projected.repeat(2,0).repeat(2,1).repeat(2,2), "", "reference")]
        for snr, method in product(snrs, METHODS):
            with np.load(predictions[target, snr, method]) as saved:
                for i, budget in enumerate(("fast", "full")):
                    x = saved["x"][i]
                    items.append((method, x, x.repeat(2, 0).repeat(2, 1).repeat(2, 2), snr, budget))
        for method, x, estimate, snr, budget in items:
            components, _ = label(estimate >= .30)
            sizes = np.bincount(components.ravel())[1:]
            areas = np.sort(sizes[sizes >= 8])[::-1][:6]
            row = {"target": target, "method": method, "snr_db": snr, "budget": budget,
                   "components_min_one_coarse_voxel": int(sum(sizes >= 8)),
                   "reference_components": ref_components,
                   "largest_six_component_voxels": ";".join(map(str, areas)),
                   "peak_contrast": float(np.max(estimate))}
            if x.size:
                row["single_coarse_voxel_max_iou_shift"] = support_floor(fine, x, .30)[1]
            if target == "eccentric_core_shell":
                high = estimate >= high_cut
                row.update(core_mean_contrast=float(estimate[core].mean()),
                           shell_mean_contrast=float(estimate[jacket].mean()),
                           core_high_volume_ratio=float(high.sum()/max(core.sum(), 1)),
                           core_high_iou=float((high & core).sum()/max((high | core).sum(), 1)))
            elif target == "hollow_cube":
                row.update(void_mean_contrast=float(estimate[hollow].mean()),
                           void_false_fill_fraction=float(np.mean(estimate[hollow] >= .30)))
            elif target == "graded_shell":
                row.update(void_mean_contrast=float(estimate[bubble].mean()),
                           void_false_fill_fraction=float(np.mean(estimate[bubble] >= .30)))
            results.append(row)
    return results


def likelihood(predictions, root, snrs=SNRS):
    with np.load(root / "legal" / "design.npz") as design:
        gamma, n = design["gamma"], int(design["n"])
    reg = regularizer(n)
    rows = []
    for target, snr in product(TARGETS, snrs):
        with np.load(root / "legal" / f"{target}.npz") as obs:
            data = obs[f"coded_{snr}"]
            sigma = float(obs[f"coded_sigma_{snr}"])
        with np.load(root / "stage1" / f"{target}_{snr}_passive.npz") as stage:
            hat = stage["scattering"]
        for method in ("pm_one_stage", "vvna_passive_cov"):
            with np.load(predictions[target, snr, method]) as trial:
                scat, recon = trial["s_fit"], trial["x"]
            for bi, budget in enumerate(("fast", "full")):
                for fi, f in enumerate(FIT_FREQS):
                    y0, jac = coded(hat[fi], gamma[fi], derivative=True)
                    r = take_upper(y0 - data[fi])/sigma
                    upper = np.triu_indices(16)
                    first = jac @ (scat[bi, fi] - hat[fi])[upper] / sigma
                    r_end = take_upper(coded(scat[bi, fi], gamma[fi]) - data[fi])/sigma
                    center = float(np.vdot(first, first).real)
                    score = float(2*np.vdot(r, first).real)
                    exact = float((np.vdot(r_end, r_end) - np.vdot(r, r)).real)
                    delta = reg @ recon[bi].ravel()
                    rows.append({"target": target, "snr_db": snr, "method": method, "budget": budget,
                                 "frequency_ghz": f, "centered_fisher_increment": center,
                                 "linear_score_term": score, "exact_raw_sse_increment": exact,
                                 "remainder_after_linearized_residual": exact-center-score,
                                 "exact_raw_sse": float(np.vdot(r_end, r_end).real),
                                 "material_penalty_sse": float(delta @ delta)})
    return rows


def gauge_diagnostics(root, snrs=SNRS):
    """Compare the legal blank-selected chart to the best offline sign orbit."""
    i, j = np.triu_indices(16)
    hidden = np.setdiff1d(np.arange(16), ACTIVE)
    signs = np.ones((2**len(hidden), 16))
    bits = (np.arange(len(signs))[:, None] >> np.arange(len(hidden))) & 1
    signs[:, hidden] = 1 - 2*bits
    products = signs[:, i] * signs[:, j]
    multiplicity = np.where(i == j, 1., 2.)
    rows = []
    for target, snr, method in product(TARGETS, snrs, ("free", "passive")):
        with np.load(root / "vault" / f"{target}.npz") as truth:
            exact = truth["fine_s"][:len(FIT_FREQS), :16, :16]
        with np.load(root / "stage1" / f"{target}_{snr}_{method}.npz") as stage:
            for frequency, estimated, reference in zip(FIT_FREQS, stage["scattering"], exact):
                dot = multiplicity * (estimated[i, j] * reference[i, j].conj()).real
                distances = products @ dot
                best = int(np.argmax(distances))
                aligned = signs[best, :, None] * estimated * signs[best, None, :]
                scale = np.linalg.norm(reference)
                rows.append({"target": target, "snr_db": snr, "network_stage": method,
                             "frequency_ghz": frequency, "legal_chart_full_s_rel_l2":
                                 float(np.linalg.norm(estimated - reference) / scale),
                             "oracle_sign_orbit_full_s_rel_l2":
                                 float(np.linalg.norm(aligned - reference) / scale),
                             "offline_oracle_changed_ports":
                                 " ".join(map(str, np.flatnonzero(signs[best] < 0)))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("evidence"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--snrs", nargs="+", type=int, choices=SNRS, default=SNRS)
    args = parser.parse_args()
    predictions = verified_predictions(args.artifacts, snrs=args.snrs)
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(physical_floor, args.artifacts, target) for target in TARGETS]
        records = [future.result() for future in futures]
    write_csv(args.output / "grid_floor.csv", [v for r, _ in records for v in r])
    write_csv(args.output / "grid_iou_floor.csv", [v for _, r in records for v in r])
    write_csv(args.output / "structure_audit.csv", structures(predictions, args.artifacts, args.snrs))
    write_csv(args.output / "common_objectives.csv", likelihood(predictions, args.artifacts, args.snrs))
    write_csv(args.output / "stage_gauge_oracle.csv", gauge_diagnostics(args.artifacts, args.snrs))
    print(f"scored grid, shape and likelihood controls on {len(records)} objects")


if __name__ == "__main__":
    main()
