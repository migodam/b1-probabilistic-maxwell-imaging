"""Compute exact noise-whitened, real Jacobian spectra at frozen truth states."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import linalg

from design import (AMPLITUDE, FREQ, NAMES, SCALE_X, TAU, TRAIN_R, TRAIN_S,
                    ImageBasis, make_waves, material, material_columns, observation_id,
                    pole, spectrum_cases)
from observe import write_json


PRIMARY = "equal_tau_split_sigma"
IMAGE_NAMES = ("closed_shell", "open_cavity")
PARAMETERS = ("epsilon_infty", "delta_eps", "sigma")


def complex_columns(matrix):
    """Real representation with column order (Re chi, Im chi)."""
    re, im = matrix.real, matrix.imag
    return np.block([[re, -im], [im, re]])


def real_rows(matrix):
    return np.concatenate((matrix.real, matrix.imag), axis=0)


def record_spectrum(values, shape):
    shape = tuple(map(int, shape))
    tolerance = np.finfo(float).eps * max(shape) * values[0]
    rank = int(np.count_nonzero(values > tolerance))
    return {"shape": list(shape), "singular_values": values.tolist(),
            "rank": rank, "rank_tolerance": float(tolerance),
            "right_null_dimension": shape[1] - rank}


def spectrum(matrix):
    return record_spectrum(linalg.svdvals(matrix, check_finite=False), matrix.shape)


def assert_restriction(shared, free):
    # A restriction through an isometry cannot raise any ordered singular value.
    left = np.asarray(shared["singular_values"])
    right = np.asarray(free["singular_values"][:len(left)])
    np.testing.assert_array_less(left, right + max(1., right[0]) * 1e-10)


def spectral_law(tau):
    """Map scaled coordinates (eps_inf, Delta eps, sigma) to complex chi."""
    base = np.stack([material_columns(f, "debye") for f in FREQ])
    base[:, 1] = SCALE_X["debye"][1] * pole(FREQ, tau)
    return base


def normalize_law(law):
    nparam = law.shape[1]
    columns = real_rows(law)
    _, upper = linalg.qr(columns, mode="economic", check_finite=False)
    transform = linalg.solve_triangular(upper, np.eye(nparam), check_finite=False)
    normalized = law @ transform
    normalized_real = real_rows(normalized)
    np.testing.assert_allclose(normalized_real.T @ normalized_real,
                               np.eye(nparam), atol=2e-14)
    return normalized


def chained(tangents, laws):
    """Stack frequencies, with columns ordered by region then material parameter."""
    return np.vstack([
        real_rows(np.hstack([matrix[:, j, None] * law[i][None, :]
                             for j, law in enumerate(laws)]))
        for i, matrix in enumerate(tangents)
    ])


def component_summary(tangents, laws):
    blocks = [complex_columns(matrix) for matrix in tangents]
    singles = [spectrum(block) for block in blocks]
    values = np.sort(np.concatenate([entry["singular_values"] for entry in singles]))[::-1]
    free = record_spectrum(values, np.sum([block.shape for block in blocks], axis=0))
    orthogonal = [normalize_law(law) for law in laws]
    shared = spectrum(chained(tangents, orthogonal))
    assert_restriction(shared, free)
    return {"independent_across_band": free, "single_frequency": singles,
            "shared_physically_scaled": spectrum(chained(tangents, laws)),
            "shared_same_chi_norm": shared}


def orthogonal_residual(matrix, value):
    u, singular_values, _ = linalg.svd(matrix, full_matrices=False, check_finite=False)
    tolerance = np.finfo(float).eps * max(matrix.shape) * singular_values[0]
    rank = int(np.count_nonzero(singular_values > tolerance))
    u = u[:, :rank]
    return value - u @ (u.T @ value), rank


def target_metric(projected, unprojected, nuisance_rank=None):
    white_norm = linalg.norm(projected)
    original_norm = linalg.norm(unprojected)
    return {"white_norm": float(white_norm), "white_rms_per_real_channel": float(
                white_norm / np.sqrt(projected.size)),
            "retained_ratio": float(white_norm / original_norm) if original_norm else None,
            "n_real_channels": int(projected.size), "nuisance_rank": nuisance_rank}


def conditional_metric(nuisance, target):
    residual, rank = orthogonal_residual(nuisance, target)
    return target_metric(residual, target, rank)


def targets_summary(tangents, laws, alternate_strong_law):
    strong, weak = laws
    strong_shared = chained(tangents[:, :, :1], [strong])
    alternate_strong = chained(tangents[:, :, :1], [alternate_strong_law])
    strong_free_blocks = [complex_columns(matrix[:, :1]) for matrix in tangents]
    n_datum_per_band = tangents.shape[1]

    # The anchored Delta eps target holds Re chi at 0.5 GHz fixed. Both other
    # weak directions are identical to the fixed-eps_inf case, up to their span.
    delta_eps_anchored = weak[:, 1] - np.real(weak[0, 1])
    weak_targets = dict(zip(PARAMETERS, weak.T, strict=True))
    weak_targets["delta_eps_anchored"] = delta_eps_anchored
    result = {}
    for name, direction in weak_targets.items():
        target_parts = real_rows_per_band(tangents[:, :, 1] * direction[:, None])
        target = target_parts.ravel()
        free_parts = [orthogonal_residual(block, part)
                      for block, part in zip(strong_free_blocks, target_parts, strict=True)]
        free_target = np.concatenate([part for part, _ in free_parts])
        free_rank = sum(rank for _, rank in free_parts)
        nuisance_columns = [j for j, label in enumerate(PARAMETERS)
                            if label != name.replace("_anchored", "")]
        weak_other = chained(tangents[:, :, 1:], [weak[:, nuisance_columns]])
        free_plus_weak_other = np.empty_like(weak_other)
        for k, block in enumerate(strong_free_blocks):
            band = slice(2*k*n_datum_per_band, 2*(k+1)*n_datum_per_band)
            free_plus_weak_other[band], _ = orthogonal_residual(block, weak_other[band])
        free_plus_residual, additional_rank = orthogonal_residual(free_plus_weak_other, free_target)
        singles = [
            {"frequency_ghz": float(f), "conditional": target_metric(part, raw, rank),
             "unprojected": target_metric(raw, raw)}
            for f, (part, rank), raw in zip(FREQ, free_parts, target_parts, strict=True)]
        result[name] = {
            "unprojected": target_metric(target, target),
            "free_strong": target_metric(free_target, target, free_rank),
            "shared_strong": conditional_metric(strong_shared, target),
            "shared_strong_alternate_tau_basis_same_target": conditional_metric(
                alternate_strong, target),
            "free_strong_and_shared_weak_other": target_metric(
                free_plus_residual, target, free_rank + additional_rank),
            "shared_strong_and_shared_weak_other": conditional_metric(
                np.column_stack((strong_shared, weak_other)), target),
            "single_frequencies": singles,
            "best_single_strong": max(singles, key=lambda x: x["conditional"]["white_norm"]),
            "best_single_strong_by_retention": max(
                singles, key=lambda x: x["conditional"]["retained_ratio"]),
            "best_single_unprojected": max(singles, key=lambda x: x["unprojected"]["white_norm"]),
        }
        item = result[name]
        for more_nuisance, less_nuisance in (
            ("free_strong", "shared_strong"),
            ("free_strong", "shared_strong_alternate_tau_basis_same_target"),
            ("free_strong_and_shared_weak_other", "shared_strong_and_shared_weak_other"),
            ("shared_strong_and_shared_weak_other", "shared_strong"),
            ("free_strong_and_shared_weak_other", "free_strong"),
            ("shared_strong", "unprojected"),
        ):
            assert item[more_nuisance]["white_norm"] <= item[less_nuisance]["white_norm"] + 1e-10
    return result


def real_rows_per_band(values):
    return np.concatenate((values.real, values.imag), axis=1)


def image_summary(tangents):
    """ImageBasis spectra without instantiating a full block diagonal Jacobian."""
    # The real representation of a complex-linear matrix duplicates each complex
    # singular value. Compute the smaller complex SVD with no loss of information.
    singles = [record_spectrum(np.repeat(linalg.svdvals(matrix, check_finite=False), 2),
                               (2 * matrix.shape[0], 2 * matrix.shape[1]))
               for matrix in tangents]
    values = np.sort(np.concatenate([entry["singular_values"] for entry in singles]))[::-1]
    free = record_spectrum(values, np.sum([entry["shape"] for entry in singles], axis=0))
    law = spectral_law(TAU)

    def shared_matrix(coefficients):
        return np.vstack([real_rows(np.hstack([scalar * matrix for scalar in row]))
                          for row, matrix in zip(coefficients, tangents, strict=True)])

    shared = spectrum(shared_matrix(normalize_law(law)))
    assert_restriction(shared, free)
    return {"independent_across_band": free, "single_frequency": singles,
            "shared_physically_scaled": spectrum(shared_matrix(law)), "shared_same_chi_norm": shared}


def frozen_tangents(waves, basis, masks, region_q, clean, noise_real, include_image):
    oracle_tangents = []
    image_tangents = []
    discrepancies = []
    for wave, region, saved in zip(waves, region_q, clean, strict=True):
        d, _, jacobian = wave.solve(
            region @ masks, source_indices=TRAIN_S, receiver_indices=TRAIN_R,
            derivative_indices=basis.ids)
        predicted = AMPLITUDE * d
        expected = saved[np.ix_(TRAIN_R, TRAIN_S)]
        discrepancies.append(np.max(np.abs(predicted - expected)))
        np.testing.assert_allclose(predicted, expected, atol=1e-11, rtol=1e-10)
        node = AMPLITUDE / noise_real * jacobian
        oracle_tangents.append(node.reshape(-1, len(basis.ids)) @ masks[:, basis.ids].T)
        if include_image:
            image_tangents.append(basis.to_tangent(node))
    return np.array(oracle_tangents), np.array(image_tangents), float(max(discrepancies))


def run(out, name):
    t_wall, t_cpu = perf_counter(), process_time()
    acquisition = json.loads((out / "acquisition.json").read_text())
    noise_real = acquisition["noise_complex_rms"] / np.sqrt(2)
    np.testing.assert_array_equal(acquisition["band_ghz"], FREQ)
    np.testing.assert_array_equal(acquisition["train_source_indices"], TRAIN_S)
    np.testing.assert_array_equal(acquisition["train_receiver_indices"], TRAIN_R)
    np.testing.assert_allclose(acquisition["applied_amplitude"], AMPLITUDE)
    waves = make_waves()
    basis = ImageBasis(waves[0])
    data_dir = out / "observations"
    with np.load(data_dir / f"{name}_geometry.npz") as geometry:
        masks = geometry["frac"]
        np.testing.assert_array_equal(geometry["xy"], waves[0].xy)
    assert np.count_nonzero(masks[:, basis.ids]) == np.count_nonzero(masks)
    result = {
        "specimen": name, "frequency_ghz": FREQ.tolist(), "train_channels_per_frequency": [
            len(TRAIN_R), len(TRAIN_S)],
        "amplitude": float(AMPLITUDE), "noise_complex_rms": acquisition["noise_complex_rms"],
        "noise_real_sd": float(noise_real),
        "contract": {
            "spectra": "Data divided by noise_real_sd. Same-chi norm is Euclidean Re/Im dimensionless chi summed over frequencies and over region coefficients or over ImageBasis coefficients. ImageBasis coefficient space uses its native grid Euclidean metric.",
            "physical_columns": "eps_inf and Delta eps are relative permittivities, sigma is in S/m. Parameter columns use the scales below. The canonical Delta eps perturbation keeps eps_inf fixed. The anchored Delta eps perturbation keeps Re chi at 0.5 GHz fixed.",
            "conditional_projection": "Unconstrained orthogonal projection onto columns for strong-region nuisance. Independent bandwidth uses separate arbitrary complex strong variation at each frequency. Optional weak-other adds the other two weak parameters with their shared spectral law in both cases.",
            "best_single": "Largest conditional white Euclidean norm among six frequencies, with two free strong coordinates. All use the unchanged acquisition amplitude. Retention and unprojected maxima are available separately.",
            "spectral_law_swap": "Exact tangents evaluated at the same saved state while the fixed diagnostic tau values in the chain rule are swapped between equal and split.",
            "raw_tangents": "Complex white port derivative per unit complex chi. Axes are frequency, receiver-major training channel with source fastest, and strong/weak region or row-major ImageBasis coefficient.",
        },
        "physical_parameter_scales": dict(zip(PARAMETERS, SCALE_X["debye"].tolist(), strict=True)),
        "cases": {},
    }
    raw = {"frequency_ghz": FREQ}
    spectrum_definitions = spectrum_cases()
    for case, (tau, ratio) in spectrum_definitions.items():
        obs_id = observation_id(name, "C" if case == PRIMARY else case)
        with np.load(data_dir / f"{obs_id}.npz") as observed:
            region_q = observed["region_q"]
            expected_q = np.array([material(f, .15, 2.4, tau=tau, ratio=ratio) for f in FREQ])
            np.testing.assert_allclose(region_q, expected_q, atol=1e-14, rtol=1e-14)
            tangents, image_tangents, mismatch = frozen_tangents(
                waves, basis, masks, region_q, observed["clean"], noise_real,
                case == PRIMARY and name in IMAGE_NAMES)
        tau_regions = np.broadcast_to(tau, (2,))
        alternate_tau = (spectrum_definitions["split_tau_split_sigma"][0]
                         if np.ndim(tau) == 0 else np.full(2, TAU))
        entry = {"observation_id": obs_id, "tau_ps": (tau_regions * 1e12).tolist(),
                 "sigma_s_m": (.15 * ratio).tolist(), "delta_eps": [2.4, .312],
                 "clean_forward_max_abs_difference": mismatch}
        for tag, region_tau, alternate_strong_tau in (
            ("standard", tau_regions, alternate_tau[0]),
            ("tau_basis_swap", alternate_tau, tau_regions[0]),
        ):
            laws = [spectral_law(t) for t in region_tau]
            entry[tag] = {
                "tau_ps": (region_tau * 1e12).tolist(),
                "spectra": {
                    "both_regions": component_summary(tangents, laws),
                    "strong_only": component_summary(tangents[:, :, :1], laws[:1]),
                    "weak_only": component_summary(tangents[:, :, 1:], laws[1:]),
                },
                "targets": targets_summary(tangents, laws, spectral_law(alternate_strong_tau)),
            }
        raw[f"{case}_regional_tangent_white"] = tangents
        raw[f"{case}_region_chi"] = region_q
        result["cases"][case] = entry
        if image_tangents.size:
            result["image_primary_C"] = {"observation_id": obs_id, **image_summary(image_tangents)}
            raw["C_image_basis_tangent_white"] = image_tangents
        print(f"{name} {case}", flush=True)

    result["cost_cpu_s"] = process_time() - t_cpu
    result["cost_wall_s"] = perf_counter() - t_wall
    directory = out / "spectra"
    write_json(directory / f"{name}.json", result)
    np.savez_compressed(directory / f"{name}_tangents.npz", **raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--name", choices=NAMES, action="append")
    args = parser.parse_args()
    for specimen in args.name or NAMES:
        run(args.out, specimen)
