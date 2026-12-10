"""Offline first-order rank and material projection audit on the frozen 70 dB runs."""

from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy.linalg import svd, svdvals
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / ".artifacts/port_maxwell_highq_parasitic_20261209"
CACHE = ROOT / ".artifacts" / HERE.name / "jacobian_nullspace"
sys.path.insert(0, str(HERE.parent / "port_maxwell_highq_parasitic_20261209"))
from window import EmptyCalibratedModel, make_model
from link_budget import RMS_MATERIAL, count, network_basis
from network import load, real_rows, upper, upper_jac, z_to_s

GEOMETRIES = ("closed_modal", "near")
MODES = {
    "full": ("full_s70", "full", 156),
    "switch": ("p4_k20_s70_r2_l1", "native", 156),
    "static": ("static_p4_s70", "static", 20),
}
FIELDS = ("detectable", "weak", "null")
FD_STEP = 2e-4


def arrays(path, keys):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in keys}


def below_root(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def json_dump(path, contents):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(contents, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def csv_dump(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    keys = list(dict.fromkeys(key for row in records for key in row))
    temporary = path.with_suffix(".partial.csv")
    with temporary.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def save_arrays(path, **contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **contents)
    temporary.replace(path)


def ratio(a, b):
    return float(a / b) if b > 0. else None


def relative_error(actual, reference):
    return float(np.linalg.norm(actual - reference) / max(np.linalg.norm(reference), np.finfo(float).tiny))


def rows(jacobian):
    return real_rows(upper_jac(jacobian))


def raw_rows(actual):
    value = upper(actual).ravel()
    return np.r_[value.real, value.imag]


def roundoff_cutoff(matrix, singular):
    # Backward-error scale for finite-precision rank evidence. Preserve this
    # separately from both user-specified relative cutoffs and exact bounds.
    return 8. * np.finfo(float).eps * max(matrix.shape) * singular[0]


def native_wave(model, material, jac=False):
    return z_to_s(*model.forward(material, jac=jac))


def wave_at(scattering, mode, active, gamma):
    return scattering if mode == "full" else load(scattering, active, gamma)[0]


def tangent_at(scattering, jacobian, mode, active, gamma):
    return rows(jacobian) if mode == "full" else rows(load(scattering, active, gamma, jacobian)[1])


def audited_anchor(calibrated, original, x, expected_z, delta):
    n = x.size
    z, jz = calibrated.forward(x, jac=True)
    wave, tangent = z_to_s(z, jz)
    wave_nocal, tangent_nocal = z_to_s(z - delta, jz)
    full = rows(tangent)
    _, spectrum, basis = svd(full, full_matrices=True, check_finite=False)
    cutoff = roundoff_cutoff(full, spectrum)
    rank = count(spectrum, cutoff)
    rng = np.random.default_rng(612100317)
    direction = rng.standard_normal(n)
    direction /= np.linalg.norm(direction)
    signed, signed_half = [
        [native_wave(calibrated, (x.ravel() + sign * step * direction).reshape(x.shape))[0]
         for sign in (1., -1.)]
        for step in (FD_STEP, FD_STEP / 2.)
    ]
    return {
        "wave": wave, "derivative": tangent, "nocal_wave": wave_nocal, "nocal_derivative": tangent_nocal,
        "full_jacobian": full, "full_spectrum": spectrum, "full_vh": basis, "full_rank": rank,
        "fd_direction": direction, "fd_full_step": np.array(signed), "fd_half_step": np.array(signed_half),
        "source_impedance_replay_relative": relative_error(z - delta, expected_z),
        "reciprocal_tangent_relative": relative_error(tangent, tangent.transpose(1, 0, 2)),
        "full_roundoff_threshold": float(cutoff),
    }


def singular_summary(jacobian, singular, rank_effective, rank, cap):
    return {
        "material_coordinates": jacobian.shape[1], "real_data_rows": jacobian.shape[0],
        "complex_channels": jacobian.shape[0] // 2, "rank_algebraic_ceiling": cap,
        "nullity_exact_lower_bound": jacobian.shape[1] - cap, "rank_algebraic_estimate": rank,
        "nullity_algebraic_estimate": jacobian.shape[1] - rank,
        "rank_rtol_1e_10": count(singular, 1e-10 * singular[0]),
        "rank_rtol_1e_6": count(singular, 1e-6 * singular[0]),
        "rank_roundoff_direct": count(singular, roundoff_cutoff(jacobian, singular)),
        "relative_rank_roundoff_threshold": float(roundoff_cutoff(jacobian, singular) / singular[0]),
        "rank_effective": rank_effective, "dim_weak": rank - rank_effective,
        "singular_first": float(singular[0]),
        "singular_at_algebraic_estimate": float(singular[rank-1]) if rank else None,
        "singular_after_algebraic_estimate": float(singular[rank]) if rank < singular.size else None,
        "singular_at_effective_rank": float(singular[rank_effective-1]) if rank_effective else None,
        "singular_after_effective_rank": float(singular[rank_effective]) if rank_effective < singular.size else None,
    }


def switch_basis(anchor, active, gamma, jacobian, singular):
    s = anchor["wave"]
    full = anchor["full_jacobian"]
    rank = anchor["full_rank"]
    full_vh = anchor["full_vh"]
    layer = rows(load(s, active, gamma, network_basis(len(s)))[1])
    layer_singular = svdvals(layer, check_finite=False)
    layer_tol = roundoff_cutoff(layer, layer_singular)
    layer_rank = count(layer_singular, layer_tol)
    closure = relative_error(layer @ full, jacobian)
    original_null = full_vh[rank:].T
    physical_leak = float(np.linalg.norm(jacobian @ original_null) / np.linalg.norm(jacobian))
    keep_shared = layer_rank == full.shape[0] and closure < 1e-11 and physical_leak < 1e-11
    if keep_shared:
        # Obtain the switched singular directions directly in its own exact
        # non-null subspace. Do not use the complete-port singular values
        # for switched rank at a detection/noise cutoff.
        _, restricted, rotation = svd(jacobian @ full_vh[:rank].T, full_matrices=False, check_finite=False)
        basis = np.vstack((rotation @ full_vh[:rank], full_vh[rank:]))
        method = "full-kernel confirmed by injective load derivative; separate switched spectrum"
    else:
        _, restricted, basis = svd(jacobian, full_matrices=True, check_finite=False)
        rank = min(count(singular, roundoff_cutoff(jacobian, singular)), full.shape[0])
        restricted = restricted[:rank]
        method = "numerical switched SVD; exact shared-kernel equality not certified"
    extra = {
        "kernel_basis_definition": method, "load_factor_real_rows": layer.shape[0],
        "load_factor_real_cols": layer.shape[1], "load_factor_rank_roundoff": layer_rank,
        "load_factor_rank_rtol_1e_10": count(layer_singular, 1e-10 * layer_singular[0]),
        "load_factor_sigma_min": float(layer_singular[-1]),
        "load_factor_sigma_max": float(layer_singular[0]),
        "load_factor_minmax_ratio": float(layer_singular[-1] / layer_singular[0]),
        "load_factor_roundoff_threshold": float(layer_tol),
        "load_factor_relative_closure": closure,
        "shared_full_null_relative_action": physical_leak,
        "shared_kernel_supported": bool(keep_shared),
        "factorized_weakest_positive_lower_estimate": (float(layer_singular[-1]*anchor["full_spectrum"][rank-1])
                                                        if keep_shared and rank else None),
        "restricted_spectrum_relative_change": relative_error(restricted, singular[:rank]),
    }
    return rank, basis, extra, {"load_factor": layer, "load_factor_singular_values": layer_singular,
                                "rowspace_singular_values": restricted}


def decomposition(vh, rank_eff, rank, truth, estimate):
    split = (slice(None, rank_eff), slice(rank_eff, rank), slice(rank, None))
    total = truth @ truth
    error = estimate - truth
    total_error = error @ error
    output = {"truth_squared_norm": float(total), "estimate_squared_norm": float(estimate @ estimate),
              "error_squared_norm": float(total_error), "relative_l2_6cube": float(np.sqrt(total_error / total))}
    projections = {}
    for name, vector, normalization in (("truth", truth, total), ("estimate", estimate, total),
                                         ("error", error, total)):
        coefficients = vh @ vector
        for interval, key in zip(split, FIELDS, strict=True):
            projection = vh[interval].T @ coefficients[interval]
            projections[f"projected_{name}_{key}"] = projection
            energy = coefficients[interval] @ coefficients[interval]
            output[f"{name}_{key}_energy"] = float(energy)
            if name == "truth":
                output[f"truth_{key}_fraction"] = ratio(energy, normalization)
            else:
                output[f"{name}_{key}_over_truth"] = ratio(energy, normalization)
        rebuilt = sum(projections[f"projected_{name}_{key}"] for key in FIELDS)
        output[f"{name}_projection_closure"] = relative_error(rebuilt, vector)
    for key in FIELDS:
        signal = output[f"truth_{key}_energy"]
        e = output[f"error_{key}_energy"]
        output[f"error_{key}_pct_total"] = ratio(100. * e, total_error)
        output[f"error_{key}_over_truth_subspace"] = ratio(e, signal)
        output[f"estimate_{key}_over_truth_subspace"] = ratio(output[f"estimate_{key}_energy"], signal)
        a, b = (projections[f"projected_{name}_{key}"] for name in ("truth", "estimate"))
        output[f"truth_estimate_{key}_cosine"] = ratio(a @ b, np.linalg.norm(a) * np.linalg.norm(b))
    return output, projections


def evaluate(anchor, mode, active, gamma, nominal, truth, estimate, contract, metadata, output):
    wave, derivative = anchor["wave"], anchor["derivative"]
    jacobian = tangent_at(wave, derivative, mode, active, gamma)
    level, _, ceiling = MODES[mode]
    if mode == "full":
        singular, vh = anchor["full_spectrum"], anchor["full_vh"]
        rank = anchor["full_rank"]
        extras = {"kernel_basis_definition": "SVD of complete reciprocal 12-port differential"}
        factors = {}
    elif mode == "static":
        _, singular, vh = svd(jacobian, full_matrices=True, check_finite=False)
        rank = count(singular, roundoff_cutoff(jacobian, singular))
        extras = {"kernel_basis_definition": "SVD of matched active-port principal differential"}
        factors = {}
    else:
        singular = svdvals(jacobian, check_finite=False)
        rank, vh, extras, factors = switch_basis(anchor, active, gamma, jacobian, singular)

    condition = contract["conditions"][level]
    sigma = float(condition["thermal_sigma"])
    model_sigma = float(condition["model_sigma"])
    modeled = float(np.hypot(sigma, model_sigma))
    amplitude = RMS_MATERIAL * np.sqrt(truth.size)
    detection = (amplitude / sigma) * singular
    effective = count(detection)
    if not 0 <= effective <= rank <= ceiling < truth.size:
        raise ArithmeticError("inconsistent rank and thermal partition")
    result = singular_summary(jacobian, singular, effective, rank, ceiling)
    result.update(rank_effective_unit_direction=count(singular / sigma),
                  rank_effective_plus_model=count(singular * amplitude / modeled),
                  rms_material_test_amplitude=RMS_MATERIAL, l2_material_test_amplitude=float(amplitude),
                  thermal_sigma=sigma, model_sigma=model_sigma, combined_sigma=modeled,
                  detectable_singular_cutoff=float(sigma / amplitude),
                  parent_target_dwell_s=float(condition["dwell_s"]),
                  rank_ceiling_reached_by_estimate=(rank == ceiling),
                  **extras)

    # Read the independent central differences through the very same port
    # condition. A small signed perturbation at zero is an offline derivative
    # test around the mathematical anchor, including the negative side.
    direction = anchor["fd_direction"]
    action = jacobian @ direction
    finite, finite_half = [
        (raw_rows(wave_at(wave_plus, mode, active, gamma)) -
         raw_rows(wave_at(wave_minus, mode, active, gamma))) / (2. * step)
        for (wave_plus, wave_minus), step in ((anchor["fd_full_step"], FD_STEP),
                                              (anchor["fd_half_step"], FD_STEP / 2.))
    ]
    kernel = vh[rank:].T
    vector = kernel @ np.cos(np.arange(kernel.shape[1]) * .43)
    vector /= np.linalg.norm(vector)
    residual = jacobian @ kernel
    result.update(
        source_impedance_replay_relative=anchor["source_impedance_replay_relative"],
        reciprocal_tangent_relative=anchor["reciprocal_tangent_relative"],
        central_fd_step=FD_STEP, central_fd_relative_error=relative_error(finite, action),
        central_fd_half_step_relative_error=relative_error(finite_half, action),
        central_fd_action_norm=float(np.linalg.norm(action)),
        kernel_action_frobenius_relative=float(np.linalg.norm(residual) / np.linalg.norm(jacobian)),
        kernel_action_max_abs=float(np.max(np.abs(residual))),
        kernel_probe_action_norm=float(np.linalg.norm(jacobian @ vector)),
        kernel_probe_action_relative=float(np.linalg.norm(jacobian @ vector) / singular[0]),
        v_orthogonality_frobenius=float(np.linalg.norm(vh @ vh.T - np.eye(truth.size))),
    )
    if result["central_fd_half_step_relative_error"] > 1e-5 or result["kernel_probe_action_relative"] > 1e-9:
        raise ArithmeticError(f"directional tangent or kernel audit failed: {metadata} {result}")

    nominal_singular = None
    if mode == "switch":
        nominal_j = tangent_at(wave, derivative, mode, active, nominal)
        nominal_singular = svdvals(nominal_j, check_finite=False)
        result.update(nominal_gamma_effective_rank=count(nominal_singular * amplitude / sigma),
                      nominal_gamma_rank_rtol_1e_10=count(nominal_singular, nominal_singular[0] * 1e-10),
                      nominal_gamma_jacobian_relative_change=relative_error(nominal_j, jacobian),
                      gamma_max_abs_difference=float(np.max(np.abs(nominal - gamma))))
    uncalibrated = tangent_at(anchor["nocal_wave"], anchor["nocal_derivative"], mode, active, gamma)
    uncal_singular = svdvals(uncalibrated, check_finite=False)
    result.update(uncalibrated_effective_rank=count(uncal_singular * amplitude / sigma),
                  uncalibrated_rank_rtol_1e_10=count(uncal_singular, uncal_singular[0] * 1e-10),
                  uncalibrated_rank_rtol_1e_6=count(uncal_singular, uncal_singular[0] * 1e-6),
                  uncalibrated_jacobian_relative_change=relative_error(uncalibrated, jacobian))
    energy, project = decomposition(vh, effective, rank, truth, estimate)
    archive = output / f"{metadata['geometry']}__{metadata['object_id']}__{metadata['anchor']}__{mode}.npz"
    spectrum_aligned = np.pad(singular, (0, jacobian.shape[1] - len(singular)))
    if nominal_singular is not None:
        factors["nominal_gamma_singular_values"] = nominal_singular
        factors["nominal_gamma"] = nominal
    if gamma is not None:
        factors["gamma_used"] = gamma
    save_arrays(archive, J_real=jacobian, singular_values_raw=singular,
                singular_values_by_material_index=spectrum_aligned, singular_value_detection_snr=detection,
                right_singular_vectors=vh.T,
                raw_material_truth=truth, raw_material_estimate=estimate, raw_material_error=estimate-truth,
                dimension_cutoffs=np.array([effective, rank, truth.size]), kernel_probe=vector,
                fd_direction=direction, tangent_directional=action, fd_directional=finite,
                fd_directional_half_step=finite_half, S12=wave,
                ports=active if active is not None else np.arange(len(wave)),
                uncalibrated_singular_values=uncal_singular, **project, **factors)
    return {**metadata, **result, **energy, "raw_array_path": below_root(archive)}


def fixture_inputs(geometry, source):
    directory = source / geometry
    contract_path = directory / "contract.json"
    legal_path = directory / "legal.npz"
    sealed_path = directory / "sealed.npz"
    contract = json.loads(contract_path.read_text())
    switch, _, _ = MODES["switch"]
    static, _, _ = MODES["static"]
    legal = arrays(legal_path, ("objects", "axes", "p4_active", "z_empty_fine", "z_empty_coarse",
                                f"{switch}_gamma", f"{static}_gamma"))
    sealed = arrays(sealed_path, ("names", "truth", "z_same_clean", f"{switch}_gamma"))
    ids = list(legal["objects"])
    if contract["geometry"] != geometry or contract["coarse_n"] != 6 or ids != contract["observations"]:
        raise ValueError(f"unexpected archived contract {contract_path}")
    if len(ids) != 6 or sealed["truth"].shape != (6, 6, 6, 6):
        raise ValueError("expected six independent 216-coordinate targets")
    if sealed[f"{switch}_gamma"].shape != (6, 20, 8):
        raise ValueError("missing 20-code true physical eight-load sessions")
    return directory, contract_path, legal_path, sealed_path, contract, legal, sealed


def analyze(geometries, source, output, evidence):
    records, group = [], {}
    source_meta = {}
    clock = perf_counter()
    for geometry in geometries:
        directory, contract_path, legal_path, sealed_path, contract, legal, sealed = fixture_inputs(geometry, source)
        started = perf_counter()
        original = make_model(geometry, geometry_config=contract["geometry_config"])
        if original.shape != (6, 6, 6) or original.ports != 12 or original.frequency != 1.:
            raise ValueError("the original 3.00 GHz 12-port Maxwell model must be used")
        if not np.allclose(np.stack(original.axes), legal["axes"], rtol=0., atol=1e-14):
            raise ArithmeticError("voxel centers do not match the archived 6^3 coordinate ordering")
        setup = perf_counter() - started
        delta = legal["z_empty_fine"] - legal["z_empty_coarse"]
        calibrated = EmptyCalibratedModel(original, delta)
        bg = audited_anchor(calibrated, original, np.zeros(original.shape), legal["z_empty_coarse"], delta)
        source_meta[geometry] = {
            "contract_path": below_root(contract_path), "legal_path": below_root(legal_path),
            "sealed_path": below_root(sealed_path),
            "max_abs_empty_impedance_offset": float(np.max(np.abs(delta))), "setup_seconds": setup,
        }
        for index, object_id in enumerate(legal["objects"]):
            target = sealed["truth"][index]
            truth = target.ravel()
            true_anchor = audited_anchor(calibrated, original, target, sealed["z_same_clean"][index], delta)
            if max(bg["source_impedance_replay_relative"], true_anchor["source_impedance_replay_relative"]) > 1e-10:
                raise ArithmeticError(f"archived original impedance replay failed {geometry} {object_id}")
            for mode, (condition, method, _) in MODES.items():
                fit_path = directory / "fits" / f"{condition}__{method}__{index:02d}.npz"
                saved = arrays(fit_path, ("x", "receipt"))
                receipt = json.loads(str(saved["receipt"]))
                estimate = saved["x"].ravel()
                if estimate.shape != truth.shape or not np.isfinite(estimate).all():
                    raise ValueError(f"the archived fit lacks a physical 216-coordinate candidate: {fit_path}")
                gamma = (sealed[f"{condition}_gamma"][index] if mode == "switch"
                         else legal[f"{condition}_gamma"] if mode == "static" else None)
                nominal = legal[f"{condition}_gamma"] if mode == "switch" else None
                active = legal["p4_active"] if mode != "full" else None
                source_details = {
                    "geometry": geometry, "target_index": index, "object_id": str(object_id),
                    "target_name": str(sealed["names"][index]), "mode": mode, "condition": condition,
                    "frequency_ghz": 3., "field_grid_side": 6, "snr_reference_db": 70,
                    "reference_plane": "original normalized fixed-empty calibrated impedance z_to_s; raw power waves",
                    "termination_source": ("sealed session gamma_true" if mode == "switch" else
                                           "matched gamma=0" if mode == "static" else "all 12 ports directly read"),
                    "fit_uses_nominal_gamma": mode == "switch",
                    "fit_id": fit_path.stem, "fit_path": below_root(fit_path),
                    "fit_stop": str(receipt["stop"]), "fit_budget_s": 12.,
                    "fit_in_budget": bool(receipt["in_budget"]), "fit_prefix_fallback": bool(receipt["prefix_fallback"]),
                    "fit_solver_seconds": float(receipt["solver_seconds"]),
                    "fit_paid_candidate_seconds": float(receipt.get("prefix_time", receipt["solver_seconds"])),
                    "contract_path": below_root(contract_path), "legal_path": below_root(legal_path),
                    "sealed_path": below_root(sealed_path),
                }
                for anchor_name, anchor in (("background", bg), ("truth", true_anchor)):
                    metadata = {**source_details, "anchor": anchor_name}
                    record = evaluate(anchor, mode, active, gamma, nominal, truth, estimate, contract, metadata, output)
                    records.append(record)
                    group.setdefault((geometry, anchor_name, mode), []).append(record)
            print(f"{geometry} {object_id}: six rows complete", flush=True)
    csv_dump(evidence / "jacobian_nullspace_decomp.csv", records)
    summary = []
    tracked = ("rank_rtol_1e_10", "rank_rtol_1e_6", "rank_algebraic_estimate", "rank_effective",
               "rank_effective_plus_model", "rank_effective_unit_direction", "relative_l2_6cube",
               "truth_detectable_fraction", "truth_weak_fraction", "truth_null_fraction",
               "error_detectable_over_truth", "error_weak_over_truth", "error_null_over_truth",
               "error_detectable_pct_total", "error_weak_pct_total", "error_null_pct_total",
               "error_detectable_over_truth_subspace", "error_weak_over_truth_subspace",
               "error_null_over_truth_subspace", "truth_estimate_null_cosine",
               "central_fd_half_step_relative_error", "kernel_probe_action_relative",
               "load_factor_sigma_min", "load_factor_minmax_ratio", "nominal_gamma_effective_rank",
               "uncalibrated_effective_rank")
    for (geometry, anchor, mode), selected in group.items():
        line = {"geometry": geometry, "anchor": anchor, "mode": mode, "independent_objects": len(selected)}
        for key in tracked:
            values = [r[key] for r in selected if r.get(key) is not None]
            if values:
                line[f"{key}_median"] = float(np.median(values))
                line[f"{key}_min"] = float(np.min(values))
                line[f"{key}_max"] = float(np.max(values))
        summary.append(line)
    csv_dump(evidence / "jacobian_nullspace_summary.csv", summary)
    json_dump(evidence / "jacobian_nullspace_audit.json", {
        "rows": len(records), "independent_objects": 6,
        "fixtures": len(geometries), "real_coordinates": 216,
        "rms_material_test_amplitude": RMS_MATERIAL,
        "frequency_ghz": 3.,
        "parent_paths": source_meta, "elapsed_wall_s": perf_counter() - clock,
        "maximum_central_fd_half_relative": max(r["central_fd_half_step_relative_error"] for r in records),
        "maximum_kernel_probe_action_relative": max(r["kernel_probe_action_relative"] for r in records),
        "maximum_projection_closure": max(r[f"{name}_projection_closure"] for r in records
                                          for name in ("truth", "estimate", "error")),
        "maximum_impedance_replay_relative": max(r["source_impedance_replay_relative"] for r in records),
        "source_fits_in_budget": all(r["fit_in_budget"] for r in records),
        "switch_rows_shared_kernel_supported": sum(r.get("shared_kernel_supported", False) for r in records),
        "zero_and_weak_statement": "The algebraic upper bounds are exact from reciprocity. Equality is supported by singular-spectrum separation after checking the load derivative; valid only at the stated local anchor.",
        "coordinate_statement": "right_singular_vectors[:, i] is the ith ordered material direction. dimension_cutoffs indexes detectable, weak, and kernel partitions. The kernel in a switched NPZ is shared with its complete-port differential only after the injective load-factor audit.",
        "eiv_statement": "The principal switched spectrum uses sealed true session loads. The estimated materials remain from the historical nominal-load inverse. Nominal-load and no-empty-calibration spectra are supplied as diagnostic controls.",
    })
    print(f"{len(records)} rows written to {evidence}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=CACHE)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--geometries", nargs="+", choices=GEOMETRIES, default=GEOMETRIES)
    args = parser.parse_args()
    if len(set(args.geometries)) != len(args.geometries):
        parser.error("Each geometry is a unique paired condition")
    with threadpool_limits(limits=1):
        analyze(args.geometries, args.source, args.output, args.evidence)


if __name__ == "__main__":
    main()
