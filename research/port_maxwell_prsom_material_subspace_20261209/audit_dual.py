"""Audit one fixed physical PEC voxel tangent in material and reciprocal data space."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import platform
from time import perf_counter, process_time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, svdvals
from scipy.linalg.blas import dsyrk
from scipy.sparse.linalg import LinearOperator, cg, splu
from threadpoolctl import threadpool_info, threadpool_limits

from campaign import OUT, center_observation, vector, write_arrays, write_json
from backend_models import MaterialPrior, pec_grid, source_modules
from material_subspace import woodbury_direction


CASE = "pmwb3d_blind_00"
DEFAULT_GRIDS = (14, 20, 24, 32)
STATE_TOLERANCE = 2e-10
FD_STEP = 4e-4


def fixed_material(fixture):
    """Compact smooth voxel anchor fixed independently of observations and targets."""
    xyz = (fixture.points - fixture.center) / fixture.width
    a = np.sum(((xyz - [.08, -.08, .025]) / [.29, .35, .25])**2, axis=1)
    b = np.sum(((xyz - [-.14, .08, -.07]) / [.28, .25, .30])**2, axis=1)
    primary = np.maximum(1. - a, 0.)**3
    secondary = np.maximum(1. - b, 0.)**3
    material = 1.8 * primary + .93 * secondary
    fd_direction = primary * (np.cos(11. * xyz[:, 2]) + .25 * np.sin(17. * xyz[:, 1])) - .37 * secondary
    return material, fd_direction


def scalar_state(fixture, material, dispersion, previous=None):
    tensor = (dispersion * material)[:, None, None] * np.eye(3)
    return fixture.state(tensor, tolerance=STATE_TOLERANCE, start=previous)


def reciprocal_design(fixture, observation, material_z, electric, dispersion, normalization):
    """Apply the center-band raw-wave RF derivative by port congruence to E."""
    chart = observation.maps[0]
    zero_u = np.linalg.inv(observation.zero_impedance[0])
    material_u = np.linalg.inv(material_z)
    graph = chart.k @ np.linalg.inv(chart.q + material_u - zero_u) @ material_u
    loaded = electric @ graph.T
    nports = loaded.shape[-1]
    pairs = np.triu_indices(nports)
    complex_rows = np.empty((len(pairs[0]), len(loaded)), dtype=complex)
    factor = 1j * fixture.omega * fixture.h**3 * dispersion
    for k, (i, j) in enumerate(zip(*pairs, strict=True)):
        product = np.einsum("vc,vc->v", loaded[:, :, i], loaded[:, :, j], optimize=False)
        complex_rows[k] = (factor / normalization[k]) * product
    return np.concatenate((complex_rows.real, complex_rows.imag), axis=0), graph


def normal_system(design, prior, shift):
    def normal(value):
        return design.T @ (design @ value) + prior @ value + shift * value

    return normal


def dense_primal(design, prior, shift, rhs):
    started = perf_counter()
    # Only the lower triangle is formed/read. Avoid copies of the 20^3 normal.
    dense = dsyrk(1., design.T, lower=1, overwrite_c=1)
    rows = sparse.tril(prior, format="coo")
    dense[rows.row, rows.col] += rows.data
    indices = np.arange(len(rhs))
    dense[indices, indices] += shift
    formed = perf_counter()
    factor = cho_factor(dense, lower=True, overwrite_a=True, check_finite=False)
    factored = perf_counter()
    direction = cho_solve(factor, rhs, check_finite=False)
    return direction, {"normal_formation_wall_s": formed - started, "factor_wall_s": factored - formed,
                       "triangular_solve_wall_s": perf_counter() - factored}


def iterative_primal(normal, prior, shift, rhs, diagonal, method):
    started = perf_counter()
    size = len(rhs)
    if method == "primal_cg_prior":
        sparse_prior = prior.tocsc() + sparse.diags(shift, format="csc")
        inverse = splu(sparse_prior).solve
    else:
        inverse_diagonal = 1. / diagonal
        inverse = lambda v: inverse_diagonal * v
    prepared = perf_counter()
    matrix = LinearOperator((size,) * 2, matvec=normal, dtype=float)
    preconditioner = LinearOperator(matrix.shape, matvec=inverse, dtype=float)
    legacy = method == "primal_cg_legacy"
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    direction, info = cg(matrix, rhs, M=preconditioner, rtol=.045 if legacy else 1e-11,
                         atol=0., maxiter=42 if legacy else 1500, callback=count)
    return direction, {"preconditioner_wall_s": prepared - started, "cg_wall_s": perf_counter() - prepared,
                       "cg_iterations": iterations, "cg_info": int(info)}


def relative(value, scale):
    return float(np.linalg.norm(value) / max(np.linalg.norm(scale), np.finfo(float).tiny))


def take_step(method, design, residual, gradient_prior, prior, shift, diagonal, rhs, normal):
    cpu = process_time()
    stamp = perf_counter()
    if method == "woodbury":
        details = Counter()
        step = woodbury_direction(design, residual, gradient_prior, prior, shift, diagnostics=details)
    elif method == "primal_dense":
        step, details = dense_primal(design, prior, shift, rhs)
    else:
        step, details = iterative_primal(normal, prior, shift, rhs, diagonal, method)
    elapsed = perf_counter() - stamp
    cpu = process_time() - cpu
    action = normal(step)
    stats = {"wall_s": elapsed, "cpu_s": cpu, "normal_relative_residual": relative(action - rhs, rhs),
             "quadratic_change": float(.5 * (step @ action) - rhs @ step), **details}
    return step, stats


def audit_grid(side, observation, packet, out, repeats, dense_limit):
    path = out / f"pec_voxel_{side:02d}.json"
    started = perf_counter()
    fixture, models = pec_grid(side, float(packet["gap"]), float(packet["loss"]),
                               float(packet["reference"]), bool(packet["fixed_tuner"]),
                               "T100", False, "pulse", "full")
    fixture_s = perf_counter() - started
    anchor, fd_direction = fixed_material(fixture)
    low, high = 0., float(models.MAX_ISO)
    if np.any(anchor < low) or np.any(anchor > high):
        raise ArithmeticError("The frozen voxel anchor left the physical scalar interval")
    if np.any(anchor - FD_STEP * fd_direction < low) or np.any(anchor + FD_STEP * fd_direction > high):
        raise ArithmeticError("The fixed finite-difference direction left the physical scalar interval")
    dispersion = 1. + 1j * models.LOSS_TANGENT / fixture.frequency
    z_background = observation.z_background[0]
    started = perf_counter()
    delta_z, electric, state_residual, state_iterations = scalar_state(fixture, anchor, dispersion)
    state_s = perf_counter() - started
    z = z_background + delta_z
    raw, _ = observation.predict_band(0, z)
    wave = observation.wave[0, 0]
    scale = float(np.asarray(observation.sigma[0]).ravel()[0]) * np.sqrt(wave.size)
    normalization = np.full(wave.size, scale)
    residual_complex = (raw[0] - wave) / normalization
    residual = np.r_[residual_complex.real, residual_complex.imag]
    started = perf_counter()
    tangent, graph = reciprocal_design(fixture, observation, z, electric, dispersion, normalization)
    tangent_s = perf_counter() - started
    tangent_action = tangent @ fd_direction
    analytic = tangent_action[:wave.size] + 1j * tangent_action[wave.size:]
    factor = 1j * fixture.omega * fixture.h**3 * dispersion
    impedance_jvp = factor * np.einsum("v,vci,vcj->ij", fd_direction, electric, electric, optimize=True)
    _, known_chain = observation.predict_band(0, z, impedance_jvp[None])
    independent_chain = known_chain[0, :, 0] / normalization
    started = perf_counter()
    plus, _, plus_residual, _ = scalar_state(fixture, anchor + FD_STEP * fd_direction, dispersion, electric)
    minus, _, minus_residual, _ = scalar_state(fixture, anchor - FD_STEP * fd_direction, dispersion, electric)
    fd_seconds = perf_counter() - started
    raw_plus, _ = observation.predict_band(0, z_background + plus)
    raw_minus, _ = observation.predict_band(0, z_background + minus)
    central = (raw_plus[0] - raw_minus[0]) / (2. * FD_STEP * normalization)
    prior = MaterialPrior((side,) * 3, anchor.size, wave.size)
    _, prior_gradient, lagged_laplacian = prior.evaluate(anchor, derivative=True)
    gradient = tangent.T @ residual + prior_gradient
    active = (((anchor <= low + 1e-11) & (gradient > 0.))
              | ((anchor >= high - 1e-11) & (gradient < 0.)))
    free = np.flatnonzero(~active)
    design = tangent[:, free].copy()
    prior_gradient_free = prior_gradient[free]
    regularizer = lagged_laplacian[free][:, free]
    diagonal = np.einsum("ij,ij->j", design, design) + regularizer.diagonal()
    shift = .012 * np.maximum(diagonal, 1e-6)
    rhs = -gradient[free]
    normal = normal_system(design, regularizer, shift)
    methods = ("woodbury", "primal_cg_legacy", "primal_cg_exact", "primal_cg_prior")
    if side <= dense_limit:
        methods += ("primal_dense",)
    records, steps = {method: [] for method in methods}, {}
    for replicate in range(repeats):
        order = replicate % len(methods)
        for method in methods[order:] + methods[:order]:
            step, details = take_step(method, design, residual, prior_gradient_free, regularizer,
                                      shift, diagonal + shift, rhs, normal)
            records[method].append(details)
            steps.setdefault(method, step)
        print(f"{side}^3 repeat {replicate + 1}/{repeats}", flush=True)
    reference = steps.get("primal_dense", steps["primal_cg_exact"])
    ref_name = "primal_dense" if "primal_dense" in steps else "primal_cg_exact"
    clipped_reference = np.clip(anchor[free] + reference, low, high)
    clipped_reference_step = clipped_reference - anchor[free]
    clipped_reference_jvp = design @ clipped_reference_step
    summaries = {}
    reference_model = .5 * (reference @ normal(reference)) - rhs @ reference
    for method, step in steps.items():
        proposed = anchor.copy()
        proposed[free] += step
        clipped = np.clip(proposed, low, high)
        summaries[method] = {
            "median_wall_s": float(np.median([rep["wall_s"] for rep in records[method]])),
            "median_cpu_s": float(np.median([rep["cpu_s"] for rep in records[method]])),
            "max_normal_relative_residual": max(rep["normal_relative_residual"] for rep in records[method]),
            "relative_direction_error": relative(step - reference, reference),
            "relative_quadratic_change_error": abs(float(records[method][0]["quadratic_change"] - reference_model))
            / max(abs(float(reference_model)), np.finfo(float).tiny),
            "relative_clipped_direction_error": relative(clipped[free] - clipped_reference, clipped_reference_step),
            "relative_clipped_tangent_error": relative(design @ (clipped[free] - clipped_reference),
                                                       clipped_reference_jvp),
            "fraction_modified_by_clipping": float(np.mean(proposed[free] != clipped[free])),
            "max_clip_displacement": float(np.max(np.abs(clipped - proposed))),
            "runs": records[method],
        }
    singular = svdvals(design, check_finite=False)
    thresholds = (1e-6, 1e-9, 1e-12)
    metadata = {
        "grid_side": side, "voxel_material_coordinates": anchor.size,
        "free_voxel_coordinates": len(free), "active_voxel_coordinates": int(np.count_nonzero(active)),
        "original_training_observation": f"{CASE}__R1 / T100 / archived native_five waves / known RF",
        "representation": "per-voxel real isotropic contrast with fixed LOSS_TANGENT; Paper 1 cell-averaged PEC VIE",
        "frequency": float(fixture.frequency), "reciprocal_complex_pairs": len(wave), "real_data_rows": len(residual),
        "relative_numerical_jacobian_rank": {str(t): int(np.count_nonzero(singular > t * singular[0]))
                                              for t in thresholds},
        "nonzero_prior_rhs_norm": float(np.linalg.norm(prior_gradient_free)),
        "state_residual": state_residual, "state_iterations": state_iterations,
        "fd_perturbed_state_residuals": [plus_residual, minus_residual],
        "fd_step": FD_STEP, "fd_relative_error": relative(central - analytic, analytic),
        "source_rf_chain_relative_error": relative(analytic - independent_chain, independent_chain),
        "fixture_wall_s": fixture_s, "common_full_state_wall_s": state_s,
        "common_reciprocal_jacobian_wall_s": tangent_s, "fd_untimed_step_wall_s": fd_seconds,
        "dense_normal_bytes": len(free)**2 * np.dtype(float).itemsize,
        "dense_full_grid_normal_bytes": anchor.size**2 * np.dtype(float).itemsize,
        "dense_reference_max_grid_side": dense_limit,
        "match_reference": ref_name, "methods": summaries,
        "primal_over_woodbury_wall_ratio": {
            method: summaries[method]["median_wall_s"] / summaries["woodbury"]["median_wall_s"]
            for method in methods if method != "woodbury"
        },
        "platform": platform.platform(), "machine": platform.machine(), "threading": threadpool_info(),
    }
    write_arrays(path.with_suffix(".npz"), anchor=anchor.reshape((side,) * 3), free=free, J=design,
                 residual=residual, prior_gradient=prior_gradient_free, shift=shift, rhs=rhs,
                 prior_data=regularizer.data, prior_indices=regularizer.indices, prior_indptr=regularizer.indptr,
                 singular_values=singular, finite_difference=central, tangent_action=analytic,
                 raw_wave_prediction=raw, state_z=z, rf_congruence=graph, **steps)
    write_json(path, metadata)
    print(f"{side}^3 FD relative {metadata['fd_relative_error']:.3g}; {path}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--grids", nargs="+", type=int, default=DEFAULT_GRIDS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dense-through", type=int, default=20)
    parser.add_argument("--out", type=Path, default=OUT / "dual_audit")
    args = parser.parse_args()
    if args.repeats < 1 or min(args.grids) < 3:
        parser.error("At least one repeat and grid sides of at least three are required")
    if os.environ.get("PM_MAXWELL_METAL") == "1":
        parser.error("The audit measures the single-thread CPU operator")
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot
    reserve_mac_memory_slot("PEC voxel data-space Woodbury audit")
    with threadpool_limits(limits=1):
        observation = center_observation(CASE)
        packet = vector.load_3d_metadata(CASE)
        for side in args.grids:
            audit_grid(side, observation, packet, args.out, args.repeats, args.dense_through)
            pec_grid.cache_clear()


if __name__ == "__main__":
    main()
