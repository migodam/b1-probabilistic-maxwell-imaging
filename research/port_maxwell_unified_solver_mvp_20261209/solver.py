"""Matched DBIM variants and replay of the archived measured-port Born start."""

from collections import Counter
from pathlib import Path
import sys
from time import perf_counter, process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

HERE = Path(__file__).resolve().parent
for sibling in ("paper1_unified_benchmark_20261208", "port_maxwell_prsom_material_subspace_20261209",
                "port_maxwell_pfc_ie_20261209"):
    sys.path.insert(0, str(HERE.parent / sibling))

import archived
from backend_fit import Deadline, sym
from inverse import WaveBand, initial_image
from material_subspace import _real_design, _tm_layout, _tm_linearize, woodbury_direction
from prsom import vector_geometry


PRIMARY = ("zero_loose", "zero_tight2", "zero_tight3", "zero_tight4", "zero_woodbury",
           "classic", "pf", "adaptive")
CONTROL = ("zero_jacobi_loose", "pf_gated")
METHODS = PRIMARY + CONTROL
TOLERANCE = {"zero_loose": .045, "zero_jacobi_loose": .045, "zero_tight2": 1e-2,
             "zero_tight3": 1e-3, "zero_tight4": 1e-4, "classic": 1e-4, "pf": 1e-4,
             "pf_gated": 1e-4}
TIGHT_CAP = 256
PF_NOISE_GATE = .5


def adaptive_tolerance(step, accepted, stalls, previous=.045):
    """Tighten on actual nonlinear progress or a plateau, independently of wall budget."""
    if step >= 12 or accepted >= 8 or stalls >= 2:
        return min(previous, 1e-4)
    if step >= 5 or accepted >= 3:
        return min(previous, 1e-3)
    return previous


def _clip_step(x, direction, free, low, high):
    updated = x.copy()
    updated[free] += direction
    return np.clip(updated, low, high)


def solve_linear(J, prior, shift, gradient, budget, method, tolerance, maxiter, trace, *,
                 outer, residual=None, prior_gradient=None, precondition=None,
                 precondition_name="jacobi", check_deadline=None):
    """Time the same reciprocal normal problem and retain the recomputed residual."""
    check = budget.check if check_deadline is None else check_deadline
    wall, cpu = perf_counter(), process_time()
    record = {"iteration": outer, "started_s": budget.elapsed(), "free_coordinates": len(gradient),
              "real_rows": J.shape[0], "requested_tolerance": tolerance,
              "requested_iteration_cap": maxiter, "iterations": 0,
              "linear_method": method, "preconditioner": precondition_name, "status": "interrupted"}
    trace.append(record)

    def action(v):
        return J.T @ (J @ v) + prior @ v + shift * v

    try:
        check()
        if method == "woodbury":
            rhs_residual = np.zeros(J.shape[0]) if residual is None else residual
            rhs_prior = gradient if prior_gradient is None else prior_gradient
            substeps = Counter()
            direction = woodbury_direction(J, rhs_residual, rhs_prior, prior, shift,
                                           clock=budget, diagnostics=substeps)
            record.update(substeps)
            flag = 0
        else:
            if precondition is None:
                diag = np.einsum("ij,ij->j", J, J) + prior.diagonal() + shift
                precondition = lambda v: v / diag
            else:
                precondition = precondition()
            record["setup_wall_s"] = perf_counter() - wall

            def count(_):
                record["iterations"] += 1
                check()

            op = LinearOperator((len(gradient),) * 2, matvec=action, dtype=float)
            conditioned = LinearOperator(op.shape, matvec=precondition, dtype=float)
            direction, flag = cg(op, -gradient, M=conditioned, rtol=tolerance, atol=0.,
                                 maxiter=maxiter, callback=count)
        record["solver_info"] = int(flag)
        record["solver_wall_s"] = perf_counter() - wall
        check()
        normal = action(direction)
        rhs_norm = float(np.linalg.norm(gradient))
        magnitude = float(np.linalg.norm(normal + gradient))
        record.update(normal_absolute_residual=magnitude, normal_rhs_norm=rhs_norm,
                      normal_relative_residual=magnitude / max(rhs_norm, np.finfo(float).tiny),
                      quadratic_change=float(.5 * (direction @ normal) + gradient @ direction),
                      status="completed")
        check()
        return direction, flag
    finally:
        record["wall_s"] = perf_counter() - wall
        record["cpu_s"] = process_time() - cpu
        record["finished_s"] = budget.elapsed()


def _impedance_chart(raw_chart, u_background):
    q = archived.inv(raw_chart.q - u_background)
    return archived.WaveMap(raw_chart.a + raw_chart.k @ q @ raw_chart.k.T, q, q @ raw_chart.k.T)


def _init_band(*, b, z, kappa, green, wave_map, measured, rows, cols, normalized_sigma, bilinear):
    nport = len(z)
    name = SimpleNamespace(B=b, C=kappa * b.T, Zb=z, kappa=kappa, wave_maps=(wave_map,), rows=rows, cols=cols,
                           grid_shape=(b.shape[0],), components=1, layout="cell", sigma=normalized_sigma,
                           observed=measured[rows, cols][None], Goc=green,
                           observed_matrix=lambda: sym(measured),
                           to_wave=lambda dz: wave_map.wave(z + dz),
                           to_impedance=lambda w: wave_map.impedance(w) - z,
                           bilinear_tangent=lambda x, left, right: bilinear(left, right),
                           tangent=lambda x, left: bilinear(left, left), nport=nport)
    return WaveBand(name)


def vector_init_band(objective):
    band = objective.bands[0]
    observation = objective.observation
    wave_map = _impedance_chart(observation.maps[0], archived.inv(observation.zero_impedance[0]))
    geometry = vector_geometry(band)
    z = archived.inv(band.u_background)
    b = geometry.feedback
    kappa = np.vdot(band.open_drive.T, band.open_receiver) / np.vdot(band.open_drive, band.open_drive)
    n = len(z)
    rows, cols = np.triu_indices(n)
    measured = np.empty((n, n), dtype=complex)
    measured[rows, cols] = measured[cols, rows] = objective.waves[0, 0]
    modes = band.electric.modes if band.components == 2 else band.chart.iso

    def bilinear(left, right):
        a, b_ = band.spatial_read(left), band.spatial_read(right)
        product = np.einsum("vcp,vcq->vpq", a, b_, optimize=True)
        scalar = (modes.T @ product.reshape(band.spatial, n * n)).reshape(-1, n, n)
        result = np.zeros((n, n, len(objective.low)), dtype=complex)
        result[:, :, :band.n_iso] = (kappa * band.dispersion) * np.moveaxis(scalar, 0, -1)
        return result

    green = archived.reciprocal_operator(len(b), lambda v: geometry.apply(v, objective.clock.check))
    chart = _init_band(b=b, z=z, kappa=kappa, green=green, wave_map=wave_map, measured=measured,
                       rows=rows, cols=cols, normalized_sigma=objective.sigma[0, 0], bilinear=bilinear)
    return chart


def tm_init_band(history, adapter, fit):
    term, block = history.term, history.block
    n = len(fit)
    full = archived.tm_raw_map(adapter.link.A, adapter.link.T, adapter.link.D + adapter.shift,
                               archived.inv(adapter.anchor_z))
    offset = full.offset[np.ix_(fit, fit)]
    z = archived.inv(offset - term.offset)
    b = block.B @ z
    c = z @ block.S_rx
    kappa = np.vdot(b.T, c) / np.vdot(b, b)
    mismatch = np.linalg.norm(c - kappa * b.T) / np.linalg.norm(c)
    if mismatch > 1e-10:
        raise ArithmeticError(f"TM open-port reciprocal scaling has relative defect {mismatch:g}")

    def opened(values):
        history.budget.check()
        block.counts["pf_open_green_rhs"] = block.counts.get("pf_open_green_rhs", 0) + values.shape[1]
        return block.apply_G(values) + block.B @ (c @ values)

    has_loss = history.limits[1] > 0.

    def bilinear(left, right):
        jac = kappa * np.einsum("vi,vj->ijv", left, right, optimize=True)
        return np.concatenate((jac, 1j * jac), axis=-1) if has_loss else jac

    rows, cols = np.indices((n, n)).reshape(2, -1)
    likelihood, normalized_scale = _tm_layout(term)
    wave_map = archived.WaveMap(offset, np.zeros_like(z), np.eye(n))
    green = archived.reciprocal_operator(len(b), opened)
    return _init_band(b=b, z=z, kappa=kappa, green=green, wave_map=wave_map, measured=likelihood.observed_target,
                      rows=rows, cols=cols, normalized_sigma=normalized_scale / np.sqrt(n*n), bilinear=bilinear)


def _eiv(chart, k, sigma, covariance):
    native = chart.band.wave_maps[0]
    n = chart.nport
    i, j = np.triu_indices(n)
    delta = chart.imp_measured()
    matrix = native.offset - chart.observed_matrix
    pull = np.linalg.solve(matrix.T, native.L.T).T
    directions = np.zeros((len(i), n, n), dtype=complex)
    rows = np.arange(len(i))
    directions[rows, i, j] = directions[rows, j, i] = 1.
    raw_delta = chart.observed_matrix - chart.s0
    if covariance is not None:
        rx, tx = covariance
        combine = np.zeros((len(i), n*n))
        combine[rows, i*n+j] = combine[rows, j*n+i] = .5
        combine[i == j] *= 2.
        variances = combine @ np.kron(rx, tx) @ combine.T
        correlate = np.linalg.cholesky(sym(variances) if np.isrealobj(variances)
                                       else .5*(variances + variances.conj().T))
        directions = np.einsum("qab,qs->sab", directions, correlate, optimize=True)
        raw_delta = chart.observed.reshape(n, n) - chart.s0
        white = np.linalg.solve(np.linalg.cholesky(rx), raw_delta)
        white = np.linalg.solve(np.linalg.cholesky(tx), white.T).T
    else:
        white = chart.read_wave(raw_delta)
    noise = float(sigma) * np.linalg.norm(k @ (pull @ directions @ pull.T))
    signal = np.linalg.norm(k @ delta)
    relative = float(noise / max(signal, np.finfo(float).tiny))
    cond = float(np.linalg.cond(matrix))
    raw = np.linalg.norm(chart.observed - chart.read_wave(chart.s0)) / (np.sqrt(len(chart.observed)) * sigma)
    keep = bool(relative <= PF_NOISE_GATE and cond < 1e8)
    target_drive = np.linalg.solve(chart.D + delta, native.L)
    baseline_field = chart.band.B @ target_drive
    correction = chart.band.B @ (k @ delta @ target_drive)
    return {"pf_feedback_eiv_ratio": relative, "pf_feedback_eiv_limit": PF_NOISE_GATE,
            "pf_eligible": keep, "inverse_wave_condition": cond, "raw_increment_rms_sigma": float(raw),
            "raw_sigma": sigma, "white_increment_rms_sigma": float(np.linalg.norm(white) / (np.sqrt(white.size) * sigma)),
            "pf_loaded_drive_correction_relative": float(np.linalg.norm(correction) /
                                                        max(np.linalg.norm(baseline_field), np.finfo(float).tiny))}


def born_start(method, chart, prior, low, high, clock, sigma, covariance=None, telemetry=None):
    started = perf_counter()
    detail = {} if telemetry is None else telemetry
    detail["requested"] = method
    initializer = "born"
    if method in ("pf", "pf_gated"):
        clock.check()
        fitted_k = chart.k("pf_born", chart.imp_measured())
        detail.update(_eiv(chart, fitted_k, sigma, covariance))
        if method == "pf" or detail["pf_eligible"]:
            chart.k = lambda kind, y: fitted_k
            initializer = "pf_born"
    detail["initializer_used"] = initializer
    material, states = initial_image([chart], initializer, prior, low, high, clock)
    detail.update(stop=states["linear_stop"], **states)
    detail["born_wall_s"] = perf_counter() - started
    detail["initialize_finished_s"] = clock.elapsed()
    return material


def vector_fit(objective, iterations, method, linear_trace, start_detail):
    """The Paper 1 vector LM and clip with only the normal-step method switched."""
    material = np.zeros_like(objective.low)
    result = objective.trial(material)
    objective.audit(material, result, 0, initializer="zero")
    if method in ("classic", "pf", "pf_gated"):
        began = perf_counter()
        chart = vector_init_band(objective)
        material = born_start(method, chart, objective.prior, objective.low, objective.high, objective.clock,
                              float(objective.sigma[0, 0, 0]), telemetry=start_detail)
        result = objective.trial(material)
        objective.audit(material, result, 0, initializer=start_detail["initializer_used"])
        start_detail["wall_through_first_original_audit_s"] = perf_counter() - began
    damping, accepted, stalls, tolerance = .012, 0, 0, .045
    refresh = True
    for step in range(1, iterations + 1):
        objective.clock.check()
        if refresh:
            J = objective.tangent(material, result)
            residual = np.r_[result[2].real, result[2].imag]
            _, prior_grad, full_prior = objective.prior.evaluate(material, derivative=True)
            gradient = J.T @ residual + prior_grad
            active = (((material <= objective.low + 1e-11) & (gradient > 0.))
                      | ((material >= objective.high - 1e-11) & (gradient < 0.)))
            free = np.flatnonzero(~active)
            if not len(free) or np.linalg.norm(gradient[free], np.inf) < 2e-6:
                return "projected gradient tolerance"
            design = J[:, free].copy()
            prior = full_prior[free][:, free]
            diag = np.sum(design * design, axis=0) + prior.diagonal()
        shift = damping * np.maximum(diag, 1e-6)
        if method == "adaptive":
            tolerance = adaptive_tolerance(step, accepted, stalls, tolerance)
        else:
            tolerance = TOLERANCE.get(method)
        direct = method == "zero_woodbury"
        cap = min(TIGHT_CAP, len(free)) if tolerance is not None and tolerance < .045 else 42
        jacobi = diag + shift
        direction, info = solve_linear(
            design, prior, shift, gradient[free], objective.clock, "woodbury" if direct else "cg",
            tolerance, None if direct else cap, linear_trace, outer=step, residual=residual,
            prior_gradient=prior_grad[free], precondition_name="none" if direct else "jacobi",
            precondition=lambda: lambda v: v / jacobi)
        proposed = _clip_step(material, direction, free, objective.low, objective.high)
        if np.linalg.norm(proposed - material) < 1e-8:
            return "projected step tolerance"
        try:
            trial = objective.trial(proposed, result)
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            damping *= 8.
            refresh = False
            stalls += 1
            objective.trace.append({"iteration": step, "wall_s": objective.clock.elapsed(), "selected": False,
                                    "rejected_state": str(exc)})
            if damping >= 1e5:
                return "repeated state failures"
            continue
        objective.audit(proposed, trial, step, damping=damping, cg_info=int(info))
        refresh = trial[0] < result[0]
        if refresh:
            material, result = proposed, trial
            damping = max(damping / 2.5, 1e-5)
            accepted += 1
            stalls = 0
        else:
            damping *= 7.
            stalls += 1
            if damping >= 1e5:
                return "damped step stalled"
    return "iteration limit"


def tm_fit(history, adapter, fit, method, linear_trace, start_detail, raw_sigma, covariance):
    """Use the original bounded TM loop, damping, tolerance exits and full-wave audit."""
    import graft_refinement as historical

    likelihood, scale = _tm_layout(history.term)
    n = history.prior.size
    channels = 2 if history.limits[1] > 0. else 1
    low = np.zeros(n * channels)
    high = np.repeat(history.limits[:channels], n)
    chi = np.zeros(n, complex)
    if method in ("classic", "pf", "pf_gated"):
        began = perf_counter()
        history.audit(chi, None, 0, 0)
        chart = tm_init_band(history, adapter, fit)

        class Prior:
            def evaluate(self, material, derivative=False):
                contrast = material[:n] + 1j * material[n:] if channels == 2 else material
                value = history.prior.value(contrast)
                if not derivative:
                    return value
                lagged = history.prior._lagged_laplacian(contrast)
                gradient = (lagged @ material.reshape(channels, n).T).T.ravel()
                return value, gradient, lagged

        material = born_start(method, chart, Prior(), low, high, history.budget, raw_sigma, covariance, start_detail)
        chi = material[:n] + 1j * material[n:] if channels == 2 else material
        start_detail["wall_before_first_warm_audit_s"] = perf_counter() - began

    full_prior = None
    current_model = None
    adaptive = .045

    def linearization(block, term, candidate, channels, counts):
        jacobian, residual = _tm_linearize(history, candidate, likelihood, scale)
        return np.asarray(_real_design(jacobian, channels), order="F"), np.r_[residual.real, residual.imag]

    def direction(model, gradient, free, budget):
        nonlocal current_model, full_prior, adaptive
        if model is not current_model:
            full_prior = sparse.block_diag((model.laplacian,)*channels, format="csr") if channels == 2 else model.laplacian
            current_model = model
        outer = model.counts["tv_outer_iterations"]
        if method == "adaptive":
            adaptive = adaptive_tolerance(outer, model.counts["accepted_steps"],
                                         model.counts["tv_material_projected_gradient_fallbacks"], adaptive)
        tolerance = adaptive if method == "adaptive" else TOLERANCE.get(method)
        legacy = method == "zero_loose"
        direct = method == "zero_woodbury"
        cap = min(36 if tolerance == .045 else TIGHT_CAP, len(free))
        selected = full_prior[free][:, free]
        design = model.design[:, free].copy()
        jacobi = model.diagonal[free]
        selected_direction, _ = solve_linear(
            design, selected, model.lm_shift, gradient[free], budget,
            "woodbury" if direct else "cg", tolerance, None if direct else cap, linear_trace,
            outer=outer, precondition=(lambda: model.preconditioner(free)) if legacy else (lambda: lambda v: v / jacobi),
            precondition_name="historical sparse TV + damping" if legacy else "none" if direct else "jacobi")
        output = np.zeros_like(gradient)
        output[free] = selected_direction
        return output

    with patch.object(historical, "_real_linearization", linearization), patch.object(historical, "_pcg_direction", direction):
        return historical.dbim_gn(history, chi, None, update_nuisance_every=0)
