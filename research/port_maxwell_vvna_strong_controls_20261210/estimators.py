"""Passive reciprocal network fitting and local-information material objectives."""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import linalg

_PARENT = Path(__file__).resolve().parents[1] / "port_maxwell_parasitic_ceiling_break_20261209"
if str(_PARENT) not in sys.path:
    sys.path.append(str(_PARENT))

import inverse as original

RANK_RTOL = 1e-9
CUT_RTOL = 1e-3
PASSIVITY_EPS = 1e-12
ARCHIVE_OBJECTIVES = {"vvna_free", "vvna_passive"}
CENTERED_OBJECTIVES = {"vvna_cov", "vvna_passive_cov"}
OLS_OBJECTIVES = {"vvna_free_ols", "vvna_passive_ols"}
MATRIX_OLS_OBJECTIVES = {"vvna_passive_projection"}


class PassiveCoordinates:
    """Represent S by an accretive complex symmetric Cayley preimage."""

    def __init__(self, coordinates, eps=PASSIVITY_EPS):
        self.coordinates = coordinates
        self.eps = eps
        self.identity = np.eye(coordinates.shape[0])
        self.lower = np.tril_indices(len(self.identity))
        self.count = coordinates.count

    def initial(self, scattering):
        symmetric = (scattering + scattering.T) / 2
        # Y = 2(I + S)^(-1) - I. Only lift eigenvalues that prevent
        # a Cholesky factorization of Re(Y) - eps I.
        admittance = 2 * linalg.solve(
            self.identity + symmetric, self.identity, assume_a="sym", check_finite=False,
        ) - self.identity
        admittance = (admittance + admittance.T) / 2
        vals, vecs = linalg.eigh(admittance.real, check_finite=False)
        floor = 32 * np.finfo(float).eps * max(1., np.max(np.abs(vals)))
        lifted = np.maximum(vals - self.eps, floor)
        real_psd = (vecs * lifted) @ vecs.T
        factor = linalg.cholesky(real_psd, lower=True, check_finite=False)
        return np.concatenate((factor[self.lower], admittance.imag[self.coordinates.rows, self.coordinates.cols]))

    def evaluate(self, value):
        lower_part, imaginary_part = np.split(value, 2)
        factor = np.zeros_like(self.identity)
        factor[self.lower] = lower_part
        imag = np.zeros_like(self.identity)
        row, col = self.coordinates.rows, self.coordinates.cols
        imag[row, col] = imag[col, row] = imaginary_part
        inverse = linalg.solve(
            (1 + self.eps) * self.identity + factor @ factor.T + 1j * imag,
            self.identity, assume_a="sym", check_finite=False,
        )
        symmetric_inverse = (inverse + inverse.T) / 2
        scattering = 2 * symmetric_inverse - self.identity

        # dS = -2 Q dY Q, Q = (I + Y)^(-1). Parameter derivatives
        # are rank-one or rank-two, evaluated directly on upper entries.
        lower_row, lower_col = self.lower
        ql = symmetric_inverse @ factor
        real_tangent = (
            symmetric_inverse[row[:, None], lower_row] * ql[col[:, None], lower_col]
            + ql[row[:, None], lower_col] * symmetric_inverse[col[:, None], lower_row]
        )
        imag_tangent = (
            symmetric_inverse[row[:, None], row] * symmetric_inverse[col[:, None], col]
            + symmetric_inverse[row[:, None], col] * symmetric_inverse[col[:, None], row]
        )
        imag_tangent[:, row == col] *= .5
        jac = -2 * np.concatenate((real_tangent, 1j * imag_tangent), axis=1)
        return scattering, np.concatenate((jac.real, jac.imag), axis=0)


def cayley_evaluator(background, active, gamma, data, *, sigma, prior=.06):
    """Return the legal Stage 1 initial parameters and the exact evaluation."""
    coordinates = original._ReciprocalCoordinates(len(background))
    chart = PassiveCoordinates(coordinates)
    observation = original._LoadedData(active, gamma, data, sigma, 1, None, None)
    initial = chart.initial(background)
    return initial, _cayley_problem(chart, observation, coordinates.pack(background), prior)


def _cayley_problem(chart, observation, center, prior):
    def evaluate(value):
        scattering, chart_jac = chart.evaluate(value)
        residual, wave_jac, _, waves, sse = observation.evaluate(
            scattering, chart.coordinates.jacobian, np.empty(0),
        )
        ridge = (chart.coordinates.pack(scattering) - center) / prior
        return original._Evaluation(
            np.concatenate((residual, ridge)),
            np.concatenate((wave_jac @ chart_jac, chart_jac / prior)),
            waves, scattering, sse,
        )

    return evaluate


def prepare_stage1(model, active, gamma, data, *, sigma, archived=None,
                   prior=.06, max_nfev=48, max_seconds=6., rank_rtol=RANK_RTOL, warm_nfev=None):
    """Fit passive S or profile an existing canonical free-S endpoint."""
    started = perf_counter()
    deadline = original._deadline(started, max_seconds)
    if not (0 < rank_rtol < 1 and np.isfinite(prior) and prior > 0):
        raise ValueError("stage I needs a rank tolerance in (0, 1) and a positive finite S prior")
    if max_nfev < 1:
        raise ValueError("stage I needs at least one evaluation")
    if warm_nfev is not None and not 0 <= warm_nfev < max_nfev:
        raise ValueError("warm stage must leave at least one evaluation for the final prior")

    coordinates = original._ReciprocalCoordinates(model.ports)
    observation = original._LoadedData(active, gamma, data, sigma, 1, None, None)
    cable = np.empty(0)
    background, _ = original._scattering(model, np.zeros(np.prod(model.shape)), False)
    center = coordinates.pack(background)
    warm_trace = []
    prefix_time = None
    numeric_parameters = np.empty(0)
    if archived is None:
        chart = PassiveCoordinates(coordinates)
        initial = chart.initial(background)
        initial_scattering, _ = chart.evaluate(initial)
        warm_budget = max_nfev // 4 if warm_nfev is None else warm_nfev
        trace = []
        nfev = 0
        if warm_budget:
            warm = original._least_squares(
                _cayley_problem(chart, observation, center, prior / 4), initial,
                started, deadline, warm_budget, trace_material=len(initial),
            )
            warm_trace = warm.trace
            initial = warm.value
            nfev = warm.nfev
        if deadline is None or perf_counter() < deadline or not warm_budget:
            solution = original._least_squares(
                _cayley_problem(chart, observation, center, prior), initial,
                started, deadline, max_nfev - warm_budget, trace_material=len(initial),
            )
            trace = solution.trace
            nfev += solution.nfev
        else:
            solution = warm
        numeric_parameters = solution.value
        stop = solution.stop
        success = solution.success
        if deadline is not None and perf_counter() >= deadline:
            success = False
            stop = "no network evaluation completed within the Stage 1 wall-clock limit"
            # Finish on the longest available legal prefix. The warm and final
            # objectives use different prior scales, so select within one phase.
            for phase in (trace, warm_trace):
                completed = [row for row in phase if row["elapsed"] <= max_seconds and "x" in row]
                if completed:
                    best = min(completed, key=lambda row: row["objective_sse"])
                    numeric_parameters = np.asarray(best["x"])
                    prefix_time = best["elapsed"]
                    stop = "Stage 1 wall-clock limit, saved in-budget network prefix"
                    break
            if prefix_time is None:
                numeric_parameters = chart.initial(background)
        matrix, _ = chart.evaluate(numeric_parameters)
        estimate, signs, branch = original._background_branch(
            matrix, background, active, observation.gamma, coordinates,
        )
        for row in warm_trace + trace:
            row.pop("x", None)
        carried_seconds = 0.
    else:
        # The stored endpoint has already been canonicalized by the parent.
        estimate = np.asarray(archived["S"])
        if estimate.shape != coordinates.shape:
            raise ValueError("archive S has the wrong port dimensions")
        if np.any(archived.get("log_d", 0.) != 0):
            raise ValueError("this comparison uses calibrated regime-I observations")
        initial_scattering = background
        signs = np.ones(model.ports)
        branch = "archived_canonical_blank"
        nfev = int(archived["nfev"])
        stop = str(archived["stop"])
        success = bool(archived.get("success", False))
        carried_seconds = float(archived["seconds"])
        trace = []

    network_seconds = perf_counter() - started
    residual, network_jac, cable_jac, waves, stage1_sse = observation.evaluate(
        estimate, coordinates.jacobian, cable,
    )
    whiten, offset, factor, singular = original._profile(residual, network_jac, cable_jac, rank_rtol)
    rank = len(whiten)
    if rank == 0:
        raise ValueError("no nonzero network sensitivity survives SVD truncation")
    retained = singular[:rank]
    _, blank_jac, _, _, _ = observation.evaluate(background, coordinates.jacobian, cable)
    # Match the mean per-coordinate Fisher precision of the legal blank.
    # The Frobenius objective gets the analogous nonorthogonal-metric correction.
    blank_rms_gain = float(np.linalg.norm(blank_jac) / np.sqrt(len(center)))
    frobenius_scale = np.tile(np.where(coordinates.rows == coordinates.cols, 1., np.sqrt(2.)), 2)
    blank_frobenius_gain = float(np.linalg.norm(blank_jac) / np.linalg.norm(frobenius_scale))
    spectrum = linalg.svdvals(estimate, check_finite=False)
    if archived is None and spectrum[0] > 1. + 1e-12:
        raise ArithmeticError("passive Cayley endpoint exceeds the passivity tolerance")
    active_seconds = perf_counter() - started
    return {
        "S": estimate, "prediction": waves, "log_d": observation.log_d(cable),
        "background_S": background, "initial_S": initial_scattering,
        "initial_blank_relative": float(linalg.norm(initial_scattering - background) / linalg.norm(background)),
        "data_sse": stage1_sse, "parameter_count": len(center),
        "rank": rank, "rank_rtol": rank_rtol, "rank_cutoff": float(singular[0] * rank_rtol),
        "informed_rank_vs_prior": int(np.count_nonzero(singular > 1. / prior)),
        "singular_values": singular, "retained_right_vectors": whiten / retained[:, None],
        "condition_fisher_retained": float((retained[0] / retained[-1]) ** 2),
        "condition_fisher_full": float((singular[0] / singular[-1]) ** 2)
        if rank == len(center) else np.inf,
        "damping_delta": float(retained[-1] ** 2),
        "covariance_factor": factor, "gls_whitener": whiten, "score_offset": offset,
        "network_jac": network_jac, "wave_residual": residual,
        "sigma_max": float(spectrum[0]), "scattering_singular_values": spectrum,
        "gauge_signs": signs, "gauge_rule": branch,
        "cayley_parameters": numeric_parameters, "cayley_eps": PASSIVITY_EPS,
        "blank_rms_gain": blank_rms_gain, "blank_frobenius_gain": blank_frobenius_gain,
        "success": success, "stop": stop, "nfev": nfev, "warm_trace": warm_trace, "trace": trace,
        "evaluation_limit": max_nfev,
        "seconds": carried_seconds + active_seconds, "profile_or_fit_seconds": active_seconds,
        "network_seconds": network_seconds if archived is None else carried_seconds,
        "profile_seconds": active_seconds - network_seconds, "prefix_time": prefix_time,
        "archive_seconds": carried_seconds, "archived": archived is not None,
    }


def material_objective(stage1, method, damping="exact"):
    """Build a material cost in normalized data units and the shared S chart."""
    coordinates = original._ReciprocalCoordinates(len(stage1["S"]))
    estimate = coordinates.pack(stage1["S"])
    if damping not in ("exact", "damped", "cut"):
        raise ValueError("damping must be exact, damped, or cut")
    offset = 0.
    if method in ARCHIVE_OBJECTIVES | CENTERED_OBJECTIVES:
        operator = stage1["gls_whitener"]
        if method in ARCHIVE_OBJECTIVES:
            offset = stage1["score_offset"]
        if damping == "damped":
            if method not in CENTERED_OBJECTIVES:
                raise ValueError("damping is defined for the centered Fisher controls")
            retained = stage1["singular_values"][:stage1["rank"]]
            regularized = np.sqrt(retained**2 + stage1["damping_delta"])
            operator = regularized[:, None] * stage1["retained_right_vectors"]
        if damping == "cut":
            if method not in CENTERED_OBJECTIVES:
                raise ValueError("increased SVD truncation is defined for centered Fisher controls")
            retained = stage1["singular_values"][:stage1["rank"]]
            operator = operator[retained > retained[0] * CUT_RTOL]
    elif method in OLS_OBJECTIVES | MATRIX_OLS_OBJECTIVES:
        if damping != "exact":
            raise ValueError("OLS does not use Fisher damping")
        if method in OLS_OBJECTIVES:
            operator = np.eye(len(estimate)) * stage1["blank_rms_gain"]
        else:
            weights = np.tile(np.where(coordinates.rows == coordinates.cols, 1., np.sqrt(2.)), 2)
            operator = np.diag(weights * stage1["blank_frobenius_gain"])
    else:
        raise ValueError(f"unknown material objective {method}")

    def objective(scattering, derivative):
        residual = operator @ (coordinates.pack(scattering) - estimate) + offset
        return residual, operator @ coordinates.real_jac(derivative), scattering

    return objective


def fit_stage2(model, stage1, active, gamma, data, *, sigma, method, damping="exact",
               lam=1., max_seconds=12., max_nfev=45, x0=.12, bounds=(0., 4.),
               prior=.75, smooth_prior=.55):
    """Run just the material fit and charge its own plus the carried network time."""
    started = perf_counter()
    if not np.isfinite(lam) or lam < 0 or (lam == 0 and method not in MATRIX_OLS_OBJECTIVES):
        raise ValueError("lambda must be positive and finite except in the unpenalized projection")
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    deadline = None if max_seconds is None else started + max_seconds - stage1["seconds"]
    prior_scales = (prior / np.sqrt(lam), smooth_prior / np.sqrt(lam)) if lam else (np.inf, np.inf)
    material = original._material_problem(model, x0, bounds, *prior_scales)
    objective = material_objective(stage1, method, damping)
    solution = original._solve_material(model, objective, material, started, deadline, max_nfev)
    stop, success = solution.stop, solution.success
    final_scattering = solution.evaluation.scattering
    x = solution.value.copy()
    material_sse = solution.evaluation.data_sse
    predicted = original.raw_waves(final_scattering, active, gamma, stage1["log_d"])
    observation = original._Waves(data, sigma, len(active))
    waves_residual = observation.residual(predicted)
    seconds = perf_counter() - started
    eligible = max_seconds is None or stage1["seconds"] + seconds <= max_seconds
    prefix_fallback = False
    prefix_time = None
    if not eligible:
        remaining = max_seconds - stage1["seconds"]
        prefixes = [row for row in solution.trace if row["elapsed"] <= remaining and "x" in row]
        success = False
        if prefixes:
            chosen = min(prefixes, key=lambda row: row["objective_sse"])
            x = np.asarray(chosen["x"])
            final_scattering, derivative = original._scattering(model, x, True)
            predicted = original.raw_waves(final_scattering, active, gamma, stage1["log_d"])
            waves_residual = observation.residual(predicted)
            residual = objective(final_scattering, derivative)[0]
            material_sse = float(residual @ residual)
            prefix_time = stage1["seconds"] + chosen["elapsed"]
            eligible = True
            prefix_fallback = True
            stop = "wall-clock limit, saved in-budget material prefix"
        else:
            stop = "no physical material evaluation completed within the wall-clock limit"
        seconds = perf_counter() - started

    return {
        "method": method, "x": x, "S": final_scattering, "prediction": predicted,
        "log_d": stage1["log_d"], "success": success, "stop": stop, "nfev": solution.nfev,
        "trace": solution.trace, "seconds": stage1["seconds"] + seconds, "stage2_seconds": seconds,
        "gls_sse": material_sse, "data_sse": float(waves_residual @ waves_residual),
        "stage1": stage1, "damping": damping, "lambda": float(lam),
        "in_budget": eligible, "prefix_fallback": prefix_fallback, "prefix_time": prefix_time,
    }


def relative_directional_error(evaluate, point, direction, step=1e-6):
    """Compare a residual's centered difference and its analytic direction."""
    _, jacobian = evaluate(point)
    shifted_plus = evaluate(point + step * direction)[0]
    shifted_minus = evaluate(point - step * direction)[0]
    centered = (shifted_plus - shifted_minus) / (2 * step)
    predicted = jacobian @ direction
    return float(linalg.norm(centered - predicted) / max(linalg.norm(predicted), linalg.norm(centered), 1e-30))
