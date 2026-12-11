"""Reciprocal network recovery from coded loads and local Fisher material targets."""

from functools import lru_cache
from time import perf_counter, process_time

import numpy as np
from scipy import linalg

# Ridge precisions are centered on the historical 0.06 component-scale blank
# prior. Each candidate is scored on every deleted training load code.
LAMBDA_GRID = (4 / .06**2, 1 / .06**2, .25 / .06**2)
PASSIVITY_EPS = 1e-12
RANK_RTOL = 1e-9


def pack(matrix):
    """Pack a reciprocal complex matrix as [Re upper, Im upper]."""
    entries = np.asarray(matrix)[np.triu_indices(len(matrix))]
    return np.r_[entries.real, entries.imag]


class _Coordinates:
    def __init__(self, ports, passive):
        self.passive = passive
        self.identity = np.eye(ports)
        self.row, self.col = np.triu_indices(ports)
        self.lower_row, self.lower_col = np.tril_indices(ports)
        self.diagonal = self.row == self.col
        self.count = len(self.row)

    def initial(self, background):
        if not self.passive:
            return pack(background)

        # Y = (I-S)(I+S)^-1. Re(Y) is positive semidefinite for a
        # passive blank, with a finite interior floor for the Cholesky chart.
        y = 2 * linalg.solve(
            self.identity + background, self.identity,
            assume_a="sym", check_finite=False,
        ) - self.identity
        y = (y + y.T) / 2
        values, vectors = linalg.eigh(y.real, check_finite=False)
        floor = 32 * np.finfo(float).eps * max(1., np.max(np.abs(values)))
        lifted = (vectors * np.maximum(values - PASSIVITY_EPS, floor)) @ vectors.T
        factor = linalg.cholesky(lifted, lower=True, check_finite=False)
        return np.r_[factor[self.lower_row, self.lower_col], y.imag[self.row, self.col]]

    def matrix(self, parameters):
        real, imaginary = np.split(parameters, 2)
        matrix = np.empty(self.identity.shape, dtype=complex)
        matrix.imag[self.row, self.col] = matrix.imag[self.col, self.row] = imaginary
        if not self.passive:
            matrix.real[self.row, self.col] = matrix.real[self.col, self.row] = real
            return matrix, None, None

        factor = np.zeros_like(self.identity)
        factor[self.lower_row, self.lower_col] = real
        matrix.real = (1 + PASSIVITY_EPS) * self.identity + factor @ factor.T
        inverse = linalg.solve(matrix, self.identity, assume_a="sym", check_finite=False)
        inverse = (inverse + inverse.T) / 2
        return 2 * inverse - self.identity, inverse, factor

    def complex_tangent(self, source_left, source_right, factor=None):
        row, col = self.row, self.col
        symmetric = (
            source_left[..., row] * source_right[..., col]
            + source_left[..., col] * source_right[..., row]
        )
        symmetric[..., self.diagonal] *= .5
        if factor is None:
            return np.concatenate((symmetric, 1j * symmetric), axis=-1)

        # For S = 2Q - I, dS = -2 Q dY Q. dRe(Y) = dL L.T + L dL.T.
        # Here source_left and source_right already contain Q.
        left_factor = source_left @ factor
        right_factor = source_right @ factor
        lower_row, lower_col = self.lower_row, self.lower_col
        real = (
            source_left[..., lower_row] * right_factor[..., lower_col]
            + left_factor[..., lower_col] * source_right[..., lower_row]
        )
        return -2 * np.concatenate((real, 1j * symmetric), axis=-1)


class _Loaded:
    def __init__(self, ports, active, gamma, wave, sigma):
        self.active = active
        self.hidden = np.setdiff1d(np.arange(ports), active)
        self.gamma = gamma
        self.wave = wave
        self.sigma = sigma
        self.row, self.col = np.triu_indices(len(active))
        self.hidden_eye = np.eye(len(self.hidden))

    def forward(self, matrix):
        """Exact diagonal-load termination, with transfers for its derivative."""
        hidden = self.hidden
        sba = matrix[np.ix_(hidden, self.active)]
        sbb = matrix[np.ix_(hidden, hidden)]
        transfer = np.zeros((len(self.gamma), len(matrix), len(self.active)), dtype=complex)
        transfer[:, self.active, :] = np.eye(len(self.active))
        transfer[:, hidden, :] = np.linalg.solve(
            self.hidden_eye - self.gamma[..., None] * sbb,
            self.gamma[..., None] * sba,
        )
        waves = matrix[self.active] @ transfer
        return waves, transfer

    def residual(self, prediction):
        delta = (prediction[:, self.row, self.col] - self.wave[:, self.row, self.col]) / self.sigma
        return np.r_[delta.real.ravel(), delta.imag.ravel()]

    def jacobian(self, coordinates, transfer, inverse=None, factor=None):
        # The transpose, rather than adjoint, is required by reciprocity:
        # dW_c = T_c.T dS T_c.
        directions = transfer.transpose(0, 2, 1)
        if inverse is not None:
            directions = directions @ inverse
        tangent = coordinates.complex_tangent(
            directions[:, self.row], directions[:, self.col], factor,
        ).reshape(-1, 2 * coordinates.count) / self.sigma
        return np.concatenate((tangent.real, tangent.imag), axis=0)


def _ridge_jacobian(coordinates, inverse, factor):
    if factor is None:
        return np.eye(2 * coordinates.count)
    tangent = coordinates.complex_tangent(
        inverse[coordinates.row], inverse[coordinates.col], factor,
    )
    return np.concatenate((tangent.real, tangent.imag), axis=0)


def _solve(coordinates, observation, initial, center, penalty, max_nfev):
    """Run a bounded LM fit with exact derivatives and safely reject bad trials."""
    began, began_cpu = perf_counter(), process_time()
    value = initial.copy()
    weight = np.sqrt(penalty)

    def evaluate(candidate):
        scattering, inverse, factor = coordinates.matrix(candidate)
        waves, transfer = observation.forward(scattering)
        wave_residual = observation.residual(waves)
        ridge_residual = weight * (pack(scattering) - center)
        residual = np.r_[wave_residual, ridge_residual]
        return scattering, inverse, factor, transfer, residual, float(residual @ residual)

    current = evaluate(value)
    nfev, njev, accepted = 1, 0, 0
    damping = 1e-3
    stop = "evaluation_limit"
    gradient_inf = None
    update_model = True
    while nfev < max_nfev:
        if update_model:
            _, inverse, factor, transfer, residual, cost = current
            wave_jac = observation.jacobian(coordinates, transfer, inverse, factor)
            if coordinates.passive:
                jac = np.concatenate((wave_jac, weight * _ridge_jacobian(coordinates, inverse, factor)))
                normal = linalg.blas.dsyrk(1., jac.T)
                gradient = jac.T @ residual
            else:
                normal = linalg.blas.dsyrk(1., wave_jac.T)
                normal.flat[::len(normal) + 1] += penalty
                data_size = len(wave_jac)
                gradient = wave_jac.T @ residual[:data_size] + weight * residual[data_size:]
            njev += 1
            diagonal = np.maximum(normal.diagonal(), normal.diagonal().max() * 1e-12)
            gradient_inf = float(np.max(np.abs(gradient) / np.sqrt(diagonal)))
            if gradient_inf <= 1e-6 * max(1., np.sqrt(cost)):
                stop = "scaled_gradient"
                break
            update_model = False

        system = normal.copy()
        system.flat[::len(system) + 1] += damping * diagonal
        step = linalg.cho_solve(
            linalg.cho_factor(system, check_finite=False), -gradient, check_finite=False,
        )
        step_norm = np.linalg.norm(step)
        if step_norm <= 1e-10 * (1 + np.linalg.norm(value)):
            stop = "small_step"
            break

        candidate = value + step
        nfev += 1
        try:
            trial = evaluate(candidate)
            trial_cost = trial[-1]
        except (np.linalg.LinAlgError, FloatingPointError):
            trial_cost = np.inf

        predicted = float(-step @ gradient + damping * ((diagonal * step) @ step))
        ratio = (cost - trial_cost) / predicted if predicted > 0 else -np.inf
        if np.isfinite(trial_cost) and ratio > 1e-4:
            current = trial
            value = candidate
            accepted += 1
            damping = max(1e-12, damping * max(1 / 3, 1 - (2 * min(ratio, 1.) - 1)**3))
            update_model = True
            if cost - trial_cost <= 1e-9 * max(1., cost):
                stop = "relative_objective"
                break
        else:
            damping *= 4
            if damping > 1e12:
                stop = "damping_limit"
                break

    scattering, _, _, _, _, cost = current
    return value, scattering, {
        "nfev": nfev, "njev": njev, "accepted": accepted, "stop": stop,
        "success": stop in ("scaled_gradient", "small_step", "relative_objective"),
        "seconds": perf_counter() - began, "cpu_seconds": process_time() - began_cpu,
        "objective_sse": cost, "scaled_gradient_inf_at_last_linearization": gradient_inf,
    }


@lru_cache(maxsize=16)
def _sign_candidates(ports, active):
    hidden = np.setdiff1d(np.arange(ports), active)
    settings = np.arange(2**len(hidden), dtype=np.uint64)[:, None]
    exponents = np.arange(len(hidden), dtype=np.uint64)
    signs = np.ones((len(settings), ports), dtype=float)
    signs[:, hidden] = 1 - 2 * ((settings >> exponents) & 1).astype(float)
    row, col = np.triu_indices(ports, k=1)
    return signs, row, col, signs[:, row] * signs[:, col]


def _canonical(matrix, background, active):
    candidates, row, col, products = _sign_candidates(len(matrix), tuple(active))
    affinity = products @ np.real(matrix[row, col].conj() * background[row, col])
    best = int(np.argmax(affinity))
    signs = candidates[best].copy()
    gap = float(affinity[best] - np.partition(affinity, -2)[-2]) if len(affinity) > 1 else None
    return signs[:, None] * matrix * signs[None, :], signs, gap, len(affinity)


def fit_stage(background_S, active, gamma, wave, sigma, passive, *,
              lambdas=LAMBDA_GRID, max_nfev=60, cv_max_nfev=16,
              selected_lambda=None, cv_only=False):
    """Fit a free or passive reciprocal S and price the raw local likelihood.

    Sigma is the standard deviation per real wave component. Each candidate
    ridge precision uses nonlinear leave-one-load-code-out refits, one fit
    per code. Every fold starts at its legal blank and runs the decreasing
    ridge continuation on its own retained codes. The CV score has no
    penalty term and neither the optimizer nor warm start sees the omitted
    code. Counts and stops reflect the bounded fits actually run. An explicit
    selected_lambda skips deletion fits and applies a legally selected ridge.
    cv_only returns fold scores and costs before the full-data refit.
    """
    began, began_cpu = perf_counter(), process_time()
    background = np.asarray(background_S, dtype=complex)
    active = np.asarray(active, dtype=int)
    gamma = np.asarray(gamma, dtype=complex)
    wave = np.asarray(wave, dtype=complex)
    sigma = float(sigma)
    if background.ndim != 2 or background.shape[0] != background.shape[1]:
        raise ValueError("background_S must be a square reciprocal matrix")
    ports = len(background)
    if active.ndim != 1 or len(active) == 0 or len(np.unique(active)) != len(active):
        raise ValueError("active ports must be a nonempty list of distinct indices")
    if np.any(active < 0) or np.any(active >= ports):
        raise ValueError("active ports must index background_S")
    hidden_count = ports - len(active)
    if gamma.ndim == 3 and gamma.shape[1:] == (hidden_count, hidden_count):
        d = np.arange(hidden_count)
        diagonal = gamma[..., d, d]
        if np.any(gamma != np.eye(len(d)) * diagonal[..., None]):
            raise ValueError("signed port gauge requires diagonal hidden loads")
        gamma = diagonal
    if gamma.ndim != 2 or len(gamma) < 2 or gamma.shape[1] != hidden_count:
        raise ValueError("gamma must specify at least two codes in sorted hidden-port order")
    if wave.shape != (len(gamma), len(active), len(active)):
        raise ValueError("wave must contain one complete active matrix per load code")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a positive finite real-component standard deviation")
    if not all(np.all(np.isfinite(array)) for array in (background, gamma, wave)):
        raise ValueError("background, load states and waves must be finite")
    if not np.allclose(background, background.T, rtol=0., atol=1e-10):
        raise ValueError("the blank scattering matrix must be reciprocal")
    background = (background + background.T) / 2
    lambdas = np.asarray(sorted(set(lambdas), reverse=True), dtype=float)
    if lambdas.size == 0 or np.any(~np.isfinite(lambdas) | (lambdas <= 0)):
        raise ValueError("candidate lambdas must be positive and finite")
    if min(max_nfev, cv_max_nfev) < 1:
        raise ValueError("the full and deleted fits must have positive evaluation caps")
    if selected_lambda is not None and (not np.isfinite(selected_lambda) or selected_lambda <= 0 or cv_only):
        raise ValueError("a selected lambda must be positive, finite and applied to a refit")

    coordinates = _Coordinates(ports, passive)
    center = pack(background)
    initial = coordinates.initial(background)
    observation = _Loaded(ports, active, gamma, wave, sigma)
    cv_started, cv_cpu_started = perf_counter(), process_time()
    folds = []
    if selected_lambda is None:
        fold_sse = np.empty((len(gamma), len(lambdas)))
        for deleted in range(len(gamma)):
            keep = np.arange(len(gamma)) != deleted
            training = _Loaded(ports, active, gamma[keep], wave[keep], sigma)
            test = _Loaded(ports, active, gamma[~keep], wave[~keep], sigma)
            value = initial
            path = []
            for candidate, ridge in enumerate(lambdas):
                value, matrix, record = _solve(coordinates, training, value, center, ridge, cv_max_nfev)
                predicted, _ = test.forward(matrix)
                residual = test.residual(predicted)
                fold_sse[deleted, candidate] = residual @ residual
                path.append(record)
            folds.append(path)
        cv_sse = fold_sse.sum(axis=0)
        chosen = float(lambdas[np.argmin(cv_sse)])
        cv_method = "nonlinear_loco"
    else:
        fold_sse = np.empty((0, len(lambdas)))
        cv_sse = np.empty(0)
        chosen = float(selected_lambda)
        cv_method = "fixed_selected_lambda"
    cv_record = {
        "lambda": chosen, "lambdas": lambdas, "cv_method": cv_method,
        "cv_sse": cv_sse, "cv_fold_sse": fold_sse, "cv_fits": folds,
        "cv_seconds": perf_counter() - cv_started,
        "cv_cpu_seconds": process_time() - cv_cpu_started,
        "cv_nfev": sum(record["nfev"] for path in folds for record in path),
        "cv_prediction_evals": fold_sse.size,
    }
    if cv_only:
        return {**cv_record, "seconds": perf_counter() - began, "cpu_seconds": process_time() - began_cpu}

    refit_started, refit_cpu_started = perf_counter(), process_time()
    value = initial
    full_path = []
    full_lambdas = np.r_[lambdas[lambdas > chosen], chosen]
    for ridge in full_lambdas:
        value, raw_matrix, record = _solve(
            coordinates, observation, value, center, ridge, max_nfev,
        )
        full_path.append(record)
    refit_seconds = perf_counter() - refit_started
    refit_cpu_seconds = process_time() - refit_cpu_started
    matrix, signs, gauge_gap, branches = _canonical(raw_matrix, background, active)
    singular_s = linalg.svdvals(matrix, check_finite=False)
    if passive and singular_s[0] > 1 + 1e-12:
        raise ArithmeticError("the passive scattering matrix exceeded the contractivity tolerance")

    # Evaluate the raw likelihood in the ambient reciprocal coordinates, at
    # the canonical representative. The stage-one blank ridge and the Cayley
    # coordinate transform do not enter this Fisher information.
    profile_started, profile_cpu_started = perf_counter(), process_time()
    predicted, transfer = observation.forward(matrix)
    residual = observation.residual(predicted)
    raw_predicted, _ = observation.forward(raw_matrix)
    gauge_wave_error = np.linalg.norm(predicted - raw_predicted) / max(np.linalg.norm(predicted), 1e-30)
    jac = observation.jacobian(coordinates, transfer)
    left, singular, right = linalg.svd(jac, full_matrices=False, check_finite=False)
    whitener = singular[:, None] * right
    score_offset = left.T @ residual
    fisher = jac.T @ jac
    _, blank_transfer = observation.forward(background)
    blank_jac = observation.jacobian(coordinates, blank_transfer)
    blank_rms_gain = float(np.linalg.norm(blank_jac) / np.sqrt(len(center)))
    rank = int(np.count_nonzero(singular > singular[0] * RANK_RTOL))
    profile_seconds = perf_counter() - profile_started
    profile_cpu_seconds = process_time() - profile_cpu_started
    full_nfev = sum(record["nfev"] for record in full_path)
    final = full_path[-1]
    return {
        "S": matrix, "background_S": background, "prediction": predicted,
        **cv_record, "full_fits": full_path, "full_lambdas": full_lambdas,
        "network_seconds": refit_seconds, "network_cpu_seconds": refit_cpu_seconds,
        "profile_seconds": profile_seconds, "profile_cpu_seconds": profile_cpu_seconds,
        "seconds": perf_counter() - began, "cpu_seconds": process_time() - began_cpu,
        "nfev": full_nfev, "profile_prediction_evals": 3,
        "total_network_evals": full_nfev + cv_record["cv_nfev"] + fold_sse.size + 3,
        "success": final["success"], "stop": final["stop"], "data_sse": float(residual @ residual),
        "sigma_max": float(singular_s[0]), "scattering_singular_values": singular_s,
        "passive": bool(passive), "passivity_eps": PASSIVITY_EPS if passive else None,
        "reciprocity_error": float(np.linalg.norm(matrix - matrix.T)),
        "gauge_rule": "global_nearest_background", "gauge_signs": signs,
        "gauge_blank_distance": float(np.linalg.norm(matrix - background)),
        "gauge_raw_blank_distance": float(np.linalg.norm(raw_matrix - background)),
        "gauge_runner_up_gap": gauge_gap, "gauge_branches": branches,
        "gauge_wave_relative_error": float(gauge_wave_error),
        "network_jac": jac, "wave_residual": residual, "W": fisher,
        "fisher_whitener": whitener, "gls_whitener": whitener,
        "retained_right_vectors": right[:rank], "right_vectors": right, "left_vectors": left,
        "singular_values": singular, "rank": rank, "rank_rtol": RANK_RTOL,
        "condition_fisher_retained": float((singular[0] / singular[rank - 1])**2) if rank else np.inf,
        "score_offset": score_offset, "score_b": jac.T @ residual,
        "blank_rms_gain": blank_rms_gain,
    }


def stage_target(stage, passive, *, score_adjusted=False):
    """Return the packed target and Fisher square root (strong) or scalar (free)."""
    target = pack(stage["S"])
    if not passive:
        if score_adjusted:
            raise ValueError("the score correction is defined in the Fisher objective")
        return target, stage["blank_rms_gain"]
    if score_adjusted:
        # Ambient tangent shifted to represent J.T @ residual in the
        # estimable subspace. The primary target remains centered at S.
        rank = stage["rank"]
        target -= stage["right_vectors"][:rank].T @ (
            stage["score_offset"][:rank] / stage["singular_values"][:rank]
        )
    return target, stage["fisher_whitener"]
