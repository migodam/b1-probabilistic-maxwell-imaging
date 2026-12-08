"""Reciprocal raw-wave DBIM and two-stage virtual-VNA inverse estimators.

Every arm uses the same bounded real material field, initial field and
Gaussian material prior. Cable tracking is shared across target and blank
load patterns. All wave weights are standard deviations per real component.
"""

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
from scipy import linalg
from scipy.optimize import least_squares

if __package__:
    from .network import exterior, load, z_to_s
else:
    from network import exterior, load, z_to_s


def _real(vector):
    return np.concatenate((vector.real.ravel(), vector.imag.ravel()))


def _real_jac(matrix):
    size = matrix.shape[-1]
    rows = int(np.prod(matrix.shape[:-1]))
    return np.concatenate((matrix.real.reshape(rows, size), matrix.imag.reshape(rows, size)))


def _scattering(model, x, jac):
    impedance, derivative = model.forward(x, jac=jac)
    return z_to_s(impedance, derivative)


def _track(waves, log_d):
    tracking = np.exp(log_d)
    scale = tracking[:, None] * tracking[None, :]
    return waves * scale, scale


def raw_waves(scattering, active, gamma, log_d=None):
    """Predict complete reciprocal active wave matrices for held-out loads."""
    waves, _ = load(scattering, active, gamma)
    return waves if log_d is None else _track(waves, log_d)[0]


class _Waves:
    def __init__(self, data, sigma, ports):
        self.rows, self.cols = np.triu_indices(ports)
        self.data = self.upper(np.asarray(data, dtype=complex))
        uncertainty = self.upper(np.asarray(sigma, dtype=float))
        self.sigma = np.broadcast_to(uncertainty, self.data.shape)
        if not np.all(np.isfinite(self.data)) or not np.all(np.isfinite(self.sigma) & (self.sigma > 0)):
            raise ValueError("observations must be finite and their real-component sigmas positive")

    def upper(self, waves):
        if waves.ndim >= 2 and waves.shape[-2:] == (self.rows[-1] + 1,) * 2:
            return waves[..., self.rows, self.cols]
        return waves

    def residual(self, predicted):
        return _real((self.upper(predicted) - self.data) / self.sigma)

    def jacobian(self, derivative):
        return _real_jac(derivative[..., self.rows, self.cols, :] / self.sigma[..., None])


class _LoadedData:
    def __init__(self, active, gamma, data, sigma, regime, blank, cable_prior):
        self.active = np.asarray(active, dtype=int)
        self.gamma = np.asarray(gamma, dtype=complex)
        self.target = _Waves(data, sigma, len(active))
        self.blank_waves = None
        self.blank = None
        if regime in (1, "I"):
            self.cable_count = 0
        elif regime in (2, "II"):
            self.cable_count = 2 * len(active)
        else:
            raise ValueError("regime must be 1/I or 2/II")
        if self.cable_count:
            cable_prior = np.asarray(cable_prior, dtype=float)
            if cable_prior.shape != (2,) or not np.all(np.isfinite(cable_prior) & (cable_prior > 0)):
                raise ValueError("cable_prior contains positive log-amplitude and phase standard deviations")
            self.cable_sigma = np.repeat(cable_prior, len(active))
            identity = np.eye(len(active))
            self.cable_incidence = identity[:, None, :] + identity[None, :, :]
            if blank is not None:
                self.blank_waves = blank.get("W")
                if self.blank_waves is None:
                    self.blank_waves, _ = load(blank["S"], self.active, blank["gamma"])
                self.blank_waves = np.asarray(self.blank_waves, dtype=complex)
                self.blank = _Waves(blank["data"], blank["sigma"], len(active))

    def log_d(self, cable):
        if not self.cable_count:
            return np.zeros(len(self.active), dtype=complex)
        ampl, phase = np.split(cable, 2)
        return ampl + 1j * phase

    def _cable_jac(self, waves):
        log_ampl = waves[..., None] * self.cable_incidence
        return np.concatenate((log_ampl, 1j * log_ampl), axis=-1)

    def calibrate(self, cable):
        """Use only the observed blank and centered calibration prior."""
        residuals = [cable / self.cable_sigma]
        derivatives = [np.diag(1 / self.cable_sigma)]
        if self.blank is not None:
            predicted, _ = _track(self.blank_waves, self.log_d(cable))
            residuals.append(self.blank.residual(predicted))
            derivatives.append(self.blank.jacobian(self._cable_jac(predicted)))
        return np.concatenate(residuals), np.concatenate(derivatives, axis=0)

    def initial_cable(self):
        cable = np.zeros(self.cable_count)
        if self.blank is None:
            return cable
        result = least_squares(
            lambda value: self.calibrate(value)[0], cable,
            jac=lambda value: self.calibrate(value)[1], method="lm", max_nfev=12,
        )
        return result.x

    def evaluate(self, scattering, derivative, cable):
        waves, wave_jac = load(scattering, self.active, self.gamma, derivative)
        waves, scale = _track(waves, self.log_d(cable))
        residual = self.target.residual(waves)
        target_sse = float(residual @ residual)
        material_jac = self.target.jacobian(wave_jac * scale[..., None])
        cable_jac = np.empty((len(residual), 0))
        if self.cable_count:
            cable_jac = self.target.jacobian(self._cable_jac(waves))
            cal_residual, cal_jac = self.calibrate(cable)
            residual = np.concatenate((residual, cal_residual))
            material_jac = np.pad(material_jac, ((0, len(cal_residual)), (0, 0)))
            cable_jac = np.concatenate((cable_jac, cal_jac), axis=0)
        return residual, material_jac, cable_jac, waves, target_sse


def _material_problem(model, x0, bounds, prior, smooth_prior):
    size = int(np.prod(model.shape))
    lower, upper = [np.broadcast_to(bound, (size,)) for bound in bounds]
    if np.any(lower >= upper):
        raise ValueError("material bounds must be strictly ordered")
    initial_values = np.zeros(size) if x0 is None else np.asarray(x0, dtype=float).ravel()
    start = np.clip(np.broadcast_to(initial_values, (size,)), lower, upper)
    # The zero/background prior is independent of the numerical initializer.
    center = np.clip(np.zeros(size), lower, upper)
    if prior <= 0 or smooth_prior <= 0:
        raise ValueError("prior scales must be positive; use infinity to omit a prior")
    regularizers = []
    if np.isfinite(prior):
        regularizers.append(np.eye(size) / prior)
    if np.isfinite(smooth_prior):
        indices = np.arange(size).reshape(model.shape)
        for axis in range(indices.ndim):
            neighbors = np.moveaxis(indices, axis, 0)
            left = neighbors[:-1].ravel()
            right = neighbors[1:].ravel()
            difference = np.zeros((len(left), size))
            difference[np.arange(len(left)), left] = -1.0 / smooth_prior
            difference[np.arange(len(right)), right] = 1.0 / smooth_prior
            regularizers.append(difference)
    regularizer = np.concatenate(regularizers, axis=0) if regularizers else np.empty((0, size))
    return start, lower, upper, center, regularizer


@dataclass
class _Evaluation:
    residual: np.ndarray
    jacobian: np.ndarray
    prediction: np.ndarray
    scattering: np.ndarray
    data_sse: float


@dataclass
class _Solve:
    value: np.ndarray
    evaluation: _Evaluation
    trace: list
    success: bool
    stop: str
    nfev: int


class _Deadline(Exception):
    pass


def _least_squares(evaluate, initial, started, deadline, max_nfev, bounds=None, trace_material=0):
    if max_nfev < 1:
        raise ValueError("a solve needs at least one evaluation")
    trace = []
    previous_value = previous_eval = None
    best_value = best_eval = None
    best_cost = np.inf

    def at(value):
        nonlocal previous_value, previous_eval, best_value, best_eval, best_cost
        if np.array_equal(value, previous_value):
            return previous_eval
        if best_eval is not None and deadline is not None and perf_counter() >= deadline:
            raise _Deadline
        previous_eval = evaluate(value)
        previous_value = value.copy()
        cost = float(previous_eval.residual @ previous_eval.residual)
        row = {
            "elapsed": perf_counter() - started,
            "objective_sse": cost,
            "data_sse": previous_eval.data_sse,
            "accepted": False,
        }
        if cost < best_cost:
            best_value = previous_value
            best_eval = previous_eval
            best_cost = cost
            if trace_material:
                row["x"] = value[:trace_material].tolist()
        trace.append(row)
        return previous_eval

    def jacobian(value):
        evaluation = at(value)
        trace[-1]["accepted"] = True
        return evaluation.jacobian

    settings = {"method": "lm"}
    if bounds is not None:
        settings = {"method": "trf", "bounds": bounds}
        if len(initial) > 120:
            settings["tr_solver"] = "lsmr"
    try:
        result = least_squares(
            lambda value: at(value).residual, initial, jac=jacobian, max_nfev=max_nfev,
            x_scale="jac", ftol=1e-7, xtol=1e-7, gtol=1e-7, **settings,
        )
    except _Deadline:
        return _Solve(best_value, best_eval, trace, False, "wall-clock limit", len(trace))
    # The returned point has already been evaluated, including when LM calls
    # its final Jacobian after hitting its nominal evaluation limit.
    if np.array_equal(result.x, previous_value):
        evaluation = previous_eval
    elif np.array_equal(result.x, best_value):
        evaluation = best_eval
    else:
        evaluation = evaluate(result.x)
    return _Solve(result.x, evaluation, trace, bool(result.success), str(result.message), len(trace))


def _deadline(started, max_seconds):
    if max_seconds is None:
        return None
    if max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    return started + max_seconds


def _result(method, solution, size, started, log_d, prediction=None):
    evaluation = solution.evaluation
    return {
        "method": method,
        "x": solution.value[:size].copy(),
        "S": evaluation.scattering,
        "prediction": evaluation.prediction if prediction is None else prediction,
        "log_d": log_d,
        "success": solution.success,
        "stop": solution.stop,
        "nfev": solution.nfev,
        "data_sse": evaluation.data_sse,
        "trace": solution.trace,
        "seconds": perf_counter() - started,
    }


def native(model, active, gamma, data, *, sigma, regime=1, blank=None, cable_prior=(0.06, 0.15),
           x0=None, bounds=(0.0, 4.0), prior=0.75, smooth_prior=0.55, max_nfev=25,
           max_seconds=None):
    """Bounded joint DBIM on training raw waves, blank waves, and shared cables."""
    started = perf_counter()
    deadline = _deadline(started, max_seconds)
    observation = _LoadedData(active, gamma, data, sigma, regime, blank, cable_prior)
    initial, lower, upper, center, regularizer = _material_problem(model, x0, bounds, prior, smooth_prior)
    size = len(initial)
    cable = observation.initial_cable()

    def evaluate(value):
        x, cable_value = value[:size], value[size:]
        scattering, derivative = _scattering(model, x, True)
        residual, jac, cable_jac, waves, data_sse = observation.evaluate(scattering, derivative, cable_value)
        ridge_jac = np.pad(regularizer, ((0, 0), (0, len(cable_value))))
        return _Evaluation(
            np.concatenate((residual, regularizer @ (x - center))),
            np.concatenate((np.concatenate((jac, cable_jac), axis=1), ridge_jac)),
            waves, scattering, data_sse,
        )

    joint_bounds = (np.concatenate((lower, np.full(len(cable), -np.inf))),
                    np.concatenate((upper, np.full(len(cable), np.inf))))
    solution = _least_squares(evaluate, np.concatenate((initial, cable)), started, deadline,
                              max_nfev, joint_bounds, trace_material=size)
    return _result("native", solution, size, started, observation.log_d(solution.value[size:]))


def _solve_material(model, objective, material, started, deadline, max_nfev):
    initial, lower, upper, center, regularizer = material

    def evaluate(x):
        scattering, derivative = _scattering(model, x, True)
        residual, jacobian, prediction = objective(scattering, derivative)
        return _Evaluation(
            np.concatenate((residual, regularizer @ (x - center))),
            np.concatenate((jacobian, regularizer)), prediction, scattering, float(residual @ residual),
        )

    return _least_squares(evaluate, initial, started, deadline, max_nfev, (lower, upper),
                          trace_material=len(initial))


def material_vna(model, data, *, sigma, active=None, gamma=None, exterior_series=None, x0=None,
                 bounds=(0.0, 4.0), prior=0.75, smooth_prior=0.55, max_nfev=25, max_seconds=None):
    """Matched full-VNA or exterior-only DBIM with the common material prior."""
    started = perf_counter()
    deadline = _deadline(started, max_seconds)
    material = _material_problem(model, x0, bounds, prior, smooth_prior)
    ports = model.ports if active is None else len(active)
    observation = _Waves(data, sigma, ports)
    if (gamma is not None or exterior_series is not None) and active is None:
        raise ValueError("supply active port indices for a loaded observation")
    if gamma is not None and exterior_series is not None:
        raise ValueError("select one load geometry")

    def objective(scattering, derivative):
        if exterior_series is not None:
            predicted, jacobian = exterior(scattering, active, exterior_series, derivative)
        elif gamma is not None:
            predicted, jacobian = load(scattering, active, gamma, derivative)
        elif active is not None:
            predicted = scattering[np.ix_(active, active)]
            jacobian = derivative[np.ix_(active, active)]
        else:
            predicted, jacobian = scattering, derivative
        return observation.residual(predicted), observation.jacobian(jacobian), predicted

    solution = _solve_material(model, objective, material, started, deadline, max_nfev)
    method = "full_vna" if active is None else "exterior_only"
    return _result(method, solution, len(material[0]), started, np.zeros(ports, dtype=complex))


class _ReciprocalCoordinates:
    def __init__(self, ports):
        self.rows, self.cols = np.triu_indices(ports)
        self.shape = (ports, ports)
        self.count = len(self.rows)
        basis = np.zeros(self.shape + (self.count,), dtype=complex)
        indices = np.arange(self.count)
        basis[self.rows, self.cols, indices] = 1
        basis[self.cols, self.rows, indices] = 1
        self.jacobian = np.concatenate((basis, 1j * basis), axis=-1)

    def pack(self, matrix):
        return _real(matrix[self.rows, self.cols])

    def unpack(self, value):
        real, imag = np.split(value, 2)
        matrix = np.zeros(self.shape, dtype=complex)
        matrix[self.rows, self.cols] = real + 1j * imag
        matrix[self.cols, self.rows] = real + 1j * imag
        return matrix

    def real_jac(self, derivative):
        return _real_jac(derivative[self.rows, self.cols])


def _background_branch(matrix, background, active, gamma, coordinates):
    """Fix the diagonal-load port-sign gauge by proximity to the nominal blank."""
    ports = len(matrix)
    passive = np.setdiff1d(np.arange(ports), active)
    signs = np.ones(ports)
    mode = "global_nearest_background"
    if gamma.ndim == 3:
        diagonal = np.zeros_like(gamma)
        index = np.arange(len(passive))
        diagonal[..., index, index] = gamma[..., index, index]
        if np.any(gamma != diagonal):
            return matrix, signs, "no_independent_sign_canonicalization_for_coupled_loads"
    row, col = coordinates.rows, coordinates.cols
    proximity = np.real(matrix[row, col].conj() * background[row, col])
    if len(passive) <= 16:
        # Nearest squared distance is equivalent to maximizing this cross term.
        candidates = np.ones((2 ** len(passive), ports))
        candidates[:, passive] = np.asarray(list(product((1, -1), repeat=len(passive)))).reshape(
            len(candidates), len(passive),
        )
        best = np.argmax((candidates[:, row] * candidates[:, col]) @ proximity)
        signs = candidates[best]
    else:
        mode = "coordinate_nearest_background"
        affinity = np.zeros((ports, ports))
        affinity[row, col] = proximity
        affinity[col, row] = proximity
        np.fill_diagonal(affinity, 0)
        while True:
            gain = -signs * (affinity @ signs)
            best = passive[np.argmax(gain[passive])]
            if gain[best] <= 1e-14:
                break
            signs[best] *= -1
    return signs[:, None] * matrix * signs[None, :], signs, mode


def _profile(evaluation, network_jac, cable_jac, rank_rtol):
    # The observed blank and cable prior identify the nuisance coordinates.
    # Eliminate them jointly without forming or inverting a normal matrix.
    residual = evaluation.copy()
    if cable_jac.shape[1]:
        nuisance, _ = linalg.qr(cable_jac, mode="economic", check_finite=False)
        network_jac = network_jac - nuisance @ (nuisance.T @ network_jac)
        residual -= nuisance @ (nuisance.T @ residual)
    left, singular, right = linalg.svd(network_jac, full_matrices=False, check_finite=False)
    keep = singular > singular[0] * rank_rtol
    whitener = singular[keep, None] * right[keep]
    score_offset = left[:, keep].T @ residual
    covariance_factor = right[keep].T / singular[keep]
    return whitener, score_offset, covariance_factor, singular


def virtual_vna(model, active, gamma, data, *, sigma, regime=1, blank=None,
                cable_prior=(0.06, 0.15), x0=None, bounds=(0.0, 4.0), prior=0.75, smooth_prior=0.55,
                scattering_prior=0.06, stage1_nfev=32, rank_rtol=1e-9, max_nfev=25,
                max_seconds=None, stage1_fraction=0.5):
    """Estimate full reciprocal S, then invert material with profiled local GLS.

    The stage-I prior selects a stable local branch. Stage II uses the raw
    likelihood's profiled information and score, so the stage-I S prior does
    not enter the material objective again. GLS has zero precision in its
    unresolved subspace. Diagonal loads also admit discrete passive sign
    changes, for which the nominal background anchors branch choice.
    """
    started = perf_counter()
    deadline = _deadline(started, max_seconds)
    if not 0 < stage1_fraction < 1:
        raise ValueError("stage1_fraction must lie strictly between zero and one")
    stage1_deadline = None if deadline is None else started + max_seconds * stage1_fraction
    if not (0 < rank_rtol < 1 and np.isfinite(scattering_prior) and scattering_prior > 0):
        raise ValueError("stage I needs a relative rank tolerance in (0, 1) and a finite positive S prior")
    if stage1_nfev < 1:
        raise ValueError("stage1_nfev must be positive")
    observation = _LoadedData(active, gamma, data, sigma, regime, blank, cable_prior)
    material = _material_problem(model, x0, bounds, prior, smooth_prior)
    coordinates = _ReciprocalCoordinates(model.ports)
    background, _ = _scattering(model, material[3], False)
    center = coordinates.pack(background)
    size = len(center)
    cable = observation.initial_cable()
    state = np.concatenate((center, cable))

    def stage1_evaluator(std):
        ridge = np.pad(np.eye(size) / std, ((0, 0), (0, len(cable))))

        def evaluate(value):
            matrix = coordinates.unpack(value[:size])
            residual, jac, cable_jac, waves, data_sse = observation.evaluate(
                matrix, coordinates.jacobian, value[size:],
            )
            return _Evaluation(
                np.concatenate((residual, (value[:size] - center) / std)),
                np.concatenate((np.concatenate((jac, cable_jac), axis=1), ridge)),
                waves, matrix, data_sse,
            )

        return evaluate

    # A strong short continuation initializes the final full-S fit in a local
    # basin anchored to the background, before the regular prior takes over.
    warm_trace = []
    warm_budget = stage1_nfev // 4
    if warm_budget:
        warm = _least_squares(stage1_evaluator(scattering_prior / 4), state, started,
                              stage1_deadline, warm_budget)
        state = warm.value
        warm_trace = warm.trace
    stage1 = _least_squares(stage1_evaluator(scattering_prior), state, started, stage1_deadline,
                            stage1_nfev - warm_budget)
    cable_value = stage1.value[size:]
    log_d = observation.log_d(cable_value)
    estimate, signs, branch = _background_branch(stage1.evaluation.scattering, background, active,
                                                  observation.gamma, coordinates)
    residual, network_jac, cable_jac, waves, stage1_sse = observation.evaluate(
        estimate, coordinates.jacobian, cable_value,
    )
    whiten, offset, covariance_factor, singular = _profile(residual, network_jac, cable_jac, rank_rtol)
    estimate_coordinates = coordinates.pack(estimate)
    stage1_result = {
        "S": estimate,
        "prediction": waves,
        "log_d": log_d,
        "data_sse": stage1_sse,
        "parameter_count": size,
        "rank": len(whiten),
        "informed_rank_vs_prior": int(np.count_nonzero(singular > 1.0 / scattering_prior)),
        "singular_values": singular,
        "covariance_factor": covariance_factor,
        "gls_whitener": whiten,
        "score_offset": offset,
        "gauge_signs": signs,
        "gauge_rule": branch,
        "success": stage1.success,
        "stop": stage1.stop,
        "nfev": len(warm_trace) + stage1.nfev,
        "warm_trace": warm_trace,
        "trace": stage1.trace,
        "seconds": perf_counter() - started,
    }

    def objective(scattering, derivative):
        residual = whiten @ (coordinates.pack(scattering) - estimate_coordinates) + offset
        return residual, whiten @ coordinates.real_jac(derivative), scattering

    solution = _solve_material(model, objective, material, started, deadline, max_nfev)
    predicted = raw_waves(solution.evaluation.scattering, active, gamma, log_d)
    result = _result("virtual_vna", solution, len(material[0]), started, log_d, predicted)
    raw_residual = observation.target.residual(predicted)
    result["gls_sse"] = result["data_sse"]
    result["data_sse"] = float(raw_residual @ raw_residual)
    result["stage1"] = stage1_result
    return result
