"""Exact data-space material steps on the Paper 1 reciprocal forward models."""

from collections import Counter
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, cholesky, eigh, null_space, qr
from scipy.sparse.linalg import splu


METHODS = ("dual", "takagi", "takagi_control")
STAGE_PORTS = (3, 6, 9)
STAGE_ATTEMPTS = 2


def woodbury_direction(design, residual, prior_gradient, laplacian, shift, *,
                       clock=None, diagnostics=None):
    """Solve (J.T J + A) d = -J.T r - g, A = L + diag(shift).

    All inputs use packed real material coordinates. For a free-set solve,
    pass the principal submatrix of L and the corresponding columns of J.
    Shift may be scalar or diagonal. No material-size dense normal is formed.
    """
    check = (lambda: None) if clock is None else clock.check
    check()
    started = perf_counter()
    diagonal = np.broadcast_to(shift, (design.shape[1],))
    factor = splu(laplacian.tocsc() + sparse.diags(diagonal, format="csc"))
    factored = perf_counter()
    rhs = np.empty((design.shape[1], 1 + design.shape[0]), order="F")
    rhs[:, 0] = -prior_gradient
    rhs[:, 1:] = design.T
    inverse = factor.solve(rhs)
    solved = perf_counter()
    check()
    base = inverse[:, 0]
    response = inverse[:, 1:]
    gram = design @ response
    gram = (gram + gram.T) * .5
    gram.flat[::len(gram) + 1] += 1.
    gram_built = perf_counter()
    cholesky = cho_factor(gram, lower=True, check_finite=False)
    multiplier = cho_solve(cholesky, residual + design @ base, check_finite=False)
    direction = base - response @ multiplier
    check()
    if diagnostics is not None:
        finished = perf_counter()
        additions = {"woodbury_solves": 1, "woodbury_sparse_rhs": rhs.shape[1],
                     "woodbury_factor_wall_s": factored - started,
                     "woodbury_inverse_wall_s": solved - factored,
                     "woodbury_gram_wall_s": gram_built - solved,
                     "woodbury_small_solve_wall_s": finished - gram_built,
                     "woodbury_wall_s": finished - started}
        for key, value in additions.items():
            diagnostics[key] = diagnostics.get(key, 0) + value
        largest = diagnostics.get("woodbury_max_real_rows", 0)
        diagnostics["woodbury_max_real_rows"] = max(largest, design.shape[0])
    return direction


def takagi(matrix):
    """Return U, s in the complex-symmetric factorization M = U diag(s) U.T."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Takagi factorization requires a square matrix")
    if np.linalg.norm(matrix - matrix.T) > 1e-12 * max(np.linalg.norm(matrix), np.finfo(float).tiny):
        raise ValueError("Takagi factorization requires transpose symmetry")
    n = len(matrix)
    lifted = np.block([[matrix.real, matrix.imag], [matrix.imag, -matrix.real]])
    values, vectors = eigh(lifted, subset_by_index=(n, 2 * n - 1))
    values, vectors = values[::-1], vectors[:, ::-1]
    rank = np.count_nonzero(values > np.finfo(float).eps * 8 * n * max(values[0], 0.))
    modes = vectors[:n, :rank] + 1j * vectors[n:, :rank]
    if rank:
        # Remove finite-precision loss of orthogonality near a null subspace.
        # QR keeps every leading subspace, including degenerate blocks.
        q, r = qr(modes, mode="economic")
        phases = r.diagonal() / np.abs(r.diagonal())
        modes = q * phases
    if rank < n:
        modes = np.column_stack((modes, null_space(modes.conj().T)))
        values[rank:] = 0.
    return modes, values


def _pairs(n):
    i, j = np.triu_indices(n)
    return i, j, np.where(i == j, 1., np.sqrt(2.))


def _symmetric(values, n):
    i, j, _ = _pairs(n)
    matrix = np.empty((n, n), dtype=values.dtype)
    matrix[i, j] = matrix[j, i] = values
    return matrix


def _sym(matrix):
    return (matrix + matrix.T) * .5


def _pack(array):
    return np.concatenate((array.real, array.imag), axis=0)


def _real_design(jacobian, channels):
    if channels == 1:
        return _pack(jacobian)
    return np.block([[jacobian.real, -jacobian.imag], [jacobian.imag, jacobian.real]])


def _complex_step(packed, channels):
    if channels == 1:
        return packed
    n = packed.size // 2
    return packed[:n] + 1j * packed[n:]


class _ModalObservation:
    """Choose modes with a port noise metric, then retain exact pair GLS.

    A covariance-normalized port congruence sets the mode ordering. Each
    principal submatrix is projected by its actual noise covariance in the
    independent raw-pair coordinates, including all off-diagonal entries.
    """

    def __init__(self, increment, raw_signal, raw_sigma, pull, method, plane, *,
                 ordering_covariance=None, **details):
        self.n = len(increment)
        i, j, _ = _pairs(self.n)
        basis = np.zeros((len(i), self.n, self.n), dtype=complex)
        axis = np.arange(len(i))
        basis[axis, i, j] = basis[axis, j, i] = raw_sigma
        pushed = pull @ basis @ pull.T
        ordering_noise = pushed
        if ordering_covariance is not None:
            factor = cholesky(ordering_covariance, lower=True)
            ordering_noise = np.einsum("qab,qs->sab", pushed, factor, optimize=True)
        marginal = np.sum(ordering_noise @ ordering_noise.conj().swapaxes(-1, -2), axis=0)
        variance, modes = eigh(marginal)
        if variance[0] <= 0.:
            raise ArithmeticError("Pulled training-port noise marginal is singular")
        inverse_root = (modes / np.sqrt(variance)) @ modes.conj().T
        whitened = inverse_root @ increment @ inverse_root.T
        if method == "takagi":
            ordering, values = takagi(_sym(whitened))
            rebuilt = (ordering * values) @ ordering.T
            details["takagi_relative_reconstruction"] = float(
                np.linalg.norm(rebuilt - whitened) / max(np.linalg.norm(whitened), np.finfo(float).tiny))
            details["takagi_orthogonality"] = float(np.linalg.norm(ordering.conj().T @ ordering - np.eye(self.n)))
        else:
            modes = np.arange(self.n)
            ordering = np.exp(2j * np.pi * modes[:, None] * modes / self.n) / np.sqrt(self.n)
            values = None
        port_map = ordering.conj().T @ inverse_root
        rotated = port_map @ pushed @ port_map.T
        norm = float(np.vdot(raw_signal, raw_signal).real)
        self.projectors = {}
        released = []
        for k in sorted(set(min(k, self.n) for k in (*STAGE_PORTS, self.n))):
            u, v, _ = _pairs(k)
            if k == self.n:
                fraction = 1. if norm > 0. else 0.
            else:
                # Q^H acts on already whitened raw residuals. Its row space
                # represents the compressed congruence with exact marginal GLS.
                measured = rotated[:, u, v].T
                q, triangular = qr(measured.conj().T, mode="economic")
                condition = np.linalg.cond(triangular)
                if not np.isfinite(condition) or condition > 1e12:
                    raise ArithmeticError("Congruence-projected pair covariance is ill conditioned")
                projector = self.projectors[k] = q.conj().T.copy()
                retained = projector @ raw_signal
                fraction = float(np.vdot(retained, retained).real) / norm if norm > 0. else 0.
            stage = {"ports": k, "unique_pairs": len(u), "raw_signal_energy_fraction": fraction}
            if k < self.n and values is not None:
                stage["relative_boundary_gap"] = float((values[k-1] - values[k]) / max(values[0], np.finfo(float).tiny))
            released.append(stage)
        self.summary = {"plane": plane, "port_marginal_condition": float(variance[-1] / variance[0]),
                        "takagi_values": values.tolist() if values is not None else None,
                        "stages": released, **details}

    def compress(self, jacobian, residual, rank):
        if rank == self.n:
            return jacobian, residual
        projection = self.projectors[rank]
        return projection @ jacobian, projection @ residual


def _schedule(n, iterations, method):
    if method == "dual":
        return (n,) * iterations
    prefix = [rank for rank in STAGE_PORTS if rank < n for _ in range(STAGE_ATTEMPTS)]
    prefix = tuple(prefix[:max(0, iterations - 1)])
    return prefix + (n,) * (iterations - len(prefix))


def _direct_vector_modes(objective, initial, method):
    from rf_observation import DIRECT, reduce_ports

    observation = objective.observation
    n = len(observation.active_port_index)
    if observation.method not in DIRECT or objective.waves.shape[1] != 1:
        raise ValueError("This continuation uses one directly calibrated RF target state per band")
    modes = []
    for k, chart in enumerate(observation.maps):
        objective.clock.check()
        measured = _symmetric(objective.waves[k, 0], n)
        background = _symmetric(initial[3][k][0], n)
        raw_sigma = objective.normalization[k, 0]
        raw_signal = (objective.waves[k, 0] - initial[3][k][0]) / raw_sigma
        active_z = reduce_ports(initial[1][k][0], observation.active_port_index,
                                observation.reserve_load[k])
        measured_condition = float(np.linalg.cond(measured - chart.a))
        measurement = "exact inverse RF target minus physical background"
        if measured_condition > 1e10:
            measured_u = None
        else:
            measured_u = chart.inverse(measured) + np.linalg.inv(observation.zero_impedance[k])
        # The complete inverse RF LFT plus Z=U^-1 differential maps delta-W
        # to pull @ delta-W @ pull.T at the legal measured target or background.
        if measured_u is None or np.linalg.cond(measured_u) > 1e10:
            pull = np.linalg.solve((background - chart.a).T, chart.k @ active_z.T).T
            increment = pull @ (measured - background) @ pull.T
            measurement = "linearized inverse RF increment at physical background"
            pull_reference = "background"
        else:
            measured_z = np.linalg.inv(measured_u)
            pull = np.linalg.solve((measured - chart.a).T, chart.k @ measured_z.T).T
            increment = measured_z - active_z
            pull_reference = "measured target"
        modes.append(_ModalObservation(_sym(increment), raw_signal, raw_sigma, pull, method,
                                       "loaded active-port impedance", measurement=measurement,
                                       measured_rf_denominator_condition=(measured_condition
                                                                          if np.isfinite(measured_condition) else None),
                                       covariance_pull_reference=pull_reference))
    objective.clock.check()
    return modes


def _vector_compress(jacobian, residual, objective, modes, rank, n):
    if rank == n:
        return jacobian, _pack(residual)
    rows = len(residual)
    complex_jacobian = jacobian[:rows] + 1j * jacobian[rows:]
    packed = []
    q = objective.waves.shape[-1]
    for k, modal in enumerate(modes):
        part = slice(k * q, (k + 1) * q)
        packed.append(modal.compress(complex_jacobian[part], residual[part], rank))
    arrays, values = zip(*packed, strict=True)
    return _real_design(np.concatenate(arrays), 1), _pack(np.concatenate(values))


def vector_fit(objective, material, initial, iterations, method="dual", instrument=None):
    """Reuse the vector Paper 1 fit and replace its data curvature solve."""
    if method not in METHODS:
        raise ValueError(f"Unknown material subspace method {method}")
    metrics = Counter() if instrument is None else instrument
    n = len(objective.observation.active_port_index)
    schedule = _schedule(n, iterations, method)
    modes = None if method == "dual" or not schedule else _direct_vector_modes(objective, initial, method)
    if modes is not None:
        objective.trace.append({"iteration": 0, "wall_s": objective.clock.elapsed(), "selected": False,
                                "modal_observations": [modal.summary for modal in modes],
                                "continuation_schedule": schedule})
    damping = .012
    result = initial
    linearization = None
    stage = None
    for step, rank in enumerate(schedule, 1):
        objective.clock.check()
        if linearization is None:
            tangent = objective.tangent(material, result)
            _, prior_gradient, laplacian = objective.prior.evaluate(material, derivative=True)
        if linearization is None or stage != rank:
            jacobian, residual = _vector_compress(tangent, result[2], objective, modes, rank, n)
            gradient = jacobian.T @ residual + prior_gradient
            active = (((material <= objective.low + 1e-11) & (gradient > 0.))
                      | ((material >= objective.high - 1e-11) & (gradient < 0.)))
            free = np.flatnonzero(~active)
            design = jacobian[:, free].copy()
            tangent_prior = laplacian[free][:, free]
            diag = np.einsum("ij,ij->j", design, design) + tangent_prior.diagonal()
            linearization = True
            stage = rank
        detail = {"released_ports": rank, "real_data_rows": design.shape[0], "damping": damping}
        metrics["outer_attempts"] += 1
        metrics["full_release_attempts"] += (rank == n)
        if not len(free) or np.linalg.norm(gradient[free], np.inf) < 2e-6:
            if rank == n:
                return "projected gradient tolerance"
            objective.trace.append({"iteration": step, "wall_s": objective.clock.elapsed(), "selected": False,
                                    "rejected_step": "projected gradient tolerance", **detail})
            continue
        shift = damping * np.maximum(diag, 1e-6)
        direction = woodbury_direction(design, residual, prior_gradient[free], tangent_prior, shift,
                                       clock=objective.clock, diagnostics=metrics)
        proposed = material.copy()
        proposed[free] += direction
        proposed = np.clip(proposed, objective.low, objective.high)
        if np.linalg.norm(proposed - material) < 1e-8:
            if rank == n:
                return "projected step tolerance"
            objective.trace.append({"iteration": step, "wall_s": objective.clock.elapsed(), "selected": False,
                                    "rejected_step": "projected step tolerance", **detail})
            continue
        try:
            trial = objective.trial(proposed, result)
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as error:
            damping *= 8.
            objective.trace.append({"iteration": step, "wall_s": objective.clock.elapsed(), "selected": False,
                                    "rejected_state": str(error), **detail})
            if damping >= 1e5 and rank == n:
                return "repeated state failures"
            continue
        objective.audit(proposed, trial, step, **detail)
        if trial[0] < result[0]:
            material, result = proposed, trial
            linearization = None
            damping = max(damping / 2.5, 1e-5)
        else:
            damping *= 7.
            if damping >= 1e5 and rank == n:
                return "damped step stalled"
    return "iteration limit"


def _tm_layout(term):
    likelihood = term.likelihood
    n = term.n
    if (term.joint or term.link is not None or likelihood.observed_background.size
            or likelihood.observed_target.shape != (n, n) or likelihood.real_coordinates
            or likelihood._cholesky is not None or likelihood._separable is not None
            or (likelihood._std is not None and likelihood._std.ndim != 0)):
        raise ValueError("TM requires Paper 1's masked reciprocal closure and scalar raw variance")
    raw_std = 1. if likelihood._std is None else float(likelihood._std)
    return likelihood, raw_std / np.sqrt(likelihood.weight)


def _tm_modes(term, scale, method, offset, covariance):
    likelihood = term.likelihood
    n = term.n
    i, j, weight = _pairs(n)
    raw_delta = _sym(likelihood.observed_target - term.offset)
    increment = raw_delta
    pull = np.eye(n)
    plane = "masked 12-port RF closure"
    measurement = "target minus fitted background on the loaded raw-wave plane"
    pull_reference = "identity"
    details = {}
    if offset is not None:
        if np.shape(offset) != (n, n):
            raise ValueError("The known TM RF offset must match the observed port block")
        target_u = _sym(likelihood.observed_target - offset)
        background_u = _sym(term.offset - offset)
        target_condition = float(np.linalg.cond(target_u))
        background_condition = float(np.linalg.cond(background_u))
        details = {"target_effective_admittance_condition": target_condition if np.isfinite(target_condition) else None,
                   "background_effective_admittance_condition": (background_condition
                                                                  if np.isfinite(background_condition) else None)}
        if max(target_condition, background_condition) <= 1e10:
            target_z = np.linalg.inv(target_u)
            pull = 1j * target_z
            increment = target_z - np.linalg.inv(background_u)
            plane = "effective impedance of the masked 12-port RF closure"
            measurement = "exact inverses of target and fitted-background effective admittances"
            pull_reference = "measured target"
        elif background_condition <= 1e10:
            pull = 1j * np.linalg.inv(background_u)
            increment = pull @ raw_delta @ pull.T
            plane = "effective impedance of the masked 12-port RF closure"
            measurement = "linearized effective impedance increment at fitted background"
            pull_reference = "background"
    pair_covariance = None
    if covariance is not None:
        rx, tx = covariance
        if np.shape(rx) != (n, n) or np.shape(tx) != (n, n):
            raise ValueError("TM noise covariance must match the observed port block")
        pairs = np.zeros((len(i), n * n))
        rows = np.arange(len(i))
        pairs[rows, i * n + j] = pairs[rows, j * n + i] = .5 * weight
        pairs[i == j] *= 2.
        pair_covariance = pairs @ np.kron(rx, tx) @ pairs.T
        details["ordering_noise"] = "saved proper complex receive/transmit covariance"
    return _ModalObservation(_sym(increment), weight * raw_delta[i, j] / scale, scale / weight,
                             pull, method, plane, ordering_covariance=pair_covariance,
                             measurement=measurement, covariance_pull_reference=pull_reference,
                             **details)


def _tm_linearize(history, current, likelihood, scale):
    n = history.term.n
    i, j, weight = _pairs(n)
    # A reciprocal model spans only the symmetric part of the raw matrix.
    # Its independent off-diagonal pairs carry both directed observations.
    # The antisymmetric residual contributes a material-independent constant
    # and stays in every original full-wave acceptance audit.
    jacobian = history.block.diagonal_jacobian(current.chi, current.state)
    jacobian = 0.5 * (jacobian[i, j] + jacobian[j, i]) * (weight / scale)[:, None]
    dense_residual = current.point.white.reshape((n, n), order=likelihood.order)
    residual = 0.5 * (dense_residual[i, j] + dense_residual[j, i]) * weight
    history.count["tv_material_linearizations"] += 1
    return jacobian, residual


def _tm_project_step(model, prior, packed, high, residual, budget, metrics):
    from graft_refinement import _free_indices, _LINE_SCALES

    low = -packed
    high = high - packed
    displacement = np.zeros_like(packed)
    gradient = model.gradient.copy()
    merit_scale = max(float(np.max(np.abs(gradient))), np.finfo(float).tiny)
    prior_gradient = prior @ packed
    for _ in range(4):
        budget.check()
        free = _free_indices(displacement, gradient, low, high)
        if not free.size or np.max(np.abs(gradient[free])) <= 2e-4 * merit_scale:
            break
        model.counts["tv_bounded_subproblem_rounds"] += 1
        current_residual = residual + model.design @ displacement
        current_prior_gradient = prior_gradient + prior @ displacement + model.lm_shift * displacement
        direction = np.zeros_like(displacement)
        direction[free] = woodbury_direction(model.design[:, free], current_residual,
                                             current_prior_gradient[free], prior[free][:, free],
                                             model.lm_shift, clock=budget, diagnostics=metrics)
        for scale in _LINE_SCALES[:5]:
            step = np.clip(displacement + scale * direction, low, high) - displacement
            slope = float(gradient @ step)
            if slope >= 0.:
                continue
            action = model.curvature(step)
            if slope + 0.5 * float(step @ action) <= 1e-4 * slope:
                break
        else:
            step = np.clip(displacement - gradient / model.diagonal, low, high) - displacement
            slope = float(gradient @ step)
            if slope >= 0.:
                break
            action = model.curvature(step)
            scale = min(1., -slope / max(float(step @ action), np.finfo(float).tiny))
            step, action = scale * step, scale * action
            model.counts["tv_inner_projected_gradient_fallbacks"] += 1
        displacement += step
        gradient += action
    return displacement


def tm_fit(history, chi, link=None, method="dual", instrument=None, *, tm_offset=None, tm_covariance=None):
    """Reuse the original complex box, lagged TV, and exact TM line search."""
    from graft_refinement import _candidate_step, _LM_FLOOR, _QuadraticModel, _record

    if method not in METHODS:
        raise ValueError(f"Unknown material subspace method {method}")
    budget = history.budget
    term = history.term
    likelihood, scale = _tm_layout(term)
    metrics = history.count if instrument is None else instrument
    limits = np.asarray(history.limits, dtype=float)
    channels = 2 if limits[1] > 0. else 1
    chi = np.asarray(chi).ravel()
    high = np.repeat(limits[:channels], chi.size)
    initial = chi.real if channels == 1 else _pack(chi.astype(complex))
    initial = _complex_step(np.clip(initial, 0., high), channels)
    schedule = _schedule(term.n, budget.iterations, method)
    current = history.audit(initial, link, 0, schedule[0] if schedule else term.n)
    modes = None if method == "dual" or not schedule else _tm_modes(term, scale, method, tm_offset, tm_covariance)
    damping = .045
    stalls = 0
    previous_rank = None
    for index, rank in enumerate(schedule, 1):
        budget.check()
        if previous_rank != rank:
            stage = {"stage": rank, "released_ports": rank, "mode": method,
                     "iterations": 0, "stop_reason": "in_progress",
                     "aux_data_obj": [], "exact_data_trace": []}
            history.phases.append(stage)
            if previous_rank is None and modes is not None:
                stage["modal_observation"] = modes.summary
                stage["continuation_schedule"] = schedule
            previous_rank = rank
            stalls = 0
            _record(stage, current, index - 1, "phase_start")
        history.count["outer_iterations"] = index
        history.count["tv_outer_iterations"] += 1
        metrics["outer_attempts"] += 1
        metrics["full_release_attempts"] += (rank == term.n)
        stage["iterations"] += 1
        packed = current.chi.real if channels == 1 else _pack(current.chi)
        jacobian, residual = _tm_linearize(history, current, likelihood, scale)
        if modes is not None:
            jacobian, residual = modes.compress(jacobian, residual, rank)
        design, residual = _real_design(jacobian, channels), _pack(residual)
        stage["real_data_rows"] = design.shape[0]
        laplacian = history.prior._lagged_laplacian(current.chi)
        history.count["tv_lagged_laplacians"] += 1
        prior = laplacian if channels == 1 else sparse.block_diag((laplacian, laplacian), format="csr")
        model = _QuadraticModel(design, residual, laplacian, packed, damping, history.count)
        budget.check()
        direction = _tm_project_step(model, prior, packed, high, residual, budget, metrics)
        accepted, step_scale = _candidate_step(history, current, packed, direction, high, model.gradient,
                                               channels, index, rank, history.count)
        if accepted is None:
            direction = np.clip(packed - model.gradient / model.diagonal, 0., high) - packed
            slope = float(model.gradient @ direction)
            curvature = float(direction @ model.curvature(direction))
            direction *= min(1., max(0., -slope / max(curvature, np.finfo(float).tiny)))
            history.count["tv_material_projected_gradient_fallbacks"] += 1
            accepted, step_scale = _candidate_step(history, current, packed, direction, high, model.gradient,
                                                   channels, index, rank, history.count)
            damping = min(100., 2.4 * damping)
        elif step_scale == 1.:
            damping = max(_LM_FLOOR, .6 * damping)
        elif step_scale < .5:
            damping = min(100., 1.7 * damping)
        relative_decrease = 0.
        if accepted is not None:
            relative_decrease = (current.objective - accepted.objective) / max(1., abs(current.objective))
            current = accepted
            _record(stage, current, index, "accepted_material_update")
        stalls = stalls + 1 if relative_decrease <= 1e-8 else 0
        stage["last_relative_decrease"] = float(relative_decrease)
        stage["last_lm_damping"] = float(damping)
        if stalls >= 5 and rank == term.n:
            stage["stop_reason"] = "insufficient_decrease"
            return "insufficient_decrease"
        if index == len(schedule) or schedule[index] != rank:
            stage["stop_reason"] = "phase_iteration_limit"
    return "iteration_limit"
