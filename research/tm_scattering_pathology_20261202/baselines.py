"""Classical two-dimensional TM inversion on the shared real contrast box."""

from time import perf_counter, process_time

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.linalg import LinAlgError, cho_factor, cho_solve, svd
from scipy.linalg.blas import dsyrk

CHECKPOINTS = (1, 10, 50, 200)
METHODS = ("born", "tsom", "csi", "cie_hard", "cie_soft", "dbim")
CHI_MAX = 6.0
FOURIER_SCHEDULE = ((50, 5, 8.0), (125, 8, 2.0), (200, 10, 0.5))
MIN_POWER = np.finfo(np.float64).tiny


def _power(values, axis=None):
    return np.sum(values.real**2 + values.imag**2, axis=axis)


def _weighted_power(values, weight):
    return float(_power(values, axis=0) @ weight)


def _real_dot(left, right, axis=None):
    return np.sum(left.real * right.real + left.imag * right.imag, axis=axis)


def _read_material(current, field, state_weight, previous):
    """Exact per-cell real box-constrained least squares."""
    numerator = (current.real * field.real + current.imag * field.imag) @ state_weight
    denominator = (field.real**2 + field.imag**2) @ state_weight
    value = np.divide(numerator, denominator, out=previous.copy(), where=denominator > MIN_POWER)
    return np.clip(value, 0.0, CHI_MAX)


def cie_weight(chi, beta):
    """Diagonal of the CIE state-residual multiplier in physical chi."""
    return beta / (1.0 + beta * np.asarray(chi))


def cie_residual_and_derivative(chi, current, field, beta):
    """Return CIE equation residual and diagonal real-chi derivative at fixed J."""
    chi = np.asarray(chi)[:, None]
    scale = 1.0 + beta * chi
    residual = beta * (current - chi * field) / scale
    derivative = -beta * (field + beta * current) / scale**2
    return residual, derivative


def _material_gradient(chi, current, field, state_weight, beta=None):
    if beta is None:
        residual = current - chi[:, None] * field
        derivative = -field
    else:
        residual, derivative = cie_residual_and_derivative(chi, current, field, beta)
    return (residual.real * derivative.real + residual.imag * derivative.imag) @ state_weight


def _state_objective(chi, current, field, residual_data, data_weight, state_weight, beta=None):
    residual = current - chi[:, None] * field
    if beta is not None:
        residual *= cie_weight(chi, beta)[:, None]
    return 0.5 * (_weighted_power(residual_data, data_weight)
                  + _weighted_power(residual, state_weight))


def _cie_read_material(current, field, state_weight, previous, beta):
    # Read out r=beta*chi/(1+beta*chi) by bounded real LS, then invert it.
    previous_r = beta * previous / (1.0 + beta * previous)
    transformed_field = field + beta * current
    numerator = beta * (current.real * transformed_field.real
                        + current.imag * transformed_field.imag) @ state_weight
    denominator = (transformed_field.real**2 + transformed_field.imag**2) @ state_weight
    readout_r = np.divide(numerator, denominator, out=previous_r, where=denominator > MIN_POWER)
    readout_r = np.clip(readout_r, 0.0, beta * CHI_MAX / (1.0 + beta * CHI_MAX))
    return np.clip(readout_r / (beta * (1.0 - readout_r)), 0.0, CHI_MAX)


def _direction(gradient, previous_gradient, previous_direction, axis, pr_plus):
    if previous_gradient is None:
        return -gradient
    denominator = np.maximum(_power(previous_gradient, axis=axis), MIN_POWER)
    coefficient = _real_dot(gradient, gradient - previous_gradient, axis=axis) / denominator
    if pr_plus:
        coefficient = np.maximum(0.0, coefficient)
    direction = -gradient + previous_direction * coefficient
    restart = _real_dot(gradient, direction, axis=axis) >= 0.0
    return np.where(restart, -gradient, direction)


class _FourierCurrent:
    """R8 native projected Fourier actions, with an optional visible block."""

    def __init__(self, side, corner, visible, release_visible):
        self.side = side
        corner = min(corner, side // 2)
        indices = np.r_[np.arange(corner), np.arange(side - corner, side)]
        self.rows, self.columns = map(np.ravel, np.meshgrid(indices, indices, indexing="ij"))
        self.count = self.rows.size
        self.visible = visible
        self.visible_h = np.ascontiguousarray(visible.conj().T)
        self.release_visible = release_visible

    def project(self, current):
        return current - self.visible @ (self.visible_h @ current)

    def fourier(self, coefficients):
        packed = np.zeros((self.side, self.side, coefficients.shape[1]), dtype=np.complex128)
        packed[self.rows, self.columns] = coefficients
        return ifft2(packed, axes=(0, 1), norm="ortho").reshape(self.side**2, -1)

    def apply(self, coefficients):
        current = self.project(self.fourier(coefficients[:self.count]))
        if self.release_visible:
            current += self.visible @ coefficients[self.count:]
        return current

    def adjoint(self, current):
        visible_coefficients = self.visible_h @ current
        current = current - self.visible @ visible_coefficients
        spectrum = fft2(current.reshape(self.side, self.side, -1), axes=(0, 1), norm="ortho")
        coefficients = spectrum[self.rows, self.columns]
        if self.release_visible:
            coefficients = np.r_[coefficients, visible_coefficients]
        return coefficients

    def pad(self, previous, previous_coefficients, sources):
        packed = np.zeros((self.side, self.side, sources), dtype=np.complex128)
        if previous is not None:
            packed[previous.rows, previous.columns] = previous_coefficients[:previous.count]
        coefficients = packed[self.rows, self.columns]
        if self.release_visible:
            visible_coefficients = (np.zeros((self.visible.shape[1], sources), dtype=np.complex128)
                                    if previous is None else previous_coefficients[previous.count:])
            coefficients = np.r_[coefficients, visible_coefficients]
        return coefficients

    def explicit(self):
        columns = self.count + self.release_visible * self.visible.shape[1]
        return self.apply(np.eye(columns, dtype=np.complex128))


class _History:
    def __init__(self, size, steps, method):
        self.active_checkpoints = set(CHECKPOINTS) | {steps}
        self.checkpoints = {}
        self.chi = np.empty((steps + 1, size), dtype=float)
        self.objective = np.empty(steps + 1, dtype=float)
        self.wall = np.empty(steps + 1, dtype=float)
        self.cpu = np.empty(steps + 1, dtype=float)
        self.info = {"method": method, "steps": steps}
        self.wall_start = perf_counter()
        self.cpu_start = process_time()

    def save(self, index, chi, objective):
        self.chi[index] = chi
        self.objective[index] = objective
        self.wall[index] = perf_counter() - self.wall_start
        self.cpu[index] = process_time() - self.cpu_start

    def checkpoint(self, index, current, gradient, **values):
        self.checkpoints[index] = {"J": current.copy(), "gradient": gradient.copy(), **values}

    def result(self, **values):
        self.info.update(wall_seconds=perf_counter() - self.wall_start,
                         cpu_seconds=process_time() - self.cpu_start)
        return dict(chi=self.chi, checkpoints=self.checkpoints, info=self.info,
                    native_objective=self.objective, wall_seconds=self.wall, cpu_seconds=self.cpu,
                    **values)


def _run_fourier(model, data, steps, method):
    history = _History(model.size, steps, method)
    receive = model.port
    incident = model.incident
    use_cie = method != "tsom"
    release_visible = method == "cie_soft"
    n_sources = incident.shape[1]
    data_weight = 1.0 / np.maximum(_power(data, axis=0), MIN_POWER)
    state_weight = 1.0 / np.maximum(_power(incident, axis=0), MIN_POWER)
    left, singular, right_h = svd(receive, full_matrices=False, check_finite=False)
    relative_noise = float(getattr(model, "noise_relative", 0.10))
    cutoff = max(relative_noise, max(receive.shape) * np.finfo(float).eps)
    rank = int(np.count_nonzero(singular > cutoff * singular[0]))
    visible = np.ascontiguousarray(right_h[:rank].conj().T)
    offset = visible @ ((left[:, :rank].conj().T @ data) / singular[:rank, None])
    chi = np.zeros(model.size)
    current = offset.copy()
    field = incident + model.G(current)
    residual_data = receive @ current - data
    initial_beta = FOURIER_SCHEDULE[0][2] if use_cie else None
    history.save(0, chi, _state_objective(chi, current, field, residual_data,
                                          data_weight, state_weight, initial_beta))

    basis = coefficients = beta = None
    schedule_info = []
    coefficient_delta = np.empty(steps)
    visible_change = np.empty(steps)
    last = 0
    for end, corner, stage_beta in FOURIER_SCHEDULE:
        stage_end = min(end, steps) if end != FOURIER_SCHEDULE[-1][0] else steps
        beta = stage_beta if use_cie else None
        next_basis = _FourierCurrent(model.n, corner, visible, release_visible)
        coefficients = next_basis.pad(basis, coefficients, n_sources)
        basis = next_basis
        # Precompute S B through the same adjoint action used for currents.
        receive_basis_h = basis.adjoint(receive.conj().T)
        receive_basis = receive_basis_h.conj().T
        current = offset + basis.apply(coefficients)
        field = incident + model.G(current)
        residual_data = receive @ current - data
        old_gradient = old_direction = None
        stage_first_gate = stage_first_original_gate = None
        original_gate = 0.01 if last == 0 else 0.001
        for index in range(last + 1, stage_end + 1):
            m = chi[:, None]
            multiplier = cie_weight(chi, beta)[:, None] if use_cie else 1.0
            residual_state = multiplier * (current - m * field)
            weighted_state = multiplier * residual_state * state_weight
            gradient = (receive_basis_h @ (residual_data * data_weight)
                        + basis.adjoint(weighted_state - model.GH(m * weighted_state)))
            direction = _direction(gradient, old_gradient, old_direction, axis=0, pr_plus=True)
            delta_j = basis.apply(direction)
            delta_field = model.G(delta_j)
            delta_data = receive_basis @ direction
            delta_state = multiplier * (delta_j - m * delta_field)
            line_curvature = data_weight * _power(delta_data, axis=0) + state_weight * _power(delta_state, axis=0)
            line = np.divide(-_real_dot(gradient, direction, axis=0), line_curvature,
                             out=np.zeros(n_sources), where=line_curvature > MIN_POWER)
            change = line * direction
            # The published gate concerns Fourier APCS coefficients. The extra
            # visible block has no counterpart in that gate and is logged separately.
            change2 = _power(change[:basis.count], axis=0)
            previous2 = _power(coefficients[:basis.count], axis=0)
            with np.errstate(over="ignore"):
                delta = float(np.sqrt(np.mean(change2 / np.maximum(previous2, MIN_POWER))))
            coefficient_delta[index - 1] = delta
            visible_change[index - 1] = np.sqrt(_power(change[basis.count:]))
            if stage_first_gate is None and delta < 0.001:
                stage_first_gate = index
            if stage_first_original_gate is None and delta < original_gate:
                stage_first_original_gate = index
            coefficients += change
            current += delta_j * line
            field += delta_field * line
            residual_data += delta_data * line
            previous_chi = chi
            if use_cie:
                chi = _cie_read_material(current, field, state_weight, previous_chi, beta)
            else:
                chi = _read_material(current, field, state_weight, previous_chi)
            old_gradient, old_direction = gradient, direction
            objective = _state_objective(chi, current, field, residual_data, data_weight, state_weight, beta)
            if index in history.active_checkpoints:
                history.checkpoint(index, current, _material_gradient(chi, current, field, state_weight, beta),
                                   beta=beta, chi_before_material=previous_chi.copy(),
                                   gradient_before_material=_material_gradient(
                                       previous_chi, current, field, state_weight, beta))
            history.save(index, chi, objective)
        schedule_info.append(dict(first_step=last + 1, last_step=stage_end,
                                  fourier_corner=corner, fourier_columns=basis.count, beta=beta,
                                  coefficient_delta_first_below_0p001=stage_first_gate,
                                  original_2d_threshold=original_gate,
                                  original_2d_first_below_threshold=stage_first_original_gate))
        last = stage_end
        if last == steps:
            break

    first_gate = next((stage["coefficient_delta_first_below_0p001"] for stage in schedule_info
                       if stage["coefficient_delta_first_below_0p001"] is not None), None)
    history.info.update(receiver_svd_rank=rank, receiver_singular_values=singular.tolist(),
                        receiver_svd_relative_threshold=cutoff, stages=schedule_info,
                        coefficient_delta_first_below_0p001=first_gate, full_wave_solves=0,
                        stop_reason="fixed_steps")
    values = {"coefficient_delta": coefficient_delta, "visible_coefficient_change": visible_change}
    if use_cie:
        values["profile"] = dict(cie_beta=beta, cie_basis=basis.explicit(), cie_offset=offset,
                                 cie_eta_data=data_weight, cie_eta_state=state_weight,
                                 cie_coefficients=coefficients.copy())
    return history.result(**values)


def _run_csi(model, data, steps):
    history = _History(model.size, steps, "csi")
    receive = model.port
    receive_h = np.ascontiguousarray(receive.conj().T)
    incident = model.incident
    data_weight = np.full(data.shape[1], 1.0 / max(_power(data), MIN_POWER))
    backprop = receive_h @ data
    backprop_power = _power(receive @ backprop, axis=0)
    alpha = np.divide(_power(backprop, axis=0), backprop_power,
                      out=np.zeros(data.shape[1]), where=backprop_power > MIN_POWER)
    current = backprop * alpha
    field = incident + model.G(current)
    chi = _read_material(current, field, np.ones(data.shape[1]), np.zeros(model.size))
    residual_data = receive @ current - data
    power_floor = 1e-12 * _power(incident)
    den = max(_power(chi[:, None] * incident), power_floor)
    state_weight = np.full(data.shape[1], 1.0 / den)
    history.save(0, chi, _state_objective(chi, current, field, residual_data,
                                          data_weight, state_weight))
    old_gradient = old_direction = None
    for index in range(1, steps + 1):
        m = chi[:, None]
        den = max(_power(m * incident), power_floor)
        state_weight = np.full(data.shape[1], 1.0 / den)
        weighted_state = (current - m * field) * state_weight
        gradient = receive_h @ (residual_data * data_weight) + weighted_state - model.GH(m * weighted_state)
        direction = _direction(gradient, old_gradient, old_direction, axis=None, pr_plus=False)
        delta_field = model.G(direction)
        delta_data = receive @ direction
        delta_state = direction - m * delta_field
        curvature = _weighted_power(delta_data, data_weight) + _weighted_power(delta_state, state_weight)
        line = -_real_dot(gradient, direction) / curvature if curvature > MIN_POWER else 0.0
        current += line * direction
        field += line * delta_field
        residual_data += line * delta_data
        previous_chi = chi
        chi = _read_material(current, field, state_weight, previous_chi)
        old_gradient, old_direction = gradient, direction
        objective = _state_objective(chi, current, field, residual_data, data_weight, state_weight)
        if index in history.active_checkpoints:
            history.checkpoint(index, current, _material_gradient(chi, current, field, state_weight),
                               state_weight=float(state_weight[0]), chi_before_material=previous_chi.copy(),
                               gradient_before_material=_material_gradient(
                                   previous_chi, current, field, state_weight))
        history.save(index, chi, objective)
    history.info.update(full_wave_solves=0, stop_reason="fixed_steps", initialization="CSI backpropagation")
    return history.result()


def _run_born(model, data):
    history = _History(model.size, 1, "born")
    incident = model.incident
    receive = model.port
    energy = max(_power(data), MIN_POWER)

    def adjoint(residual):
        return _real_dot(incident, receive.conj().T @ residual, axis=1) / energy

    chi0 = np.zeros(model.size)
    grad0 = adjoint(-data)
    history.save(0, chi0, 0.5 * _power(data) / energy)
    positive = np.maximum(0.0, -grad0)
    port_direction = receive @ (positive[:, None] * incident)
    curvature = _power(port_direction)
    alpha = max(0.0, _real_dot(data, port_direction) / curvature) if curvature > MIN_POWER else 0.0
    chi = np.clip(alpha * positive, 0.0, CHI_MAX)
    current = chi[:, None] * incident
    residual = receive @ current - data
    history.checkpoint(1, current, adjoint(residual))
    history.save(1, chi, 0.5 * _power(residual) / energy)
    history.info.update(full_wave_solves=0, stop_reason="one_backprojection", backprojection_scale=alpha)
    return history.result()


def _run_dbim(model, data, steps):
    history = _History(model.size, steps, "dbim")
    chi = np.zeros(model.size)
    field = model.incident.copy()
    current = np.zeros_like(field)
    pred = np.zeros_like(data)
    energy = max(_power(data), MIN_POWER)
    normalization = np.sqrt(energy)
    value = 0.5 * _power(data) / energy
    residual = -data
    real_jacobian = np.empty((2 * data.size, model.size), dtype=float, order="F")
    norm_residual = np.empty(2 * data.size)
    damping = 0.02
    damping_history = np.empty(steps)
    accepted = np.zeros(steps, dtype=bool)
    trials = np.zeros(steps, dtype=np.int64)
    rejected_solves = fallback_steps = failed_solves = 0
    used_jacobians = 0
    known_gradient = known_gram = None
    nominal_noise = float(getattr(model, "noise_relative", 0.10))
    first_discrepancy = 0 if np.sqrt(2.0 * value) <= nominal_noise else None
    first_zero_update = None
    history.save(0, chi, value)

    def evaluate(direction, step):
        nonlocal rejected_solves, failed_solves
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            proposal = np.clip(chi + scale * direction, 0.0, CHI_MAX)
            decrease_bound = float(known_gradient @ (proposal - chi))
            if decrease_bound >= 0.0:
                continue
            trials[step] += 1
            try:
                new_pred, new_current, new_field = model.forward(proposal)
            except (LinAlgError, RuntimeError):
                failed_solves += 1
                rejected_solves += 1
                continue
            new_residual = new_pred - data
            new_value = 0.5 * _power(new_residual) / energy
            if np.isfinite(new_value) and new_value <= value + 1e-4 * decrease_bound:
                return proposal, new_value, new_residual, new_pred, new_current, new_field, scale
            rejected_solves += 1
        return None

    def linearize(need_gram):
        nonlocal used_jacobians
        jac = model.jacobian(chi, field=field).reshape(data.size, model.size)
        used_jacobians += 1
        real_jacobian[:data.size] = jac.real / normalization
        real_jacobian[data.size:] = jac.imag / normalization
        norm_residual[:data.size] = residual.real.ravel() / normalization
        norm_residual[data.size:] = residual.imag.ravel() / normalization
        gradient = real_jacobian.T @ norm_residual
        gram = dsyrk(1.0, real_jacobian, lower=1) if need_gram else None
        return gradient, gram

    for step in range(steps):
        if known_gradient is None:
            known_gradient, known_gram = linearize(True)
        elif known_gram is None:
            known_gram = dsyrk(1.0, real_jacobian, lower=1)
        scaled_damping = damping * max(float(np.max(known_gram.diagonal())), MIN_POWER)
        damping_history[step] = scaled_damping
        damped = known_gram.copy(order="F")
        damped.flat[::damped.shape[0] + 1] += scaled_damping
        dual = cho_solve(cho_factor(damped, lower=True, check_finite=False, overwrite_a=True),
                         norm_residual, check_finite=False)
        direction = -(real_jacobian.T @ dual)
        candidate = evaluate(direction, step)
        if candidate is None:
            projected = np.clip(chi - known_gradient, 0.0, CHI_MAX) - chi
            curvature = _power(real_jacobian @ projected) + scaled_damping * _power(projected)
            scale = max(0.0, -(known_gradient @ projected) / curvature) if curvature > MIN_POWER else 0.0
            candidate = evaluate(scale * projected, step)
            if candidate is not None:
                fallback_steps += 1
            damping = min(100.0, 2.0 * damping)
        elif candidate[-1] == 1.0:
            damping = max(0.002, 0.8 * damping)
        else:
            damping = min(100.0, 1.5 * damping)
        if candidate is not None:
            chi, value, residual, pred, current, field, _ = candidate
            known_gradient = known_gram = None
            accepted[step] = True
        elif first_zero_update is None:
            first_zero_update = step + 1
        index = step + 1
        if first_discrepancy is None and np.sqrt(2.0 * value) <= nominal_noise:
            first_discrepancy = index
        if index in history.active_checkpoints:
            if known_gradient is None:
                known_gradient, known_gram = linearize(False)
            history.checkpoint(index, current, known_gradient, Y=pred.copy())
        history.save(index, chi, value)

    history.info.update(full_wave_solves=int(trials.sum()), rejected_forward_solves=rejected_solves,
                        failed_forward_solves=failed_solves, jacobian_evaluations=used_jacobians,
                        accepted_steps=int(accepted.sum()), fallback_steps=fallback_steps,
                        first_zero_update=first_zero_update, discrepancy_first_step=first_discrepancy,
                        discrepancy_relative=nominal_noise, stop_reason="fixed_steps")
    return history.result(dbim_damping=damping_history, dbim_trials=trials, dbim_accepted=accepted)


def run_method(model, data, method, steps=200):
    """Run one baseline using measured complex ports and the supplied common TM model."""
    data = np.asarray(data, dtype=np.complex128)
    if data.shape != (model.port.shape[0], model.incident.shape[1]):
        raise ValueError("Data must be a receiver by source matrix")
    if not np.all(np.isfinite(data)):
        raise ValueError("Data must be finite")
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if steps < 1:
        raise ValueError("The requested step count must be positive")
    if method == "born":
        return _run_born(model, data)
    if method == "csi":
        return _run_csi(model, data, steps)
    if method == "dbim":
        return _run_dbim(model, data, steps)
    return _run_fourier(model, data, steps, method)
