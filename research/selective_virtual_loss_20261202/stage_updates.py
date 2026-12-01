"""Matched CIE-I current and DBIM material updates for the full-image arms."""

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, svd
from scipy.linalg.blas import dsyrk

from stage_model import effective_contrast
from baselines import MIN_POWER, _FourierCurrent, _direction, _power, _real_dot


def material_project(x, upper, free_cap):
    real = np.clip(np.asarray(x).real, 0.0, upper)
    if free_cap:
        return real + 1j * np.clip(np.asarray(x).imag, 0.0, free_cap)
    return real


def state_cost(q, current, field, weight, beta):
    residual = beta * (current - q[:, None] * field) / (1 + beta * q[:, None])
    return _power(residual, axis=0) @ weight


def _line_minimum(current, field, weight, beta, offset, direction, limit):
    """Minimize the exact CIE block objective on one parameterized line segment."""
    a = current - offset * field
    b = direction * field
    numerator_0 = (abs(a)**2) @ weight
    numerator_1 = -2 * ((a.conj() * b).real @ weight)
    numerator_2 = (abs(b)**2) @ weight
    c = 1 + beta * offset
    e = beta * direction
    denom_0, denom_1, denom_2 = abs(c)**2, 2 * (np.conj(c) * e).real, abs(e)**2
    quadratic = numerator_2 * denom_1 - numerator_1 * denom_2
    linear = 2 * (numerator_2 * denom_0 - numerator_0 * denom_2)
    constant = numerator_1 * denom_0 - numerator_0 * denom_1
    tolerance = 32 * np.finfo(float).eps * np.maximum.reduce(
        [abs(quadratic), abs(linear), abs(constant), np.full_like(constant, MIN_POWER)]
    )
    is_quadratic = abs(quadratic) > tolerance
    discriminant = linear**2 - 4 * quadratic * constant
    root_term = -0.5 * (linear + np.copysign(np.sqrt(np.maximum(0.0, discriminant)), linear))
    root_a = np.divide(root_term, quadratic, out=np.zeros_like(quadratic), where=is_quadratic)
    root_b = np.divide(constant, root_term, out=np.zeros_like(constant), where=root_term != 0)
    root_linear = np.divide(-constant, linear, out=np.zeros_like(constant), where=abs(linear) > tolerance)
    root_a = np.where(is_quadratic & (discriminant >= 0.0), root_a, root_linear)
    root_b = np.where(is_quadratic & (discriminant >= 0.0), root_b, root_linear)
    candidates = np.clip(np.array([np.zeros_like(root_a), np.full_like(root_a, limit), root_a, root_b]), 0, limit)
    values = _readout_score(offset + direction * candidates, current, field, weight, beta)
    best = np.argmin(values, axis=0)
    return offset + direction * np.take_along_axis(candidates, best[None], axis=0)[0]


def _readout_score(candidates, current, field, weight, beta):
    residual_q = candidates[..., None]
    residual = beta * (current - residual_q * field) / (1 + beta * residual_q)
    return abs(residual)**2 @ weight


def cie_material(current, field, weight, previous, beta, upper, arm, dose):
    """Exact bounded block solve via the ray or the boundary of a complex box."""
    transform = field + beta * current
    denominator = abs(transform)**2 @ weight
    numerator = beta * (transform.conj() * current) @ weight
    if dose == 0 or arm not in ("selective", "free_complex"):
        transformed = np.divide(numerator.real, denominator, out=np.zeros_like(denominator),
                                where=denominator > MIN_POWER)
        transformed = np.clip(transformed, 0.0, beta * upper / (1 + beta * upper))
        readout = np.clip(transformed / (beta * (1 - transformed)), 0.0, upper)
        return np.where(denominator > MIN_POWER, readout, previous.real)
    if arm == "selective":
        ray = 1 + 1j * dose
        readout = _line_minimum(current, field, weight, beta, 0.0, ray, upper).real
        return np.where(denominator > MIN_POWER, readout, previous.real)

    cap = upper * dose
    transformed = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                            where=denominator > MIN_POWER)
    inverse_factor = beta * (1 - transformed)
    interior = np.divide(transformed, inverse_factor, out=np.zeros_like(transformed),
                         where=abs(inverse_factor) > MIN_POWER)
    feasible = ((abs(inverse_factor) > MIN_POWER) & (0 <= interior.real)
                & (interior.real <= upper) & (0 <= interior.imag) & (interior.imag <= cap))
    # The Möbius map is invertible here, so an exterior unconstrained optimum
    # can only be minimized on the four edges of the rectangle.
    edges = np.stack([
        _line_minimum(current, field, weight, beta, 0.0, 1.0, upper),
        _line_minimum(current, field, weight, beta, 1j * cap, 1.0, upper),
        _line_minimum(current, field, weight, beta, 0.0, 1j, cap),
        _line_minimum(current, field, weight, beta, upper, 1j, cap),
        previous,
    ])
    best = np.argmin(_readout_score(edges, current, field, weight, beta), axis=0)
    boundary = np.take_along_axis(edges, best[None], axis=0)[0]
    return np.where(feasible, interior, boundary)


class CurrentSpace:
    """Train-data offset and coordinate subspace frozen from the original port."""

    def __init__(self, model, data, noise_relative, release_visible):
        left, singular, right_h = svd(model.port, full_matrices=False, check_finite=False)
        cutoff = max(noise_relative, max(model.port.shape) * np.finfo(float).eps)
        self.rank = int(np.count_nonzero(singular > cutoff * singular[0]))
        self.singular = singular
        self.visible = np.ascontiguousarray(right_h[:self.rank].conj().T)
        self.offset = self.visible @ ((left[:, :self.rank].conj().T @ data) / singular[:self.rank, None])
        self.release_visible = release_visible
        self.n = model.n
        self.sources = data.shape[1]

    def basis(self, corner):
        return _FourierCurrent(self.n, corner, self.visible, self.release_visible)


class CIE:
    def __init__(self, data, upper, arm, space, incident):
        self.data, self.upper, self.arm, self.space = data, upper, arm, space
        self.data_weight = 1.0 / np.maximum(_power(data, axis=0), MIN_POWER)
        self.state_weight = 1.0 / np.maximum(_power(incident, axis=0), MIN_POWER)
        self.basis = self.coefficients = None

    def start(self, coordinate):
        self.coordinate = coordinate
        self.basis = self.coefficients = None
        self.stage_key = None

    def stage(self, model, dose, corner, beta):
        key = (model, dose, corner, beta)
        if key == self.stage_key:
            return
        self.stage_key = key
        self.model, self.dose, self.beta = model, dose, beta
        free_cap = self.upper * dose if self.arm == "free_complex" else 0
        self.coordinate = material_project(self.coordinate, self.upper, free_cap)
        basis = self.space.basis(corner)
        self.coefficients = basis.pad(self.basis, self.coefficients, self.space.sources)
        self.basis = basis
        self.receive_basis_h = basis.adjoint(model.port.conj().T)
        self.receive_basis = self.receive_basis_h.conj().T
        self.current = self.space.offset + basis.apply(self.coefficients)
        self.field = model.incident + model.G(self.current)
        self.prediction = model.port @ self.current
        self.residual_data = self.prediction - self.data
        self.old_gradient = self.old_direction = None
        self.refresh_objective()

    def refresh_objective(self):
        q = effective_contrast(self.coordinate, self.arm, self.dose)
        self.objective = 0.5 * (_power(self.residual_data, axis=0) @ self.data_weight
                                + state_cost(q, self.current, self.field, self.state_weight, self.beta))

    def step(self):
        q = effective_contrast(self.coordinate, self.arm, self.dose)[:, None]
        multiplier = self.beta / (1 + self.beta * q)
        residual_state = multiplier * (self.current - q * self.field)
        weighted_state = multiplier.conj() * residual_state * self.state_weight
        gradient = (self.receive_basis_h @ (self.residual_data * self.data_weight)
                    + self.basis.adjoint(weighted_state - self.model.GH(q.conj() * weighted_state)))
        direction = _direction(gradient, self.old_gradient, self.old_direction, axis=0, pr_plus=True)
        delta_j = self.basis.apply(direction)
        delta_field = self.model.G(delta_j)
        delta_data = self.receive_basis @ direction
        delta_state = multiplier * (delta_j - q * delta_field)
        line_curvature = (self.data_weight * _power(delta_data, axis=0)
                          + self.state_weight * _power(delta_state, axis=0))
        line = np.divide(-_real_dot(gradient, direction, axis=0), line_curvature,
                         out=np.zeros_like(line_curvature), where=line_curvature > MIN_POWER)
        change = line * direction
        with np.errstate(over="ignore"):
            relative_change = _power(change[:self.basis.count], axis=0) / np.maximum(
                _power(self.coefficients[:self.basis.count], axis=0), MIN_POWER
            )
        self.coefficient_gate = float(np.sqrt(np.mean(relative_change)))
        self.coefficients += change
        self.current += delta_j * line
        self.field += delta_field * line
        port_change = delta_data * line
        self.residual_data += port_change
        self.prediction += port_change
        self.coordinate = cie_material(self.current, self.field, self.state_weight,
                                       self.coordinate, self.beta, self.upper, self.arm, self.dose)
        self.old_gradient, self.old_direction = gradient, direction
        self.refresh_objective()
        return True


class DBIM:
    def __init__(self, data, upper, arm):
        self.data, self.upper, self.arm = data, upper, arm
        self.normalization = max(np.linalg.norm(data), np.sqrt(MIN_POWER))
        self.damping = 0.02
        self.linear_factors = self.trials = self.rejected = self.failed = 0
        self.fallbacks = self.accepted = 0

    def start(self, coordinate):
        self.coordinate = coordinate
        self.damping = 0.02
        self.model = None
        self.dose = None

    def stage(self, model, dose, corner, beta):
        if model is self.model and dose == self.dose:
            return
        self.model, self.dose = model, dose
        self.free_cap = self.upper * dose if self.arm == "free_complex" else 0
        self.phase = 1 + 1j * dose if self.arm == "selective" else 1.0
        self.coordinate = material_project(self.coordinate, self.upper, self.free_cap)
        self.prediction, self.current, self.field = model.forward(self.phase * self.coordinate)
        self.residual = self.prediction - self.data
        self.objective = 0.5 * (np.linalg.norm(self.residual) / self.normalization)**2
        self.jac = self.gradient = self.gram = None

    def _vec(self, coordinate):
        return np.r_[coordinate.real, coordinate.imag] if self.free_cap else coordinate.real

    def _map(self, vector):
        if not self.free_cap:
            return vector
        real, imag = np.split(vector, 2)
        return real + 1j * imag

    def _trial(self, direction):
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            proposed = material_project(self.coordinate + scale * self._map(direction), self.upper, self.free_cap)
            slope = float(self.gradient @ self._vec(proposed - self.coordinate))
            if slope >= 0:
                continue
            self.trials += 1
            try:
                pred, current, field = self.model.forward(self.phase * proposed)
            except (LinAlgError, RuntimeError):
                self.failed += 1
                self.rejected += 1
                continue
            residual = pred - self.data
            value = 0.5 * (np.linalg.norm(residual) / self.normalization)**2
            if np.isfinite(value) and value <= self.objective + 1e-4 * slope:
                return proposed, value, residual, pred, current, field, scale
            self.rejected += 1
        return None

    def step(self):
        if self.jac is None:
            jacobian = self.model.jacobian(self.phase * self.coordinate, field=self.field)
            jacobian = self.phase * jacobian.reshape(self.data.size, self.model.size)
            if self.free_cap:
                jacobian = np.column_stack((jacobian, 1j * jacobian))
            self.jac = np.asfortranarray(np.vstack((jacobian.real, jacobian.imag)) / self.normalization)
            residual = self.residual.ravel()
            self.normalized_residual = np.r_[residual.real, residual.imag] / self.normalization
            self.gradient = self.jac.T @ self.normalized_residual
        projected = self._vec(material_project(self.coordinate - self._map(self.gradient),
                                               self.upper, self.free_cap) - self.coordinate)
        self.kkt = not np.any(projected)
        if self.kkt:
            return False
        if self.gram is None:
            dual = self.jac.shape[0] <= self.jac.shape[1]
            self.gram = dsyrk(1.0, self.jac, trans=0 if dual else 1, lower=1)
            self.damping_scale = np.einsum('ij,ij->i', self.jac, self.jac).max()
        damped = self.gram.copy(order="F")
        damping = self.damping * max(float(self.damping_scale), MIN_POWER)
        damped.flat[::damped.shape[0] + 1] += damping
        factor = cho_factor(damped, lower=True, check_finite=False, overwrite_a=True)
        self.linear_factors += 1
        if self.jac.shape[0] <= self.jac.shape[1]:
            dual = cho_solve(factor, self.normalized_residual, check_finite=False)
            direction = -(self.jac.T @ dual)
        else:
            direction = -cho_solve(factor, self.gradient, check_finite=False)
        candidate = self._trial(direction)
        if candidate is None:
            curvature = _power(self.jac @ projected) + damping * _power(projected)
            scale = max(0.0, -(self.gradient @ projected) / curvature) if curvature > MIN_POWER else 0.0
            candidate = self._trial(scale * projected)
            self.fallbacks += int(candidate is not None)
            self.damping = min(100.0, 2.0 * self.damping)
        elif candidate[-1] == 1.0:
            self.damping = max(0.002, 0.8 * self.damping)
        else:
            self.damping = min(100.0, 1.5 * self.damping)
        if candidate is None:
            return False
        self.coordinate, self.objective, self.residual, self.prediction, self.current, self.field, _ = candidate
        self.jac = self.gradient = self.gram = None
        self.accepted += 1
        return True
