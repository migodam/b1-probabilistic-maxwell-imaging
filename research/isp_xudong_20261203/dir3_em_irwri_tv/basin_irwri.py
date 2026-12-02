"""Analytic-basin IR-WRI in radiation-consistent extended-current coordinates."""

from dataclasses import dataclass
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import lstsq


def adjoint(array):
    return array.conj().swapaxes(-1, -2)


def material_prox(curvature, correlation, upper, tv, previous):
    """Exact weighted two-region TV and box minimizer.

    Each sign half-space has a clipped unconstrained quadratic optimum.
    When it violates the sign constraint, the optimum lies on the fused face.
    """
    if tv == 0:
        point = np.divide(correlation, curvature, out=previous.copy(), where=curvature > 0)
        return np.clip(point, 0, upper)
    if not np.all(curvature > 0):
        raise np.linalg.LinAlgError("Positive curvature required in both illuminated regions")
    direction = np.array([1., -1.])
    positive = np.clip((correlation - tv * direction) / curvature, 0, upper)
    if positive[0] >= positive[1]:
        return positive
    negative = np.clip((correlation + tv * direction) / curvature, 0, upper)
    if negative[0] <= negative[1]:
        return negative
    fused = np.clip(correlation.sum() / curvature.sum(), 0, upper.min())
    return np.full(2, fused)


@dataclass
class Iteration:
    current: np.ndarray
    field: np.ndarray
    material: np.ndarray
    shifted_data: np.ndarray
    shifted_source: np.ndarray
    auxiliary_fit: float
    source_defect: float


class ExtendedWaves:
    def __init__(self, op, data, penalty, tv):
        self.op = op
        self.data = data
        self.data_norm = np.linalg.norm(data)
        self.incident_norm = np.linalg.norm(op.inc)
        self.wave_weight = np.sqrt(penalty) / self.incident_norm
        self.data_rows = op.R / self.data_norm
        self.identity = op.identity
        self.tv_weight = tv / op.upper.max()

    def wave_system(self, q, shifted_data, shifted_source):
        chi = self.op.contrast(q)
        state_rows = self.wave_weight * (self.identity - chi * self.op.G)
        rhs_state = self.wave_weight * (chi * self.op.inc + shifted_source)
        rhs_data = (self.data + shifted_data) / self.data_norm
        return np.concatenate((self.data_rows, state_rows), axis=1), np.concatenate(
            (rhs_data, rhs_state), axis=1)

    def wave(self, q, shifted_data, shifted_source):
        matrix, rhs = self.wave_system(q, shifted_data, shifted_source)
        # QR-based complex least squares avoids squaring the wave condition number.
        return np.array([lstsq(a, b, lapack_driver="gelsy", check_finite=False)[0]
                         for a, b in zip(matrix, rhs)])

    def material_terms(self, current, field, shifted_source):
        weighted = self.wave_weight**2
        curvature = weighted * self.op.material_sum((abs(field)**2).sum(axis=-1))
        cross = (field.conj() * (current - shifted_source)).real.sum(axis=-1)
        correlation = weighted * self.op.material_sum(cross)
        return curvature, correlation

    def step(self, q, shifted_data, shifted_source):
        current = self.wave(q, shifted_data, shifted_source)
        field = self.op.inc + self.op.G @ current
        curvature, correlation = self.material_terms(current, field, shifted_source)
        updated = material_prox(curvature, correlation, self.op.upper, self.tv_weight, q)
        data_defect = self.op.R @ current - self.data
        source_defect = current - self.op.contrast(updated) * field
        return Iteration(current, field, updated, shifted_data - data_defect,
                         shifted_source - source_defect,
                         float(np.linalg.norm(data_defect) / self.data_norm),
                         float(np.linalg.norm(source_defect) / self.incident_norm))


def run_irwri(op, data, seed, penalty, tv, *, max_steps=200, wall_cap=.2,
              data_tolerance=9e-8):
    wall_start, cpu_start = perf_counter(), process_time()
    q = np.array(seed, dtype=float)
    data_norm = np.linalg.norm(data)
    pred, current = op.forward(q)
    loss = float(np.linalg.norm(pred - data) / data_norm)
    history = [(perf_counter() - wall_start, process_time() - cpu_start, loss, q.copy())]
    stats = [(0, loss, 0., 0., 0.)]
    chosen = loss
    start_wall, start_cpu = perf_counter(), process_time()
    model = ExtendedWaves(op, data, penalty, tv)
    shifted_data = np.zeros_like(data)
    shifted_source = np.zeros(current.shape, dtype=complex)
    setup_wall, setup_cpu = perf_counter() - start_wall, process_time() - start_cpu
    stop = "iteration_cap"
    for iteration in range(1, max_steps + 1):
        if chosen <= data_tolerance or perf_counter() - wall_start >= wall_cap:
            break
        update = model.step(q, shifted_data, shifted_source)
        q = update.material
        shifted_data, shifted_source = update.shifted_data, update.shifted_source
        pred, _ = op.forward(q)
        loss = float(np.linalg.norm(pred - data) / data_norm)
        history.append((perf_counter() - wall_start, process_time() - cpu_start, loss, q.copy()))
        chosen = min(chosen, loss)
        stats.append((iteration, update.auxiliary_fit, update.source_defect,
                      float(np.linalg.norm(shifted_data) / model.data_norm),
                      float(np.linalg.norm(shifted_source) / model.incident_norm)))
    wall, cpu = perf_counter() - wall_start, process_time() - cpu_start
    if chosen <= data_tolerance:
        stop = "physical_residual"
    elif wall >= wall_cap:
        stop = "wall_cap"
    steps = len(history) - 1
    return history, dict(cpu=cpu, wall=wall, stop=stop,
                         current_solves=steps, forward_solves=steps + 1,
                         projections=0, tangent_solves=0, line_trials=0,
                         setup_cpu=setup_cpu, setup_wall=setup_wall,
                         projection_floor=0., projection_ranks=[], terminal=q.tolist()), stats
