"""Matched full-wave updates on small dense Green blocks."""
from dataclasses import dataclass
from time import perf_counter, process_time

import numpy as np
from scipy import linalg, optimize


def power(array):
    return float(np.vdot(array, array).real)


def adjoint(array):
    return array.conj().swapaxes(-1, -2)


@dataclass
class Green:
    """Batched arrays G=(b,n,n), R=(b,p,n), inc=(b,n,s), labels=(b,n).

    Integer material labels start at zero and are shared by all blocks and
    all sources. A dense single Green operator uses a leading size 1.
    Internal coordinate norms should use quadrature sqrt weighting if needed.
    """
    G: np.ndarray
    R: np.ndarray
    inc: np.ndarray
    labels: np.ndarray
    upper: np.ndarray

    @property
    def identity(self):
        return np.eye(self.G.shape[1], dtype=complex)[None]

    def contrast(self, point):
        return np.asarray(point)[self.labels, None]

    def material_sum(self, field):
        return np.bincount(self.labels.ravel(), weights=field.ravel(),
                           minlength=self.upper.size)

    def forward(self, point, tangent=False):
        q = self.contrast(point)
        lhs = self.identity - self.G * q.swapaxes(-1, -2)
        if not tangent:
            field = np.linalg.solve(lhs, self.inc)
            return self.R @ (q * field), q * field
        field = np.empty(self.inc.shape, dtype=complex)
        response = np.empty(self.R.shape, dtype=complex)
        for b, frame in enumerate(lhs):
            factor = linalg.lu_factor(frame, check_finite=False)
            field[b] = linalg.lu_solve(factor, self.inc[b], check_finite=False)
            weighted = self.R[b] * q[b].T
            response[b] = self.R[b] + linalg.lu_solve(
                factor, weighted.T, trans=1, check_finite=False).T @ self.G[b]
        jac = np.stack([response @ ((self.labels == group)[..., None] * field)
                        for group in range(self.upper.size)], axis=-1)
        return self.R @ (q * field), q * field, jac


def real_vector(array):
    return np.concatenate((array.real.ravel(), array.imag.ravel()))


def as_real_jac(jac):
    return np.concatenate((jac.real.reshape(-1, jac.shape[-1]),
                           jac.imag.reshape(-1, jac.shape[-1])), axis=0)


def cayley(q, gamma):
    return (1 + 1j * gamma * q) / (1 - 1j * gamma * q)


def project_phase(op, minus, plus, gamma, previous):
    # For the stated w signs the constitutive relation is w_minus=S*w_plus.
    cross = (plus.conj() * minus).sum(axis=-1)
    target = op.material_sum(cross.real) + 1j * op.material_sum(cross.imag)
    cap = 2 * np.arctan(gamma * op.upper)
    unclipped = np.angle(target)
    ends = np.where((target * np.exp(-1j * cap)).real > target.real, cap, 0.0)
    theta = np.where((unclipped >= 0) & (unclipped <= cap), unclipped, ends)
    return np.where(abs(target) > 1e-30, np.tan(theta / 2) / gamma, previous)


def current_step(op, data, q, current, beta, gamma, coordinate, exact):
    if coordinate == "cie":
        multiplier = beta / (1 + beta * q)
        block = multiplier * (op.identity - q * op.G)
        rhs = multiplier * q * op.inc
    else:
        phase = cayley(q, gamma)
        scale = beta / (2 * gamma)
        block = scale * ((1 - phase) * op.G + 1j * gamma * (1 + phase) * op.identity)
        rhs = scale * (phase - 1) * op.inc
    state = block @ current - rhs
    residual = op.R @ current - data
    data_scale = max(power(data), 1e-30)
    state_scale = max(power(op.inc), 1e-30)
    gradient = adjoint(op.R) @ residual / data_scale + adjoint(block) @ state / state_scale
    if exact:
        full = np.concatenate((op.R / data_scale**.5, block / state_scale**.5), axis=1)
        direct_rhs = np.concatenate((data / data_scale**.5, rhs / state_scale**.5), axis=1)
        return np.array([linalg.lstsq(frame, target, lapack_driver="gelsy", check_finite=False)[0]
                         for frame, target in zip(full, direct_rhs)])
    delta_r = op.R @ gradient
    delta_s = block @ gradient
    weights = ((abs(delta_r)**2).sum(axis=1) / data_scale
               + (abs(delta_s)**2).sum(axis=1) / state_scale)
    length = np.divide((abs(gradient)**2).sum(axis=1), weights,
                       out=np.zeros_like(weights), where=weights > 1e-30)
    return current - length[:, None, :] * gradient


def material_step(op, current, previous, beta, gamma, coordinate):
    field = op.inc + op.G @ current
    if coordinate == "cayley":
        return project_phase(op, field + 1j * gamma * current,
                             field - 1j * gamma * current, gamma, previous)
    transform = field + beta * current
    denom = op.material_sum((abs(transform)**2).sum(axis=-1))
    numer = op.material_sum((transform.conj() * beta * current).real.sum(axis=-1))
    alpha = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1e-30)
    alpha = np.clip(alpha, 0.0, beta * op.upper / (1 + beta * op.upper))
    return np.where(denom > 1e-30, alpha / (beta * (1 - alpha)), previous)


class WaveProjection:
    """Project onto both affine physical wave channels and the train data."""
    def __init__(self, op, data, gamma, rank_relative=1e-12, radius=0.):
        self.incident = op.inc
        self.a = op.G + 1j * gamma * op.identity
        self.b = op.G - 1j * gamma * op.identity
        self.ah, self.bh = adjoint(self.a), adjoint(self.b)
        self.factors, self.corrections, self.ranks = [], [], []
        self.range_left, self.metric_strength, self.range_inverse = [], [], []
        self.radius = radius
        for block, receiver in enumerate(op.R):
            gram = self.ah[block] @ self.a[block] + self.bh[block] @ self.b[block]
            # gram=L L*, whiten via K=L^-1 R*; correction is L^-* (K*)^+.
            low = linalg.cholesky(gram, lower=True, check_finite=False)
            k = linalg.solve_triangular(low, receiver.conj().T, lower=True,
                                        check_finite=False)
            u, singular, vh = np.linalg.svd(k, full_matrices=False)
            rank = int(np.count_nonzero(singular > rank_relative * singular[0]))
            white_inverse = (u[:, :rank] / singular[:rank]) @ vh[:rank]
            correction = linalg.solve_triangular(low.conj().T, white_inverse,
                                                 check_finite=False)
            self.factors.append((low, True))
            self.corrections.append(correction)
            self.ranks.append(rank)
            self.range_left.append(vh[:rank].conj().T)
            self.metric_strength.append(singular[:rank]**2)
            self.range_inverse.append(correction @ self.range_left[-1])
        self.corrections = np.array(self.corrections)
        self.receiver, self.data = op.R, data
        self.data_floor = np.linalg.norm(op.R @ (self.corrections @ data) - data)
        self.op = op
        self.gamma = gamma

    def lift(self, current):
        return self.incident + self.a @ current, self.incident + self.b @ current

    def physical(self, minus, plus):
        rhs = self.ah @ (minus - self.incident) + self.bh @ (plus - self.incident)
        current = np.array([linalg.cho_solve(f, z, check_finite=False)
                            for f, z in zip(self.factors, rhs)])
        residual = self.receiver @ current - self.data
        if self.radius <= self.data_floor or self.radius == 0.:
            current += self.corrections @ (-residual)
        elif power(residual) > self.radius**2:
            coefficients = [vectors.conj().T @ r
                            for vectors, r in zip(self.range_left, residual)]
            remaining = self.radius**2 - self.data_floor**2
            value = np.concatenate([abs(z)**2 for z in coefficients], axis=0)
            strengths = np.concatenate(self.metric_strength)
            # Optimize in log-multiplier to resolve disparate singular values.
            strength_log = np.log(strengths)
            def excess(log_multiplier):
                exponent = np.clip(log_multiplier + strength_log, -300, 300)
                scaled = value / (1 + np.exp(exponent[:, None]))**2
                return float(np.sum(scaled) - remaining)
            left = -50. - strength_log.max()
            right = 50. - strength_log.min() + max(0., np.log(power(residual) / remaining))
            log_multiplier = optimize.brentq(excess, left, right, xtol=1e-12)
            offset = 0
            for block, coeff in enumerate(coefficients):
                stop = offset + coeff.shape[0]
                exponent = np.clip(log_multiplier + strength_log[offset:stop], -300, 300)
                decay = 1 / (1 + np.exp(-exponent))
                current[block] -= self.range_inverse[block] @ (decay[:, None] * coeff)
                offset = stop
        return self.lift(current)

    def material(self, minus, plus, previous):
        point = project_phase(self.op, minus, plus, self.gamma, previous)
        phase = cayley(self.op.contrast(point), self.gamma)
        projected_plus = 0.5 * (plus + phase.conj() * minus)
        return (phase * projected_plus, projected_plus), point


def run(op, data, seed, method, *, beta=.5, gamma=.5, relax=1., max_steps=200,
        data_tolerance=1e-8, wall_cap=np.inf, exact_cie=True, noise_radius=0.0):
    """Return each original-forward audit and the cost including setup.

    DR is RRR at relax=1. The physical projection enforces a joint data
    ball, or projects to the least-squares set if that ball is unreachable.
    The original-forward gate uses the same relative noise_radius.
    """
    data_norm = max(np.linalg.norm(data), 1e-30)
    wall_start, cpu_start = perf_counter(), process_time()
    q = np.array(seed, dtype=float)
    prediction, current = op.forward(q)
    loss = float(np.linalg.norm(prediction - data) / data_norm)
    wall = perf_counter() - wall_start
    costs = [(wall, process_time() - cpu_start, loss, q.copy())]
    model_solves, tangent_solves, current_solves = 1, 0, 0
    line_trials, projections = 0, 0
    setup_cpu, setup_wall, floor, ranks = 0., 0., 0., []
    if method == "rrr" and loss > max(data_tolerance, noise_radius) and wall <= wall_cap:
        start, cpu = perf_counter(), process_time()
        projector = WaveProjection(op, data, gamma, radius=noise_radius * data_norm)
        setup_wall, setup_cpu = perf_counter() - start, process_time() - cpu
        minus, plus = projector.lift(current)
        floor, ranks = projector.data_floor / data_norm, projector.ranks
    minimum = loss
    stop = "iteration_cap"
    for _ in range(max_steps):
        if minimum <= max(noise_radius, data_tolerance):
            stop = "physical_residual"
            break
        if perf_counter() - wall_start >= wall_cap:
            stop = "wall_cap"
            break
        if method == "dbim":
            prediction, _, jac = op.forward(q, tangent=True)
            model_solves += 1
            tangent_solves += 1
            tangent = as_real_jac(jac)
            residual = real_vector(data - prediction)
            step = np.linalg.lstsq(tangent, residual, rcond=1e-12)[0]
            new_loss = loss
            q_next = q
            for length in 0.5 ** np.arange(12):
                if perf_counter() - wall_start >= wall_cap:
                    break
                trial = np.clip(q + length * step, 0., op.upper)
                if np.array_equal(trial, q):
                    continue
                pred, _ = op.forward(trial)
                line_trials += 1
                model_solves += 1
                score = float(np.linalg.norm(data - pred) / data_norm)
                completed = (perf_counter() - wall_start, process_time() - cpu_start)
                costs.append((*completed, score, trial.copy()))
                if score >= loss:
                    continue
                new_loss, q_next = score, trial
                break
            minimum = min(minimum, new_loss)
            loss = new_loss
            if np.array_equal(q, q_next):
                stop = "dbim_line_stalled"
                break
            q = q_next
            continue
        if method in ("cie", "cayley"):
            current = current_step(op, data, op.contrast(q), current, beta, gamma,
                                   method, exact_cie)
            current_solves += 1
            q = material_step(op, current, q, beta, gamma, method)
        elif method == "rrr":
            a, b = projector.physical(minus, plus)
            (c, d), q = projector.material(2 * a - minus, 2 * b - plus, q)
            minus += relax * (c - a)
            plus += relax * (d - b)
            projections += 1
        else:
            raise ValueError(f"Unknown method {method}")
        pred, _ = op.forward(q)
        model_solves += 1
        loss = float(np.linalg.norm(data - pred) / data_norm)
        minimum = min(minimum, loss)
        costs.append((perf_counter() - wall_start, process_time() - cpu_start, loss, q.copy()))
    if minimum <= max(noise_radius, data_tolerance):
        stop = "physical_residual"
    if perf_counter() - wall_start >= wall_cap:
        stop = "wall_cap" if stop != "physical_residual" else stop
    return costs, dict(cpu=process_time() - cpu_start, wall=perf_counter() - wall_start,
                       stop=stop, current_solves=current_solves, forward_solves=model_solves,
                       projections=projections, tangent_solves=tangent_solves,
                       line_trials=line_trials, setup_cpu=setup_cpu, setup_wall=setup_wall,
                       projection_floor=floor, projection_ranks=ranks, terminal=q.tolist())
