"""Coupled material and RF updates using the native background standards.

The same 5+1 data and starting RF map are used by both policies. Fisher
anchoring limits estimated instrument movement in independently measured
background coordinates. It never changes the material forward operator.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.sparse.linalg import LinearOperator, cg
from scipy.stats import chi2

from rf_models import adaptive
from rf_observation import Chart, upper


FISHER_RTOL = 1e-10
FISHER_COVERAGE = .95
SCALES = (1., .5, .25, .125, .0625)


def chart_parameters(chart):
    return np.r_[upper(chart.a), upper(chart.q), chart.k.ravel()]


def chart_from_parameters(parameters, n):
    indices = np.triu_indices(n)
    count = len(indices[0])
    a, q = np.zeros((2, n, n), complex)
    a[indices] = a[indices[::-1]] = parameters[:count]
    q[indices] = q[indices[::-1]] = parameters[count:2*count]
    return Chart(a, parameters[2*count:].reshape(n, n), q)


@dataclass
class BandRecord:
    zstate: tuple
    delta: np.ndarray
    wave: np.ndarray
    residual: np.ndarray
    map: Chart


class FisherBall:
    def __init__(self, chart, anchors, sigma):
        self.origin = chart_parameters(chart)
        anchor_jac = adaptive.chart_jacobian(chart, anchors) / sigma[:, None, None]
        anchor_jac = anchor_jac.reshape(-1, len(self.origin))
        values, vectors = eigh(anchor_jac.conj().T @ anchor_jac, check_finite=False)
        keep = values > FISHER_RTOL * values[-1]
        self.values, self.vectors = values[keep], vectors[:, keep]
        self.rank = np.count_nonzero(keep)
        if self.rank == 0:
            raise ArithmeticError("Background calibration has no resolved Fisher directions")
        self.limit = float(chi2.ppf(FISHER_COVERAGE, 2 * self.rank))

    def project(self, eta):
        local = self.vectors.conj().T @ (eta - self.origin)
        distance_sq = float(2 * np.sum(self.values * abs(local)**2))
        scale = min(1., (self.limit / max(distance_sq, 1e-300))**.5)
        return self.origin + self.vectors @ (local * scale)

    def ratio(self, eta):
        d = self.vectors.conj().T @ (eta - self.origin)
        return float(2 * np.sum(self.values * abs(d)**2) / self.limit)


class JointProblem:
    def __init__(self, objective, fisher):
        self.objective = objective
        self.bands = objective.bands
        obs = objective.observation
        self.anchors = obs.anchors
        self.observed = tuple(np.concatenate((upper(waves), obj), axis=0)
                              for waves, obj in zip(obs.anchor_wave, obs.wave, strict=True))
        self.sigma = tuple(np.concatenate((bg, science)) for bg, science in
                           zip(obs.anchor_sigma, obs.sigma, strict=True))
        self.scale = tuple(values * np.sqrt(objective.rows) for values in self.sigma)
        self.maps = obs.maps
        self.balls = tuple(FisherBall(chart, loads, sigma)
                           for chart, loads, sigma in zip(self.maps, self.anchors, obs.anchor_sigma, strict=True)
                           ) if fisher else (None,) * len(self.bands)

    def evaluate(self, material, charts, earlier=None):
        records = []
        for k, (chart, band) in enumerate(zip(charts, self.bands, strict=True)):
            self.objective.clock.check()
            previous = None if earlier is None else earlier[k].zstate[1]
            state = band.state(material, previous)
            delta, _ = band.active_increment(state[0])
            inputs = np.concatenate((self.anchors[k], delta[None]))
            wave = chart.apply(inputs)
            residual = (upper(wave) - self.observed[k]) / self.scale[k][:, None]
            records.append(BandRecord(state, delta, wave, residual, chart))
            self.objective.state_calls += 1
        flat = np.concatenate([record.residual.ravel() for record in records])
        cost = .5 * float(np.vdot(flat, flat).real) + self.objective.prior.evaluate(material)
        self.objective.clock.check()
        if not np.isfinite(cost):
            raise ArithmeticError("Nonfinite objective in joint fit")
        return cost, records

    def selected_metrics(self, candidate, **diagnostics):
        cost, records = candidate
        residual = np.concatenate([record.residual[-1].ravel() for record in records])
        shapes = tuple(record.zstate for record in records)
        wave = tuple(upper(record.wave[-1:]) for record in records)
        safety = np.array([np.max(np.linalg.svd(record.wave, compute_uv=False)) for record in records])
        extra = {"raw_maximum_singular_value": safety.tolist(),
                 "fit_fisher_distance_ratio": [None if ball is None else ball.ratio(chart_parameters(rec.map))
                                               for ball, rec in zip(self.balls, records, strict=True)],
                 **diagnostics}
        return (cost, shapes, residual, wave, [r.map.array() for r in records]), extra

    def linearize(self, material, records, damping):
        fitted = []
        for k, (record, band) in enumerate(zip(records, self.bands, strict=True)):
            self.objective.clock.check()
            chart = record.map
            inputs = np.concatenate((self.anchors[k], record.delta[None]))
            raw = adaptive.chart_jacobian(chart, inputs) / self.scale[k][:, None, None]
            nuisance = raw.reshape(-1, raw.shape[-1])
            derivative = band.jacobian(material, record.zstate)
            _, du = band.active_increment(record.zstate[0], derivative)
            _, wave_jac = chart.apply(record.delta[None], du)
            science = upper(wave_jac[0]).T / self.scale[k][-1]
            self.objective.tangent_calls += 1
            # Schur-complement elimination of complex RF nuisance, with real
            # material coordinates. Unresolved Fisher directions stay frozen.
            ball = self.balls[k]
            if ball is not None:
                nuisance = nuisance @ ball.vectors
            nuisance_h = nuisance.conj().T
            gram = nuisance_h @ nuisance
            diagonal = np.diag(gram).real
            ridge = damping * np.maximum(diagonal, 1e-12)
            a = cho_factor(gram + np.diag(ridge), lower=True, check_finite=False)
            k_s = nuisance[-len(science):]
            lift = cho_solve(a, k_s.conj().T @ science, check_finite=False)
            eta_gradient = nuisance_h @ record.residual.ravel()
            rf_zero_step = cho_solve(a, eta_gradient, check_finite=False)
            active_residual = record.residual[-1] - k_s @ rf_zero_step
            projected = science - k_s @ lift
            base_diag = np.sum(abs(science)**2, axis=0)
            compressed = np.sum((science.conj() * projected).real, axis=0)
            fitted.append({"science": science, "projected": projected, "null_step": rf_zero_step,
                           "nuisance_lift": lift, "gradient": (science.conj().T @ active_residual).real,
                           "diag": compressed, "base_trace": float(np.sum(base_diag)),
                           "projected_trace": float(np.sum(compressed))})
        return fitted

    def direction(self, material, fitted, damping):
        _, prior_grad, prior_hessian = self.objective.prior.evaluate(material, derivative=True)
        gradient = prior_grad + np.sum([row["gradient"] for row in fitted], axis=0)
        diag = prior_hessian.diagonal() + np.sum([row["diag"] for row in fitted], axis=0)
        diag = np.maximum(diag, 1e-12)
        shift = damping * np.maximum(diag, 1e-6)
        free = ~(((material <= self.objective.low + 1e-11) & (gradient > 0))
                 | ((material >= self.objective.high - 1e-11) & (gradient < 0)))
        if not np.any(free):
            return np.zeros_like(material)

        def normal(v):
            all_v = np.zeros_like(material)
            all_v[free] = v
            power = prior_hessian @ all_v + shift * all_v
            for row in fitted:
                power += (row["science"].conj().T @ (row["projected"] @ all_v)).real
            return power[free]

        n = np.count_nonzero(free)
        operator = LinearOperator((n, n), matvec=normal, dtype=float)
        pre = LinearOperator(operator.shape, matvec=lambda v: v / (diag[free] + shift[free]), dtype=float)
        values, _ = cg(operator, -gradient[free], M=pre, maxiter=42, rtol=.045, atol=0.,
                       callback=lambda _: self.objective.clock.check())
        direction = np.zeros_like(material)
        direction[free] = values
        return direction

    def propose_maps(self, records, fitted, displacement, scale):
        charts = []
        for rec, row, ball in zip(records, fitted, self.balls, strict=True):
            nuisance = -scale * row["null_step"] - row["nuisance_lift"] @ displacement
            if ball is not None:
                nuisance = ball.vectors @ nuisance
            proposed = chart_parameters(rec.map) + nuisance
            if ball is not None:
                proposed = ball.project(proposed)
            charts.append(chart_from_parameters(proposed, len(rec.map.a)))
        return charts


def joint_fit(objective, material, iterations, fisher=False):
    problem = JointProblem(objective, fisher)
    current = problem.evaluate(material, problem.maps)
    snapshot, diagnostic = problem.selected_metrics(current)
    objective.audit(material, snapshot, 0, **diagnostic)
    damping = .012
    for iteration in range(1, iterations + 1):
        objective.clock.check()
        value, records = current
        derivatives = problem.linearize(material, records, damping)
        direction = problem.direction(material, derivatives, damping)
        accepted = None
        for scale in SCALES:
            objective.clock.check()
            candidate = np.clip(material + scale * direction, objective.low, objective.high)
            charts = problem.propose_maps(records, derivatives, candidate - material, scale)
            try:
                trial = problem.evaluate(candidate, charts, records)
            except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
                continue
            if trial[0] < value:
                accepted = trial
                break
        if accepted is None:
            damping *= 7.
            if damping > 1e5:
                return "joint damped step stalled"
            continue
        current, material = accepted, candidate
        base = sum(row["base_trace"] for row in derivatives)
        projected = sum(row["projected_trace"] for row in derivatives)
        snapshot, diagnostic = problem.selected_metrics(
            current, damping=damping,
            previous_linearization_schur_fraction_lost=float(1. - projected / max(base, 1e-300)),
            fisher_resolved_complex_rank=[None if ball is None else int(ball.rank) for ball in problem.balls])
        objective.audit(material, snapshot, iteration, **diagnostic)
        damping = max(damping / 2.5, 1e-6)
    return "iteration limit"
