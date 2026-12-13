"""Fixed-exciting-field CG under the shared Fresnel PP training contract.

Adapted from Chaumet & Belkebir, Inverse Problems 25 (2009) 024003, Sec. 3.
The shared VIE provides the exciting field once per new material. Subsequent
line-search evaluations keep that field fixed, as in equations (7)–(12).
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from fresnel_dbim import FIT_MHZ, FitResult, FresnelPorts, _BudgetReached, _host, _sync, _validate_keys


@dataclass(frozen=True)
class FairCGOptions:
    steps: int = 200
    min_steps: int = 40
    patience: int = 12
    ftol: float = 1e-5
    xtol: float = 1e-3
    frozen_trials: int = 10

    def __post_init__(self):
        if min(self.steps, self.min_steps, self.patience, self.frozen_trials) < 1:
            raise ValueError("Positive iteration and trial caps are required")
        if not (0 < self.ftol < 1 and 0 < self.xtol < 1):
            raise ValueError("Stopping tolerances must lie in (0, 1)")


def _alpha(chi):
    return chi / (1 + chi / 3)


def _material(xp, alpha):
    return xp.stack((alpha / (1 - alpha / 3), xp.zeros_like(alpha)))


class _PPProblem:
    """The legal instrument map and masked data operator for each frequency."""

    def __init__(self, model, keys, waveform, enforce_contract):
        keys, waveform = np.asarray(keys), np.asarray(waveform)
        _validate_keys(keys)
        frequencies = tuple(map(int, np.unique(keys[:, 0])))
        if np.any(keys[:, 4] != 0) or (enforce_contract and frequencies != FIT_MHZ):
            raise ValueError("Expected precisely the 13 legal Fresnel PP frequencies")
        if waveform.shape != (len(keys),) or not np.iscomplexobj(waveform) or not np.all(np.isfinite(waveform)):
            raise ValueError("Expected finite complex PP samples matching the keys")
        if model.options.loss_max != 0:
            raise ValueError("This baseline uses the shared real, lossless material box")
        self.model = model
        self.xp = model.xp
        self.shape = (model.geometry.n,) * 3
        self.maximum = _alpha(model.options.eps_max - 1)
        self.by_frequency = {}
        weights = np.empty(len(keys), dtype=model.rd)
        for frequency in frequencies:
            positions = np.flatnonzero(keys[:, 0] == frequency)
            instrument = model.calibration.by_frequency[frequency]
            ports = FresnelPorts(model.geometry, keys[positions], self.xp, model.dtype)
            self.by_frequency[frequency] = positions, ports, instrument
            weights[positions] = instrument.fit_weight
        self.norm = float(np.linalg.norm(waveform * weights))
        if not 0 < self.norm < np.inf:
            raise ValueError("Expected nonzero weighted training power")
        self.weight = self.xp.asarray(weights / self.norm)
        self.observed = self.xp.asarray(waveform, dtype=model.dtype)

    def fields(self, states=None, material=None):
        fields = {}
        local = None if material is None else 1 + material[0] / 3
        for frequency, (_, ports, _) in self.by_frequency.items():
            tx, rx = ports.tx_incident, ports.rx_incident
            if states is not None:
                if self.model.reciprocal and states[frequency].rx is not None:
                    rx = self.xp.asarray(states[frequency].rx) * local
                elif not self.model.reciprocal and states[frequency].tx is not None:
                    tx = self.xp.asarray(states[frequency].tx) * local
            fields[frequency] = tx, rx
        return fields

    def frozen_forward(self, fields, alpha):
        image = self.xp.empty_like(self.observed)
        for frequency, (positions, ports, instrument) in self.by_frequency.items():
            self.model.calls["jacobian_products"] += 1
            tx, rx = fields[frequency]
            wave = ports.jv(tx, rx, alpha)
            if instrument.conjugate_model:
                wave = wave.conj()
            image[positions] = instrument.gain_pp * self.weight[positions] * wave
        return image

    def frozen_adjoint(self, fields, image):
        gradient = self.xp.zeros(self.shape, dtype=self.model.rd)
        for frequency, (positions, ports, instrument) in self.by_frequency.items():
            self.model.calls["adjoint_products"] += 1
            tx, rx = fields[frequency]
            vector = self.weight[positions] * image[positions]
            if instrument.conjugate_model:
                scaled = instrument.gain_pp * vector.conj()
            else:
                scaled = instrument.gain_pp.conjugate() * vector
            gradient += ports.jh(tx, rx, scaled).real
        return gradient

    def backprop(self):
        fields = self.fields()
        y = self.weight * self.observed
        direction = self.xp.maximum(self.frozen_adjoint(fields, y), 0)
        image = self.frozen_forward(fields, direction)
        denominator = float(self.xp.vdot(image, image).real)
        if denominator == 0:
            return direction
        scale = float(self.xp.vdot(image, y).real) / denominator
        return self.xp.clip(scale * direction, 0, self.maximum)

    def solve(self, material, check_budget):
        states = self.model._fit_state(material, self.by_frequency, check_budget)
        prediction = self.xp.empty_like(self.observed)
        for frequency, (positions, _, instrument) in self.by_frequency.items():
            wave = states[frequency].waveform
            if instrument.conjugate_model:
                wave = wave.conj()
            prediction[positions] = instrument.gain_pp * wave
        residual = self.weight * (prediction - self.observed)
        cost = float(self.xp.vdot(residual, residual).real)
        maximum = max(state.residual_max for state in states.values())
        if not np.isfinite(cost):
            raise ArithmeticError("Nonfinite physical training objective")
        return states, prediction, residual, cost, maximum


def backprop_initial(model, keys, waveform, *, enforce_contract=True):
    """Positive Born adjoint, scaled by a one-dimensional PP least-squares fit."""
    problem = _PPProblem(model, keys, waveform, enforce_contract)
    return _host(model.xp, _material(model.xp, problem.backprop()))


def _projected_direction(xp, alpha, gradient, maximum, previous, restart):
    free = ((alpha > 0) | (gradient < 0)) & ((alpha < maximum) | (gradient > 0))
    steepest = -gradient * free
    if previous is None or restart:
        return steepest, steepest, 0.0
    old_steepest, old_direction = previous
    denominator = float(xp.vdot(old_steepest, old_steepest).real)
    beta = max(0.0, float(xp.vdot(steepest, steepest - old_steepest).real) / denominator)
    direction = (steepest + beta * old_direction) * free
    outward = ((alpha <= 0) & (direction < 0)) | ((alpha >= maximum) & (direction > 0))
    direction = xp.where(outward, 0, direction)
    if float(xp.vdot(gradient, direction).real) < 0:
        return steepest, direction, beta
    return steepest, steepest, 0.0


def _frozen_line(problem, fields, alpha, residual, gradient, direction, cost, trials):
    xp = problem.xp
    image = problem.frozen_forward(fields, direction)
    curvature = float(xp.vdot(image, image).real)
    slope = float(xp.vdot(gradient, direction).real)
    if curvature <= 0 or slope >= 0 or not np.isfinite(curvature + slope):
        return None
    length = -slope / curvature
    for _ in range(trials):
        candidate = xp.clip(alpha + length * direction, 0, problem.maximum)
        delta = candidate - alpha
        if not bool(xp.any(delta)):
            break
        frozen_residual = residual + problem.frozen_forward(fields, delta)
        frozen_cost = float(xp.vdot(frozen_residual, frozen_residual).real)
        if frozen_cost < cost:
            return candidate, length, frozen_cost
        length *= 0.5
    return None


def fit_fair_cg(model, keys, waveform, *, initial=None, on_checkpoint=None, on_proposal=None,
                include_checkpoint_wave=True, options=FairCGOptions(), enforce_contract=True):
    """Fit the shared real polarizability by projected Polak–Ribière CG.

    A step uses the paper's frozen-field objective and a real analytic line
    scale. Box projection is checked with that same frozen field. The original
    VIE is solved on the new iterate to refresh the field for the next step.
    Checkpoints reuse that solve. They never trigger a trial forward solve or
    request a holdout waveform.
    """
    xp = model.xp
    _sync(xp)
    started = perf_counter()
    budget = model.options.budget_seconds
    deadline = np.inf if budget is None else started + budget

    def check_budget():
        if perf_counter() >= deadline:
            raise _BudgetReached

    problem = _PPProblem(model, keys, waveform, enforce_contract)
    if initial is None:
        alpha = problem.backprop()
    else:
        initial = xp.asarray(initial, dtype=model.rd)
        if (initial.shape != (2,) + problem.shape or not bool(xp.all(xp.isfinite(initial)))
                or bool(xp.any(initial[0] < 0)) or bool(xp.any(initial[0] > model.options.eps_max - 1))
                or bool(xp.any(initial[1] != 0))):
            raise ValueError("Initial material is outside the shared real contrast box")
        alpha = _alpha(initial[0])
    material = _material(xp, alpha)
    history = []
    seconds_solving = 0.0

    def solve(trial):
        nonlocal seconds_solving
        start = perf_counter()
        model.calls["physical_trials"] += 1
        try:
            return problem.solve(trial, check_budget)
        finally:
            seconds_solving += perf_counter() - start

    def checkpoint(step, candidate, wave, cost, maximum, *, beta=None, length=None,
                   frozen_cost=None, relative_step=None):
        _sync(xp)
        if on_checkpoint is not None:
            host_material = _host(xp, candidate).copy()
            host_wave = _host(xp, wave).copy() if include_checkpoint_wave else None
        elapsed = perf_counter() - started
        if elapsed > deadline - started:
            raise _BudgetReached
        entry = dict(
            event="initial" if step == 0 else "accepted", step=step, elapsed_s=elapsed,
            fit_objective=0.5 * cost, weighted_fit_relative_l2=float(np.sqrt(cost)),
            original_vie_residual_max=maximum, pr_beta=beta, frozen_line_step=length,
            frozen_cost=frozen_cost, relative_step=relative_step,
            core_vie_seconds=seconds_solving, counts=model.calls.copy(),
        )
        history.append(entry)
        if on_checkpoint is not None:
            on_checkpoint(host_material, host_wave, dict(entry))

    if on_proposal is not None:
        on_proposal(material, 0)
    try:
        states, prediction, residual, cost, maximum = solve(material)
        checkpoint(0, material, prediction, cost, maximum)
    except _BudgetReached as error:
        raise TimeoutError("Budget elapsed before the back-propagated material was solved") from error
    previous, restart = None, False
    stop = "iteration_limit"
    try:
        for step in range(1, options.steps + 1):
            check_budget()
            fields = problem.fields(states, material)
            gradient = problem.frozen_adjoint(fields, residual)
            steepest, direction, beta = _projected_direction(
                xp, alpha, gradient, problem.maximum, previous, restart)
            if not bool(xp.any(steepest)):
                stop = "projected_frozen_stationary"
                break
            proposal = _frozen_line(problem, fields, alpha, residual, gradient, direction, cost,
                                    options.frozen_trials)
            if proposal is None and beta > 0:
                direction, beta = steepest, 0.0
                proposal = _frozen_line(problem, fields, alpha, residual, gradient, direction, cost,
                                        options.frozen_trials)
            if proposal is None:
                stop = "no_projected_frozen_decrease"
                break
            next_alpha, length, frozen_cost = proposal
            next_material = _material(xp, next_alpha)
            relative_step = float(xp.linalg.norm(next_material - material)) / max(
                float(xp.linalg.norm(material)), np.finfo(model.rd).tiny)
            if on_proposal is not None:
                on_proposal(next_material, step)
            next_states, next_prediction, next_residual, next_cost, next_maximum = solve(next_material)
            checkpoint(step, next_material, next_prediction, next_cost, next_maximum,
                       beta=beta, length=length, frozen_cost=frozen_cost, relative_step=relative_step)
            restart = next_cost > cost
            previous = steepest, direction
            alpha, material, states = next_alpha, next_material, next_states
            prediction, residual, cost, maximum = next_prediction, next_residual, next_cost, next_maximum
            if step >= max(options.min_steps, options.patience):
                window = history[-options.patience:]
                objective = [entry["fit_objective"] for entry in window]
                if (max(objective) - min(objective) <= options.ftol * max(objective)
                        and max(entry["relative_step"] for entry in window) <= options.xtol):
                    stop = "fit_and_material_stability"
                    break
    except _BudgetReached:
        stop = "time_budget"
    except ArithmeticError as error:
        history.append(dict(event="solver_stop", reason=str(error)))
        stop = "original_state_or_frozen_operator_failure"
    _sync(xp)
    elapsed = perf_counter() - started
    history.append(dict(event="stop", reason=stop, elapsed_s=elapsed, core_vie_seconds=seconds_solving,
                        counts=model.calls.copy()))
    return FitResult(_host(xp, material), _host(xp, prediction), history, stop, elapsed)
