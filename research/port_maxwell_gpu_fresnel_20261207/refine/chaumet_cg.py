"""Chaumet–Belkebir frozen-field CG, adapted to the common Fresnel contract."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from fresnel_dbim import (
    FIT_MHZ, LOSS_REF_MHZ, FitResult, FresnelPorts, _BudgetReached, _host, _sync,
    _validate_keys, contrast_at,
)


@dataclass(frozen=True)
class CGOptions:
    steps: int = 200
    trials_per_step: int = 6

    def __post_init__(self):
        if self.steps < 0 or self.trials_per_step < 1:
            raise ValueError("Invalid CG iteration or backtracking limit")


def paper_pr_step(alpha, observed, frozen_forward, frozen_adjoint, *, previous_gradient=None,
                  previous_direction=None, xp=np):
    """Unconstrained complex polarizability block, paper equations (7)–(12).

    Forward and adjoint include multiplication by the same fixed exciting field.
    `alpha` in this function may use the author's polarizability or any single
    positive real rescaling jointly absorbed into the supplied operators.
    """
    power = float(xp.vdot(observed, observed).real)
    if not 0 < power < np.inf or (previous_gradient is None) != (previous_direction is None):
        raise ValueError("Expected nonzero complex data power and paired PR history")
    residual = observed - frozen_forward(alpha)
    gradient = -frozen_adjoint(residual) / power
    gamma = 0j
    direction = gradient.copy()
    if previous_gradient is not None:
        denominator = float(xp.vdot(previous_gradient, previous_gradient).real)
        if denominator > 0:
            gamma = complex(xp.vdot(gradient - previous_gradient, gradient)) / denominator
            direction += gamma * previous_direction
    image = frozen_forward(direction)
    denominator = float(xp.vdot(image, image).real)
    step = complex(xp.vdot(image, residual)) / denominator if denominator > 0 else 0j
    if not np.all(np.isfinite((step, gamma))):
        raise ArithmeticError("Nonfinite complex polarizability CG step")
    return alpha + step * direction, gradient, direction, step, gamma


def _frozen_fields(model, ports, state, material, frequency):
    """Fold out just the static contact term, retaining the common radiation term."""
    x = contrast_at(material, frequency)
    local = 1 + x / 3
    if model.reciprocal:
        total = ports.rx_incident if state.rx is None else model.xp.asarray(state.rx)
        tx, rx = ports.tx_incident, total * local
    else:
        total = ports.tx_incident if state.tx is None else model.xp.asarray(state.tx)
        tx, rx = total * local, ports.rx_incident
    return tx, rx, 1 / local**2


def _forward_frozen(model, ports, state, material, frequency, direction, gain, conjugate):
    tx, rx, prime = _frozen_fields(model, ports, state, material, frequency)
    image = ports.jv(tx, rx, prime * contrast_at(direction, frequency))
    return gain * (image.conj() if conjugate else image)


def _adjoint_frozen(model, ports, state, material, frequency, vector, gain, conjugate):
    tx, rx, prime = _frozen_fields(model, ports, state, material, frequency)
    vector = gain * vector.conj() if conjugate else gain.conjugate() * vector
    pull = prime.conj() * ports.jh(tx, rx, vector)
    return model.xp.stack((pull.real, (LOSS_REF_MHZ / frequency) * pull.imag))


def fit_chaumet_cg(model, keys, waveform, *, initial=None, on_checkpoint=None,
                   options=CGOptions(), enforce_contract=True):
    """Fit 13 legal PP frequencies using shared physical bounds, prior and budget.

    `model` is a FresnelDBIM instance with the desired shared backend and
    LMOptions. This function uses its state tolerance, wall deadline, ridge,
    smoothness, material box and field-cache settings. `options` sets only the
    outer PR and backtracking limits. The returned FitResult and checkpoint
    arguments have the same contract as FresnelDBIM.fit.
    """
    keys, waveform = np.asarray(keys), np.asarray(waveform)
    _validate_keys(keys)
    frequencies = tuple(map(int, np.unique(keys[:, 0])))
    if np.any(keys[:, 4] != 0) or (enforce_contract and frequencies != FIT_MHZ):
        raise ValueError("Fit requires PP only, with precisely the 13 legal Fresnel frequencies")
    if waveform.shape != (len(keys),) or not np.iscomplexobj(waveform) or not np.all(np.isfinite(waveform)):
        raise ValueError("Require a finite complex waveform matching the fit keys")
    xp, shared = model.xp, model.options
    _sync(xp)
    started = perf_counter()
    deadline = np.inf if shared.budget_seconds is None else started + shared.budget_seconds

    def check_budget():
        if perf_counter() >= deadline:
            raise _BudgetReached

    by_frequency = {}
    norm2 = 0.0
    for frequency in frequencies:
        positions = np.flatnonzero(keys[:, 0] == frequency)
        instrument = model.calibration.by_frequency[frequency]
        norm2 += instrument.fit_weight**2 * np.vdot(waveform[positions], waveform[positions]).real
        by_frequency[frequency] = positions, FresnelPorts(model.geometry, keys[positions], xp, model.dtype), instrument
    norm = np.sqrt(norm2) if norm2 else 1.0
    observed = xp.asarray(waveform, dtype=model.dtype)
    shape = (2,) + (model.geometry.n,) * 3
    box = xp.asarray([shared.eps_max - 1, shared.loss_max], dtype=model.rd)[:, None, None, None]
    material = xp.zeros(shape, dtype=model.rd) if initial is None else xp.asarray(initial, dtype=model.rd).copy()
    if (material.shape != shape or not bool(xp.all(xp.isfinite(material)))
            or bool(xp.any((material < 0) | (material > box)))):
        raise ValueError("Common initial material is outside the finite fixed material box")

    def normalized(states, candidate):
        prediction = xp.empty(len(keys), dtype=model.dtype)
        weighted_residual = {}
        data_cost = 0.0
        for frequency, (positions, _, instrument) in by_frequency.items():
            wave = states[frequency].waveform
            if instrument.conjugate_model:
                wave = wave.conj()
            prediction[positions] = instrument.gain_pp * wave
            residual = (prediction[positions] - observed[positions]) * (instrument.fit_weight / norm)
            weighted_residual[frequency] = residual
            data_cost += float(xp.vdot(residual, residual).real)
        prior = float(xp.vdot(candidate, model._prior(candidate)).real)
        if not np.isfinite(data_cost + prior):
            raise ArithmeticError("Nonfinite common training objective")
        return 0.5 * (data_cost + prior), data_cost, prediction, weighted_residual

    history = []
    calls = model.calls

    def checkpoint(event):
        _sync(xp)
        entry = dict(event=event, fit_objective=value,
                     weighted_fit_relative_l2=float(np.sqrt(data_cost)) if norm2 else None,
                     original_vie_residual_max=max(state.residual_max for state in states.values()),
                     elapsed_s=perf_counter() - started, counts=calls.copy())
        history.append(entry)
        if on_checkpoint is not None:
            on_checkpoint(_host(xp, material).copy(), _host(xp, prediction).copy(), dict(entry))

    def forward(direction, frequency):
        _, ports, instrument = by_frequency[frequency]
        gain = model.dtype.type(instrument.gain_pp * instrument.fit_weight / norm)
        calls["jacobian_products"] += 1
        return _forward_frozen(model, ports, states[frequency], material, frequency, direction,
                               gain, instrument.conjugate_model)

    def adjoint(vector, frequency):
        _, ports, instrument = by_frequency[frequency]
        gain = model.dtype.type(instrument.gain_pp * instrument.fit_weight / norm)
        calls["adjoint_products"] += 1
        return _adjoint_frozen(model, ports, states[frequency], material, frequency, vector,
                               gain, instrument.conjugate_model)

    # Air has a known original-state audit even when the charged time is zero.
    initial_check = check_budget if bool(xp.any(material)) else lambda: None
    try:
        states = model._fit_state(material, by_frequency, initial_check)
        value, data_cost, prediction, residuals = normalized(states, material)
        initial_check()
    except _BudgetReached as error:
        raise TimeoutError("Budget elapsed before the non-air initial material was physically audited") from error
    checkpoint("initial")
    previous_gradient, previous_direction = None, None
    stop = "iteration_limit"
    try:
        for step in range(options.steps):
            check_budget()
            gradient = model._prior(material)
            for frequency in frequencies:
                check_budget()
                gradient += adjoint(residuals[frequency], frequency)
            free = (box > 0) & ((material > 0) | (gradient < 0)) & ((material < box) | (gradient > 0))
            steepest = -gradient * free
            grad2 = float(xp.vdot(steepest, steepest).real)
            if not np.isfinite(grad2):
                raise ArithmeticError("Nonfinite projected frozen-field gradient")
            if grad2 <= np.finfo(model.rd).tiny:
                stop = "projected_frozen_stationary"
                break

            beta = 0.0
            direction = steepest
            if previous_gradient is not None:
                denominator = float(xp.vdot(previous_gradient, previous_gradient).real)
                beta = max(0.0, float(xp.vdot(steepest, steepest - previous_gradient).real) / denominator)
                direction = (steepest + beta * previous_direction) * free
                outward = ((material <= 0) & (direction < 0)) | ((material >= box) & (direction > 0))
                direction = xp.where(outward, 0, direction)
                if float(xp.vdot(gradient, direction).real) >= 0:
                    direction, beta = steepest, 0.0
            accepted = False
            directions = [(direction, beta)]
            if beta:
                directions.append((steepest, 0.0))
            for direction, beta in directions:
                check_budget()
                curvature = float(xp.vdot(direction, model._prior(direction)).real)
                for frequency in frequencies:
                    check_budget()
                    image = forward(direction, frequency)
                    curvature += float(xp.vdot(image, image).real)
                slope = float(xp.vdot(gradient, direction).real)
                if curvature <= 0 or not np.isfinite(curvature + slope):
                    raise ArithmeticError("Invalid frozen quadratic curvature")
                steplength = -slope / curvature
                for attempt in range(options.trials_per_step):
                    check_budget()
                    trial = xp.clip(material + steplength * direction, 0, box)
                    if not bool(xp.any(trial != material)):
                        break
                    entry = dict(event="trial", step=step, attempt=attempt, pr_beta=beta,
                                 frozen_line_step=steplength, accepted=False)
                    started_audit = perf_counter()
                    calls["physical_trials"] += 1
                    try:
                        trial_states = model._fit_state(trial, by_frequency, check_budget)
                        trial_value, trial_cost, trial_prediction, trial_residuals = normalized(trial_states, trial)
                        entry["fit_objective"] = trial_value
                        entry["original_vie_residual_max"] = max(state.residual_max for state in trial_states.values())
                        check_budget()
                    except _BudgetReached:
                        entry["reject_reason"] = "time_budget_in_original_audit"
                        entry["audit_seconds"] = perf_counter() - started_audit
                        history.append(entry)
                        raise
                    except ArithmeticError as error:
                        trial_value = np.inf
                        entry["reject_reason"] = str(error)
                    entry["audit_seconds"] = perf_counter() - started_audit
                    if trial_value < value:
                        entry["accepted"] = True
                        history.append(entry)
                        material, states, value = trial, trial_states, trial_value
                        data_cost, prediction, residuals = trial_cost, trial_prediction, trial_residuals
                        previous_gradient, previous_direction = steepest, direction
                        checkpoint("accepted")
                        accepted = True
                        break
                    history.append(entry)
                    steplength *= 0.5
                if accepted:
                    break
            if not accepted:
                stop = "no_audited_frozen_cg_decrease"
                break
    except _BudgetReached:
        stop = "time_budget"
    except ArithmeticError as error:
        history.append(dict(event="solver_stop", reason=str(error)))
        stop = "original_state_or_frozen_operator_failure"
    _sync(xp)
    elapsed = perf_counter() - started
    history.append(dict(event="stop", reason=stop, elapsed_s=elapsed, counts=calls.copy()))
    return FitResult(_host(xp, material), _host(xp, prediction), history, stop, elapsed)
