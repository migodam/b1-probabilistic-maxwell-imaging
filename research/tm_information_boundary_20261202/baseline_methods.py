"""Six online mechanisms on the same real, fixed-loss, scalar-TM material box."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter, process_time

import numpy as np
from scipy import fft, linalg
from scipy.optimize import minimize


ARMS = ("bp", "som", "csi", "hard_cie", "soft_cie", "dbim")
TINY = np.finfo(float).tiny


class _CpuLimit(Exception):
    pass


def norm2(x):
    return float(np.vdot(x, x).real)


@dataclass
class BaselineResult:
    raw_m: np.ndarray
    selected_m: np.ndarray
    raw_data: np.ndarray
    raw_native_data: np.ndarray
    selected_data: np.ndarray
    history: list[dict]
    stop: str
    elapsed_cpu: float
    elapsed_wall: float
    counts: dict
    updates: int
    selected_step: int
    candidate_m: np.ndarray
    candidate_data: np.ndarray
    candidate_steps: np.ndarray
    candidate_cpu: np.ndarray


class PhysicalAudit:
    """Route every candidate selection through the unchanged original-frequency solver."""

    def __init__(self, op, y, max_cpu, radius):
        self.op = op
        self.y = y
        self.radius = radius
        self.norm_y = max(norm2(y), TINY) ** 0.5
        self.start_cpu = process_time()
        self.start_wall = perf_counter()
        self.max_cpu = max_cpu
        self.initial_counts = dict(op.counts)
        self.history = []
        self.candidates = []
        self.best = None

    def expired(self):
        return process_time() - self.start_cpu >= self.max_cpu

    def log(self, **fields):
        record = dict(
            cpu_s=process_time() - self.start_cpu, wall_s=perf_counter() - self.start_wall,
            **fields,
        )
        self.history.append(record)
        return record

    def audit(self, m, state, step, *, accepted=False, label="checkpoint"):
        y = state.data
        linear_error = float(state.linear_error)
        feasible = (
            np.all(np.isfinite(m)) and np.all(np.isfinite(y))
            and np.isfinite(linear_error) and linear_error <= self.op.rtol
            and np.min(m) >= self.op.bounds[0] and np.max(m) <= self.op.bounds[1]
        )
        absolute = norm2(y - self.y) ** 0.5 if feasible else np.inf
        if feasible:
            material = m.copy()
            audited_data = y.copy()
        elapsed_cpu = process_time() - self.start_cpu
        eligible = feasible and elapsed_cpu <= self.max_cpu
        self.log(
            event="physical_audit", step=step, label=label, native_accepted=bool(accepted),
            physically_audited=bool(feasible), within_cpu_budget=bool(eligible),
            rel_res=absolute / self.norm_y, linear_error=linear_error,
            radius_ratio=absolute / self.radius if self.radius else None,
        )
        if feasible:
            entry = (material, audited_data, step, elapsed_cpu, absolute)
            self.candidates.append(entry)
            if eligible and (self.best is None or absolute < self.best[4]):
                self.best = entry
        return absolute / self.norm_y

    def finish(self, raw_m, raw_data, stop, updates, raw_native_data=None):
        if self.best is None:
            raise RuntimeError("No original-frequency candidate was audited within the budget")
        material, data, step, _, _ = self.best
        counts = {key: val - self.initial_counts.get(key, 0) for key, val in self.op.counts.items()}
        return BaselineResult(
            raw_m.copy(), material, raw_data.copy(),
            raw_data.copy() if raw_native_data is None else raw_native_data.copy(),
            data, self.history, stop,
            process_time() - self.start_cpu, perf_counter() - self.start_wall,
            counts, updates, step,
            np.stack([item[0] for item in self.candidates]),
            np.stack([item[1] for item in self.candidates]),
            np.array([item[2] for item in self.candidates]),
            np.array([item[3] for item in self.candidates]),
        )


def run_dbim(
    op, y, *, start=None, max_steps=16, max_cpu=12.0, inner_steps=12, damping=0.02,
    max_backtracks=5, direct_limit_bytes=0, radius=None,
):
    """Bounded damped exact distorted-Born substeps with original-frequency backtracking."""
    audit = PhysicalAudit(op, y, max_cpu, radius)
    lower, upper = op.bounds
    m = np.zeros(op.n) if start is None else np.clip(np.asarray(start, dtype=float), lower, upper).reshape(op.n)
    state = op.state(m)
    previous = audit.audit(m, state, 0, accepted=True, label="initial")
    if not np.isfinite(previous):
        raise RuntimeError("DBIM initial state failed the original-frequency audit")

    stop = "update_limit"
    updates = 0
    for step in range(1, max_steps + 1):
        if audit.expired():
            stop = "cpu_budget"
            break
        residual = (state.data - y) / audit.norm_y
        explicit = state.data.size * op.n * np.dtype(np.complex128).itemsize <= direct_limit_bytes
        if explicit:
            jacobian = op.jacobian(state)
            jacobian /= audit.norm_y
            adjoint = jacobian.T.conj().copy()
            tangent = lambda dm: (jacobian @ dm.astype(complex)).reshape(y.shape)
            pullback = lambda weights: (adjoint @ weights.ravel()).real
            average_diagonal = norm2(jacobian) / op.n
        else:
            tangent = lambda dm: op.jvp(state, dm) / audit.norm_y
            pullback = lambda weights: op.jtp(state, weights) / audit.norm_y
            tx_power = np.sum(abs(state.tx_total)**2, axis=1)
            rx_power = np.sum(abs(state.rx_total)**2, axis=1)
            average_diagonal = float(
                abs(op.coeff * op.loss_factor)**2 * np.mean(tx_power * rx_power) / audit.norm_y**2
            )
        regularizer = damping * average_diagonal
        scale = max(average_diagonal, TINY)

        def subproblem(dm):
            if audit.expired():
                raise _CpuLimit
            linear_residual = residual + tangent(dm)
            value = (norm2(linear_residual) + regularizer * norm2(dm)) / (2 * scale)
            gradient = (pullback(linear_residual) + regularizer * dm) / scale
            return value, gradient

        try:
            solution = minimize(
                subproblem, np.zeros(op.n), method="L-BFGS-B", jac=True,
                bounds=list(zip(lower - m, upper - m)),
                options=dict(maxiter=inner_steps, maxfun=4 * inner_steps, ftol=1e-12, gtol=1e-8),
            )
        except _CpuLimit:
            stop = "cpu_during_linear_subproblem"
            audit.log(event="dbim_substep_interrupted", step=step)
            break
        dm = solution.x
        base = norm2(residual)
        linear_delta = tangent(dm)
        predicted = norm2(residual + linear_delta)
        audit.log(
            event="dbim_substep", step=step, explicit_jacobian=explicit,
            linear_solver_iterations=int(solution.nit), linear_solver_evaluations=int(solution.nfev),
            linear_solver_stop=str(solution.message), tangent_rel_res=predicted**0.5,
            original_rel_res=base**0.5, full_step_predicted_gain=base-predicted,
            step_l2=norm2(dm)**0.5, mean_jtj=average_diagonal, damping=regularizer,
        )
        if not np.all(np.isfinite(dm)) or base - predicted <= 1e-12 * max(base, TINY):
            stop = "linear_no_descent"
            break
        if audit.expired():
            stop = "cpu_after_linear_subproblem"
            break
        for trial in range(max_backtracks + 1):
            alpha = 2.0**-trial
            proposal = np.clip(m + alpha * dm, lower, upper)
            try:
                proposal_state = op.state(proposal)
            except (RuntimeError, np.linalg.LinAlgError) as error:
                audit.log(
                    event="physical_audit_failed", step=step, trial=trial,
                    label="dbim_backtrack", error=str(error),
                )
                if audit.expired():
                    break
                continue
            candidate_residual = norm2(proposal_state.data - y) / audit.norm_y**2
            linear_gain = base - norm2(residual + alpha * linear_delta)
            actual_gain = base - candidate_residual
            valid = (
                np.isfinite(candidate_residual) and np.isfinite(proposal_state.linear_error)
                and proposal_state.linear_error <= op.rtol
            )
            accept = valid and actual_gain > 1e-10 * max(base, TINY) and not audit.expired()
            audit.audit(proposal, proposal_state, step, accepted=accept, label=f"backtrack_{trial}")
            audit.log(
                event="dbim_trial", step=step, trial=trial, alpha=alpha, accepted=bool(accept),
                tangent_rel_res=max(0, base - linear_gain)**0.5, original_rel_res=candidate_residual**0.5,
                predicted_gain=linear_gain, actual_gain=actual_gain, agreement=actual_gain/linear_gain if linear_gain else None,
                box_fraction=float(np.mean((proposal == lower) | (proposal == upper))),
            )
            if accept:
                m, state = proposal, proposal_state
                updates += 1
                break
            if audit.expired():
                break
        else:
            stop = "original_frequency_backtracking_failed"
            break
        if audit.expired():
            stop = "cpu_during_original_frequency_audit"
            break
    return audit.finish(m, state.data, stop, updates)


def _readout(current, total, lower, upper, z, weights, beta=None):
    """Analytic box minimizer of a pointwise LS or fixed-loss CIE state error."""
    basis = z * total
    a = np.sum(np.abs(basis)**2 * weights, axis=1)
    b = np.sum((basis.conj() * current).real * weights, axis=1)
    material = np.clip(b / np.maximum(a, TINY), lower, upper)
    if beta is None:
        return material

    c = np.sum(np.abs(current)**2 * weights, axis=1)
    d1 = 2.0 * beta * z.real
    d2 = abs(beta * z)**2
    # The cubic terms in the derivative of the rational state loss cancel.
    coefficient2 = a * d1 + 2 * b * d2
    coefficient1 = 2 * (a - c * d2)
    coefficient0 = -2 * b - c * d1
    discriminant = coefficient1**2 - 4 * coefficient2 * coefficient0
    real_roots = discriminant >= 0
    q = -0.5 * (coefficient1 + np.copysign(np.sqrt(np.maximum(0, discriminant)), coefficient1))
    eps = np.finfo(float).eps * np.maximum.reduce(
        [abs(coefficient2), abs(coefficient1), abs(coefficient0), np.full_like(a, TINY)]
    )
    quadratic = real_roots & (abs(coefficient2) > eps)
    linear = (abs(coefficient2) <= eps) & (abs(coefficient1) > eps)
    root1 = np.divide(q, coefficient2, out=np.zeros_like(a), where=quadratic)
    root2 = np.divide(coefficient0, q, out=np.zeros_like(a), where=quadratic & (abs(q) > eps))
    np.divide(-coefficient0, coefficient1, out=root1, where=linear)
    trials = np.stack([material, np.full_like(a, lower), np.full_like(a, upper),
                       np.clip(root1, lower, upper), np.clip(root2, lower, upper)])
    values = (a * trials**2 - 2 * b * trials + c) / (1 + d1 * trials + d2 * trials**2)
    return np.take_along_axis(trials, np.argmin(values, axis=0)[None, :], axis=0)[0]


class _CurrentOperators:
    def __init__(self, op, y, audit):
        self.op = op
        self.audit = audit
        self.y = y.T
        self.z = 1 + 1j * op.loss
        self.incident = op.E
        self.receiver = op.S
        self.receiver_star = op.S.T.conj().copy()
        self.incident_weights = 1 / np.maximum(np.sum(abs(op.E)**2, axis=0), TINY)

    def forward(self, current):
        self.op.counts["aux_port_forward_rhs"] += current.shape[1]
        return self.receiver @ current

    def back(self, ports):
        self.op.counts["aux_port_adjoint_rhs"] += ports.shape[1]
        return self.receiver_star @ ports

    def green_adj(self, x):
        # The Green kernel is reciprocal with constant cell quadrature.
        self.op.counts["aux_green_adjoint_rhs"] += x.shape[1]
        return self.op.green(x.conj()).conj()

    def backprojection(self):
        aux = self.back(self.y)
        projected = self.forward(aux)
        scale = np.sum(abs(aux)**2, axis=0) / np.maximum(np.sum(abs(projected)**2, axis=0), TINY)
        return aux * scale

    def receiver_space(self, cutoff, *, anchor_y=None):
        u, sing, vstar = linalg.svd(self.receiver, full_matrices=False, check_finite=False)
        self.op.counts["aux_receiver_svd"] += 1
        rank = int(np.count_nonzero(sing >= cutoff * sing[0]))
        anchor_data = self.y if anchor_y is None else anchor_y.T
        coeff = u[:, :rank].T.conj() @ anchor_data
        vstar = vstar[:rank].copy()
        visible = vstar.T.conj().copy()
        det = visible @ (coeff / sing[:rank, None])
        total = norm2(anchor_data)
        self.audit.log(
            event="receiver_spectrum", anchor="noisy_online" if anchor_y is None else "clean_oracle", rank=rank, spectrum=(sing / sing[0]).tolist(),
            cutoff=cutoff, retained_signal_fraction=norm2(coeff) / max(total, TINY),
            inverse_smallest_retained=float(1 / sing[rank - 1]),
            relative_inverse_amplification=float(sing[0] / sing[rank - 1]),
            determined_current_l2=norm2(det)**0.5,
        )
        return det, visible, vstar


class _CurrentSpace:
    """Full, constrained-complement, or projected Fourier/visible coordinates."""

    def __init__(self, ops, arm, visible, visible_star, fourier_radius=None):
        self.ops = ops
        self.arm = arm
        self.visible = visible
        self.visible_star = visible_star
        self.shape = (ops.op.side, ops.op.side)
        self.mask = None
        if fourier_radius is not None:
            frequency = fft.fftfreq(ops.op.side) * ops.op.side
            self.mask = frequency[:, None]**2 + frequency[None, :]**2 <= fourier_radius**2 + 1e-8
            self.weak_columns = int(np.count_nonzero(self.mask))

    def project_weak(self, x):
        return x - self.visible @ (self.visible_star @ x)

    def pullback(self, x):
        if self.arm == "csi":
            return x
        weak = self.project_weak(x)
        if self.arm == "som":
            return weak
        self.ops.op.counts["aux_fft_rhs"] += x.shape[1]
        coeff = fft.fft2(weak.reshape((*self.shape, x.shape[1])), axes=(0, 1), norm="ortho")[self.mask]
        if self.arm == "soft_cie":
            coeff = np.vstack([coeff, self.visible_star @ x])
        return coeff

    def pushforward(self, coeff):
        if self.arm in ("csi", "som"):
            # SOM directions already belong to the retained modes’ orthogonal complement.
            return coeff
        ns = coeff.shape[1]
        spec = np.zeros((*self.shape, ns), dtype=np.complex128)
        spec[self.mask] = coeff[:self.weak_columns]
        self.ops.op.counts["aux_ifft_rhs"] += ns
        x = fft.ifft2(spec, axes=(0, 1), norm="ortho").reshape(self.ops.op.n, ns)
        weak = self.project_weak(x)
        if self.arm == "soft_cie":
            weak += self.visible @ coeff[self.weak_columns:]
        return weak


def run_bp(op, y, *, max_cpu=12.0, radius=None):
    audit = PhysicalAudit(op, y, max_cpu, radius)
    ops = _CurrentOperators(op, y, audit)
    air = np.zeros(op.n)
    audit.audit(air, op.state(air, need_rx=False), 0, label="initial")
    current = ops.backprojection()
    m = _readout(current, op.E, *op.bounds, ops.z, ops.incident_weights)
    born = ops.forward(ops.z * m[:, None] * op.E).T
    state = op.state(m, need_rx=False)
    audit.audit(m, state, 1, accepted=True, label="backpropagated_material")
    audit.log(
        event="bp_readout", step=1, born_material_rel_res=norm2(born - y)**0.5 / audit.norm_y,
        original_rel_res=norm2(state.data - y)**0.5 / audit.norm_y,
        saturation_upper=float(np.mean(m >= op.bounds[1])),
    )
    return audit.finish(m, state.data, "linear_readout", 1, raw_native_data=born)


def run_current_method(
    op, y, arm, *, max_steps=72, max_cpu=12.0, radius=None, receiver_cutoff=0.1, audit_stride=6,
    anchor_y=None,
):
    """One alternating material/current scheme with four explicitly declared current spaces."""
    if arm not in ("som", "csi", "hard_cie", "soft_cie"):
        raise ValueError(f"Invalid current method {arm}")
    if anchor_y is not None and (arm != "hard_cie" or anchor_y.shape != y.shape):
        raise ValueError("The offline anchor intervention requires a matched Hard-CIE readout")
    audit = PhysicalAudit(op, y, max_cpu, radius)
    ops = _CurrentOperators(op, y, audit)
    lower, upper = op.bounds
    m = np.zeros(op.n)
    raw_state = op.state(m, need_rx=False)
    audit.audit(m, raw_state, 0, accepted=True, label="initial")

    is_cie = arm in ("hard_cie", "soft_cie")
    if arm == "csi":
        current = ops.backprojection()
        visible = visible_star = None
    else:
        current, visible, visible_star = ops.receiver_space(receiver_cutoff, anchor_y=anchor_y)
    fixed_current = current.copy()
    total = op.E + op.green(current)
    native_data = ops.forward(current).T
    wd = 1 / np.maximum(np.sum(abs(ops.y)**2, axis=0), TINY)
    last_stage = -1
    audited_step = 0
    updates = 0
    stop = "update_limit"
    initial_norm = max(norm2(fixed_current), TINY)**0.5

    for step in range(1, max_steps + 1):
        if audit.expired():
            stop = "cpu_budget"
            break
        stage = min(2, 3 * (step - 1) // max_steps) if is_cie else 0
        beta = (2.0, 1.0, 0.5)[stage] if is_cie else None
        if stage != last_stage:
            fourier_radius = (3, 6, 10)[stage] if is_cie else None
            space = _CurrentSpace(ops, arm, visible, visible_star, fourier_radius)
            coefficients = None
            previous_g = previous_d = None
            last_stage = stage
            audit.log(
                event="current_stage", step=step, stage=stage, beta=beta,
                current_space=arm, fourier_radius=fourier_radius,
                fourier_columns=space.weak_columns if is_cie else None,
            )
        if step == 1:
            # Initialize the first material update from a legal data-only auxiliary current.
            proposed_current = current
            proposed_total = total
            proposed_data = native_data
            proposed_m = _readout(current, total, lower, upper, ops.z, ops.incident_weights, beta)
            coefficient_delta = None
            accepted_current_gain = None
        else:
            a = ops.z * m[:, None]
            discrepancy = current - a * total
            state_weights = ops.incident_weights
            if arm == "csi":
                incident_power = np.sum(abs(a * op.E)**2, axis=0)
                floor = (0.05**2) / ops.incident_weights
                state_weights = 1 / np.maximum(incident_power, floor)
            multiplier = abs(beta / (1 + beta * a))**2 if is_cie else 1.0
            weighted_state = state_weights * multiplier
            v = weighted_state * discrepancy
            data_residual = native_data.T - ops.y
            full_gradient = ops.back(wd * data_residual) + v - ops.green_adj(a.conj() * v)
            gradient = space.pullback(full_gradient)
            direction = -gradient
            if previous_g is not None:
                pr = np.maximum(
                    0, np.sum((gradient.conj() * (gradient - previous_g)).real, axis=0)
                    / np.maximum(np.sum(abs(previous_g)**2, axis=0), TINY),
                )
                direction += pr * previous_d
                bad = np.sum((gradient.conj() * direction).real, axis=0) >= 0
                direction[:, bad] = -gradient[:, bad]

            change = space.pushforward(direction)
            change_total = op.green(change)
            change_data = ops.forward(change)
            change_state = change - a * change_total
            slope = np.sum((gradient.conj() * direction).real, axis=0)
            curvature = np.sum(
                abs(change_data)**2 * wd, axis=0,
            ) + np.sum(abs(change_state)**2 * weighted_state, axis=0)
            length = -slope / np.maximum(curvature, TINY)
            delta_coeff = direction * length
            coefficient_delta = None
            if coefficients is not None:
                coefficient_delta = float(np.sqrt(np.mean(
                    np.sum(abs(delta_coeff)**2, axis=0)
                    / np.maximum(np.sum(abs(coefficients)**2, axis=0), 1e-30)
                )))
                coefficients += delta_coeff
            else:
                coefficients = delta_coeff.copy()
            previous_g, previous_d = gradient, direction

            proposed_current = current + change * length
            proposed_total = total + change_total * length
            proposed_data = native_data + (change_data * length).T
            proposed_m = _readout(
                proposed_current, proposed_total, lower, upper, ops.z, state_weights, beta
            )
            accepted_current_gain = float(np.sum(-0.5 * length * slope))

        if not all(np.all(np.isfinite(item)) for item in (
            proposed_current, proposed_total, proposed_m, proposed_data,
        )):
            stop = "nonfinite_native_update"
            break
        current, total, m, native_data = proposed_current, proposed_total, proposed_m, proposed_data
        step_a = ops.z * m[:, None]
        step_state = current - step_a * total
        step_state_w = abs(beta / (1 + beta * step_a)) * step_state if is_cie else step_state
        adrift = None
        if visible_star is not None:
            adrift = norm2(visible_star @ (current - fixed_current))**0.5 / initial_norm
        audit.log(
            event="current_iteration", step=step, stage=stage,
            auxiliary_port_rel_res=norm2(native_data-y)**0.5 / audit.norm_y,
            native_state_rel_res=norm2(step_state)**0.5 / max(norm2(current), TINY)**0.5,
            weighted_state_incident=norm2(step_state_w)**0.5 / max(norm2(op.E), TINY)**0.5,
            weighted_current_objective_gain=accepted_current_gain,
            determined_relative_drift=adrift, coefficient_relative_change=coefficient_delta,
            upper_box_fraction=float(np.mean(m >= upper)),
        )
        updates += 1
        stage_boundary = is_cie and stage != min(2, 3 * step // max_steps)
        if step == 1 or step % audit_stride == 0 or stage_boundary or step == max_steps:
            raw_state = op.state(m, need_rx=False)
            audit.audit(m, raw_state, step, accepted=True)
            audited_step = step

    if audited_step != updates:
        # Seal the native endpoint even when its re-solve crosses the online selection cap.
        raw_state = op.state(m, need_rx=False)
        audit.audit(m, raw_state, updates, accepted=True, label="native_terminal_replay")

    return audit.finish(m, raw_state.data, stop, updates, raw_native_data=native_data)


def run_arm(op, y, arm, *, radius=None, max_cpu=12.0):
    if arm == "bp":
        return run_bp(op, y, radius=radius, max_cpu=max_cpu)
    if arm == "dbim":
        return run_dbim(op, y, radius=radius, max_cpu=max_cpu)
    return run_current_method(op, y, arm, radius=radius, max_cpu=max_cpu)
