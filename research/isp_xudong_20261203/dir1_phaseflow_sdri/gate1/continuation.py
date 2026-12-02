"""Transformed training stages with original VIE-paid checkpoint selection."""
import numpy as np
from scipy.optimize import minimize

from exact import norm2
from run import SETTINGS, TV_WEIGHT, tv
from engine import _PhysicalFailure, _WallLimit


def continue_dbim_tv(ports, timer, monitor, material):
    """The inherited Gate-1 DBIM+TV with an explicit physical starting material."""
    material = material.copy()
    upper = ports[0].upper
    shape, scale = ports[0].shape, upper.max()
    dense = len(material) <= 3600
    for step in range(1, 33):
        timer.check()
        knots = []
        values, residuals, diag = [], [], []
        for op, phys in zip(ports, monitor.physical, strict=True):
            if dense:
                j, e, effective, err = op.forward(material, tangent=True)
                timer.counts["dbim_dense_state_calls"] += 1
                rhs = op.z * e
                receive = lambda d, rhs=rhs, effective=effective, op=op: np.where(
                    op.mask, effective @ (rhs*d[:, None]), 0)
                back = lambda u, rhs=rhs, effective=effective, op=op: np.sum(
                    (rhs * (effective.conj().T @ np.where(op.mask, u, 0)).conj()).real, axis=1)
                tangent_weight = abs(effective)**2
                res = op.receive(j)-op.Y
            else:
                state = phys.state(material)
                res = state.data-op.Y
                err = state.error
                receive = lambda d, p=phys, s=state: p.jvp(material, s, d)
                back = lambda u, p=phys, s=state: p.jtp(material, s, u)
                rhs = op.z*state.total
                tangent_weight = abs(op.S)**2
            diag.append(float(np.mean(np.sum((tangent_weight.T @ op.mask)*abs(rhs)**2, axis=1))/op.scale))
            values.append(norm2(res)/op.scale)
            residuals.append(err)
            knots.append((op.scale, res, receive, back))
        if max(residuals) > SETTINGS.solve_rtol:
            raise ArithmeticError("DBIM original audit residual")
        damping = .02*max(np.mean(diag), 1e-20)

        def linear(delta):
            timer.check()
            value, grad = tv(material+delta, shape, scale)
            value *= TV_WEIGHT
            grad *= TV_WEIGHT
            for y2, res, receive, back in knots:
                r = res + receive(delta)
                value += .5 * norm2(r)/(len(knots)*y2)
                grad += back(r)/(len(knots)*y2)
            return float(value+.5*damping*norm2(delta)), np.asarray(grad+damping*delta, dtype=float)

        sol = minimize(linear, np.zeros_like(material), jac=True, method="L-BFGS-B",
                       bounds=list(zip(-material, upper-material, strict=True)),
                       options=dict(maxiter=14, maxfun=42, ftol=1e-12, gtol=1e-10))
        base = .5*float(np.mean(values)) + TV_WEIGHT*tv(material, shape, scale)[0]
        for length in (1., .5, .25, .125, .0625, .03125):
            timer.check()
            candidate = np.clip(material+length*sol.x, 0, upper)
            monitor.last_raw = candidate.copy()
            old_len = len(monitor.paid)
            if not monitor.audit(candidate, step, "DBIM_TV_line_search"):
                continue
            new_loss = .5*monitor.paid[-1][2] + TV_WEIGHT*tv(candidate, shape, scale)[0]
            if new_loss < base - 1e-12:
                material = candidate
                timer.counts["inverse_updates"] += 1
                break
            # The original-frequency audit is paid regardless of acceptance.
            assert len(monitor.paid) == old_len+1
        else:
            return "DBIM_no_original_descent"
    return "DBIM_step_cap"



def original_fit(states, ports):
    return [norm2(state.data-port.Y)/port.scale for state, port in zip(states, ports, strict=True)]


def state_pool(material, step, monitor, label):
    states = [physical.state(material) for physical in monitor.physical]
    monitor.last_raw = material.copy()
    monitor.save(material, step, label, original_fit(states, monitor.ports),
                 [state.error for state in states])
    return states


def objective(ports, states, transform, weight):
    original = [.5 * (state.data-op.Y)/op.scale for state, op in zip(states, ports, strict=True)]
    old_fit = .5 * float(np.mean(original_fit(states, ports)))
    transformed, cotangent = transform.metric.loss_gradient(transform.prediction([state.data for state in states]))
    cotan = [2 * (1-weight)*value/len(ports) + weight*other
             for value, other in zip(original, transform.unpack(cotangent), strict=True)]
    return weight*transformed + (1-weight)*old_fit, cotan


def transformed_stage(ports, timer, monitor, transform, *, phase_anneal):
    """Use 8 transformed steps and 8 cosine steps, bounded by 45% of wall time."""
    material = np.zeros_like(ports[0].upper)
    upper = ports[0].upper
    scale = upper.max()
    local_deadline = timer.local_deadline
    if phase_anneal:
        timer.local_deadline = min(timer.deadline, timer.start + .45*timer.budget)
    previous_m = previous_grad = None
    reason = "transformed_step_cap"
    try:
        monitor.transformed_last = material.copy()
        step, step_cap = 0, 16 if phase_anneal else 32
        while step < step_cap:
            step += 1
            timer.check()
            weight = 1.0
            if phase_anneal and step > 8:
                weight = .5 * (1 + np.cos(np.pi*(step-8)/8))
            states = state_pool(material, step, monitor, "transformed_stage_iterate")
            value, cotan = objective(ports, states, transform, weight)
            tv_value, tv_grad = tv(material, ports[0].shape, scale)
            value += TV_WEIGHT * tv_value
            gradient = TV_WEIGHT * tv_grad
            for physical, state, cot in zip(monitor.physical, states, cotan, strict=True):
                gradient += physical.jtp(material, state, cot)
            if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
                reason = "transformed_nonfinite"
                break
            projected_gradient = gradient.copy()
            projected_gradient[(material <= 0) & (gradient > 0)] = 0
            projected_gradient[(material >= upper) & (gradient < 0)] = 0
            steepest_step = .10*scale/max(float(np.max(abs(projected_gradient))), 1e-30)
            step_size = steepest_step
            if previous_m is not None:
                delta = material - previous_m
                curvature = float(np.dot(delta, gradient - previous_grad))
                if curvature > 0:
                    step_size = min(norm2(delta)/curvature, steepest_step)
            previous_m, previous_grad = material.copy(), gradient.copy()
            for reduction in (1., .5, .25, .125, .0625, .03125):
                timer.check()
                candidate = np.clip(material - step_size*reduction*gradient, 0, upper)
                slope = float(np.dot(gradient, candidate-material))
                if slope >= -1e-15:
                    continue
                try:
                    trial = state_pool(candidate, step, monitor, "transformed_stage_trial")
                except _PhysicalFailure as e:
                    timer.counts["failed_native_audit_calls"] += 1
                    timer.log(event="transformed_trial_vie_failed", step=step, failure=str(e))
                    continue
                candidate_value, _ = objective(ports, trial, transform, weight)
                candidate_value += TV_WEIGHT*tv(candidate, ports[0].shape, scale)[0]
                timer.check()
                if candidate_value <= value + 1e-4*slope:
                    material = candidate
                    monitor.transformed_last = material.copy()
                    timer.counts["inverse_updates"] += 1
                    timer.counts["transformed_updates"] += 1
                    timer.log(event="transformed_step_accepted", step=step, transformed_weight=float(weight),
                              objective_before=float(value), objective_after=float(candidate_value))
                    break
            else:
                timer.log(event="transformed_no_descent", step=step, transformed_weight=float(weight))
                if not phase_anneal:
                    reason = "transformed_stationary"
                    break
                if step < 8:
                    step = 8
    except _WallLimit:
        reason = "transformed_wall_cap"
    except _PhysicalFailure as error:
        reason = "transformed_vie_failure"
        timer.log(event="transformed_vie_failure", failure=str(error))
    finally:
        timer.local_deadline = local_deadline
    timer.log(event="transformed_complete", reason=reason)
    return material, reason
