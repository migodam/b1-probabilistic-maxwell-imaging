"""Parent DBIM+TV objective with seeded single-band matrix-free updates."""

import numpy as np
from scipy.optimize import minimize

from run import SETTINGS, TV_WEIGHT, tv


def dbim_tv_seeded(ports, timer, monitor, material):
    port, physical = ports[0], monitor.physical[0]
    upper = port.upper
    for step in range(1, 33):
        timer.check()
        state = physical.state(material)
        if state.error > SETTINGS.solve_rtol:
            raise ArithmeticError("DBIM original audit residual")
        residual = state.data - port.Y
        rhs_weight = abs(port.z * state.total)**2
        tangent_weight = abs(port.S)**2
        mean_curvature = np.mean(np.sum((tangent_weight.T @ port.mask) * rhs_weight, axis=1)) / port.scale
        damping = .02 * max(float(mean_curvature), 1e-20)

        def linear(delta):
            timer.check()
            misfit = residual + physical.jvp(material, state, delta)
            value, gradient = tv(material + delta, port.shape, upper.max())
            q = .5 * np.vdot(misfit, misfit).real / port.scale
            g = physical.jtp(material, state, misfit) / port.scale
            return (float(q + TV_WEIGHT * value + .5 * damping * np.dot(delta, delta)),
                    g + TV_WEIGHT * gradient + damping * delta)

        result = minimize(linear, np.zeros_like(material), jac=True, method="L-BFGS-B",
                          bounds=list(zip(-material, upper - material, strict=True)),
                          options=dict(maxiter=14, maxfun=42, ftol=1e-12, gtol=1e-10))
        base = .5 * float(np.vdot(residual, residual).real) / port.scale
        base += TV_WEIGHT * tv(material, port.shape, upper.max())[0]
        for length in (1., .5, .25, .125, .0625, .03125):
            timer.check()
            candidate = np.clip(material + length * result.x, 0., upper)
            if monitor.audit(candidate, step, "DBIM_TV_line_search"):
                objective = .5 * monitor.paid[-1][2] + TV_WEIGHT * tv(candidate, port.shape, upper.max())[0]
                if objective < base - 1e-12:
                    material = candidate
                    timer.counts["inverse_updates"] += 1
                    break
        else:
            return "DBIM_no_original_descent"
    return "DBIM_step_cap"
