"""Bounded Gauss–Newton polishing with an exact full-objective line search.

The inner quadratic only uses a cached residual and matrix-free Jacobian.
Counts distinguish expensive residual trials from inner Jacobian actions.
"""

from time import perf_counter, process_time

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.sparse.linalg import aslinearoperator


def _projected_gradient(x, gradient, lower, upper):
    return x - np.clip(x - gradient, lower, upper)


def _lbfgsb_step(operator, gradient, x, lower, upper, damping, inner_maxiter):
    """Minimize the box quadratic with the original cached Jacobian."""
    def quadratic(step):
        tangent = operator.matvec(step)
        loss = float(gradient @ step + .5 * (tangent @ tangent + damping * (step @ step)))
        derivative = gradient + operator.rmatvec(tangent) + damping * step
        return loss, derivative

    optimality = np.linalg.norm(_projected_gradient(x, gradient, lower, upper), np.inf)
    tolerance = min(1e-6, 1e-2 * optimality)
    result = minimize(
        quadratic, np.zeros_like(x), jac=True, method="L-BFGS-B",
        bounds=list(zip(lower - x, upper - x)),
        options={"maxiter": inner_maxiter, "ftol": 1e-13, "gtol": tolerance,
                 "maxcor": 20, "maxls": 30},
    )
    return result.x, {
        "model_objective_change": float(result.fun),
        "j_matvecs": int(result.nfev), "jt_matvecs": int(result.njev),
        "inner_iterations": int(result.nit), "inner_stop": str(result.message),
    }


def polish(fun, jac, x0, bounds, *, max_nfev=30, gtol=1e-6,
           ftol=1e-7, xtol=1e-5, damping=0., inner_maxiter=150, data_rows=None,
           callback=None):
    """Polish a bounded least-squares endpoint using cached fun and jac calls.

    The objective is 0.5 times the residual squared norm, including the prior.
    A trial counts against max_nfev even when its true state audit fails or
    Armijo rejects it. With a shared objective cache, jac at an accepted point
    needs no new full-wave solve. callback(x, trial) receives accepted steps.
    """
    x = np.asarray(x0, dtype=float).copy()
    if x.ndim != 1 or not len(x) or np.any(~np.isfinite(x)):
        raise ValueError("x0 must be a nonempty finite vector")
    lower, upper = [np.broadcast_to(bound, x.shape).astype(float) for bound in bounds]
    if np.any(~(lower < upper)) or np.any((x < lower) | (x > upper)):
        raise ValueError("bounds must be strictly ordered and contain x0")
    if min(max_nfev, inner_maxiter) < 1:
        raise ValueError("evaluation and inner iteration limits must be positive")
    if not np.isfinite(damping) or damping < 0:
        raise ValueError("damping must be finite and nonnegative")
    if not all(np.isfinite(v) and v >= 0 for v in (gtol, ftol, xtol)):
        raise ValueError("termination tolerances must be finite and nonnegative")

    began, cpu_began = perf_counter(), process_time()
    residual = np.asarray(fun(x), dtype=float)
    if residual.ndim != 1 or np.any(~np.isfinite(residual)):
        raise ValueError("fun(x0) must be a finite residual vector")
    nfev, njev, iterations = 1, 0, 0
    matvecs = transposes = 0
    cost = float(.5 * (residual @ residual))
    initial_cost = cost
    history = []
    outer = []
    stop = "evaluation_limit"
    if data_rows is not None and not 0 <= data_rows <= len(residual):
        raise ValueError("data_rows must index the data prefix of the residual")

    def losses(values):
        if data_rows is None:
            return {}
        data, prior = values[:data_rows], values[data_rows:]
        return {
            "data_objective": float(.5 * (data @ data)),
            "prior_objective": float(.5 * (prior @ prior)),
        }

    initial_losses = losses(residual)

    def linearize():
        nonlocal njev, transposes
        operator = aslinearoperator(jac(x))
        if operator.shape != (len(residual), len(x)):
            raise ValueError("jac(x) does not match residual and parameter dimensions")
        gradient = np.asarray(operator.rmatvec(residual), dtype=float)
        if np.any(~np.isfinite(gradient)):
            raise ArithmeticError("nonfinite full-objective gradient")
        njev += 1
        transposes += 1
        optimality = float(np.linalg.norm(_projected_gradient(x, gradient, lower, upper), np.inf))
        return operator, gradient, optimality

    operator, gradient, optimality = linearize()
    initial_optimality = optimality
    while nfev < max_nfev:
        if optimality <= gtol:
            stop = "projected_gradient"
            break

        step, model = _lbfgsb_step(operator, gradient, x, lower, upper, damping, inner_maxiter)
        outer.append({"at_nfev": nfev, "objective": cost, "optimality": optimality, **model})
        matvecs += model["j_matvecs"]
        transposes += model["jt_matvecs"]
        if not np.any(step) or gradient @ step >= 0:
            stop = "non_descent_quadratic_step"
            break

        tangent = operator.matvec(step)
        matvecs += 1
        curvature = float(tangent @ tangent)
        accepted = False
        for level in range(min(13, max_nfev - nfev)):
            scale = 2.**(-level)
            candidate = np.clip(x + scale * step, lower, upper)
            displacement = candidate - x
            slope = float(gradient @ displacement)
            if not np.any(displacement) or slope >= 0:
                break
            predicted = -slope - .5 * scale**2 * curvature
            nfev += 1
            try:
                new_residual = np.asarray(fun(candidate), dtype=float)
                new_cost = float(.5 * (new_residual @ new_residual))
                finite = bool(np.isfinite(new_cost))
                failed = None if finite else "nonfinite_trial_residual"
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                new_cost, finite, failed = np.inf, False, str(exc)

            actual = cost - new_cost if finite else None
            accepted = finite and actual >= -1e-4 * slope
            event = {
                "nfev": nfev, "accepted": bool(accepted), "alpha": scale,
                "objective": new_cost if finite else None, "base_objective": cost,
                "actual_reduction": actual, "predicted_reduction": predicted,
                "actual_over_predicted": actual / predicted if finite and predicted > 0 else None,
                "relative_step": float(np.linalg.norm(displacement) / max(1., np.linalg.norm(x))),
                "failure": failed, "seconds": perf_counter() - began,
                "cpu_seconds": process_time() - cpu_began,
            }
            if finite:
                event.update(losses(new_residual))
            history.append(event)
            if accepted:
                previous_cost = cost
                x, residual, cost = candidate, new_residual, new_cost
                iterations += 1
                operator, gradient, optimality = linearize()
                event["optimality"] = optimality
                if callback is not None:
                    callback(x.copy(), event.copy())
                if optimality <= gtol:
                    stop = "projected_gradient"
                elif 0 <= actual <= ftol * previous_cost and event["actual_over_predicted"] is not None:
                    if event["actual_over_predicted"] >= .25:
                        stop = "relative_objective"
                if stop == "evaluation_limit" and scale == 1. and event["relative_step"] <= xtol:
                    stop = "relative_step"
                break
        if not accepted:
            if nfev < max_nfev:
                stop = "armijo_line_search_failed"
            break
        if stop != "evaluation_limit":
            break

    if optimality <= gtol:
        stop = "projected_gradient"
    status = {"evaluation_limit": 0, "projected_gradient": 1,
              "relative_objective": 2, "relative_step": 3}.get(stop, -1)
    return OptimizeResult(
        x=x, fun=residual, cost=cost, optimality=optimality, nfev=nfev, njev=njev,
        nit=iterations, success=status > 0, status=status, stop=stop, message=stop,
        initial_cost=initial_cost, initial_optimality=initial_optimality,
        initial_losses=initial_losses, j_matvecs=matvecs, jt_matvecs=transposes,
        history=history, quadratics=outer, inner_method="lbfgsb",
        seconds=perf_counter() - began, cpu_seconds=process_time() - cpu_began,
        **losses(residual),
    )
