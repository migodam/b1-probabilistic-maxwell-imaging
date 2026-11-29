"""Finite differences for the realized AO blocks and continuation weights."""
from collections import Counter
import json
from unittest.mock import patch

from solver import (HERE, PhysicalAudit, Ports, block_value, complex_readout, dense_green,
                    load, norm2, preconditioner, square_sum)
from inputs_model import LEGACY
from material_step import material_value_grad

import numpy as np
from scipy import linalg as la
from scipy.optimize import minimize


def difference(function, h=3e-4):
    return (function(-2*h) - 8*function(-h) + 8*function(h) - function(2*h)) / (12*h)


def mismatch(a, b):
    return float(np.linalg.norm(a-b) / max(1., np.linalg.norm(a), np.linalg.norm(b)))


def main():
    rng = np.random.default_rng(2026112932)
    case = load(LEGACY)
    costs = Counter()
    green = case.green(counts=costs)
    ports = Ports(case, costs)
    J = .04 * (rng.normal(size=case.B.shape) + 1j*rng.normal(size=case.B.shape))
    direction = .1 * (rng.normal(size=J.shape) + 1j*rng.normal(size=J.shape))
    E = case.B + green.apply(J)
    dE = green.apply(direction)
    m = rng.uniform(.2, 6, case.n)
    h = rng.normal(size=case.n)
    wd = 1 / np.sum(abs(case.Y)**2, axis=0)
    ws = 1 / np.sum(abs(case.B)**2, axis=0)
    beta = 3.4 - 2.1j
    b2 = abs(beta)**2
    a = beta.real
    errors = {}
    p = preconditioner(beta, m)
    state = J - m[:,None]*E
    q = abs(p)**2 * (state*ws)
    D = ports.apply(J)-case.Y
    dD = ports.apply(direction)
    g = ports.adjoint(D*wd) + q - green.adjoint(m[:,None]*q)
    g_dir = np.real(np.vdot(g, direction))
    g2 = square_sum(dD, wd) + square_sum(p*(direction-m[:,None]*dE), ws)
    fJ = lambda t: block_value(D+t*dD, J+t*direction, E+t*dE, m, beta, wd, ws, case.reg.evaluate)
    errors["implemented_current_directional_FD"] = mismatch(difference(fJ), g_dir)
    length = -g_dir / g2
    errors["exact_current_line_energy"] = mismatch(fJ(length) - fJ(0.), -.5*g_dir*g_dir/g2)

    def validate_then_minimize(f, x, **kwargs):
        value, grad = f(m)
        plain, gp = material_value_grad(J, E, m, beta, ws)
        prior, rg = case.reg.evaluate(m)[:2]
        errors["compiled_material_inner_value"] = mismatch(value, plain + prior)
        errors["compiled_material_inner_gradient"] = mismatch(grad, gp + rg)
        errors["compiled_material_inner_gradient_FD"] = mismatch(difference(lambda t: f(m+t*h)[0]), np.dot(grad,h))
        return minimize(f, x, **kwargs)

    with patch("solver.minimize", validate_then_minimize):
        _ = complex_readout(J, E, m, beta, ws, case, [(case.lower, case.upper)]*case.n, costs)

    circle = beta*m/(1+beta*m)
    center = .5 - .5j*a/beta.imag
    errors["Mobius_arc_circle"] = mismatch(abs(circle-center), np.full(case.n, abs(beta)/(2*abs(beta.imag))))
    W = lambda x: abs(preconditioner(beta, x))[:,0]**2 / preconditioner(a,x)[:,0]**2
    den = 1 + 2*a*m + b2*m**2
    excess = beta.imag**2 * (1+2*a*m) / (a*a*den)
    d_ratio = -2*beta.imag**2*b2*m*(1+a*m)/(a*a*den**2)
    errors["same_real_beta_weight_ratio"] = mismatch(W(m), 1+excess)
    errors["weight_ratio_FD"] = mismatch(difference(lambda t: W(m+t*h)), d_ratio*h)

    sol = PhysicalAudit(case, green, costs)
    m[m < 2.] = 0.
    accepted, err = sol.state(m)
    dim = len(m)
    A = -m[:,None] * dense_green(green)
    A.flat[::dim+1] += 1
    full = la.solve(A, m[:,None]*case.B, check_finite=False)
    errors["physical_original_support_elimination"] = mismatch(accepted, full)
    errors["physical_original_equation"] = err
    payload = {"errors": errors, "max_error": max(errors.values()),
               "gate": 1e-9, "pass": max(errors.values()) < 1e-9}
    (HERE/"results/verify_solver_wiring.json").write_text(json.dumps(payload, indent=2)+"\n")
    print(json.dumps(payload, indent=2))
    if not payload["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
