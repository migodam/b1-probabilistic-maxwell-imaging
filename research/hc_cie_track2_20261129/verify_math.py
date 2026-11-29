"""Numerical checks of track 2 formulas on toy and archived public inputs."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

from collections import Counter
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigvalsh, svdvals
from scipy.optimize import minimize_scalar
from scipy.special import h1vp, hankel1, jv, jvp

from inputs_model import LEGACY, load
from material_step import material_minimum, material_value_grad


GATE = 1e-9
HERE = Path(__file__).resolve().parent


def relative_error(first, second):
    difference = np.linalg.norm(np.asarray(first) - np.asarray(second))
    return float(difference / max(np.linalg.norm(first), np.linalg.norm(second), 1e-300))


def finite_difference(function, h=4e-4):
    return ((function(-2 * h) - function(2 * h)) +
            8 * (function(h) - function(-h))) / (12 * h)


def complex_normal(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def independent_row_minimum(J, E, beta, weights, lower, upper):
    def value(x):
        residual = beta * (J - x * E) / (1 + beta * x)
        return 0.5 * np.dot(weights, np.abs(residual) ** 2)

    grid = np.linspace(lower, upper, 257)
    values = np.array([value(pixel) for pixel in grid])
    minima = [values[0], values[-1]]
    for index in np.flatnonzero((values[1:-1] < values[:-2]) &
                                (values[1:-1] < values[2:])) + 1:
        fit = minimize_scalar(value, bounds=(grid[index - 1], grid[index + 1]),
                              method="bounded", options={"xatol": 1e-14})
        minima.append(fit.fun)
    return float(min(minima))


def check_minimum(rng):
    n, ns = 48, 5
    J = complex_normal(rng, (n, ns))
    E = complex_normal(rng, (n, ns))
    weights = rng.uniform(0.01, 2, ns)
    lower = rng.uniform(0, .2, n)
    upper = rng.uniform(1.3, 6, n)
    old = rng.uniform(lower, upper)
    betas = [0., 6., .02, 3.25 + 2.75j, 3.25 - 2.75j, .4j, -1.0 + .08j, -.125]
    objective_regret = []
    greatest_increase = 0.
    for beta in betas:
        best = material_minimum(J, E, old, beta, weights, upper, lower=lower)
        assert np.all((lower <= best) & (best <= upper))
        residual = beta * (J - best[:, None] * E) / (1 + beta * best[:, None])
        objective = 0.5 * np.sum(weights * np.abs(residual) ** 2, axis=1)
        reference = np.array([independent_row_minimum(j, e, beta, weights, lo, hi)
                              for j, e, lo, hi in zip(J, E, lower, upper)])
        objective_regret.append(float(np.max(np.maximum(0, objective - reference) /
                                              np.maximum(1, reference))))
        old_value = material_value_grad(J, E, old, beta, weights)[0]
        new_value = material_value_grad(J, E, best, beta, weights)[0]
        greatest_increase = max(greatest_increase, (new_value - old_value) / max(1., old_value))

    plus, minus = betas[3:5]
    first = material_minimum(J, E, old, plus, weights, upper, lower=lower)
    second = material_minimum(J, E, old, minus, weights, upper, lower=lower)
    assert np.array_equal(first, second)

    for beta in (0., .5, .5 + .75j):
        result = material_minimum(J, -beta * J, old, beta, weights, upper, lower=lower)
        assert np.array_equal(result, old)
        result = material_minimum(J, E, old, beta, weights * 0, upper, lower=lower)
        assert np.array_equal(result, old)

    J_toy, E_toy, x_toy = np.array([[.5]]), np.array([[1.]]), np.array([.8])
    linear = material_minimum(J_toy, E_toy, x_toy, -1 + 1j, 1., 2.)
    assert relative_error(linear, .5) < GATE
    near_pole = material_minimum(E_toy, E_toy, x_toy, -1 + 1e-7j, 1., 2.)
    assert relative_error(near_pole, 1.) < GATE
    fixed = material_minimum(J_toy, E_toy, x_toy, .3 + .2j, 1., .17, lower=.17)
    assert np.array_equal(fixed, [.17])
    try:
        material_minimum(J_toy, E_toy, x_toy, -1.0, 1., 2.)
    except ValueError as error:
        assert "singular" in str(error)
    else:
        raise AssertionError("Interior pole accepted")

    # Compare positive-beta seeds through the repository's unregularized entry point.
    from research.research_fbg_r3_experiments.src.cie_tsom_baseline import _readout

    legacy_gap = 0.
    for beta in (6., 2., .5):
        legacy, _ = _readout(J, E, old, beta, weights, 1., (lower, upper), None, False, {}, Counter())
        current = material_minimum(J, E, old, beta, weights, upper, lower=lower)
        legacy_gap = max(legacy_gap, relative_error(current, legacy))
    assert max(objective_regret + [greatest_increase, legacy_gap]) < GATE
    return {"independent_pixel_objectives": n * len(betas),
            "max_relative_objective_regret": max(objective_regret),
            "max_measured_objective_increase": greatest_increase,
            "real_beta_legacy_material_relative_gap": legacy_gap,
            "conjugate_material_readout_bitwise_equal": True,
            "flat_zero_weight_zero_beta_linear_near_pole_singleton_and_pole_cases": "PASS"}


def check_material_gradient(rng):
    errors = []
    residual_formula_errors = []
    for beta in (0., .5, .3 + .9j, .3 - .9j, -1.5 + .3j):
        J = complex_normal(rng, (13, 5))
        E = complex_normal(rng, J.shape)
        x = rng.uniform(.8, 1.4, J.shape[0])
        weights = rng.uniform(.2, 1., J.shape[1])
        _, grad = material_value_grad(J, E, x, beta, weights)
        analytic = beta * (J - x[:, None] * E) / (1 + beta * x[:, None])
        dres = -beta * (E + beta * J) / (1 + beta * x[:, None]) ** 2
        expected_grad = np.sum(weights * (analytic.conj() * dres).real, axis=1)
        residual_formula_errors.append(relative_error(grad, expected_grad))
        errors.append(relative_error(dres, finite_difference(
            lambda t: beta * (J - (x + t)[:, None] * E) / (1 + beta * (x + t)[:, None]),
            h=1e-4)))
        h = rng.normal(size=x.shape)
        h /= np.linalg.norm(h)

        def objective(t):
            m = (x + t * h)[:, None]
            res = beta * (J - m * E) / (1 + beta * m)
            return .5 * np.sum(weights * np.abs(res) ** 2)

        errors.append(relative_error(np.dot(grad, h), finite_difference(objective, h=2e-4)))
    assert max(errors + residual_formula_errors) < GATE
    return {"max_gradient_and_residual_finite_difference_relative_error": max(errors),
            "max_phase_free_vs_residual_gradient_relative_error": max(residual_formula_errors)}


def check_fixed_material(rng):
    # Reciprocal passive G, with G nonnormal and a heterogeneous diagonal X.
    G = np.array([[.8 + .8j, .8j], [.8j, -.8 + .8j]])
    X = np.diag([1., .93])
    identity = np.eye(len(X))
    A = identity - X @ G
    beta = 1.1 + .65j

    def pieces(beta):
        M = identity + beta * X
        N = X @ (G + beta * identity)
        T = np.linalg.solve(M, N)
        return M, N, T

    real_G = (G + G.conj().T) / 2
    imag_G = (G - G.conj().T) / (2j)
    M, N, T = pieces(beta)
    Mb, Nb, Tb = pieces(beta.conjugate())
    sign_removed = np.diag(1 / np.abs(np.diag(M)))
    unitary_reduced_gap = sign_removed @ (N @ N.conj().T - Nb @ Nb.conj().T) @ sign_removed
    expected_gap = 4 * beta.imag * sign_removed @ X @ imag_G @ X @ sign_removed
    H = identity - X @ G @ G.conj().T @ X + 2 * beta.real * (X - X @ real_G @ X) - 2 * beta.imag * X @ imag_G @ X
    H_error = relative_error(H, M @ M.conj().T - N @ N.conj().T)
    gap_error = relative_error(unitary_reduced_gap, expected_gap)
    expected_derivative = 1j * np.linalg.solve(M, X @ np.linalg.solve(M, A))
    derivative_error = relative_error(expected_derivative,
                                      finite_difference(lambda t: pieces(beta + 1j * t)[2]))
    forward = complex_normal(rng, (2, 2))
    current = np.linalg.solve(A, X @ forward)
    fixed_point_errors = [relative_error(current, pieces(b)[2] @ current +
                                         np.linalg.solve(pieces(b)[0], X @ forward))
                          for b in (beta, beta.conjugate(), beta.real)]
    assert eigvalsh(imag_G)[0] >= -1e-14
    assert max(H_error, gap_error, derivative_error, *fixed_point_errors) < GATE
    assert np.all(svdvals(Tb) <= svdvals(T) + 1e-14)
    assert bool(eigvalsh(H)[0] > 0) == bool(svdvals(T)[0] < 1)
    other_H = Mb @ Mb.conj().T - Nb @ Nb.conj().T
    assert bool(eigvalsh(other_H)[0] > 0) == bool(svdvals(Tb)[0] < 1)
    return {"non_normality_commutator_norm": float(np.linalg.norm(G.conj().T @ G - G @ G.conj().T)),
            "contraction_congruence_relative_error": H_error,
            "opposite_imaginary_sign_normalized_psd_gap_relative_error": gap_error,
            "imaginary_beta_T_derivative_relative_error": derivative_error,
            "fixed_point_relative_error": max(fixed_point_errors),
            "singular_values_plus": svdvals(T).tolist(), "singular_values_minus": svdvals(Tb).tolist()}


def direct_impulse_response(case, rows, columns, k):
    distance = np.linalg.norm(case.centers[rows, None, :] - case.centers[None, columns, :], axis=2)
    diagonal = distance == 0
    distance[diagonal] = 1.
    kr = k * case.radius
    kd = k * distance
    prefactor = .5j * np.pi
    value = prefactor * kr * jv(1, kr) * hankel1(0, kd)
    derivative = prefactor * (
        case.radius * (jv(1, kr) + kr * jvp(1, kr)) * hankel1(0, kd) +
        kr * jv(1, kr) * distance * h1vp(0, kd))
    value[diagonal] = prefactor * kr * hankel1(1, kr) - 1
    derivative[diagonal] = prefactor * case.radius * (hankel1(1, kr) + kr * h1vp(1, kr))
    return value, 1j * derivative


def check_archived_green(case, rng):
    alpha = .35
    rows = np.array([0, 7, 41, case.n // 2, case.n - 1])
    columns = np.array([0, 23, 41, case.n // 3, case.n - 1])
    impulses = np.zeros((case.n, len(columns)), dtype=complex)
    impulses[columns, np.arange(len(columns))] = 1
    counts = Counter()
    green = case.green(alpha, counts)
    reference, derivative = direct_impulse_response(case, rows, columns, case.k0 + 1j * alpha)
    native_response = green.apply(impulses)[rows, :]
    kernel_error = relative_error(reference, native_response)
    derivative_error = relative_error(derivative, finite_difference(
        lambda t: case.green(alpha + t, counts).apply(impulses)[rows, :]))

    J = complex_normal(rng, (case.n, case.ns))
    H = complex_normal(rng, J.shape)
    B, S, Y = case.B, case.S, case.Y
    x = rng.uniform(.3, 1.3, (case.n, 1))
    weights = 1 / np.sum(abs(B) ** 2, axis=0)
    wd = 1 / np.sum(abs(Y) ** 2, axis=0)
    beta = 3.25 - 2.75j
    E = B + green.apply(J)
    D = S @ J - Y
    p = beta / (1 + beta * x)
    state = p * (J - x * E)
    dual = complex_normal(rng, J.shape)

    def weighted_state_adjoint(dual):
        v = p.conj() * dual
        return v - green.adjoint(x * v)

    adjoint_errors = [relative_error(np.vdot(dual, green.apply(H)), np.vdot(green.adjoint(dual), H)),
                      relative_error(np.vdot(dual, p * (H - x * green.apply(H))),
                                     np.vdot(weighted_state_adjoint(dual), H))]
    gradient = S.conj().T @ (wd * D) + weighted_state_adjoint(weights * state)

    def objective(current, beta):
        E = B + green.apply(current)
        D = S @ current - Y
        state = beta * (current - x * E) / (1 + beta * x)
        return .5 * np.sum(wd * abs(D) ** 2) + .5 * np.sum(weights * abs(state) ** 2)

    direction_errors = [relative_error(np.vdot(gradient, h).real,
                                       finite_difference(lambda t: objective(J + t * h, beta)))
                        for h in (H, 1j * H)]
    sign_gap = relative_error(objective(J, beta), objective(J, beta.conjugate()))
    plus_value, plus_grad = material_value_grad(J, E, x.ravel(), beta.conjugate(), weights)
    minus_value, minus_grad = material_value_grad(J, E, x.ravel(), beta, weights)
    assert plus_value == minus_value and np.array_equal(plus_grad, minus_grad)
    assert max(kernel_error, derivative_error, sign_gap, *adjoint_errors, *direction_errors) < GATE
    return {"observation_id": case.id, "alpha_inv_m": alpha,
            "native_complex_k_vs_direct_discrete_G_relative_error": kernel_error,
            "complex_k_alpha_derivative_relative_error": derivative_error,
            "max_complex_adjoint_relative_error": max(adjoint_errors),
            "max_real_imag_current_gradient_relative_error": max(direction_errors),
            "conjugate_beta_joint_objective_relative_gap": sign_gap,
            "conjugate_beta_material_value_gradient_bitwise_equal": True,
            "operator_counts": dict(counts)}


def main():
    start, cpu = perf_counter(), process_time()
    rng = np.random.default_rng(20261129)
    case = load(LEGACY)
    receipt = {"relative_error_gate": GATE,
               "real_box_minimum": check_minimum(rng),
               "material_gradient": check_material_gradient(rng),
               "fixed_material_propagation": check_fixed_material(rng),
               "archived_green_and_current": check_archived_green(case, rng),
               "read_ground_truth": False, "new_inversions": 0, "new_physical_rhs": 0,
               "status": "PASS", "wall_seconds": perf_counter() - start,
               "cpu_seconds": process_time() - cpu}
    output = HERE / "results/verify_math.json"
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
