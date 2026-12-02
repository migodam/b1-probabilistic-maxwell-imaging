"""Double-precision cross-checks using a recorded public training geometry."""

import argparse
from collections import Counter
import json
from pathlib import Path

import run_phaseless  # Set the same CPU thread policy before importing NumPy.
import numpy as np
from scipy.special import hankel1, j1

from phaseless_solver import (
    Band, exact_power_line, initial_material, recover_bounded_reference, recover_reference,
)


def relative_error(actual, expected):
    return float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-300))


def independent_dense(band, chi):
    h = band.side / band.n
    radius = h / np.sqrt(np.pi)
    kn = band.k * radius
    grid = (np.arange(band.n) + 0.5) * h
    x, y = np.meshgrid(grid, grid)
    coordinates = np.column_stack((x.ravel(), y.ravel()))
    r = np.linalg.norm(coordinates[:, None] - coordinates, axis=-1)
    np.fill_diagonal(r, h)
    kernel = 0.5j * np.pi * kn * j1(kn) * hankel1(0, band.k * r)
    np.fill_diagonal(kernel, 0.5j * np.pi * kn * hankel1(1, kn) - 1)
    total = np.linalg.solve(np.eye(band.size) - kernel * chi, band.incident)
    if band.receiver_active.ndim == 2:
        return (band.receiver_active @ (chi[:, None] * total)).T
    return np.stack([operator @ (chi * field) for operator, field in
                     zip(band.receiver_active, total.T)])


def verify(path):
    rng = np.random.default_rng(43168)
    with np.load(path, allow_pickle=False) as data:
        band = Band(data, "f0_", "phaseless_dbim", Counter())
    chi = initial_material(band.n) + rng.uniform(0, 0.35, band.size)
    state = band.physical(chi)
    separate_prediction = independent_dense(band, chi)
    state_error = relative_error(state.scattered, separate_prediction)
    direction = rng.standard_normal(band.size)
    direction /= np.max(abs(direction))
    eps = 2e-6
    finite_difference = (band.residual(band.physical(chi + eps * direction).scattered)
                         - band.residual(band.physical(chi - eps * direction).scattered)) / (2 * eps)
    tangent = band.jacobian(state, direction)
    tangent_error = relative_error(tangent, finite_difference)
    cotangent = rng.standard_normal(band.training.shape)
    left = float(np.sum(tangent * cotangent))
    right = float(direction @ band.adjoint(state, cotangent))
    power_adjoint_error = abs(left - right) / max(abs(left), abs(right), 1e-300)

    total = state.scattered + band.active_offset
    current = chi[:, None] * state.field
    dcurrent = (rng.standard_normal(current.shape) + 1j*rng.standard_normal(current.shape)) * .3
    dtotal = band.ports(dcurrent)
    beta = 2
    weight = (beta / (1 + beta*chi))[:, None]
    equation = weight * (current - chi[:, None] * (band.incident + band.green(current)))
    dequation = weight * (dcurrent - chi[:, None] * band.green(dcurrent))
    step = exact_power_line(total, dtotal, equation, dequation, band.power,
                            band.training, band.weight, band.state_weight)

    def line_objective(t):
        r = np.where(band.training, abs(total + t[:, None]*dtotal)**2 - band.power, 0)
        q = equation + t*dequation
        return .5 * (band.weight * (r*r).sum(axis=1)
                     + band.state_weight * (abs(q)**2).sum(axis=0))

    coordinate_mesh = np.linspace(-2, 2, 101)
    line_error = float(max(np.max(line_objective(step) - line_objective(
        np.full(step.shape, t))) for t in coordinate_mesh))
    optimum_total = total + step[:, None]*dtotal
    power_residual = np.where(band.training, abs(optimum_total)**2 - band.power, 0)
    term_data = (2 * band.weight * power_residual * (optimum_total.conj()*dtotal).real).sum(axis=1)
    term_state = band.state_weight * ((equation + step*dequation).conj()*dequation).real.sum(axis=0)
    stationary_error = float(np.max(abs(term_data + term_state)) / max(
        np.max(abs(term_data)) + np.max(abs(term_state)), 1e-300))

    band.mode = "coherent"
    band.coherent = np.where(band.training, state.scattered*.6, 0)
    coherent_tangent = band.jacobian(state, direction)
    cotangent = cotangent + 1j*rng.standard_normal(cotangent.shape)
    left = float(np.vdot(cotangent, coherent_tangent).real)
    right = float(direction @ band.adjoint(state, cotangent))
    coherent_adjoint_error = abs(left - right) / max(abs(left), abs(right), 1e-300)

    unit = np.exp(1j*rng.uniform(-np.pi, np.pi, total.shape))
    refs = np.stack((.03*unit, .03j*unit))
    recovered = recover_reference(abs(total)**2, abs(total[None]+refs)**2, refs, band.training)
    quadrature_error = relative_error(recovered[band.training], total[band.training])
    a, c = .07, 2*float(abs(total).max()) + .02
    references = np.stack((unit*(a + 1j*c), unit*(-a + 1j*c)))
    recovered, clips = recover_bounded_reference(
        abs(total[None] + references)**2, unit, a, c, band.training)
    bounded_error = relative_error(recovered[band.training], total[band.training])

    output = {
        "public_observation": path.name, "training_ports": int(band.training.sum()),
        "grid": band.n, "dense_prediction_relative_error": state_error,
        "original_equation_relative_error": state.linear_error,
        "central_difference_relative_error": tangent_error,
        "power_adjoint_relative_error": power_adjoint_error,
        "coherent_adjoint_relative_error": coherent_adjoint_error,
        "quartic_stationary_relative_error": stationary_error,
        "quartic_max_excess_vs_grid_search": line_error,
        "three_power_clean_recovery_relative_error": quadrature_error,
        "two_bounded_powers_clean_recovery_relative_error": bounded_error,
        "two_bounded_powers_clipped": clips,
    }
    within_tolerance = (max(state_error, state.linear_error, power_adjoint_error,
                            coherent_adjoint_error, quadrature_error, bounded_error) < 1e-10
                        and tangent_error < 1e-6 and stationary_error < 1e-8
                        and line_error < 1e-13 and clips == 0)
    output["passed"] = within_tolerance
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.observation)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
