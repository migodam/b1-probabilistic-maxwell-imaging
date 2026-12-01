"""No-truth independent dense verification of Track 3's exact edit algebra."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import linalg
from scipy.special import hankel1, jv

from carve_methods import _analytic_amplitude
from carve_physics import EditDictionary, ExactTM
from campaign_inputs import _make_case


def reference_green(case):
    offsets = case.centers[:, None, :] - case.centers[None, :, :]
    distance = np.linalg.norm(offsets, axis=-1)
    np.fill_diagonal(distance, 1.0)
    k, radius = case.k0, case.radius
    matrix = .5j * np.pi * k * radius * jv(1, k * radius) * hankel1(0, k * distance)
    np.fill_diagonal(matrix, .5j * np.pi * k * radius * hankel1(1, k * radius) - 1)
    return matrix


def fixture():
    rng = np.random.default_rng(820126)
    side, dx, k = 11, .027, 41.
    axis = (np.arange(side) - (side - 1) / 2) * dx
    centers = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    directions = np.stack((np.cos(np.arange(4)*1.57), np.sin(np.arange(4)*1.57)), axis=1)
    incidence = np.exp(1j * k * (centers @ directions.T))
    rx = np.linspace(.12, 2*np.pi, 9, endpoint=False)
    receivers = .5 * np.stack((np.cos(rx), np.sin(rx)), axis=1)
    radius = dx / np.sqrt(np.pi)
    distance = np.linalg.norm(receivers[:, None] - centers[None, :], axis=2)
    ports = .5j * np.pi * k * radius * jv(1, k * radius) * hankel1(0, k * distance)
    mask = np.ones((len(rx), len(directions)), dtype=bool)
    mask[[0, 3, 4], 0] = False
    mask[[1, 6], 1] = False
    mask[[4, 5, 8], 2] = False
    mask[[2], 3] = False
    readings = (rng.normal(size=mask.shape) + 1j*rng.normal(size=mask.shape)) * mask
    case = _make_case("audit_public_ports", "audit_public_ports", "independent", "diagnostic",
                      incidence, ports, readings, centers, (side, side), radius, k,
                      mask=mask, lower=0., upper=6.)
    return case


def material_prior(case, material):
    grid = material.reshape(case.shape)
    differences = np.concatenate((np.diff(grid, axis=0).ravel(), np.diff(grid, axis=1).ravel())) / 19.5
    return (1e-4 * np.mean(differences ** 2) +
            1e-4 * np.mean(np.sqrt(.01 ** 2 + differences ** 2) - .01))


def reference_state(case, green, material):
    system = np.eye(case.n) - material[:, None] * green
    current = linalg.solve(system, material[:, None] * case.B)
    prediction = np.where(case.mask, case.S @ current, 0)
    misfit2 = np.sum(np.abs(prediction - case.Y) ** 2) / np.sum(np.abs(case.Y) ** 2)
    return system, current, prediction, .5 * misfit2 + material_prior(case, material)


def relative(actual, reference):
    return float(linalg.norm(actual - reference) / max(1e-30, linalg.norm(reference)))


def verify_edits(case, green, materials, edits):
    audit = ExactTM(case, 20., rank_dense=case.n)
    result = []
    support = np.unique(np.concatenate([indices for _, indices, _ in edits]))
    for bg_index, background in enumerate(materials):
        reference = reference_state(case, green, background)
        state = audit.try_material(background, f"background/{bg_index}")
        assert state is not None
        np.testing.assert_allclose(state.current, reference[1], rtol=1e-11, atol=1e-11)
        dictionary = EditDictionary(audit, state, support)
        columns = linalg.solve(reference[0], np.eye(case.n, dtype=complex)[:, support])
        np.testing.assert_allclose(dictionary.resolvent, columns, rtol=1e-11, atol=1e-11)
        for label, indices, change in edits:
            response = dictionary.evaluate(indices, change)
            assert response is not None
            intended = state.material.copy()
            intended[indices] = np.clip(intended[indices] + change, case.lower, case.upper)
            _, current, prediction, loss = reference_state(case, green, intended)
            np.testing.assert_array_equal(response.material, intended)
            np.testing.assert_allclose(response.current, current, rtol=2e-11, atol=2e-11)
            np.testing.assert_allclose(response.prediction, prediction, rtol=2e-11, atol=2e-11)
            np.testing.assert_allclose(response.finite_loss, loss, rtol=2e-12, atol=2e-12)
            np.testing.assert_array_equal(response.prediction[~case.mask], 0.)
            reconstructed = audit.try_material(intended, f"qualified/{bg_index}/{label}", current=response.current)
            assert reconstructed is not None
            result.append(dict(background=bg_index, edit=label, cells=len(indices), condition=response.condition,
                               current_relative_error=relative(response.current, current),
                               predicted_relative_error=relative(response.prediction, prediction),
                               loss_error=abs(response.finite_loss - loss), born_loss_error=abs(response.born_loss - loss),
                               residual=audit.rows[-1]["state_relres"]))
    return result, audit


def verify_derivatives(case, green, material):
    audit = ExactTM(case, 20., rank_dense=case.n)
    state = audit.try_material(material, "gradient_background")
    rng = np.random.default_rng(55166)
    direction = rng.normal(size=case.n)
    direction[material <= .02] = 0.
    direction /= linalg.norm(direction)
    gradient = audit.gradient(state)
    tangent = audit.solve(state, state.field * direction[:, None])
    derivative = np.where(case.mask, case.S @ tangent, 0)
    linear_residual = (rng.normal(size=case.Y.shape) + 1j*rng.normal(size=case.Y.shape)) * case.mask
    adjoint = audit.adjoint(state, residual=linear_residual)
    lhs = np.vdot(linear_residual, derivative).real / np.sum(np.abs(case.Y) ** 2)
    rhs = np.sum((adjoint.conj() * state.field).real * direction[:, None])
    duality_defect = float(abs(lhs - rhs))
    assert duality_defect < 2e-13

    out = []
    directional = float(gradient @ direction)
    for h in (3e-4, 1e-4, 3e-5):
        _, _, plus, positive = reference_state(case, green, material + h * direction)
        _, _, minus, negative = reference_state(case, green, material - h * direction)
        loss_fd = (positive - negative) / (2 * h)
        prediction_fd = (plus - minus) / (2 * h)
        out.append(dict(h=h, loss_direction_error=abs(loss_fd - directional),
                        port_tangent_relative_error=relative(derivative, prediction_fd)))
    assert min(row["loss_direction_error"] for row in out) < 2e-8
    assert min(row["port_tangent_relative_error"] for row in out) < 2e-7
    return dict(direction_derivative=directional, adjoint_duality_defect=duality_defect, differences=out,
                counts=dict(audit.counts), cpu_s=audit.elapsed, wall_s=audit.wall)


def verify_rejections(case, material, indices):
    audit = ExactTM(case, 20., rank_dense=case.n)
    state = audit.try_material(material, "failure_control")
    assert state is not None
    invalid_current = state.current.copy()
    invalid_current[indices[0], 0] += 10.
    assert audit.try_material(material, "false_current", current=invalid_current) is None
    false_current_status = audit.rows[-1]["status"]
    assert false_current_status == "original_residual_failure" and audit.best is state

    dictionary = EditDictionary(audit, state, indices)
    ordered = dictionary.support
    assert len(ordered) > 1
    delta = np.ones(len(ordered))
    delta = np.minimum(delta, case.upper - material[ordered])
    assert np.all(delta > 0)
    # Controlled failure injection: make one row of I - diag(delta)G_B exactly zero.
    dictionary.interaction[:] = 0
    dictionary.interaction[0, 0] = 1. / delta[0]
    assert dictionary.evaluate(ordered, delta) is None
    assert audit.counts["local_condition_rejections"] == 1

    audit.budget_s = 0.
    recorded = len(audit.rows)
    assert dictionary.evaluate(ordered, delta) is None
    assert audit.try_material(material, "past_deadline") is None and len(audit.rows) == recorded
    return dict(false_current_status=false_current_status,
                retained_incumbent=audit.best is state, condition_rejections=audit.counts["local_condition_rejections"],
                expired_budget_blocks_edits=True, cpu_s=audit.elapsed, wall_s=audit.wall)


def verify_refined_models(case, green, material):
    audit = ExactTM(case, 20., rank_dense=case.n)
    state = audit.try_material(material, "refinement_manufactured_background")
    cells = np.arange(0, case.n, 3)
    dictionary = EditDictionary(audit, state, cells)
    seen = []
    for index, amplitude in _analytic_amplitude(audit, state, dictionary, cells):
        trial = material.copy()
        trial[index] += amplitude
        if not case.lower + 1e-5 < trial[index] < case.upper - 1e-5:
            continue
        increment = np.zeros_like(material)
        increment[index] = 1e-5
        plus, minus = trial + increment, trial - increment
        pos = reference_state(case, green, plus)[3] - material_prior(case, plus)
        neg = reference_state(case, green, minus)[3] - material_prior(case, minus)
        slope = (pos - neg) / (2e-5)
        seen.append(dict(pixel=index, amplitude=amplitude, dense_port_loss_direction=slope))
    assert seen and max(abs(row["dense_port_loss_direction"]) for row in seen) < 1e-8

    other = material.copy()
    other[cells[:3]] = np.maximum(other[cells[:3]] - 1.2, 0)
    y0 = reference_state(case, green, material)[2]
    y1 = reference_state(case, green, other)[2]
    shift = y0 - y1
    radius = .08 * linalg.norm(case.Y)
    epsilon = radius * shift / linalg.norm(shift)
    normalizer = np.sum(np.abs(case.Y)**2)

    def gap(port_data):
        data = .5 * (linalg.norm(y0 - port_data)**2 - linalg.norm(y1 - port_data)**2) / normalizer
        return data + material_prior(case, material) - material_prior(case, other)

    nominal = gap(case.Y)
    bound = nominal - radius * linalg.norm(shift) / normalizer
    realized = gap(case.Y + epsilon)
    assert abs(realized - bound) < 2e-12
    return dict(data_only_stationary_amplitudes=seen, noise_ball_radius=radius,
                nominal_objective_gap=nominal, worst_gap_formula=bound, worst_gap_constructed=realized,
                worst_gap_abs_difference=abs(realized-bound), cpu_s=audit.elapsed, wall_s=audit.wall)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = p.parse_args()
    wall, cpu = perf_counter(), process_time()
    case = fixture()
    green = reference_green(case)
    radii = np.linalg.norm(case.centers, axis=1)
    sparse = np.where((radii > .043) & (radii < .126), 3.9 +
                      2. * case.centers[:, 0] + 3. * case.centers[:, 1], 0.)
    dense = 2.7 + 12. * np.abs(case.centers[:, 0]) - 5. * case.centers[:, 1]
    edits = [
        ("mixed_removal_and_addition_unsorted", np.array([120, 40, 55, 63, 13]), np.array([3.9, -2.8, 2., -4., -2.])),
        ("separated_finite_holes", np.array([37, 48, 50, 73, 83]), np.full(5, -3.1)),
        ("positive_in_two_voids", np.array([0, 60, 121-1]), np.array([4.7, 5.8, 1.9])),
        ("upper_and_lower_clamping", np.array([72, 90, 56]), np.array([20., -50., 8.])),
        ("no_change", np.array([59, 79, 87]), np.zeros(3)),
    ]
    verification, audit = verify_edits(case, green, (sparse, dense), edits)
    gradients = [
        verify_derivatives(case, green, material)
        for material in (sparse, dense)
    ]
    failures = verify_rejections(case, sparse, np.array([10, 74]))
    refinement = verify_refined_models(case, green, dense)
    output = dict(status="PASS", observation_id=case.id, grid=case.shape, ports=int(case.mask.sum()),
                  source_count=case.ns, private_arrays_read=0, edits=verification, gradient=gradients,
                  rejections=failures, refinement=refinement, edit_audit_counts=dict(audit.counts),
                  wall_s=perf_counter() - wall, cpu_s=process_time() - cpu)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(f"Verified {len(verification)} edits, {len(gradients)} gradients, and {len(failures)-2} rejection checks")


if __name__ == "__main__":
    main()
