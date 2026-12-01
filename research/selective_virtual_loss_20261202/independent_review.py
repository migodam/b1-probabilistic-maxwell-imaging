"""Independent direct Hankel and dense current-equation checks for this study.

The code builds matrices from geometry and compares to saved outputs. It imports no
online solver, optimizer, scoring routine, or parent-study operator.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import hankel1, jv


def file_hash(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def relative_error(predicted, reference):
    return float(np.linalg.norm(predicted - reference) / np.linalg.norm(reference))


def disk_operators(side, width, wavenumber, source_angles, receiver_xy, incident_k=None):
    h = width / side
    axis = h * (np.arange(side) - (side - 1) / 2)
    center = np.column_stack((np.tile(axis, side), np.repeat(axis, side)))
    disk = wavenumber * h / np.sqrt(np.pi)
    monopole = 1j * np.pi / 2 * disk * jv(1, disk)
    center_distance = np.linalg.norm(center[:, None] - center[None, :], axis=2)
    np.fill_diagonal(center_distance, h)
    interior = monopole * hankel1(0, wavenumber * center_distance)
    np.fill_diagonal(interior, 1j * np.pi / 2 * disk * hankel1(1, disk) - 1)
    receiver_distance = np.linalg.norm(receiver_xy[:, None] - center[None, :], axis=2)
    receiver = monopole * hankel1(0, wavenumber * receiver_distance)
    incident_k = wavenumber if incident_k is None else incident_k
    direction = np.vstack((np.cos(source_angles), np.sin(source_angles)))
    incident = np.exp(-1j * incident_k * (center @ direction))
    return interior, receiver, incident


def solve_current_system(contrast, operators, rhs=None):
    green, receiver, incident = operators
    if rhs is None:
        rhs = contrast[:, None] * incident
    active = np.flatnonzero(np.any(rhs != 0, axis=1) | (contrast != 0))
    current = np.zeros_like(rhs)
    if active.size:
        system = np.eye(active.size) - contrast[active, None] * green[np.ix_(active, active)]
        current[active] = solve(system, rhs[active], assume_a="gen", check_finite=False)
    return receiver @ current, current, incident + green @ current


def exact_material_tangent(contrast, operators, direction, phase):
    _, _, field = solve_current_system(contrast, operators)
    differential_current_input = (phase * direction)[:, None] * field
    return solve_current_system(contrast, operators, differential_current_input)[0]


def vacuum_gradients(receiver, incident, observed):
    # Direct Born columns at exactly zero current in (receiver,source,pixel) order.
    tangent = receiver[:, None, :] * incident.T[None, :, :]
    contraction = -2 * np.einsum("rs,rsn->n", observed.conj(), tangent) / np.vdot(observed, observed).real
    return contraction.real, -contraction.imag


def scalar_gradient_evidence(g0, g_loss, truth):
    with np.errstate(divide="ignore", invalid="ignore"):
        first_crossing = np.where(g_loss < 0, -g0 / g_loss, np.inf)
    first_index = int(np.argmin(first_crossing))
    return {
        "count": int(g0.size),
        "positive_original": int(np.count_nonzero(g0 > 0)),
        "original_min": float(np.min(g0)),
        "original_max": float(np.max(g0)),
        "original_ray_slope": float(g0 @ truth),
        "gamma_derivative_min": float(np.min(g_loss)),
        "gamma_derivative_max": float(np.max(g_loss)),
        "first_zero_gamma": float(first_crossing[first_index]) if np.isfinite(first_crossing[first_index]) else None,
        "first_zero_pixel": first_index if np.isfinite(first_crossing[first_index]) else None,
        "first_zero_ray_gamma": float(-(g0 @ truth) / (g_loss @ truth)) if g_loss @ truth < 0 else None,
    }


def parent_vacuum(parent, artifact):
    public = parent / "data/public/closed_shell__full.npz"
    private = parent / "data/private/closed_shell.npz"
    records = parent / "results/vacuum.csv"
    with np.load(public) as obs, np.load(private) as answer, records.open() as table:
        side, width, k = (obs[key].item() for key in ("n", "width", "k"))
        angles, xy, observed = (obs[key] for key in ("tx_angles", "rx_xy", "Y"))
        truth = answer["chi_true"]
        prior = next(row for row in csv.DictReader(table) if row["case"] == "closed_shell" and row["aperture"] == "full")
        real = disk_operators(side, width, k, angles, xy)
        g0, g_loss = vacuum_gradients(real[1], real[2], observed)
        evidence = scalar_gradient_evidence(g0, g_loss, truth)
        expected = np.array([float(prior[key]) for key in ("minimum_gradient", "maximum_gradient", "ray_derivative_at_zero")])
        computed = np.array([evidence[key] for key in ("original_min", "original_max", "original_ray_slope")])
        np.testing.assert_allclose(computed, expected, rtol=1e-12)
        assert evidence["positive_original"] == int(prior["positive_coordinates"]) == 1024
        prediction, _, field = solve_current_system(truth, real)
        phase = 1 + .2j
        target = truth * .83
        direction = np.random.default_rng(132).uniform(-1, 1, size=truth.size)
        analytic = exact_material_tangent(phase * target, real, direction, phase)
        h = 2e-6
        plus = solve_current_system(phase * (target + h * direction), real)[0]
        minus = solve_current_system(phase * (target - h * direction), real)[0]
        omitted_chain = exact_material_tangent(phase * target, real, direction, 1)
        feature_mask = answer["feature_fraction"]
        strong_mask = answer["strong_fraction"]
        true_ray_slope_fd = (
            relative_error(solve_current_system(1e-7 * truth, real)[0], observed) ** 2 - 1
        ) / 1e-7
        modes = np.column_stack((4.5 * answer["strong_fraction"], .6 * answer["feature_fraction"]))
        np.testing.assert_allclose(truth, modes.sum(axis=1), atol=1e-14)
        direction_thresholds = -(g0 @ modes) / (g_loss @ modes)
        steepest = g0 + .6 * g_loss
        negative_cells = np.flatnonzero(steepest < 0)
        assert negative_cells.size == 4 and np.all(answer["cavity_fraction"][negative_cells] == 1)
        evidence.update(
            material_mode_names=["wall", "weak_core"],
            material_mode_first_zero_gamma=direction_thresholds.tolist(),
            high_dose_negative_cells=[
                {"zero_based_flat": int(cell), "zero_based_row_col": [int(v) for v in divmod(cell, side)],
                 "gradient": float(steepest[cell]), "true_chi": float(truth[cell]),
                 "true_air_cavity_fraction": float(answer["cavity_fraction"][cell])}
                for cell in negative_cells
            ],
            observation_id=obs["observation_id"].item(),
            public_sha256=file_hash(public),
            private_sha256=file_hash(private),
            parent_row_max_abs_difference=float(np.max(np.abs(expected - computed))),
            phi_true=relative_error(prediction, observed) ** 2,
            phi_zero=1.0,
            ray_derivative_forward_difference=true_ray_slope_fd,
            tangent_centered_fd_relative_error=relative_error((plus - minus) / (2 * h), analytic),
            tangent_without_chain_relative_error=relative_error(omitted_chain, analytic),
            gamma_loss_sum_gradient=float(g_loss.sum()),
            gamma_tests=[],
        )
        for gamma in (0, .015, .03, .06, .10, .15, .20, .40, .60, .80, 1.6):
            contrast = (1 + 1j * gamma) * truth
            state = solve_current_system(contrast, real)
            perturbed = solve_current_system(contrast - .03 * (1 + 1j * gamma) * feature_mask, real)[0]
            g = g0 + gamma * g_loss
            unit = np.zeros_like(truth)
            coordinate = int(np.argmin(g))
            unit[coordinate] = 1
            finite_slope = []
            for step in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
                candidate_data = solve_current_system((1 + 1j * gamma) * step * unit, real)[0]
                finite_slope.append({"step": step, "slope": (relative_error(candidate_data, observed) ** 2 - 1) / step})
            evidence["gamma_tests"].append({
                "gamma": gamma,
                "vacuum_negative_coordinates": int(np.count_nonzero(g < 0)),
                "vacuum_minimum": float(g.min()),
                "vacuum_maximum": float(g.max()),
                "minimum_coordinate": coordinate,
                "minimum_coordinate_right_differences": finite_slope,
                "true_ray_slope": float(g @ truth),
                "material_mode_slopes": (g @ modes).tolist(),
                "original_observation_phi_candidate_at_truth": relative_error(state[0], observed) ** 2,
                "mean_wall_field_intensity": float(np.sum(strong_mask[:, None] * abs(state[2]) ** 2) / (strong_mask.sum() * len(angles))),
                "mean_core_field_intensity": float(np.sum(feature_mask[:, None] * abs(state[2]) ** 2) / (feature_mask.sum() * len(angles))),
                "weak_delta_frobenius_norm": float(np.linalg.norm(state[0] - perturbed)),
            })
        control_gradients = {}
        evidence["vacuum_control_gradients"] = {
            "free_complex_original_real_negative": int(np.count_nonzero(g0 < 0)),
            "free_complex_original_imag_negative_at_positive_cap": int(np.count_nonzero(g_loss < 0)),
        }
        for gamma in (.15, .60):
            alpha = np.sqrt(7 + 6j * gamma).imag / np.sqrt(7)
            alpha_operators = disk_operators(side, width, k * (1 + 1j * alpha), angles, xy, incident_k=k)
            control, _ = vacuum_gradients(alpha_operators[1], alpha_operators[2], observed)
            control_gradients[f"full_space_g{gamma:g}"] = control
            evidence["vacuum_control_gradients"][f"full_space_{gamma:g}"] = {
                "alpha_relative": float(alpha),
                "negative": int(np.count_nonzero(control < 0)),
                "minimum": float(control.min()),
                "maximum": float(control.max()),
            }
        artifacts = {
            "g0": g0, "g_gamma": g_loss, "g0p15": g0 + .15 * g_loss, "g0p60": g0 + .60 * g_loss,
            "truth": truth, "truth_field": field, "truth_original_ports": prediction, **control_gradients,
        }
        np.savez_compressed(artifact / "parent_vacuum_derivatives.npz", **artifacts)
        assert evidence["tangent_centered_fd_relative_error"] < 5e-6
        return evidence


def receiver_spaces(original_port, observed, side, cutoff, corner):
    """Take an independent SVD of the original air operator and explicitly form IDFT columns."""
    left, sigma, right_h = np.linalg.svd(original_port, full_matrices=False)
    rank = int(np.count_nonzero(sigma > cutoff * sigma[0]))
    visible = right_h[:rank].conj().T
    lift = visible @ ((left[:, :rank].conj().T @ observed) / sigma[:rank, None])
    counts = np.r_[np.arange(corner), np.arange(side - corner, side)]
    fx, fy = np.meshgrid(counts, counts)
    x, y = np.meshgrid(np.arange(side), np.arange(side))
    frequencies = x.ravel()[:, None] * fx.ravel() + y.ravel()[:, None] * fy.ravel()
    fourier = np.exp(2j * np.pi * frequencies / side) / side
    hard = fourier - visible @ (visible.conj().T @ fourier)
    return sigma, visible, lift, hard, np.column_stack((hard, visible))


def cie_terms(contrast, current, observed, operators, beta):
    green, port, incident = operators
    field = incident + green @ current
    scale = 1 + beta * contrast[:, None]
    residual = beta * (current - contrast[:, None] * field) / scale
    derivative = -beta * (field + beta * current) / scale ** 2
    train_power = np.sum(abs(observed) ** 2, axis=0)
    field_power = np.sum(abs(incident) ** 2, axis=0)
    objective = .5 * np.sum(np.sum(abs(port @ current - observed) ** 2, axis=0) / train_power +
                             np.sum(abs(residual) ** 2, axis=0) / field_power)
    return float(objective), residual, derivative


def solve_cie_current(contrast, basis, offset, observed, operators, beta):
    green, port, incident = operators
    multiplier = beta / (1 + beta * contrast)
    state_basis = multiplier[:, None] * (basis - contrast[:, None] * (green @ basis))
    state_offset = multiplier[:, None] * (offset - contrast[:, None] * (incident + green @ offset))
    data_basis = port @ basis
    data_offset = port @ offset - observed
    solved = np.empty_like(offset)
    for source in range(observed.shape[1]):
        yd = np.linalg.norm(observed[:, source])
        bd = np.linalg.norm(incident[:, source])
        lhs = np.vstack((data_basis / yd, state_basis / bd))
        rhs = -np.r_[data_offset[:, source] / yd, state_offset[:, source] / bd]
        parameters = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        solved[:, source] = offset[:, source] + basis @ parameters
    return solved


def compare_operators(parent):
    # The running implementation is the device under test. Disk and current oracles are defined above.
    from scipy.optimize import minimize, minimize_scalar
    from stage_model import build_operator, effective_contrast
    from stage_updates import CIE, CurrentSpace, DBIM

    public = parent / "data/public/closed_shell__full.npz"
    private = parent / "data/private/closed_shell.npz"
    dose = .6
    alpha_rel = np.sqrt(7 + 6j * dose).imag / np.sqrt(7)
    with np.load(public) as obs, np.load(private) as answer:
        side, width, k = (obs[key].item() for key in ("n", "width", "k"))
        angles, xy, observed = (obs[key] for key in ("tx_angles", "rx_xy", "Y"))
        operators = disk_operators(side, width, k, angles, xy)
        a_operators = disk_operators(side, width, k * (1 + 1j * alpha_rel), angles, xy, incident_k=k)
        stage_original = build_operator(side, width, k, angles, xy)
        stage_alpha = build_operator(side, width, k, angles, xy, alpha_rel=alpha_rel)
        held = answer["chi_true"] * .83
        direction = np.random.default_rng(132).normal(size=held.size)
        comparisons = []
        arm_specs = (("none", held, 0, stage_original, operators),
                     ("selective", held, dose, stage_original, operators),
                     ("free_complex", held + .12j * (held > 0), dose, stage_original, operators),
                     ("full_space", held, dose, stage_alpha, a_operators))
        for arm, material, gamma, engine, oracle in arm_specs:
            phase = 1 + 1j * gamma if arm == "selective" else 1
            exact = phase * material
            model = effective_contrast(material, arm, gamma)
            got = engine.forward(model)
            expected = solve_current_system(exact, oracle)
            tangent = exact_material_tangent(exact, oracle, direction, phase)
            bad_tangent = engine.forward_tangent(model, phase * direction)
            jacobian = engine.jacobian(model)
            dense_tangent = np.einsum("rsn,n->rs", jacobian, phase * direction)
            free_imag_error = None
            if arm == "free_complex":
                expected_imag = exact_material_tangent(exact, oracle, direction, 1j)
                free_imag_error = relative_error(np.einsum("rsn,n->rs", jacobian, 1j * direction), expected_imag)
            row = {
                "arm": arm,
                "dose": gamma,
                "coefficient_max_error": float(np.max(abs(model - exact))),
                "G_relative_error": relative_error(engine.dense_green, oracle[0]),
                "S_relative_error": relative_error(engine.port, oracle[1]),
                "incident_relative_error": relative_error(engine.incident, oracle[2]),
                "port_relative_error": relative_error(got[0], expected[0]),
                "current_relative_error": relative_error(got[1], expected[1]),
                "field_relative_error": relative_error(got[2], expected[2]),
                "tangent_relative_error": relative_error(bad_tangent, tangent),
                "jacobian_action_relative_error": relative_error(dense_tangent, tangent),
                "free_imag_action_relative_error": free_imag_error,
                "conditional_minus_real_squared_misfit": (relative_error(got[0], observed) ** 2 -
                                                          relative_error(solve_current_system(held, operators)[0], observed) ** 2),
            }
            for key, value in row.items():
                if (key.endswith("_error") or key == "free_imag_action_relative_error") and value is not None:
                    assert value < 1e-10, (arm, key, value)
            comparisons.append(row)
        result = {
            "arm_checks": comparisons,
            "complex_alpha_rel": float(alpha_rel),
            "complex_alpha_per_lambda": float(k * alpha_rel),
            "full_space_G_change": relative_error(a_operators[0], operators[0]),
            "full_space_S_change": relative_error(a_operators[1], operators[1]),
            "full_space_B_change": relative_error(a_operators[2], operators[2]),
            "same_p_forward_changed_alpha_rel": relative_error(solve_current_system(held, a_operators)[0],
                                                                 solve_current_system(held, operators)[0]),
            "same_p_forward_selective_rel": relative_error(solve_current_system((1 + 1j * dose) * held, operators)[0],
                                                           solve_current_system(held, operators)[0]),
            "cie_beta_checks": [],
        }
        for corner, beta in ((5, 8.0), (8, 2.0), (10, .5)):
            sigma, visible, offset, hard, soft = receiver_spaces(operators[1], observed, side, .1, corner)
            rank_hard = int(np.linalg.matrix_rank(hard))
            rank_soft = int(np.linalg.matrix_rank(soft))
            assert rank_hard + visible.shape[1] == rank_soft
            assert np.linalg.norm(visible.conj().T @ hard) < 1e-10
            frozen_ranks = {
                "beta": beta,
                "corner": corner,
                "DPCS_rank": visible.shape[1],
                "hard_columns": hard.shape[1],
                "hard_rank": rank_hard,
                "soft_columns": soft.shape[1],
                "soft_rank": rank_soft,
                "S0_singular_value_ratio_at_rank": float(sigma[visible.shape[1] - 1] / sigma[0]),
                "visible_projection_of_hard": float(np.linalg.norm(visible.conj().T @ hard)),
            }
            result["cie_beta_checks"].append(frozen_ranks)
        contrast = (1 + 1j * dose) * held
        # One source is enough to test the dimension inclusion and holomorphic material derivative.
        cie_operators = (operators[0], operators[1], operators[2][:, :1])
        hard_j = solve_cie_current(contrast, hard, offset[:, :1], observed[:, :1], cie_operators, beta)
        soft_j = solve_cie_current(contrast, soft, offset[:, :1], observed[:, :1], cie_operators, beta)
        hard_phi = cie_terms(contrast, hard_j, observed[:, :1], cie_operators, beta)[0]
        soft_phi, residual, derivative = cie_terms(contrast, soft_j, observed[:, :1], cie_operators, beta)
        h = 1e-6
        complex_ray = (1 + 1j * dose) * direction
        plus = cie_terms(contrast + h * complex_ray, soft_j, observed[:, :1], cie_operators, beta)[1]
        minus = cie_terms(contrast - h * complex_ray, soft_j, observed[:, :1], cie_operators, beta)[1]
        rel = relative_error((plus - minus) / (2 * h), derivative * complex_ray[:, None])
        assert soft_phi < hard_phi and rel < 1e-6
        hard_space = CurrentSpace(stage_original, observed, .1, False)
        soft_space = CurrentSpace(stage_original, observed, .1, True)
        for expected, space in ((hard, hard_space), (soft, soft_space)):
            computed = space.basis(corner).explicit()
            projector_difference = relative_error(space.visible @ space.visible.conj().T,
                                                  visible @ visible.conj().T)
            assert projector_difference < 1e-11
            np.testing.assert_allclose(space.offset, offset, atol=1e-11)
            np.testing.assert_allclose(computed[:, :hard.shape[1]], expected[:, :hard.shape[1]], atol=1e-11)
        result["cie_projector_error"] = projector_difference
        result["cie_alpha_hard_visibility_ratio"] = relative_error(a_operators[1] @ hard, operators[1] @ hard)
        _, _, initial_offset, _, initial_soft = receiver_spaces(operators[1], observed, side, .1, 5)
        gradient_audits = []
        for arm, engine, oracle in (("selective", stage_original, operators),
                                    ("free_complex", stage_original, operators),
                                    ("full_space", stage_alpha, a_operators),
                                    ("no_loss", stage_original, operators)):
            gamma = 0 if arm == "no_loss" else dose
            q = effective_contrast(held, arm, gamma)
            auxiliary = CIE(observed, 6., arm, soft_space, engine.incident)
            auxiliary.start(held.copy())
            auxiliary.stage(engine, gamma, 5, 8.0)
            obj_before, weighted_state, _ = cie_terms(q, initial_offset, observed, oracle, 8.)
            green, port, incident = oracle
            data_residual = port @ initial_offset - observed
            data_weight = np.sum(abs(observed)**2, axis=0) ** -1
            state_weight = np.sum(abs(incident)**2, axis=0) ** -1
            port_map = port @ initial_soft
            state_map = (8 / (1 + 8 * q[:, None])) * (initial_soft - q[:, None] * (green @ initial_soft))
            coefficients_gradient = (port_map.conj().T @ (data_weight * data_residual)
                                     + state_map.conj().T @ (state_weight * weighted_state))
            dlambda = (data_weight * np.sum(abs(port_map @ coefficients_gradient)**2, axis=0)
                       + state_weight * np.sum(abs(state_map @ coefficients_gradient)**2, axis=0))
            ls = np.sum(abs(coefficients_gradient)**2, axis=0) / dlambda
            witness_current = initial_offset - initial_soft @ (ls * coefficients_gradient)
            with np.errstate(over="ignore"):
                auxiliary.step()
            independent_current_step_error = relative_error(auxiliary.current, witness_current)
            assert independent_current_step_error < 1e-11
            p_out = auxiliary.coordinate
            q_out = effective_contrast(p_out, arm, gamma)
            obj_after = cie_terms(q_out, auxiliary.current, observed, oracle, 8.)[0]
            assert obj_after <= obj_before
            np.testing.assert_allclose(auxiliary.objective, obj_after, atol=1e-12)
            np.testing.assert_allclose(auxiliary.field, oracle[2] + oracle[0] @ auxiliary.current, atol=1e-11)
            np.testing.assert_allclose(auxiliary.prediction, oracle[1] @ auxiliary.current, atol=1e-11)
            assert np.all((0 <= p_out.real) & (p_out.real <= 6))
            assert np.all((0 <= q_out.imag) & (q_out.imag <= 6 * gamma))
            weight = np.sum(abs(oracle[2])**2, axis=0) ** -1
            selected = [55, 401, 429, 601, 901, int(np.argmax(p_out.real))]
            gaps = []
            for i in selected:
                current = auxiliary.current[i]
                field = auxiliary.field[i]

                def point_score(q):
                    return np.dot(weight, abs(8 * (current - q * field) / (1 + 8 * q))**2)

                value = point_score(q_out[i])
                if arm == "free_complex":
                    bounds = ((0, 6), (0, 6 * gamma))
                    solved = [minimize(lambda xy: 1e6 * point_score(complex(*xy)), x0, bounds=bounds,
                                       method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-8})
                              for x0 in ((0, 0), (0, 3.6), (6, 0), (6, 3.6), (1, .6))]
                    best = min([entry.fun / 1e6 for entry in solved] + [
                        point_score(complex(real, imag)) for real in (0, 6) for imag in (0, 6 * gamma)])
                else:
                    phase = 1 + 1j * gamma if arm == "selective" else 1
                    integral = minimize_scalar(lambda real: point_score(phase * real), bounds=(0, 6),
                                               method="bounded", options={"xatol": 1e-13})
                    best = min(integral.fun, point_score(0), point_score(phase * 6))
                gaps.append(float(value - best))
            assert max(gaps) < 5e-10
            reduction = None
            if arm == "free_complex":
                before = q_out.imag.copy()
                auxiliary.stage(engine, .15, 5, 8.0)
                np.testing.assert_allclose(auxiliary.coordinate.imag, np.clip(before, 0, .9), atol=1e-14)
                auxiliary.stage(engine, 0, 5, 8.0)
                np.testing.assert_array_equal(auxiliary.coordinate.imag, 0)
                reduction = float(before.max())
            gradient_audits.append({
                "arm": arm,
                "independent_current_step_relative_error": independent_current_step_error,
                "objective_before_sample_update": obj_before,
                "objective_after_sample_update": obj_after,
                "maximum_point_readout_excess": max(gaps),
                "free_imag_taper_before": reduction,
            })
        result["cie_engine_one_step_checks"] = gradient_audits
        first_steps = []
        for dose in (0, .15, .60):
            dbim = DBIM(observed, 6., "selective")
            dbim.start(np.zeros_like(held))
            dbim.stage(stage_original, dose, 5, 8.)
            accepted = dbim.step()
            independently_reduced = relative_error(
                solve_current_system((1 + 1j * dose) * dbim.coordinate, operators)[0], observed
            ) ** 2
            first_steps.append({
                "gamma": dose,
                "accepted": accepted,
                "nonzero_coordinates_after": int(np.count_nonzero(dbim.coordinate)),
                "conditional_squared_misfit_after": independently_reduced,
                "original_squared_misfit_after": relative_error(
                    solve_current_system(dbim.coordinate, operators)[0], observed
                ) ** 2,
            })
            assert accepted == (dose == .60)
            assert (independently_reduced < 1) == accepted
        result["first_steps_from_zero_in_DUT"] = first_steps
        born = (operators[1][:, None, :] * operators[2].T[None, :, :]).reshape(observed.size, -1)
        original_real = np.vstack((born.real, born.imag))
        rotated = (1 + .60j) * born
        rotated_real = np.vstack((rotated.real, rotated.imag))
        original_spectrum = np.linalg.svd(original_real, compute_uv=False)
        loss_spectrum = np.linalg.svd(rotated_real, compute_uv=False)
        scaled_spectrum_error = relative_error(loss_spectrum, np.hypot(1, .60) * original_spectrum)
        assert scaled_spectrum_error < 1e-13
        spectrum_ratio = original_spectrum / original_spectrum[0]
        result["exact_vacuum_jacobian_rank"] = {
            "shape_real_phase_locked": list(original_real.shape),
            "shape_real_free_complex": [2 * observed.size, 2 * held.size],
            "scaled_singular_spectrum_relative_error": scaled_spectrum_error,
            "practical_original_real_rank_by_relative_threshold": {
                str(floor): int(np.count_nonzero(spectrum_ratio >= floor))
                for floor in (1e-2, 1e-4, 1e-6, 1e-9, 1e-12)
            },
        }
        result["cie_fixed_material_witness"] = {
            "source_index": 0,
            "beta": beta,
            "hard_phi": hard_phi,
            "soft_phi": soft_phi,
            "residual_tangent_norm": float(np.linalg.norm(residual)),
            "material_residual_tangent_fd_error": rel,
        }
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path(__file__).resolve().parents[1] / "tm_scattering_pathology_20261202")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-engine", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evidence = parent_vacuum(args.parent, args.output)
    (args.output / "parent_vacuum_review.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    if args.check_engine:
        values = compare_operators(args.parent)
        (args.output / "operator_review.json").write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
