"""Reproduce an archived 25-port Maxwell circuit and check feedback controls."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from oracle import (
    close_feedback, disk_model, grid_centers, impedance_from_waves, offdiagonal,
    reduced_impedance, schur_voltage, simultaneous,
)


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PORTS = ROOT / 'research/z_alg_optical_inertia/blind_uq_mimo_theory/ports/public/operators'
HISTORY = ROOT / 'research/mimo_material_compensation/environment'


def absolute(a, b):
    return float(np.max(abs(a - b)))


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def archive_replay(side, band):
    with np.load(HISTORY / f'adversary_{side}.npz') as history:
        material = history['material_plus']
        archived_scattering = history[f'plus{band}']
        archived_impedance = history['augmented_empty_Z'] if band == 400 else None
    filename = f'n{side}_f400_a08.npz' if band == 400 else f'n{side}_f{band}_a08_c048.npz'
    with np.load(PORTS / filename) as instrument:
        positions = np.vstack((instrument['positions'], [.12, 1.12]))
        gains = np.r_[instrument['gain'], np.sqrt(48)]
        nominal_reactance = 12 * (band / 400 - 400 / band) + 2 * np.cos(np.arange(len(gains) - 1))
        series = np.r_[8 + 1j * nominal_reactance, 8]
        active = np.flatnonzero(material)
        model = disk_model(material[active], grid_centers(side)[active], side, band, positions, gains, series)
        pulse_relative = relative(model.pulse, instrument['pulse'])

    n = len(gains)
    scattering_result = simultaneous(model, np.zeros((n, n)), np.eye(n))
    scattering = scattering_result['b']
    impedance = impedance_from_waves(scattering)
    undriven = n - 1
    incident = np.eye(n)[:, :16] / 4
    states = []
    for gamma_value in (0., -1., 1., 0.7j, 0.93 * np.exp(-0.73j)):
        gamma = np.zeros((n, n), complex)
        gamma[undriven, undriven] = gamma_value
        direct = simultaneous(model, gamma, incident)
        loaded = close_feedback(scattering, gamma, incident)
        states.append({
            'gamma': [float(np.real(gamma_value)), float(np.imag(gamma_value))],
            'feedback_vs_joint_max_abs_sqrt_watts': absolute(direct['b'], loaded),
            'joint_relative_residual': float(direct['joint_relative_residual']),
            'energy_decomposition_max_abs_watts': float(direct['energy_decomposition_max_abs_watts']),
            'feedback_max_abs_sqrt_watts': float(direct['feedback_max_abs']),
            'net_max_load_energy_residual_watts': float(np.max(abs(
                (abs(incident[:16])**2 - abs(direct['b'][:16])**2).sum(axis=0)
                - direct['antenna_watts'] - (abs(direct['b'][16:])**2 - abs(direct['a'][16:])**2).sum(axis=0)
            ))),
        })

    observed = np.arange(n - 1)
    gamma = np.zeros((n, n))
    received = simultaneous(model, gamma, np.eye(n)[:, :n - 1])['b'][observed]
    reduced, self_energy = reduced_impedance(impedance, observed, np.array([n - 1]), np.array([[50.]]))
    result = {
        'archived_observation_parent': f'bmtm26_n{side}_c01_f{band}_a08_c48',
        'archived_pressure_pair_material_file': f'adversary_{side}.npz',
        'frequency_MHz': band, 'grid_side': side, 'active_material_cells': len(active), 'ports': n,
        'pulse_relative': pulse_relative,
        'archived_empty_z_relative': relative(model.empty_impedance, archived_impedance) if archived_impedance is not None else None,
        'archived_s_relative': relative(scattering, archived_scattering),
        'wave_impedance_vs_current_schur_relative': relative(impedance, schur_voltage(model)),
        'scattering_reciprocity_relative': relative(scattering, scattering.T),
        'scattering_spectral_norm': float(np.linalg.norm(scattering, 2)),
        'impedance_passivity_min_ohms': float(np.linalg.eigvalsh((impedance + impedance.conj().T) / 2)[0]),
        'dirichlet_load_hidden_reduction_relative': relative(impedance_from_waves(received), reduced),
        'dirichlet_load_hidden_offdiagonal_self_energy_frobenius_ohms': float(np.linalg.norm(offdiagonal(self_energy))),
        'load_states': states,
    }
    return result


def interface_controls():
    side, band, n = 32, 400, 8
    centers = grid_centers(side)
    target = np.linalg.norm(centers - [.10, -.12], axis=1) < .36
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    port_xy = 1.08 * np.column_stack((np.cos(angles), np.sin(angles)))
    gains = np.full(n, np.sqrt(48.))
    series = 8 + 2j * np.cos(np.arange(n))
    rng = np.random.default_rng(20404)
    change = rng.uniform(0, 40, n) + 1j * rng.uniform(-60, 60, n)
    model = disk_model(np.full(target.sum(), 3.0 + 0.1j), centers[target], side, band, port_xy, gains, series)
    drift = disk_model(model.material, centers[target], side, band, port_xy, gains, series + change)
    gamma0 = np.zeros((n, n))
    s0 = simultaneous(model, gamma0, np.eye(n))['b']
    s1 = simultaneous(drift, gamma0, np.eye(n))['b']
    z0 = impedance_from_waves(s0)
    z1 = impedance_from_waves(s1)
    sign = np.eye(n)
    sign[2, 2] = -1.
    gauged = sign @ s1 @ sign
    incident = np.eye(n)[:, [0, 1]] / np.sqrt(2)
    observed = np.array([4, 5])
    diagonal = np.diag([0, 0, -1, .6j, 0, 0, 1, -.41j])
    coupled = diagonal.copy()
    coupled[2, 2] = coupled[3, 3] = 0
    coupled[2, 3] = coupled[3, 2] = .7j
    direct = simultaneous(drift, coupled, incident)
    common_sign = np.diag([1, 1, -1, -1, 1, 1, -1, -1])
    common_gauge = common_sign @ s1 @ common_sign
    anchored = coupled.copy()
    anchored[2, 4] = anchored[4, 2] = .3 * np.exp(.2j)
    augmented_positions = np.vstack((port_xy, [.61, .65]))
    hidden = disk_model(model.material, centers[target], side, band, augmented_positions,
                        np.r_[gains, np.sqrt(48.)], np.r_[series, 8. + 25j])
    hidden_z = schur_voltage(hidden)
    hidden_terminated, self_energy = reduced_impedance(hidden_z, np.arange(n), np.array([n]), np.array([[50.]]))
    return {
        'unloaded_local_diagonal_drift_max_abs_ohms': absolute(z1 - z0, np.diag(change)),
        'unloaded_local_offdiagonal_drift_frobenius_ohms': float(np.linalg.norm(offdiagonal(z1 - z0))),
        'hidden_switch_offdiagonal_frobenius_ohms': float(np.linalg.norm(offdiagonal(hidden_terminated - z0))),
        'hidden_schur_explains_drift_max_abs_ohms': absolute(hidden_terminated - z0, -self_energy),
        'coupled_passive_load_spectral_norm': float(np.linalg.norm(coupled, 2)),
        'coupled_feedback_vs_joint_max_abs_sqrt_watts': absolute(direct['b'], close_feedback(s1, coupled, incident)),
        'coupled_energy_decomposition_max_abs_watts': float(direct['energy_decomposition_max_abs_watts']),
        'material_absorption_minimum_watts': float(min(direct['material_absorption_watts'])),
        'diagonal_load_fixed_observation_gauge_max_abs_sqrt_watts': absolute(
            close_feedback(s1, diagonal, incident)[observed], close_feedback(gauged, diagonal, incident)[observed]),
        'coupled_load_fixed_observation_gauge_max_abs_sqrt_watts': absolute(
            close_feedback(s1, coupled, incident)[observed], close_feedback(gauged, coupled, incident)[observed]),
        'coupled_load_transformed_gauge_max_abs_sqrt_watts': absolute(
            close_feedback(s1, coupled, incident)[observed], close_feedback(gauged, sign @ coupled @ sign, incident)[observed]),
        'hidden_only_coupling_common_sign_gauge_max_abs_sqrt_watts': absolute(
            close_feedback(s1, coupled, incident)[observed], close_feedback(common_gauge, coupled, incident)[observed]),
        'observed_hidden_anchor_common_sign_gauge_max_abs_sqrt_watts': absolute(
            close_feedback(s1, anchored, incident)[observed], close_feedback(common_gauge, anchored, incident)[observed]),
        'observed_hidden_anchor_load_spectral_norm': float(np.linalg.norm(anchored, 2)),
        'gauge_reaction_offdiagonal_change_frobenius_ohms': float(np.linalg.norm(offdiagonal(impedance_from_waves(gauged) - z1))),
    }


def four_dipole_control():
    """Sec. 10.5, independently using impedance Schur and power waves."""
    points = np.array([[-.2, 0], [.2, 0], [0, 0], [.05, .13]])
    distance = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    np.fill_diagonal(distance, 1.)
    k = 2 * np.pi
    kr = k * distance
    green = (kr**2 + 1j * kr - 1) * np.exp(1j * kr) / (4 * np.pi * distance**3)
    np.fill_diagonal(green, 0)
    radiation = k**3 / (6 * np.pi)
    q = np.diag(np.array([10., 25., 20., 18.]) - 1j * (radiation + np.array([8., 8., 5., 10.]))) - green
    c = q[:2, 2:]
    hidden = q[2:, 2:].copy()
    sigma = (c @ np.linalg.solve(hidden, c.T))[0, 1]
    hidden[0, 0] += 2.
    # The cross-product c[0] @ adj(hidden) @ c[1] and det(hidden)
    # are affine in hidden[1,1], so their ratio constraint is linear there.
    hidden[1, 1] = 0.
    def affine(z):
        h = hidden.copy()
        h[1, 1] = z
        adjugate = np.array([[h[1, 1], -h[0, 1]], [-h[1, 0], h[0, 0]]])
        return c[0] @ adjugate @ c[1] - sigma * (h[0, 0] * h[1, 1] - h[0, 1] * h[1, 0])

    hidden[1, 1] = -affine(0.) / (affine(1.) - affine(0.))
    q_alt = q.copy()
    q_alt[2:, 2:] = hidden
    diagonal_delta = np.diag(c @ (np.linalg.solve(hidden, c.T) - np.linalg.solve(q[2:, 2:], c.T)))
    q_alt[:2, :2] += np.diag(diagonal_delta)
    zero_load = np.zeros((2, 2))
    obs, hid = np.array([0, 1]), np.array([2, 3])
    z, _ = reduced_impedance(1j * q, obs, hid, zero_load)
    z_alt, _ = reduced_impedance(1j * q_alt, obs, hid, zero_load)
    waves = lambda matrix: np.eye(2) - 100 * np.linalg.solve(matrix + 50 * np.eye(2), np.eye(2))
    s, s_alt = waves(z), waves(z_alt)
    max_error = 0.
    rng = np.random.default_rng(103148)
    for _ in range(24):
        full_load = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        full_load += full_load.T.copy()
        full_load *= rng.uniform(0, 1) / np.linalg.norm(full_load, 2)
        error = absolute(close_feedback(s, full_load, np.eye(2)), close_feedback(s_alt, full_load, np.eye(2)))
        max_error = max(max_error, error)
    return {
        'target_polarizability_relative_change': relative(1 / q_alt[2, 2], 1 / q[2, 2]),
        'both_state_local_passivity_margin_min': float(min(
            np.min(-np.diag(a).imag - radiation) for a in (q, q_alt))),
        'both_state_network_impedance_passivity_min_eigenvalue': float(min(
            np.linalg.eigvalsh((1j * a - 1j * a.conj().T) / 2)[0] for a in (q, q_alt))),
        'reduced_impedance_relative_difference': relative(z_alt, z),
        'open_interface_s_relative_difference': relative(s_alt, s),
        'twenty_four_known_coupled_loads_max_abs_sqrt_watts_per_unit_shot': max_error,
    }


if __name__ == '__main__':
    with threadpool_limits(1):
        result = {'historical_audit': [archive_replay(side, band) for side in (32, 96) for band in (400, 460)],
                  'independent_interface_controls': interface_controls(),
                  'four_dipole_control': four_dipole_control()}
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    (HERE / 'oracle_results.json').write_text(rendered)
    print(rendered, end='')
