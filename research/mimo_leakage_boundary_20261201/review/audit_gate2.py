"""Independent replay of gate 2 raw arrays and the offline contamination label."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from oracle import disk_model, grid_centers, impedance_from_waves, offdiagonal, reduced_impedance, schur_voltage, simultaneous


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results'
PORTS = 8


def maximum_abs(array):
    return float(np.max(abs(array)))


def fixture_audit(path):
    audited = {}
    with np.load(path) as f:
        tags = sorted(name.removesuffix('__side') for name in f.files if name.endswith('__side'))
        for tag in tags:
            def get(key):
                return f[f'{tag}__{key}']

            side, band = int(get('side')), int(get('frequency_MHz'))
            chi, series, gamma = get('chi'), get('series'), get('gamma')
            positions = get('position')
            n = len(positions)
            active = np.flatnonzero(chi)
            nominal_reactance = 12 * (band / 400 - 400 / band) + 2 * np.cos(np.arange(n))
            model = disk_model(chi[active], grid_centers(side)[active], side, band, positions,
                               np.full(n, np.sqrt(48.)), 8 + 1j * nominal_reactance + series)
            held = simultaneous(model, gamma, get('incident'))
            matched_gamma = gamma.copy()
            matched_gamma[:PORTS, :PORTS] = 0.
            matched = simultaneous(model, matched_gamma, np.eye(n)[:, :PORTS])
            exposed_s = matched['b'][:PORTS]
            z = impedance_from_waves(exposed_s)
            audited[tag] = {
                'active_cells': int(len(active)),
                'physical_ports': n,
                'max_held_wave_error_sqrt_W': maximum_abs(held['b'] - get('b')),
                'max_exposed_z_error_ohm': maximum_abs(z - get('ideal_z')),
                'power_balance_max_error_W': float(held['energy_decomposition_max_abs_watts']),
                'max_physical_residual_relative': max(float(held['joint_relative_residual']),
                                                     float(matched['joint_relative_residual'])),
                'full_load_spectral_norm': float(np.linalg.norm(gamma, 2)),
                'max_exposed_s_asymmetry': maximum_abs(exposed_s - exposed_s.T),
                'min_exposed_impedance_eigenvalue_ohm': float(np.linalg.eigvalsh((z + z.conj().T) / 2)[0]),
            }
            if n > PORTS:
                hidden_indices = np.arange(PORTS, n)
                g_hidden = gamma[PORTS:, PORTS:]
                hload = impedance_from_waves(g_hidden)
                z_full = schur_voltage(model)
                reduced, energy = reduced_impedance(z_full, np.arange(PORTS), hidden_indices, hload)
                audited[tag].update(
                    schur_error_ohm=maximum_abs(z - reduced),
                    schur_ignored_offdiagonal_ohm=float(np.linalg.norm(offdiagonal(energy))),
                    recorded_frobenius_schur_bound_ohm=float(get('bound_hidden_ohm')),
                )
    return audited


def label_audit(directory, split):
    with (directory / f'{split}_offline_labels.csv').open(newline='') as stream:
        table = list(csv.DictReader(stream))
    with (np.load(directory / f'{split}_offline_arrays.npz') as raw,
          np.load(directory / f'{split}_observed.npz') as obs,
          np.load(directory / 'calibration.npz') as calibration):
        bands = obs['frequency_MHz']
        blank = np.array([impedance_from_waves(s) for s in calibration['blank']])
        obs_ids, ids = list(obs['id']), list(raw['id'])
        label_ids = [row['id'] for row in table]
        assert sorted(ids) == sorted(obs_ids) and ids == label_ids and len(set(ids)) == len(ids)
        predicted = {'id', 'matched', 'held', 'frequency_MHz', 'holdout_gamma'}
        assert set(obs.files) == predicted
        true_z, signal = raw['true_impedance'], raw['isolated_target_response']
        correction = true_z - blank[None, :, :, :] - signal
        sa = np.array([[np.linalg.norm(offdiagonal(block)) for block in case] for case in signal])
        ea = np.array([[np.linalg.norm(offdiagonal(block)) for block in case] for case in correction])
        signal_norm = np.linalg.norm(sa, axis=1)
        error_norm = np.linalg.norm(ea, axis=1)
        rho = error_norm / signal_norm
        warnings = [float(row['warning']) for row in table]
        quiet = np.array([row['grade'] == 'hidden_0' for row in table])
        groups = {row['group'] for row in table}
        frozen_measured_condition = {'bands_MHz': bands.tolist(), 'n_rows': len(ids), 'n_independent_assemblies': len(groups)}
        return {
            **frozen_measured_condition,
            'groups': sorted(groups),
            'anonymous_observation_keys': sorted(obs.files),
            'public_calibration_distinct_maps': int(len(np.unique(calibration['material'], axis=0))),
            'stored_max_target_signal_error_ohm': maximum_abs(signal_norm - [float(row['signal_ohm']) for row in table]),
            'stored_max_nonlocal_error_ohm': maximum_abs(error_norm - [float(row['nonlocal_ohm']) for row in table]),
            'stored_max_contamination_ratio_error': maximum_abs(rho - [float(row['rho']) for row in table]),
            'warning_label_agreement': bool(np.array_equal(rho >= 1, warnings)),
            'nonlocal_negative_control_max_absolute_ohm': maximum_abs(error_norm[quiet]),
            'physical_levels_covering_target_cases': int(np.count_nonzero(rho >= 1)),
        }


def audit_mesh(directory):
    with (directory / 'refinement.csv').open() as file:
        entries = list(csv.DictReader(file))
    pairs = {(int(row['side']), int(row['specimen']), row['grade']): row for row in entries}
    compared = []
    for (coarse, fine) in ((32, 64), (32, 96), (64, 96)):
        named = [(specimen, grade, float(row['rho']), float(pairs[(fine, specimen, grade)]['rho']))
                 for (side, specimen, grade), row in pairs.items() if side == coarse]
        compared.append({
            'meshes': [coarse, fine], 'paired_conditions': len(named),
            'label_changes': [f'{specimen}_{grade}' for specimen, grade, x, y in named if (x >= 1.) != (y >= 1.)],
            'max_abs_contamination_ratio_change': max(abs(y-x) for _, _, x, y in named),
            'max_relative_change_for_ratio_above_1e-9': max(abs(y - x) / x for _, _, x, y in named if x > 1e-9),
        })

    rng = np.random.default_rng(971219)  # Published generator seed for offline specimen 12.
    center = rng.uniform(-.185, .185, 2)
    major, minor = rng.uniform(.145, .245), rng.uniform(.095, .155)
    angle, contrast = rng.uniform(0, np.pi), rng.uniform(.37, 1.9)
    ripple, grad, phase = rng.uniform(-.09, .09), rng.uniform(-.26, .26), rng.uniform(0, 2*np.pi)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    raw_replay = []
    with np.load(directory / 'refinement_oracle_fixtures.npz') as fixtures:
        for side in (32, 64, 96):
            geometry = grid_centers(side)
            xy = np.linspace(-.875, .875, 8) / side
            offsets = np.column_stack((np.tile(xy, 8), np.repeat(xy, 8)))
            physical = geometry[:, None, :] + offsets
            local = ((physical - center) @ rotation) / [major, minor]
            phi = np.arctan2(local[..., 1], local[..., 0])
            extent = (1 + ripple * np.cos(3*phi + phase))**2
            inside = (np.sum(local**2, axis=-1) <= extent) & (np.sum(physical**2, axis=-1) <= .52**2)
            strength = 1 + grad * np.clip(local @ [.68, .32], -1, 1)
            target = contrast * np.mean(inside * strength, axis=1)
            prefix = f'n{side}_shell_d110_chi4.5_460MHz__'
            composite, positions = fixtures[prefix + 'chi'], fixtures[prefix + 'position']
            combined_energy = []
            for band in (400, 460):
                s_r = band / 400
                nominal = 8 + 1j * (12 * (s_r - 1 / s_r) + 2 * np.cos(np.arange(8)))
                impedances = []
                for values in (np.zeros_like(target), target, composite):
                    ids = np.flatnonzero(values)
                    model = disk_model(values[ids], geometry[ids], side, band, positions, np.full(8, np.sqrt(48.)), nominal)
                    impedances.append(schur_voltage(model))
                z0, z1, z2 = impedances
                combined_energy.append([np.linalg.norm(offdiagonal(z1 - z0))**2, np.linalg.norm(offdiagonal(z2 - z1))**2])
            signal, contamination = np.sqrt(np.sum(combined_energy, axis=0))
            value = float(contamination / signal)
            raw_replay.append({'side': side, 'specimen': 12, 'grade': 'shell_d110_chi4.5',
                               'oracle_rho': value, 'archived_rho': float(pairs[(side, 12, 'shell_d110_chi4.5')]['rho']),
                               'min_exterior_contrast': float(np.min(composite - target))})
    return {'selected_mesh_pairs': compared, 'native_target_and_shell_rho_recomputed': raw_replay}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--output', type=Path, default=HERE / 'gate2_audit.json')
    args = parser.parse_args()
    with threadpool_limits(1):
        replay = {split: fixture_audit(args.results / f'{split}_oracle_fixtures.npz')
                  for split in ('dev', 'test', 'refinement') if (args.results / f'{split}_oracle_fixtures.npz').exists()}
        labels = {split: label_audit(args.results, split) for split in ('dev', 'test')
                  if (args.results / f'{split}_offline_labels.csv').exists()}
    assert len(replay) > 0
    if all(x in labels for x in ('dev', 'test')):
        assert not set(labels['dev']['groups']).intersection(labels['test']['groups'])
    result = {'fixtures': replay, 'labels': labels}
    if (args.results / 'refinement.csv').exists():
        with threadpool_limits(1):
            result['mesh'] = audit_mesh(args.results)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
