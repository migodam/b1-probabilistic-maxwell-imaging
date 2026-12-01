"""Independent first-gate array verification against sealed acquisition files."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from oracle import close_feedback, disk_model, grid_centers, impedance_from_waves, offdiagonal, simultaneous


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results' / 'gate1'


def maximum_abs(array):
    return float(np.max(np.abs(array)))


def audit(directory):
    ledger = json.loads((directory / 'ledger.json').read_text())
    side, band = 32, 400
    n = 8
    with (np.load(directory / 'public_protocol.npz') as protocol,
          np.load(directory / 'scoring_truth.npz') as truth,
          np.load(directory / 'fits.npz') as fits,
          np.load(directory / 'blind_reads.npz') as observations):
        chain = protocol['chains']
        positions, gains = protocol['positions'], protocol['gain']
        gamma = protocol['calibrated']
        train, held = protocol['train'], protocol['held']
        active_train = protocol['active_train'] if 'active_train' in protocol else np.ones((len(train), len(chain)), bool)
        active_held = protocol['active_held'] if 'active_held' in protocol else np.ones((len(held), len(chain)), bool)
        identity = np.eye(n)
        observed = identity[:, chain]
        hidden = np.setdiff1d(np.arange(n), chain)
        common_sign = identity.copy()
        common_sign[hidden, hidden] = -1.
        chain_drive_train = observed * protocol['amp_virtual']
        chain_drive_held = observed * protocol['amp_held']
        train_joules = ledger['dwell_s'] * active_train.sum() * float(protocol['amp_virtual'])**2
        held_joules = ledger['dwell_s'] * active_held.sum() * float(protocol['amp_held'])**2
        side_grid = grid_centers(side)
        expected_angles = (np.arange(n) + .29) * 2 * np.pi / n
        expected_positions = 1.08 * np.column_stack((np.cos(expected_angles), np.sin(expected_angles)))
        empty_z = protocol['z_empty']
        cases = []
        tags = sorted(key.removesuffix('_s') for key in truth.files if key.endswith('_s'))
        for tag in tags:
            material, extra_series = truth[tag + '_chi'], truth[tag + '_series']
            active = np.flatnonzero(material)
            nominal = 8 + 2j * np.cos(np.arange(n))
            model = disk_model(material[active], side_grid[active], side, band, positions, gains, nominal + extra_series)
            full = simultaneous(model, np.zeros_like(identity), identity)
            s = full['b']
            z = impedance_from_waves(s)
            local_signal = np.linalg.norm(offdiagonal(z - empty_z))
            direct_error = maximum_abs(s * protocol['amp_direct'] - truth[tag + '_direct_clean'])
            output_replay = []
            for which, ids, drive, active_shots in (('virtual', train, chain_drive_train, active_train),
                                                     ('held', held, chain_drive_held, active_held)):
                clean = truth[f'{tag}_{which}_clean']
                for j, (index, selected) in enumerate(zip(ids, active_shots)):
                    wave = simultaneous(model, gamma[index], drive[:, selected])
                    output_replay.append({
                        'id': ledger['actions'][int(index)]['id'],
                        'wave_error_sqrt_W': maximum_abs(wave['b'][chain] - clean[j][:, selected]),
                        'energy_error_W': float(wave['energy_decomposition_max_abs_watts']),
                        'feedback_error_sqrt_W': float(wave['feedback_max_abs']),
                        'relative_state_residual': float(wave['joint_relative_residual']),
                    })

            fit_rows = {}
            for noise in ledger['receiver_noise_cases']:
                for arm in ('direct', 'virtual'):
                    s_fit = fits[f'{tag}_{noise}_{arm}']
                    alt = common_sign @ s_fit @ common_sign
                    z_fit = impedance_from_waves(s_fit)
                    active = np.zeros((len(gamma), len(chain)), bool)
                    active[train], active[held] = active_train, active_held
                    gauge_diff = np.array([maximum_abs(close_feedback(s_fit, g, observed[:, mask])[chain] -
                                                       close_feedback(alt, g, observed[:, mask])[chain])
                                           for g, mask in zip(gamma, active)])
                    held_prediction = np.array([close_feedback(s_fit, g, chain_drive_held * mask)[chain]
                                                for g, mask in zip(gamma[held], active_held)])
                    held_true = truth[tag + '_held_clean']
                    noise_index = list(ledger['receiver_noise_cases']).index(noise)
                    held_measured = observations[tag + '_held'][noise_index]
                    ordinary_held = np.array([ledger['actions'][int(index)]['type'] == 'held' for index in held])
                    fit_rows[f'{noise}_{arm}'] = {
                        'scattering_relative_error': float(np.linalg.norm(s_fit - s) / np.linalg.norm(s)),
                        'reaction_error_over_target_signal': float(np.linalg.norm(offdiagonal(z_fit - z)) / local_signal),
                        'common_sign_relative_held_wave_error_clean': float(np.linalg.norm(held_prediction - held_true) / np.linalg.norm(held_true)),
                        'original_six_held_wave_relative_error': float(np.linalg.norm((held_prediction - held_true)[ordinary_held]) /
                                                                      np.linalg.norm(held_true[ordinary_held])),
                        'common_sign_relative_held_wave_error_measured': float(np.linalg.norm(held_prediction - held_measured) / np.linalg.norm(held_measured)),
                        'training_gauge_max_abs_per_unit_source': float(max(gauge_diff[train])),
                        'held_gauge_max_abs_per_unit_source': float(max(gauge_diff[held])),
                        'unobserved_gauge_reaction_error_ohms': float(np.linalg.norm(offdiagonal(impedance_from_waves(alt) - z_fit))),
                    }
            cases.append({
                'condition': tag,
                'relative_s_error': float(np.linalg.norm(s - truth[tag + '_s']) / np.linalg.norm(s)),
                'direct_wave_max_error_sqrt_W': direct_error,
                'clean_target_offdiagonal_frobenius_ohms': float(local_signal),
                'maximum_replay_errors': {key: max(row[key] for row in output_replay) for key in output_replay[0] if key != 'id'},
                'fits': fit_rows,
            })

    qualification = {}
    for arm in ('direct', 'virtual'):
        grouped = {}
        for case in cases:
            row = case['fits'][f'calibrated_quiet_{arm}']
            passed = row['reaction_error_over_target_signal'] <= .20 and row['original_six_held_wave_relative_error'] <= .002
            grouped.setdefault(case['condition'].split('r')[0], []).append(bool(passed))
        qualification[arm] = {'pass_by_material': {key: all(group) for key, group in grouped.items()},
                              'both_repeats_pass_materials': sum(all(group) for group in grouped.values())}
    return {
        'instrument_positions_max_abs_delta': maximum_abs(positions - expected_positions),
        'load_common_sign_commutator_max_abs': maximum_abs(common_sign @ gamma - gamma @ common_sign),
        'train_loads': len(train),
        'held_loads': len(held),
        'train_shots': int(active_train.sum()),
        'held_shots': int(active_held.sum()),
        'train_total_incident_J': float(train_joules),
        'holdout_total_incident_J': float(held_joules),
        'independent_materials': len({tag.split('r')[0] for tag in tags}),
        'cases': cases,
        'quiet_frozen_engineering_score': qualification,
    }


def audit_calibration(directory):
    ledger = json.loads((directory / 'calibration_ledger.json').read_text())
    pool = json.loads((directory / 'calibration_scores.json').read_text())['pooled']
    scores = []
    wave_error, power_error, energy_error = 0., 0., 0.
    with (np.load(directory / 'public_protocol.npz') as protocol,
          np.load(directory / 'scoring_truth.npz') as truth,
          np.load(directory / 'calibration_offline_factors.npz') as factors,
          np.load(directory / 'calibration_blind_reads.npz') as measurements,
          np.load(directory / 'calibration_fits.npz') as estimates):
        identity = np.eye(8)
        chain = protocol['chains']
        conditions = (
            ('direct', np.arange(8), protocol['amp_direct'], np.zeros((1, 8, 8)), np.ones((1, 8), bool)),
            ('train', chain, protocol['amp_virtual'], protocol['calibrated'][protocol['train']], protocol['active_train']),
            ('held', chain, protocol['amp_held'], protocol['calibrated'][protocol['held']], protocol['active_held']),
        )
        for tag in ledger['conditions']:
            material, extras = truth[tag + '_chi'], truth[tag + '_series']
            ids = np.flatnonzero(material)
            ohmic = 8 + 2j * np.cos(np.arange(8)) + extras
            model = disk_model(material[ids], grid_centers(32)[ids], 32, 400, protocol['positions'], protocol['gain'], ohmic)
            z_true = impedance_from_waves(truth[tag + '_s'])
            marker = np.linalg.norm(offdiagonal(z_true - protocol['z_empty']))
            for j, by_arm in enumerate(ledger['conditions'][tag]):
                for key, port, source_scale, gammas, active in conditions:
                    prefix = f'{tag}_k{j}_{key}'
                    rx, tx = factors[prefix + '_rx'][port], factors[prefix + '_tx'][port]
                    launched = identity[:, port] * tx * source_scale * np.sqrt(active.sum() / np.sum(active * abs(tx)**2))
                    launched_energy = 0.
                    for i, (gamma, selected) in enumerate(zip(gammas, active)):
                        actual = launched[:, selected]
                        amplitude = simultaneous(model, gamma, actual)
                        expected = measurements[prefix + '_calibration_only'][i][:, selected]
                        wave_error = max(wave_error, maximum_abs(rx[:, None] * amplitude['b'][port] - expected))
                        power_error = max(power_error, float(amplitude['energy_decomposition_max_abs_watts']))
                        launched_energy += np.linalg.norm(actual)**2 * 0.001
                    energy_error = max(energy_error, abs(launched_energy - by_arm[key]['incident_energy_J']))
                for kind in ('calibration_only', 'combined'):
                    for arm in ('direct', 'virtual'):
                        z_fit = impedance_from_waves(estimates[f'{tag}_k{j}_{kind}_{arm}'])
                        scores.append((j, kind, arm, np.linalg.norm(offdiagonal(z_fit - z_true)) / marker))

    by_condition = []
    for row in pool:
        key = (row['level'], row['mode'], row['arm'])
        ratios = np.array([value for j, kind, arm, value in scores if (j, kind, arm) == key])
        by_condition.append({'level': key[0], 'kind': key[1], 'arm': key[2],
                             'median_target_error_ratio': float(np.median(ratios)),
                             'max_target_error_ratio': float(max(ratios)),
                             'source_median_difference': float(np.median(ratios) - row['median_target_error_ratio'])})
    return {'maximum_systematics_wave_replay_delta_sqrt_W': wave_error,
            'maximum_systematics_power_balance_error_W': power_error,
            'maximum_systematics_energy_ledger_error_J': energy_error,
            'independent_score': by_condition}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--output', type=Path, default=HERE / 'gate1_audit.json')
    args = parser.parse_args()
    with threadpool_limits(1):
        result = audit(args.results)
        if (args.results / 'calibration_ledger.json').exists():
            result['residual_gain_phase_audit'] = audit_calibration(args.results)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
