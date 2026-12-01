"""Check two-band 3-chain transfer scores and finite-difference IF covariance."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from oracle import close_feedback, impedance_from_waves, offdiagonal

HERE = Path(__file__).resolve().parent
DIRECTORY = HERE.parent / 'results' / 'gate2_virtual'


def numerical_covariance(s, g, available, sigma, launched, chains=(0, 1, 2)):
    i, j = np.triu_indices(len(s))
    r, c = np.triu_indices(3)
    open_drive = np.eye(len(s))[:, chains]

    def read(matrix):
        blocks = np.stack([close_feedback(matrix, gamma, open_drive)[list(chains)] for gamma in g])
        return blocks[:, r, c][available[:, c]]

    h = 2e-6
    physical, receiver = [], []
    for row, col in zip(i, j):
        update = np.zeros_like(s)
        update[row, col] = update[col, row] = h
        up, down = s + update, s - update
        dz = (impedance_from_waves(up) - impedance_from_waves(down)) / (2 * h)
        physical.append(offdiagonal(dz).ravel())
        receiver.append((read(up) - read(down)) / (2 * h))
    dz, jac = np.array(physical).T, np.array(receiver).T
    sv = np.linalg.svd(jac, compute_uv=False)
    return (float(np.sqrt(2) * sigma / launched * np.linalg.norm(dz @ np.linalg.pinv(jac))), float(min(sv)))


def run():
    score_path = DIRECTORY / 'scores.json'
    score = json.loads(score_path.read_text())['rows']
    covariance = json.loads((DIRECTORY / 'thermal_covariance.json').read_text())['rows']
    error, selected = [], []
    medians = {'direct': {}, 'virtual': {}}
    with (np.load(DIRECTORY / 'fits.npz') as fits, np.load(DIRECTORY / 'scoring_arrays.npz') as target,
          np.load(DIRECTORY / 'waves.npz') as waves, np.load(DIRECTORY / 'public_protocol.npz') as public):
        for row in score:
            name, band = row['id'], row['frequency_MHz']
            marker = np.linalg.norm(target[f'{name}_signal'])
            true = impedance_from_waves(waves[f'{name}_direct_ideal'][0] / public[f'{band}_direct_amp'])
            for arm in row['fits']:
                method, mode = arm['arm'], arm['mode']
                key = f'{name}_{mode}_{method}'
                estimate = fits[key]
                residual = np.linalg.norm(offdiagonal(impedance_from_waves(estimate) - true)) / marker
                medians[method].setdefault(mode, []).append(float(residual))
                h = public[f'{band}_held_g'][0]
                predicted = close_feedback(estimate, h, np.eye(8)[:, :3])[:3] * public[f'{band}_held_amp']
                actual = waves[f'{name}_held_ideal'][0]
                held = np.linalg.norm(predicted - actual) / np.linalg.norm(actual)
                error.append([abs(residual - arm['target_normalized_reconstruction']),
                              abs(held - arm['held_clean']['relative_complex_L2'])])
                if (row['specimen'] == 12 and row['grade'] in ('hidden_0', 'shell_d110_chi2') and
                        method == 'virtual' and mode != 'ideal'):
                    g = public[f'{band}_virtual_g']
                    mask = public[f'{band}_virtual_mask']
                    sigma = 2e-7 if mode == 'quiet' else 1.2e-6
                    rms, singular = numerical_covariance(estimate, g, mask, sigma, public[f'{band}_virtual_amp'])
                    source = covariance[key]
                    selected.append({'frequency_MHz': band, 'specimen': row['specimen'], 'grade': row['grade'],
                                     'mode': mode, 'IF_RMS_ohm_fd': rms, 'normalized_IF_RMS_fd': float(rms / marker),
                                     'relative_IF_RMS_error': abs(rms / source['rms_ohm'] - 1),
                                     'minimum_jacobian_svd_fd': singular,
                                     'relative_svd_min_error': abs(singular / source['min_jacobian_sv'] - 1)})
    return {'max_scoring_discrepancy': np.max(error, axis=0).tolist(),
            'median_target_normalized_reconstruction_error': {method: {mode: np.median(v) for mode, v in m.items()}
                                                               for method, m in medians.items()},
            'finite_difference_IF_covariance': selected}


def audit_spread():
    spread = DIRECTORY.with_name('gate2_virtual_spread')
    acquisition = json.loads((spread / 'acquisition.json').read_text())
    source = json.loads((spread / 'scores.json').read_text())
    errors, tolerance = {}, []
    with (np.load(spread / 'fits.npz') as fits, np.load(spread / 'public_protocol.npz') as protocol,
          np.load(DIRECTORY / 'waves.npz') as waves, np.load(DIRECTORY / 'public_protocol.npz') as baseline):
        for row in source['details']:
            tag, band = row['id'], row['frequency_MHz']
            empty = waves[f'{tag}_direct_ideal'][0] / baseline[f'{band}_direct_amp']
            z = impedance_from_waves(empty)
            for method in ('spread_equal', 'spread_100x'):
                s = fits[f'{tag}_{method}']
                ratio = float(np.linalg.norm(offdiagonal(impedance_from_waves(s) - z)) / row['target_norm_ohm'])
                ref = row['assessments'][method]
                errors.setdefault(method, []).append(ratio)
                if row['grade'] == 'hidden_0' and row['specimen'] == 12:
                    rms, _ = numerical_covariance(s, protocol[f'{band}_gamma'], protocol[f'{band}_active'],
                                                  acquisition['thermal_sigma_per_component_sqrtW'],
                                                  protocol[f'{band}_{method}_amp'], tuple(acquisition['chains']))
                    tolerance.append(abs(rms / ref['thermal_rms_ohm'] - 1))
    return {'two_case_covariance_finite_difference_max_relative_delta': max(tolerance),
            'arms': {method: {'median': np.median(values), 'passing_of_12': int(sum(x <= .2 for x in values)),
                              'actual_min_incident_J': min(item['incident_J'] for k, item in acquisition['ledger'].items()
                                                           if k.endswith(method)),
                              'actual_max_incident_J': max(item['incident_J'] for k, item in acquisition['ledger'].items()
                                                           if k.endswith(method))}
                     for method, values in errors.items()}}


if __name__ == '__main__':
    with threadpool_limits(1):
        result = run()
        if DIRECTORY.with_name('gate2_virtual_spread').exists():
            result['spread_arm_replay'] = audit_spread()
    (HERE / 'transfer_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
