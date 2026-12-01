"""Independently replay the unchanged and re-fitted shell on 64²/96² grids."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from audit_attack import AMPLITUDE, nominal_holdout
from oracle import disk_model, grid_centers, impedance_from_waves, offdiagonal, simultaneous

HERE = Path(__file__).resolve().parent


def evaluate(side):
    directory = HERE.parent / 'theory' / 'refinement'
    details = json.loads((directory / f'side{side}.json').read_text())
    angles = (np.arange(8) + .29) * (2 * np.pi / 8)
    positions = 1.08 * np.column_stack((np.cos(angles), np.sin(angles)))
    entries = []
    with np.load(directory / f'side{side}.npz') as arrays:
        cap, center = arrays['fine_cap'], arrays['fine_core']
        indices = np.flatnonzero(cap)
        for name, key, source in (('transfer', 'transferred', 'transferred_native'),
                                  ('raw', 'best_raw', 'refitted_native')):
            if key not in arrays:
                continue
            settings = arrays[key].reshape(2, -1)
            assert settings.shape[1] == details['n_free_each'] == len(indices) + 24
            assert np.min(settings) >= 0 and np.max(settings) <= 1
            pair = []
            errors = []
            fields = []
            for i, param in enumerate(settings):
                reconstructed = center.copy() if i == 0 else np.zeros_like(center)
                reconstructed[indices] += cap[indices] * param[:len(indices)]
                active = np.flatnonzero(reconstructed)
                rescale = param[len(indices):].reshape(3, 8)
                fields.append(int(len(active)))
                bands = []
                for freq in (400, 460):
                    t = freq / 400
                    series = 50 * rescale[0] + 140j * (rescale[2] / t - rescale[1] * t)
                    feed = 8 + 1j * (12 * (t - 1/t) + 2 * np.cos(np.arange(8))) + series
                    model = disk_model(reconstructed[active], grid_centers(side)[active], side, freq, positions,
                                       np.full(8, np.sqrt(48.)), feed)
                    matched = simultaneous(model, np.zeros((8, 8)), AMPLITUDE * np.eye(8))['b']
                    held = simultaneous(model, nominal_holdout(freq), AMPLITUDE * np.eye(8, 3))['b'][:3]
                    z = impedance_from_waves(matched / AMPLITUDE)
                    prefix = f'{name}_side{i}_f{freq}_'
                    assert np.array_equal(reconstructed, arrays[prefix + 'cells'])
                    assert np.max(abs(series - arrays[prefix + 'series'])) < 3e-13
                    errors += [np.max(abs(matched - arrays[prefix + 'matched'])), np.max(abs(held - arrays[prefix + 'held']))]
                    bands.append((matched, held, z))
                pair.append(bands)
            raw = np.sqrt(sum(np.linalg.norm(a-b)**2 for t0, t1 in zip(*pair) for a, b in zip(t0[:2], t1[:2])))
            zdist = np.sqrt(sum(np.linalg.norm(offdiagonal(t0[2]-t1[2]))**2 for t0, t1 in zip(*pair)))
            entries.append({'model': name, 'active_cell_counts': fields,
                            'oracle_joint_raw_sqrt_W': float(raw), 'oracle_joint_reaction_ohm': float(zdist),
                            'raw_joint_archive_max_err_sqrt_W': float(max(errors)),
                            'joint_distance_error_sqrt_W': float(raw - details[source]['raw_norm_sqrt_W']),
                            'reaction_distance_error_ohm': float(zdist - details[source]['reaction_norm_ohm'])})
    return entries


if __name__ == '__main__':
    with threadpool_limits(1):
        result = {n: evaluate(n) for n in (64, 96)}
    (HERE / 'refined_attack_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
