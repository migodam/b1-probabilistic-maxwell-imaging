"""Verify matched-time, receiver-draw and legal-file invariants on saved RF data."""

import json
import os
for _variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'

import sys
sys.dont_write_bytecode = True

import numpy as np

from rf_acquire import archive
from rf_models import TIME_BUDGET_SECONDS
from rf_observation import ACTIVE, DEFAULT_DIRECTORY, METHODS, REGIMES, TE_CASES, VECTOR_CASES, upper


def verify(directory, cases=TE_CASES + VECTOR_CASES):
    completeness, records, failures = [], [], []
    timing_error = paired_error = reciprocity_error = 0.
    all_sigma = []
    for case in cases:
        directions = {}
        for condition in REGIMES:
            path = directory / 'legal' / f'{case}__{condition}.npz'
            legal = archive(path)
            truth = archive(directory / 'sealed' / path.name)
            hidden_tags = ('truth', 'holdout', 'target_chart', 'z_reference', 'clean', 'actual_loads')
            if any(tag in key for tag in hidden_tags for key in legal):
                raise AssertionError(f'Private RF array was serialized in {path.name}.')
            assert str(legal['case']) == case and str(legal['regime']) == condition
            report = json.loads(str(legal['metadata']))
            if 'reference' in report or 'box' in report:
                raise AssertionError(f'Offline RF metadata was left in {path.name}.')
            for method, meta in report['methods'].items():
                completeness.append((case, condition, method))
                physical = meta['schedule']
                n = len(legal['active_port_index'])
                finish = sum(physical['dwell_s']) * n + physical['scalar_dwell_s'] * physical['scalar_states']
                finish += physical['switch_and_settle_s'] + n * 6 * physical['pilot_dwell_s']
                timing_error = max(timing_error, abs(finish - TIME_BUDGET_SECONDS))
                if meta['failed']:
                    failures.append((case, condition, method, meta['reason']))
                    continue
                if any(key.startswith(('clean_', 'new_raw_grid_')) for band in meta['bands'] for key in band):
                    raise AssertionError(f'Truth-dependent calibration diagnostics remain in {path.name}.')
                cleandata = truth[f'{method}__science_clean']
                sigma = legal[f'{method}__sigma'][:, :cleandata.shape[1]]
                all_sigma.extend([float(np.min(sigma)), float(np.max(sigma))])
                W = legal[f'{method}__wave'][:, :cleandata.shape[1]]
                eps = (W - upper(cleandata)) / sigma[..., None]
                pool = 'loaded' if method in ACTIVE else 'off'
                if pool in directions:
                    paired_error = max(paired_error, float(np.abs(eps-directions[pool]).max()))
                else:
                    directions[pool] = eps
                reciprocity_error = max(reciprocity_error, float(np.abs(cleandata-cleandata.swapaxes(-1, -2)).max()))
                records.append((case, condition, method))
    if set(completeness) != {(case, condition, m) for case in cases
                             for condition in REGIMES for m in METHODS}:
        raise AssertionError('One or more promised RF condition records are missing.')
    if timing_error > 2e-11 or paired_error > 2e-10 or reciprocity_error > 1e-12:
        raise AssertionError(f'RF measurement invariants failed {timing_error}, {paired_error}, {reciprocity_error}')
    return {'cases': len(cases), 'conditions': len(REGIMES), 'methods': len(METHODS),
            'expected_methods': len(completeness), 'calibrated_methods': len(records),
            'failed_methods': failures, 'max_time_difference_seconds': timing_error,
            'max_paired_receiver_draw_difference': paired_error, 'max_reciprocity_defect': reciprocity_error,
            'actual_complex_rms_interval': [min(all_sigma), max(all_sigma)]}


if __name__ == '__main__':
    root = DEFAULT_DIRECTORY
    evidence = verify(root)
    result = json.dumps(evidence, indent=2) + '\n'
    (root/'verification.json').write_text(result)
    print(result)
