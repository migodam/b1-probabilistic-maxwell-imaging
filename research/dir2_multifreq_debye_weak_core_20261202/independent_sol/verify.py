"""Independent DIR2 read-only audit. Reads no blind reference until full seal checks pass."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
import json
import subprocess
import sys
from pathlib import Path
from time import time

import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, gaussian_filter, label
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.stats import beta

from contract import (ALL, ARMS, BATH, F_HZ, HELD_R, HELD_S, N_FINE, N_IMAGE, N_RECEIVER,
                      N_SOURCE, PML, RECEIVER_XY, SCORE_F, SIDE, SOURCE_XY, VIEW_NAMES, columns, view, xy_grid)
from fine_forward import C0, FineTM, green
from nine_point import NinePointTM


ROOT = Path(__file__).resolve().parents[1]
VIEWS = tuple(VIEW_NAMES)
PAIRINGS = [('dual', base) for base in ('flat', 'hop', 'independent', 'single')]
PAIRINGS.append(('dual_staged', 'dual'))
HELD_NAMES = {'crossed': '', 'new_source': '_source_only', 'new_receiver': '_receiver_only'}
HELD_CSV = {'crossed': 'field_held_clean', 'new_source': 'field_held_source_only_clean',
            'new_receiver': 'field_held_receiver_only_clean'}
SCALARS = ('physical_contrast_relative_error', 'location_in_core_radii', 'iou_gated',
           'iou_core', 'field_train_noisy', *HELD_CSV.values())


def read_json(path):
    return json.loads(path.read_text())


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def summary(values):
    data = np.asarray(values)
    return {'mean': float(data.mean()), 'median': float(np.median(data)),
            'min': float(data.min()), 'max': float(data.max())}


def nrmse(candidate, reference):
    return float(np.linalg.norm(candidate - reference) / max(np.linalg.norm(reference), 1e-30))


def utc(seconds):
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()


def posix_readonly(path):
    return not (path.stat().st_mode & 0o222)


def seal_check(root):
    """Do not resolve, list, or read the blind/reference path in this phase."""
    public, pred = (root / 'blind' / name for name in ('public', 'predictions'))
    marker = pred / 'SEALED.json'
    if not marker.exists():
        raise SystemExit('Waiting for full blind prediction seal; no reference data read.')
    seal = read_json(marker)
    schedule = read_json(public / 'schedule.json')
    expected = {f'{i}_{v}_{a}.npz' for i in schedule for v in VIEWS for a in ARMS}
    assert len(schedule) == 22 == len(set(schedule))
    assert seal['mode'] == 'blind' and seal['n_records'] == 528 == len(expected)
    assert seal['wall_budget_s'] == 9 and set(seal['arm_names']) == set(ARMS)
    assert seal['workers'] == 4 and seal['process_return_codes'] == [0] * 4
    assert len(seal['records']) == 528 and set(seal['records']) == expected
    assert set(seal['timing']) == expected == {p.name for p in pred.glob('*.npz')}
    assert posix_readonly(marker)
    gate = seal['public_gate']
    assert all(gate[key] for key in ('public_read', 'prediction_write', 'private_read_denied', 'public_write_denied'))
    assert gate['n_private_checks'] == 3
    assert all(posix_readonly(pred / k) for k in expected)
    assert all(seal['start_unix_s'] <= (pred / k).stat().st_mtime <= seal['seal_unix_s'] for k in expected)
    allowed_inputs = {f'{i}_{v}.npz' for i in schedule for v in VIEWS}
    assert {p.name for p in public.glob('*.npz')} == allowed_inputs
    public_times = [(public / k).stat() for k in allowed_inputs]
    first_public = min(s.st_mtime for s in public_times)
    threshold = root / 'FROZEN_THRESHOLDS.json'
    assert posix_readonly(threshold)
    assert threshold.stat().st_mtime < first_public < (public / 'schedule.json').stat().st_mtime <= seal['start_unix_s']
    assert (root / 'FROZEN_PROTOCOL_ZH.md').stat().st_mtime < first_public
    assert (root / 'ASTRA_GATES_ZH.md').stat().st_mtime < first_public
    raw_emission = [json.loads(line) for p in sorted(pred.glob('emission_*.jsonl'))
                    for line in p.read_text().splitlines() if line]
    assert len(raw_emission) == 528
    assert {r['file']: r for r in raw_emission} == seal['timing']
    return schedule, seal, {'preflight': gate, 'freeze_utc': utc(threshold.stat().st_mtime),
                            'first_public_observation_utc': utc(first_public),
                            'first_public_observation_after_freeze_s': first_public - threshold.stat().st_mtime,
                            'online_start_utc': utc(seal['start_unix_s']), 'seal_utc': utc(seal['seal_unix_s']),
                            'wall_s': seal['seal_unix_s'] - seal['start_unix_s'],
                            'online_outputs': len(expected), 'sealed_files_posix_readonly': True,
                            'prediction_directory_posix_readonly': posix_readonly(pred)}



def check_live_profile(root):
    profile = root / 'blind' / 'predictions_logs' / 'online.sb'
    probe = '''
import errno
import json
from pathlib import Path
p = Path('blind/public/schedule.json')
with p.open('rb') as f:
    assert f.read(1) == b'['
result = {'public_schedule_read': True}
for name, path, mode in (
    ('public_schedule_writable_open_denied', p, 'r+b'),
    ('DEV_reference_open_denied', Path('development/reference/labels.json'), 'rb'),
    ('inverse_code_writable_open_denied', Path('code/invert.py'), 'r+b'),
):
    try:
        with path.open(mode):
            raise RuntimeError('Protected path opened')
    except OSError as error:
        assert error.errno in (errno.EACCES, errno.EPERM)
        result[name] = error.errno
print(json.dumps(result))
'''
    checks = subprocess.check_output(['/usr/bin/sandbox-exec', '-f', str(profile), sys.executable,
                                      '-B', '-c', probe], cwd=root, text=True)
    return {'check_utc': utc(time()), **json.loads(checks)}


def thresholds_check(root):
    dev = root / 'development'
    frozen = read_json(root / 'FROZEN_THRESHOLDS.json')
    assert frozen['dev_budget_s'] == 9
    labels = read_json(dev / 'reference' / 'labels.json')
    ids = [[r['id'] for r in labels if r['positive'] == state] for state in (True, False)]
    assert [len(p) for p in ids] == [4, 3]
    assert frozen['hop_corrected_repeat']
    gap = 0.0
    for v in VIEWS:
        for a in ARMS:
            pred = dev / ('hop_corrected' if a == 'hop' else 'predictions')
            registered = frozen['data'][v][a]
            for group, key in zip(ids, ('dev_positive_scores', 'dev_negative_scores'), strict=True):
                directly = [float(arrays(pred / f'{i}_{v}_{a}.npz')['score']) for i in group]
                np.testing.assert_array_equal(directly, registered[key])
                assert all(posix_readonly(pred / f'{i}_{v}_{a}.npz') for i in group)
            gap = max(gap, abs(registered['threshold'] - max(registered['dev_negative_scores']) - 1e-12))
    assert gap < 1e-15
    return frozen['data'], {'calibration_cases': [4, 3], 'arm_view_thresholds': 24,
                            'threshold_offset_error': gap, 'corrected_hop_used': True}


def independent_detection(field):
    real = field.real
    smoothed = gaussian_filter(real, .8)
    components, _ = label(smoothed >= max(1., .5 * np.max(smoothed)))
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    shell = (components == np.argmax(sizes)) if max(sizes) >= 16 else np.zeros_like(real, dtype=bool)
    cavity = binary_erosion(binary_fill_holes(shell) & ~shell)
    if cavity.sum() < 12:
        x, y = xy_grid(N_IMAGE)
        cavity = (np.square(x) + np.square(y) < .036**2) & ~shell
    if not cavity.any():
        return 0., np.zeros_like(real, dtype=bool), np.array([-1, -1])
    smooth = gaussian_filter(real, 1.)
    prominence = smooth - gaussian_filter(real, 3.)
    center = np.argwhere(cavity)[np.argmax(prominence[cavity])]
    ij = tuple(center)
    score = min(max(0., prominence[ij]), max(0., smooth[ij] - np.median(smooth[cavity])))
    row, col = np.indices(real.shape)
    within = (row - center[0])**2 + (col - center[1])**2 <= (.015 / (SIDE / N_IMAGE))**2
    return float(score), cavity & within, center


def material_metrics(contrast, target, mask, center, positive, detected):
    core = target['core'] >= .5
    union = np.count_nonzero(core | mask)
    iou = np.count_nonzero(core & mask) / union if union else 1.
    template = target['core_template']
    region = template >= .5
    ring = (distance_transform_edt(~region) <= 3.7) & ~region & (target['cavity'] > .8)
    if not ring.any():
        ring = (target['cavity'] >= .8) & ~region
    coors = np.argwhere(region)
    truth_center = np.sum(coors * template[region, None], axis=0) / template[region].sum()
    error = float(np.linalg.norm(center - truth_center) / np.sqrt(template.sum() / np.pi))
    truth, model = target['contrast'][SCORE_F], contrast[SCORE_F]
    delta_truth = np.sum(template * truth) / template.sum() - truth[ring].mean()
    delta_model = np.sum(template * model) / template.sum() - model[ring].mean()
    delta_error = abs(delta_model - delta_truth) / max(1e-30, abs(delta_truth)) if positive else 0.
    return {'physical_contrast_relative_error': float(delta_error), 'location_in_core_radii': error,
            'iou_core': float(iou), 'iou_gated': float(iou if detected else not positive)}


def select_blocks(name):
    source, receiver, _, _ = view(name)
    assert not set(source).intersection(HELD_S) and not set(receiver).intersection(HELD_R)
    return {'crossed': np.ix_(ALL, HELD_R, HELD_S),
            'new_source': np.ix_(ALL, receiver, HELD_S),
            'new_receiver': np.ix_(ALL, HELD_R, source)}


def data_integrity(public, private, schedule, labels, material):
    groups = defaultdict(list)
    for row in labels:
        groups[row['host_index']].append(row)
    assert len(groups) == 16 and len(labels) == 22
    assert set(schedule) == set(material) and schedule != [row['id'] for row in labels]
    assert all(sum(r['positive'] for r in group) == 1 and len(group) in (1, 2) for group in groups.values())
    pairs = [[next(r['id'] for r in p if r['positive'] == flag) for flag in (True, False)]
             for p in groups.values() if len(p) == 2]
    assert len(pairs) == 6
    shape_records, max_noise_difference, max_clean_error = {}, 0., 0.
    kernels, states = {}, {}
    for key, case in material.items():
        assert case['full_eps'].shape == (5, N_FINE, N_FINE)
        for name in VIEWS:
            s, r, dose, nominal = view(name)
            path = public / f'{key}_{name}.npz'
            noisy = arrays(path)
            stored = arrays(private / path.name)
            assert set(noisy) == {'train', 'noise_rms', 'source_indices', 'receiver_indices', 'dose'}
            np.testing.assert_array_equal(s, noisy['source_indices'])
            np.testing.assert_array_equal(r, noisy['receiver_indices'])
            assert dose == float(noisy['dose'])
            np.testing.assert_allclose(len(ALL) * len(s) * dose**2, 1, rtol=1e-15)
            assert len(s) == (N_SOURCE if name.startswith('full') else N_SOURCE // 2)
            assert len(r) == (N_RECEIVER if name.startswith('full') else N_RECEIVER // 2)
            shape_records[name] = {block: [len(ix[0]), ix[1].size, ix[2].size]
                                   for block, ix in select_blocks(name).items()}
            train_select = np.ix_(ALL, r, s)
            clean_truth = case['clean_full'][train_select] * dose
            held_truth = case['clean_full'][select_blocks(name)['crossed']] * dose
            max_clean_error = max(max_clean_error, nrmse(clean_truth, stored['clean_train']),
                                  nrmse(held_truth, stored['clean_held']))
            np.testing.assert_allclose(noisy['noise_rms'],
                                       nominal * np.sqrt(np.mean(abs(noisy['train'])**2, axis=(1, 2))),
                                       rtol=1e-15, atol=0)
            np.testing.assert_array_equal(noisy['train'], stored['clean_train'] + stored['train_noise'])
            kernels[name, key] = stored
            states[name, key] = noisy
    assert max_clean_error == 0.
    contrast_distance = defaultdict(list)
    for positive, negative in pairs:
        p, n = material[positive], material[negative]
        for key in ('shell', 'cavity', 'bath', 'host_law'):
            np.testing.assert_array_equal(p[key], n[key])
        assert np.count_nonzero(n['core']) == 0 and np.count_nonzero(p['core']) > 0
        fine_patch = np.any(abs(p['full_eps'] - n['full_eps']) > 1e-13, axis=0)
        assert np.count_nonzero(fine_patch) > 0
        downsampled = fine_patch.reshape(32, 3, 32, 3).any(axis=(1, 3))
        np.testing.assert_array_equal(downsampled, p['core_template'] > 0)
        assert np.linalg.norm(p['clean_full'] - n['clean_full']) > 0.
        for name in VIEWS:
            ps, ns = kernels[name, positive], kernels[name, negative]
            np.testing.assert_array_equal(ps['true_noise_rms'], ns['true_noise_rms'])
            np.testing.assert_array_equal(ps['train_noise'], ns['train_noise'])
            contrast_distance[name].append(float(np.sqrt(2)*np.linalg.norm(
                (ps['clean_train'] - ns['clean_train']) / ps['true_noise_rms'][:, None, None])))
            max_noise_difference = max(max_noise_difference,
                                       nrmse(ps['noisy_held'] - ps['clean_held'], ns['noisy_held'] - ns['clean_held']))
    assert max_noise_difference < 1e-13
    for key in schedule:
        for aperture in ('full', 'half'):
            a, b = (kernels[aperture + noise, key] for noise in ('05', '10'))
            np.testing.assert_array_equal(a['train_noise'] * 2, b['train_noise'])
        for noise in ('05', '10'):
            fs, hs = (states[aperture + noise, key] for aperture in ('full', 'half'))
            s, r = hs['source_indices'], hs['receiver_indices']
            fi, hi = (kernels[aperture + noise, key] for aperture in ('full', 'half'))
            std = lambda q: q['train_noise'] / q['true_noise_rms'][:, None, None]
            np.testing.assert_allclose(std(fi)[np.ix_(ALL, r, s)], std(hi), rtol=1e-15, atol=1e-15)
            np.testing.assert_allclose(hs['dose'] * fi['clean_train'][np.ix_(ALL, r, s)],
                                       fs['dose'] * hi['clean_train'], rtol=1e-14, atol=1e-15)
    min_different_shell = min(np.linalg.norm(material[p]['shell'] - material[q]['shell'])
                              for p, q in combinations([r['id'] for r in labels if r['positive']], 2))
    assert min_different_shell > 0
    offsets = {}
    for key, coordinates, nt in [('source', SOURCE_XY, N_SOURCE), ('receiver', RECEIVER_XY, N_RECEIVER)]:
        theta = np.angle(coordinates[:, 0] + 1j*coordinates[:, 1])
        wrapped = np.angle(np.exp(1j*(theta[:nt, None] - theta[None, nt:])))
        offsets[key] = float(np.rad2deg(np.min(abs(wrapped))))
        assert offsets[key] > 0
    return states, pairs, {'hosts': 16, 'positive': 16, 'matched_negative': 6,
                                    'port_min_angle_to_trained_ring_deg': offsets,
                                    'uniform_dose': 1., 'matched_held_noise_relative_max': max_noise_difference,
                                    'max_clean_closure': max_clean_error, 'shapes': shape_records,
                                    'matched_known_template_whitened_distance': {
                                        name: summary(d) for name, d in contrast_distance.items()},
                                    'realized_relative_train_noise_by_view': {
                                        v: summary([np.linalg.norm(kernels[v, key]['train_noise']) /
                                                    np.linalg.norm(kernels[v, key]['clean_train'])
                                                    for key in schedule])
                                        for v in VIEWS},
                                    'min_distinct_positive_shell_norm': float(min_different_shell)}


def audit_predictions(pred, labels, material, states, thresholds, seal):
    records, cost, worker_order, sector_checks = {}, defaultdict(list), defaultdict(list), Counter()
    case_labels = {r['id']: r for r in labels}
    charts = {a: columns(a) for a in ('flat', 'single', 'dual')}
    inverse_charts = {a: np.linalg.pinv(m) for a, m in charts.items()}
    max_spectral_replay_error = 0.
    for filename in seal['records']:
        tag, name, arm = Path(filename).stem.split('_', 3)[1:]
        tag = 'd2_' + tag
        outcome = case_labels[tag]
        fit = arrays(pred / filename)
        contrast = fit['contrast']
        assert contrast.shape == (5, 32, 32)
        assert np.isfinite(contrast).all()
        assert min(contrast.real.min(), contrast.imag.min()) >= -1e-12
        if arm != 'independent':
            law = {'hop': 'flat', 'dual_staged': 'dual'}.get(arm, arm)
            inferred_coefficients = inverse_charts[law] @ contrast.reshape(5, -1)
            max_spectral_replay_error = max(max_spectral_replay_error, float(
                np.max(abs(charts[law] @ inferred_coefficients.real - contrast.reshape(5, -1)))))
            assert np.max(abs(inferred_coefficients.imag)) <= 1e-10
            assert inferred_coefficients.real.min() >= -1e-10
            physical = inferred_coefficients.real
            poles = 3*physical[1:-1].sum(axis=0)
            assert np.max(4*physical[0] + poles) <= 10 + 1e-10
            assert np.max(poles) <= 5.8 + 1e-10
            assert np.max(.20*physical[-1]) <= .70 + 1e-10
        score, mask, center = independent_detection(contrast[SCORE_F])
        np.testing.assert_allclose(score, fit['score'], rtol=1e-13, atol=1e-14)
        np.testing.assert_array_equal(mask, fit['candidate_mask'])
        np.testing.assert_array_equal(center, fit['candidate_center'])
        detected = score >= thresholds[name][arm]['threshold']
        row = {'host': outcome['host_index'], 'positive': outcome['positive'], 'detected': detected, 'score': score}
        row.update(material_metrics(contrast, material[tag], mask, center, outcome['positive'], detected))
        train = states[name, tag]['train']
        assert fit['train_prediction'].shape == train.shape and np.isfinite(fit['train_prediction']).all()
        row['field_train_noisy'] = nrmse(fit['train_prediction'], train)
        receipt = json.loads(str(fit['receipt']))
        timing = seal['timing'][filename]
        w = receipt['worker_index']
        worker_order[tag, name].append((w, arm, (pred / filename).stat().st_mtime, timing['all_required_wall_s']))
        budget = receipt['budget_s']
        candidate_s, wall = receipt['candidate_s'], receipt['wall_s']
        assert budget == seal['wall_budget_s'] and 0 <= candidate_s <= budget and candidate_s <= wall
        assert wall <= timing['all_required_wall_s'] and 0 <= timing['emission_s'] <= timing['all_required_wall_s']
        assert receipt['overrun_s'] == max(0, wall - budget) and receipt['threshold_blind_score'] == float(fit['score'])
        assert 0 <= receipt['public_input_load_s'] <= wall and receipt['worker_task_count'] > 0
        measured = {k: receipt[k] for k in ('candidate_s', 'wall_s', 'cpu_s', 'public_input_load_s',
                    'factors', 'source_rhs', 'ordinary_transpose_rhs', 'wave_s', 'jacobian_s',
                    'linear_s', 'post_s', 'overrun_s')}
        s, r, _, _ = view(name)
        assert measured['source_rhs'] == measured['factors'] * len(s)
        assert measured['ordinary_transpose_rhs'] % len(r) == 0
        measured.update(timing)
        del measured['file']
        measured['worker_setup_allocated_s'] = receipt['shared_worker_setup_s'] / receipt['worker_task_count']
        measured['total_online_wall_s'] = timing['all_required_wall_s'] + measured['worker_setup_allocated_s']
        if arm == 'dual_staged':
            low, joint = receipt['stages']
            assert all(0 <= u['wall_s'] <= .30 * budget and tuple(u['bands']) == (0, 1) for u in low['updates'])
            assert all(u['wall_s'] <= budget and tuple(u['bands']) == ALL for u in joint['updates'])
            sector_checks['staged_runs'] += 1
            sector_checks['staged_accepted_low'] += bool(low['updates'])
            sector_checks['staged_accepted_joint'] += bool(joint['updates'])
            sector_checks['staged_nonempty_shell_mask'] += receipt['shell_soft_pixels'] > 0
            measured['staged_low_accepted'] = low['accepted']
            measured['staged_all_accepted'] = joint['accepted']
        elif arm == 'hop':
            finished = [s['all_band_hop_prefix'] for s in receipt['stages'][5:] if s['complete']]
            sector_checks[f'hop_paid_prefix_{finished[0] if finished else "none"}'] += 1
        cost[arm].append(measured)
        records[tag, name, arm] = row
    per_worker = Counter()
    schedule = read_json(pred.parent / 'public' / 'schedule.json')
    for (tag, view_name), arr in worker_order.items():
        assert len(arr) == 6 and len({k[0] for k in arr}) == 1
        i, j = schedule.index(tag), VIEWS.index(view_name)
        phase = (i + 2*j) % len(ARMS)
        emitted = sorted(arr, key=lambda v: v[2])
        assert tuple(k[1] for k in emitted) == ARMS[phase:] + ARMS[:phase]
        assert all(k[0] == (4*i + j + i//4) % 4 for k in emitted)
        assert all(b[2] > a[2] for a, b in zip(emitted, emitted[1:]))
        per_worker[emitted[0][0]] += len(emitted)
    cost_breakdown = {arm: {k: summary([v[k] for v in values]) for k in values[0]}
                      for arm, values in cost.items()}
    assert max_spectral_replay_error < 1e-10
    return records, {'per_worker_records': dict(per_worker), 'arm_costs': cost_breakdown,
                     'spectral_chart_max_absolute_error': max_spectral_replay_error,
                     'within_observation_serial_and_rotated': True, 'phase_counts': dict(sector_checks),
                     'arm_overrun_counts_before_emission': {a: sum(c['wall_s'] > 9 for c in rows)
                                                           for a, rows in cost.items()},
                     'arm_overrun_counts_including_allocated_setup_and_emission': {
                         a: sum(c['total_online_wall_s'] > 9 for c in rows) for a, rows in cost.items()}}


def replay_frequency(wave, index, q):
    """Reassemble and explicitly solve the recorded compact model without NinePointTM.solve."""
    step, stiffness, stretch, incident, ports = wave._geometry(index)
    epsilon = (q + BATH).ravel()
    scale = 1 + step * epsilon / 12
    background_scale = 1 + step * BATH / 12
    background_beta = step * BATH / background_scale
    shift = step * epsilon / scale - background_beta
    diag = stretch * background_beta
    diag[wave.material] += shift
    matrix = stiffness - diags(diag, format='csc')
    right = np.zeros((matrix.shape[0], len(SOURCE_XY)), dtype=np.complex128)
    incident_v = background_scale * incident
    right[wave.material] = shift[:, None] * incident_v
    if not np.any(right):
        return np.zeros((len(RECEIVER_XY), len(SOURCE_XY)), complex), 0., 0.
    factor = splu(matrix, permc_spec='MMD_AT_PLUS_A', options={'SymmetricMode': True})
    solution = factor.solve(right)
    residual = nrmse(matrix @ solution, right)
    reciprocity = matrix - matrix.T
    defect = float(np.max(np.abs(reciprocity.data), initial=0.))
    total = (solution[wave.material] + incident_v) / scale[:, None]
    return ports @ (q.ravel()[:, None] * total), residual, defect


def replay_fine_reference(material, pair):
    """Repeat positive and removed-core fine solves at the upper-band stress frequency."""
    i = ALL[-1]
    bath = material[pair[0]]['bath']
    physical = FineTM(N_FINE, SIDE, F_HZ, SOURCE_XY, RECEIVER_XY, bath)
    k0 = 2 * np.pi * F_HZ[i] / C0
    port_distance = RECEIVER_XY[:, None] - SOURCE_XY
    drift = green(k0 * np.sqrt(bath[i]), port_distance) - green(k0 * np.sqrt(BATH), port_distance)
    worst_residual, worst_port_closure = 0., 0.
    for tag in pair:
        truth = material[tag]
        absolute = truth['full_eps'][i]
        port, field = physical.forward_one(i, absolute, return_fields=True)
        kernel = physical._kernels[i]
        incident = kernel.incident.reshape(-1, len(SOURCE_XY)).T
        v = field.reshape(-1, len(SOURCE_XY)).T
        amplitude = v * (absolute - bath[i]).ravel()
        residual = np.linalg.norm(v - kernel.action(amplitude) - incident, axis=1)
        worst_residual = max(worst_residual, float(np.max(residual / np.linalg.norm(incident, axis=1))))
        worst_port_closure = max(worst_port_closure, nrmse(port + drift, truth['clean_full'][i]))
    assert worst_residual < 1e-9 and worst_port_closure < 1e-12
    return {'frequency_ghz': float(F_HZ[i]/1e9), 'same_stress_host_two_independent_material_solves': True,
            'fine_grid': [N_FINE, N_FINE], 'max_upper_frequency_equation_residual': worst_residual,
            'max_upper_frequency_saved_port_replay_nrmse': worst_port_closure}


def representative_replay(pred, material, pairs):
    """Two matched hosts spanning standard and stress strata, all arms at two predeclared views."""
    reps = {}
    for p, n in pairs:
        reps.setdefault(bool(material[p]['hard']), (p, n))
    assert set(reps) == {False, True}
    wave = NinePointTM(N_IMAGE, SIDE, F_HZ, SOURCE_XY, RECEIVER_XY, BATH, **PML)
    result, direct_ports = {}, {}
    max_train_error, max_system_residual, max_symmetry = 0., 0., 0.
    for hard, (p, n) in sorted(reps.items()):
        for tag, label_name in ((p, 'positive'), (n, 'matched_negative')):
            for name in ('full05', 'half10'):
                s, r, dose, _ = view(name)
                indices = select_blocks(name)
                for arm in ARMS:
                    fit = arrays(pred / f'{tag}_{name}_{arm}.npz')
                    q = fit['contrast']
                    rebuilt = [replay_frequency(wave, i, q[i]) for i in ALL]
                    full = dose * np.stack([x[0] for x in rebuilt])
                    system = max(x[1] for x in rebuilt)
                    symmetry = max(x[2] for x in rebuilt)
                    max_system_residual = max(max_system_residual, system)
                    max_symmetry = max(max_symmetry, symmetry)
                    train = full[np.ix_(ALL, r, s)]
                    original = fit['train_prediction']
                    train_error = nrmse(train, original)
                    max_train_error = max(max_train_error, train_error)
                    clean = material[tag]['clean_full'] * dose
                    direct_ports[tag, name, arm] = {category: full[idx] for category, idx in indices.items()}
                    result['/'.join(('stress_or_gap' if hard else 'standard', label_name, name, arm))] = {
                        'max_compact_linear_residual': system, 'compact_symmetry_max_abs': symmetry,
                        'saved_train_replay_nrmse': train_error,
                        'raw_material_shape': list(q.shape),
                        'held_nrmse_by_frequency': {
                            category: [nrmse(a, b) for a, b in zip(full[idx], clean[idx], strict=True)]
                            for category, idx in indices.items()}}
    assert max_train_error < 1e-11 and max_system_residual < 1e-10 and max_symmetry == 0.
    return direct_ports, {'record_count': len(result), 'frequencies_ghz': (F_HZ / 1e9).tolist(),
                          'maximum_train_replay_nrmse': max_train_error,
                          'maximum_compact_linear_residual': max_system_residual,
                          'maximum_symmetry_abs': max_symmetry, 'representative_results': result,
                          'fine_replay': replay_fine_reference(material, reps[True])}


def exact_interval(successes, n):
    return [float(beta.ppf(.025, successes, n - successes + 1)) if successes else 0.,
            float(beta.ppf(.975, successes + 1, n - successes)) if successes < n else 1.]


def auc_statistic(pos, neg, weights):
    positive_scores = pos[:, None]
    wins = (positive_scores > neg).astype(float) + .5 * (positive_scores == neg)
    valid = np.isfinite(neg)
    numerator = np.einsum('ri,ij,rj->r', weights, wins, weights)
    denominator = weights.sum(axis=1) * weights[:, valid].sum(axis=1)
    result = np.full(len(weights), np.nan)
    return np.divide(numerator, denominator, out=result, where=denominator > 0)


def statistic_records(records):
    hosts = sorted({r['host'] for r in records.values()})
    draws = np.random.default_rng(2102026).integers(0, len(hosts), (4000, len(hosts)))
    baseline = np.ones((1, len(hosts)), dtype=int)
    weights = np.vstack([baseline, np.stack([(draws == i).sum(axis=1) for i in range(len(hosts))], axis=1)])
    channels = ('score', 'detected', *SCALARS)
    scores, boot, stats = {}, {}, {'four_views': {}, 'views': {}, 'paired_deltas': {},
                                   'bootstrap_draws_without_negative': None}
    for arm in ARMS:
        for name in VIEWS:
            condition = np.full((len(hosts), 2, len(channels)), np.nan)
            for (_, obs_view, method), r in records.items():
                if (obs_view, method) != (name, arm):
                    continue
                condition[hosts.index(r['host']), int(not r['positive'])] = [r.get(m, np.nan) for m in channels]
            scores[name, arm] = condition
    interval = lambda x: np.nanpercentile(x[1:], [2.5, 97.5]).tolist()
    for arm in ARMS:
        c = np.stack([scores[name, arm] for name in VIEWS])
        for name, condition in [('four_views', c.mean(axis=0)), *zip(VIEWS, c, strict=True)]:
            abs_stats = {}
            if name == 'four_views':
                pos_detected = np.any(c[:, :, 0, 1] == 1, axis=0)
                neg_detected = np.any(c[:, :, 1, 1] == 1, axis=0)
            else:
                pos_detected = condition[:, 0, 1] == 1
                neg_detected = condition[:, 1, 1] == 1
            a = auc_statistic(condition[:, 0, 0], condition[:, 1, 0], weights)
            boot[name, arm, 'auc'] = a
            tp, fp = int(pos_detected.sum()), int(neg_detected.sum())
            result = {'auc': float(a[0]), 'auc_95': interval(a),
                      'tp': tp, 'tp_exact_95': exact_interval(tp, 16),
                      'fp': fp, 'fp_exact_95': exact_interval(fp, 6)}
            stats['bootstrap_draws_without_negative'] = int(np.isnan(a[1:]).sum())
            for i, key in enumerate(channels[2:], 2):
                values = condition[:, 0, i]
                if np.isfinite(values).all():
                    b = weights @ values / len(hosts)
                    abs_stats[key] = {'mean': float(b[0]), 'median_host_mean': float(np.median(values)),
                                      'mean_95': interval(b)}
                    boot[name, arm, key] = b
            result['positive_metrics'] = abs_stats
            if name == 'four_views':
                stats['four_views'][arm] = result
            else:
                stats['views'].setdefault(name, {})[arm] = result
    for a, b in PAIRINGS:
        paired = {}
        for key in ('auc', *SCALARS):
            k = ('four_views', a, key)
            if k in boot:
                delta = boot[k] - boot['four_views', b, key]
                paired[key] = {'delta': float(delta[0]), 'ci_95': interval(delta)}
        stats['paired_deltas'][f'{a}_minus_{b}'] = paired
    return stats


def add_retained_held_metrics(root, material, records, direct_ports):
    official = root / 'blind_scores'
    if not (official / 'OFFLINE_RECEIPT.json').is_file():
        return None
    offline = read_json(official / 'OFFLINE_RECEIPT.json')
    assert offline['after_seal'] and offline['scorer_start_unix_s'] > offline['seal_unix_s']
    assert offline['n_records'] == 528
    aggregate, highest_difference, retained_replay_max, max_band_difference = {}, 0., 0., 0.
    online_band_results = defaultdict(list)
    with (official / 'signed_scores.csv').open(newline='') as f:
        signed = {(r['id'], r['view'], r['arm']): r for r in csv.DictReader(f)}
    assert set(signed) == set(records)
    with np.load(official / 'held_predictions.npz', allow_pickle=False) as retained:
        assert len(retained.files) == 528 * len(HELD_NAMES)
        for key in records:
            tag, name, arm = key
            dose = view(name)[2]
            row = records[key]
            original = signed[key]
            assert row['positive'] == bool(int(original['positive']))
            assert row['detected'] == bool(int(original['detected']))
            review_fields = ['score', 'physical_contrast_relative_error', 'location_in_core_radii',
                             'iou_gated', 'iou_core', 'field_train_noisy']
            for metric in review_fields:
                highest_difference = max(highest_difference, abs(row[metric] - float(original[metric])))
            for block, index in select_blocks(name).items():
                prediction = retained['_'.join(key) + HELD_NAMES[block]].astype(np.complex128)
                target = material[tag]['clean_full'][index] * dose
                assert prediction.shape == target.shape
                if key in direct_ports:
                    retained_replay_max = max(retained_replay_max, nrmse(prediction, direct_ports[key][block]))
                metric_key = HELD_CSV[block]
                row[metric_key] = nrmse(prediction, target)
                highest_difference = max(highest_difference, abs(row[metric_key] - float(original[metric_key])))
                errors = np.array([nrmse(a, b) for a,b in zip(prediction, target, strict=True)])
                if block == 'crossed':
                    recorded = [float(original[f'held_clean_f{i}']) for i in ALL]
                    max_band_difference = max(max_band_difference, float(np.max(abs(errors - recorded))))
                if row['positive']:
                    online_band_results[name, arm, block].append(errors)
    assert highest_difference < 1e-6 and retained_replay_max < 1e-6 and max_band_difference < 1e-6
    for (name, arm, block), errors in online_band_results.items():
        aggregate.setdefault(name, {}).setdefault(arm, {})[block] = {
            'mean': np.mean(errors, axis=0).tolist(), 'median': np.median(errors, axis=0).tolist()}
    return {'n_rows': len(records), 'n_retained_port_arrays': len(records)*len(HELD_NAMES),
            'maximum_absolute_csv_difference': highest_difference,
            'maximum_absolute_csv_band_difference': max_band_difference,
            'maximum_retained_vs_direct_sample_nrmse': retained_replay_max,
            'all_positive_port_nrmse_by_frequency': aggregate}


def compare_official_summary(root, statistics):
    compare = read_json(root / 'blind_scores' / 'summary.json')
    max_delta = 0.
    for arm in ARMS:
        independently = statistics['four_views'][arm]
        official = compare['four_view_equal_weight'][arm]
        np.testing.assert_allclose(independently['auc'], official['roc_auc']['mean'], atol=1e-15)
        np.testing.assert_allclose(independently['auc_95'], official['roc_auc']['ci_95'], atol=1e-15)
        assert independently['fp'] == official['any_view_fpr']['hits']
        np.testing.assert_allclose(independently['fp_exact_95'], official['any_view_fpr']['exact_95'], atol=1e-15)
        for metric in SCALARS:
            fitted = independently['positive_metrics'][metric]
            max_delta = max(max_delta, abs(fitted['mean'] - official[metric]['mean']))
            np.testing.assert_allclose(fitted['median_host_mean'], official[metric]['median_host_mean'], atol=1e-6)
            np.testing.assert_allclose(fitted['mean_95'], official[metric]['ci_95'], atol=1e-6)
        for name in VIEWS:
            independent = statistics['views'][name][arm]
            first = compare['by_view'][name][arm]
            assert independent['tp'] == first['true_pos'] and independent['fp'] == first['false_pos']
            np.testing.assert_allclose(independent['auc_95'], first['roc_auc_95'], atol=1e-15)
    for key, independent in statistics['paired_deltas'].items():
        official = compare['four_view_equal_weight_contrasts'][key]
        for name in set(official) & (set(independent) | {'roc_auc'}):
            item = independent['auc' if name == 'roc_auc' else name]
            np.testing.assert_allclose(item['delta'], official[name]['delta'], atol=1e-6)
            np.testing.assert_allclose(item['ci_95'], official[name]['ci_95'], atol=1e-6)
    assert max_delta < 1e-6
    return {'four_view_mean_maximum_absolute_difference': max_delta, 'all_roc_and_detection_reproduced': True,
            'all_intersection_of_predeclared_bootstrap_effects_reproduced': True}


def strata_metrics(records, material, labels):
    cases = {r['id']: material[r['id']] for r in labels if r['positive']}
    tau = np.array([[r['host_law'][2], r['core_law'][2]] for r in cases.values()])
    baths = np.stack([r['bath'] for r in cases.values()])
    high_hard = {key for key, case in cases.items() if bool(case['hard'])}
    with_gap = {key for key, case in cases.items() if int(case['gap_degrees']) > 0}
    bath_motion = {key: float(np.linalg.norm(case['bath'] - BATH)) for key, case in cases.items()}
    stronger_bath = set(sorted(bath_motion, key=bath_motion.get)[8:])
    spectra = {
        'n_different_host_core_tau': int(np.sum(tau[:,0] != tau[:,1])),
        'host_tau_ps_range': [float(tau[:,0].min()), float(tau[:,0].max())],
        'core_tau_ps_range': [float(tau[:,1].min()), float(tau[:,1].max())],
        'bath_real_shift_range': [float((baths - BATH).real.min()), float((baths - BATH).real.max())],
        'bath_imag_range': [float(baths.imag.min()), float(baths.imag.max())],
        'hard_and_gap_sets_equal': high_hard == with_gap,
        'positive_predefined_stress': len(high_hard),
        'positive_with_gap': len(with_gap)}
    groups = {'standard': set(cases) - high_hard, 'hard': high_hard,
              'less_bath_displacement': set(cases) - stronger_bath, 'more_bath_displacement': stronger_bath}
    summary_group = {}
    for group, keys in groups.items():
        summary_group[group] = {}
        for arm in ARMS:
            a = {key: [records[key, v, arm] for v in VIEWS] for key in keys}
            dual = list(a.values())
            np_groups = tuple(g for g in ('physical_contrast_relative_error', 'location_in_core_radii', 'iou_gated',
                                          *HELD_CSV.values()) if g in dual[0][0])
            reduced = {g: [np.mean([r[g] for r in d]) for d in dual] for g in np_groups}
            treatment = {g: summary(values) for g, values in reduced.items()}
            treatment['n_independent_positive'] = len(keys)
            treatment['full05_detection_count'] = int(sum(records[key, 'full05', arm]['detected'] for key in keys))
            treatment['half10_detection_count'] = int(sum(records[key, 'half10', arm]['detected'] for key in keys))
            summary_group[group][arm] = treatment
    return {'specimens': spectra, 'groups': summary_group}



def replay_dev_differences(root):
    dev = root / 'development'
    physics = read_json(dev / 'DEV_PHYSICS.json')
    assert len(physics) == 3
    worst = 0.
    for row in physics:
        for view_name, recorded in row['view'].items():
            p, n = [arrays(dev / 'reference' / f'{row[k]}_{view_name}.npz')
                    for k in ('dev_id', 'dev_twin')]
            estimated_d = np.sqrt(2) * np.linalg.norm(
                (p['clean_train'] - n['clean_train']) / p['true_noise_rms'][:, None, None])
            worst = max(worst, abs(estimated_d - recorded['known_core_fine_d']))
    assert worst < 1e-10
    wide = read_json(dev / 'DEV_WIDE_PHYSICS.json')[0]['view']
    read_wide = {}
    for name, raw in wide.items():
        keep = read_wide[name] = {}
        for arm, record in raw['methods'].items():
            keep[arm] = {'finite_whitened_d': record['known_core_finite_projected_d'],
                         'principal_angle_deg': record['min_angle_deg'],
                         'minimum_weak_singular_value': record['weak_projected_singular'][-1],
                         'nuisance_rank': record['rank']}
    return {'development_pairs': 3, 'comparison_views': 12, 'maximum_unprojected_d_difference': float(worst),
            'wide_development_record': read_wide}


def numeric_audits(root):
    raw = (
        ('compact', 'nine_point_audit.json', 'nine_point', 'material_n'),
        ('inherited_axial', 'inherited_axial_audit.json', 'inherited_axial', 'computational_n'),
    )
    out = {}
    for label, filename, key, grid_key in raw:
        rows = read_json(root / filename)[key]
        results = {}
        for n in (64, 128):
            grid = [r for r in rows if r[grid_key] == n]
            assert len(grid) == 5
            assert sorted(r['frequency_ghz'] for r in grid) == (F_HZ / 1e9).tolist()
            lu = [r['matched_forward_and_adjoint'] for r in grid]
            assert all(r['forward_rhs'] == 12 and r['adjoint_rhs'] == 24 for r in lu)
            assert all(r['exact_complex_symmetry_max_abs'] == 0 for r in lu)
            assert all(r['non_hermitian_max_abs_over_matrix_max'] > 0 for r in lu)
            results[str(n)] = {'matched_rhs_per_frequency': [12, 24],
                               'analytic_port_relative_l2': summary([r['analytic_port_relative_l2'] for r in grid])}
            for cost in ('wall', 'cpu'):
                ratios = []
                for record in lu:
                    order = record['raw_timings']
                    assert len(order['reuse']) == 3 == len(order['refactor'])
                    assert all(r['adjoint_factor_wall_s'] == 0 for r in order['reuse'])
                    assert all(r['adjoint_factor_wall_s'] > 0 for r in order['refactor'])
                    medians = [np.median([t[cost+'_s'] for t in order[k]]) for k in ('reuse', 'refactor')]
                    ratios.append(medians[1] / medians[0])
                    np.testing.assert_allclose(ratios[-1], record[f'median_{cost}_speedup'])
                results[str(n)][f'{cost}_s_matching_kernel_acceleration'] = summary(ratios)
            results[str(n)]['maximum_linear_residual'] = max(
                max(r['forward_linear_residual'], r['transpose_linear_residual']) for r in lu)
            results[str(n)]['maximum_rel_transpose_replay_difference'] = max(
                r['transpose_field_difference'] for r in lu)
        out[label] = results
    rows = read_json(root / 'nine_point_full_tangent_audit.json')['rows']
    out['full_compact_tangent'] = {}
    for n in (64, 128):
        grid = [r for r in rows if r['material_n'] == n]
        assert len(grid) == 5
        assert all(r['factors'] == 1 and r['forward_rhs'] == 12 and r['adjoint_rhs'] == 24 for r in grid)
        assert all(r['jacobian_shape'] == [24, 12, n, n] for r in grid)
        out['full_compact_tangent'][str(n)] = {
            'wall_s': sum(r['total_wall_s'] for r in grid), 'cpu_s': sum(r['total_cpu_s'] for r in grid),
            'per_frequency_jacobian_shape': [24, 12, n, n], 'compared_against_duplicate_factor_cost': False}
    return out


def main(root, output, dev_only, skip_replay):
    if dev_only:
        _, thresholds = thresholds_check(root)
        dev = root / 'development'
        sample = read_json(dev / 'reference' / 'labels.json')[0]['id']
        a = arrays(dev / 'predictions' / f'{sample}_full05_dual.npz')
        b = arrays(dev / 'reference' / f'{sample}_material.npz')
        score, mask, center = independent_detection(a['contrast'][SCORE_F])
        np.testing.assert_allclose(score, a['score'], atol=1e-14)
        np.testing.assert_array_equal(mask, a['candidate_mask'])
        np.testing.assert_array_equal(center, a['candidate_center'])
        physical = material_metrics(a['contrast'], b, mask, center, True, True)
        print(json.dumps({'DEV_only': True, 'thresholds': thresholds, 'one_DEV_material_metrics': physical,
                          'numeric_audits': numeric_audits(root), 'DEV_finite_d': replay_dev_differences(root)}))
        return
    started = time()
    schedule, seal, online = seal_check(root)
    print('Full readonly seal verified before blind reference access.', flush=True)
    preseal_receipt = root / 'independent_sol' / 'PRESEAL_GATE.json'
    if preseal_receipt.is_file():
        online['independent_live_preseal_gate'] = read_json(preseal_receipt)
    thresholds, calibration = thresholds_check(root)
    private = root / 'blind' / 'reference'
    public = root / 'blind' / 'public'
    pred = root / 'blind' / 'predictions'
    reference_access = time()
    labels = read_json(private / 'labels.json')
    material = {r['id']: arrays(private / f"{r['id']}_material.npz") for r in labels}
    acquisition = read_json(private / 'acquisition_receipt.json')
    residual = max(float(f['maximum_relative_residual']) for r in acquisition['linear_solver'].values()
                   for f in r.values())
    assert acquisition['fine'] == 96 and acquisition['independent'] == 16 and acquisition['n_twin'] == 6
    assert residual <= 1e-9
    online['first_independent_private_read_utc'] = utc(reference_access)
    online['blind_private_acquisition_wall_s'] = acquisition['wall_s']
    online['maximum_saved_fine_equation_residual'] = residual
    online['gpu_cpu_pipeline'] = 'NumPy/SciPy Mac CPU in acquisition, online and audit'
    gpu_remote_records = ('gpu_validation_attempt.json', 'GPU_REMOTE_STATUS.json', 'GPU_CUDA_AUDIT.json')
    online['present_GPU_remote_launch_or_result_artifacts'] = [n for n in gpu_remote_records if (root / n).exists()]
    for spec in ('FROZEN_THRESHOLDS.json', 'FROZEN_PROTOCOL_ZH.md', 'ASTRA_GATES_ZH.md'):
        assert (root / spec).stat().st_mtime < min(p.stat().st_mtime for p in private.glob('*.npz'))
    states, pairs, dataset = data_integrity(public, private, schedule, labels, material)
    print('Matched cohort, observation fields and noise checks complete.', flush=True)
    records, timing = audit_predictions(pred, labels, material, states, thresholds, seal)
    print('All prediction records and line-item compute accounting audited.', flush=True)
    ports, replay = ({}, None) if skip_replay else representative_replay(pred, material, pairs)
    disagreements = add_retained_held_metrics(root, material, records, ports)
    stats = statistic_records(records)
    official = compare_official_summary(root, stats) if disagreements else None
    result = {'online': online, 'calibration': calibration, 'dataset': dataset,
              'timing': timing, 'replay': replay, 'statistics': stats,
              'full_held_crosscheck': disagreements, 'official_statistics_crosscheck': official,
              'positive_strata': strata_metrics(records, material, labels), 'numeric_audits': numeric_audits(root),
              'DEV_finite_d': replay_dev_differences(root),
              'audit_wall_s': time() - started}
    with output.open('x') as fout:
        json.dump(result, fout, indent=2, ensure_ascii=False, allow_nan=False)
        fout.write('\n')
    print(f'Aggregate independent audit written to {output}.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=ROOT/'independent_sol'/'AUDIT.json')
    p.add_argument('--dev-only', action='store_true')
    p.add_argument('--skip-replay', action='store_true')
    p.add_argument('--check-live-profile', action='store_true',
                   help='Recheck live Mac public/DEV path rules without reading blind references')
    options = p.parse_args()
    if options.check_live_profile:
        print(json.dumps(check_live_profile(options.root.resolve()), indent=2))
    else:
        main(options.root, options.output, options.dev_only, options.skip_replay)
