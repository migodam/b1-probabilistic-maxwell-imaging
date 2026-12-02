"""Offline only: verify the seal before loading private material or held ports."""
from __future__ import annotations
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter, time

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import LinearConstraint, lsq_linear, minimize
from scipy.linalg import lstsq
from scipy.stats import beta

from contract import (ALL, ARMS, BATH, EPS0, F_HZ, HELD_R, HELD_S, N_IMAGE, PML,
                      RECEIVER_XY, SCORE_F, SIDE, SOURCE_XY, VIEW_NAMES, basis_matrix, columns, view)
from invert import weak_features
from nine_point import NinePointTM

BOOTSTRAPS = 4000


def as_json(filename, document):
    with filename.open('x') as handle:
        json.dump(document, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def sealed_records(sealed, mode):
    record = json.loads((sealed/'SEALED.json').read_text())
    if record['mode'] != mode or not record['public_gate']['private_read_denied']:
        raise ValueError('A compatible denied-access online seal is required')
    for filename in record['records']:
        path = sealed / filename
        if path.stat().st_mode & 0o222:
            raise ValueError(f'Mutable prediction: {filename}')
        if path.stat().st_mtime > record['seal_unix_s']:
            raise ValueError(f'Prediction after seal: {filename}')
    if mode == 'blind' and record['n_records'] != 528:
        raise ValueError('Incomplete full-cohort seal')
    return record


def frozen_thresholds(sealed, private, output, hop_supplement=None):
    seal = sealed_records(sealed, 'dev')
    labels = json.loads((private/'labels.json').read_text())
    if hop_supplement is not None:
        replay = sealed_records(hop_supplement, 'dev')
        if replay['arm_names'] != ['hop'] or replay['wall_budget_s'] != seal['wall_budget_s']:
            raise ValueError('Invalid independent hopping threshold replay')
    negatives = [r['id'] for r in labels if not r['positive']]
    positives = [r['id'] for r in labels if r['positive']]
    grouped = {}
    for name in VIEW_NAMES:
        grouped[name] = {}
        for arm in ARMS:
            above = []
            below = []
            for tags, nodes in [(positives, above), (negatives, below)]:
                for tag in tags:
                    calibrated = hop_supplement if arm=='hop' and hop_supplement else sealed
                    with np.load(calibrated/f'{tag}_{name}_{arm}.npz', allow_pickle=False) as p:
                        nodes.append(float(p['score']))
            grouped[name][arm] = {'threshold': max(below)+1e-12,
                                  'dev_positive_scores': above, 'dev_negative_scores': below}
    as_json(output, {'dev_n_positive': len(positives), 'dev_n_negative': len(negatives),
                     'dev_budget_s': seal['wall_budget_s'], 'hop_corrected_repeat': hop_supplement is not None,
                     'data': grouped,
                     'decision': 'score >= max(DEV-negative score by arm and view) + 1e-12'})


def relative(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30))


def root_mean_square(q, weights):
    return float(np.sqrt(np.sum(np.abs(q)**2 * weights) / max(np.sum(weights), 1e-30)))


def norm_by_band(a):
    return np.linalg.norm(a.reshape(len(ALL), -1), axis=1)


def iou(a, b):
    den = np.sum(a | b)
    return float(np.sum(a & b) / den) if den else 1.


def field_geometry(contrast, target, target_mask, candidate_mask, center):
    weak = target['core_template']
    core_area = weak >= .5
    if not np.any(core_area):
        raise RuntimeError('Missing coarse reference cells for weak core')
    local_ring = ((distance_transform_edt(~core_area) <= 3.7) & (~core_area)
                  & (target['cavity'] > .8))
    cavity_background = target['cavity'] >= .8
    if not local_ring.any():
        local_ring = cavity_background & ~core_area
    i = SCORE_F
    pred, actual = contrast[i], target['contrast'][i]
    q = lambda a: np.average(a, weights=weak) - np.mean(a[local_ring])
    delta, truth_delta = q(pred), q(actual)
    source_pos = np.argwhere(core_area)
    core_center = np.average(source_pos, weights=weak[core_area], axis=0)
    localization_error = float(1000*SIDE/N_IMAGE*np.linalg.norm(center-core_center))
    core_radius_mm = 1000*SIDE/N_IMAGE*np.sqrt(weak.sum()/np.pi)
    normalized_delta = abs(delta-truth_delta)/max(abs(truth_delta), 1e-30)
    error = contrast-target['contrast']
    core_weight = np.broadcast_to(weak, error.shape)
    return {
        'relative_material': relative(contrast, target['contrast']),
        'weak_complex_rms': root_mean_square(error, core_weight),
        'weak_complex_relative': root_mean_square(error, core_weight) /
                                max(root_mean_square(target['contrast']-target['bath'][:, None, None]+BATH,
                                                      core_weight), 1e-30) if target_mask.any() else np.nan,
        'shell_complex_rms': root_mean_square(error, np.broadcast_to(target['shell'], error.shape)),
        'background_complex_rms': root_mean_square(error, np.broadcast_to(
            np.maximum(1-target['shell']-target['core'], 0), error.shape)),
        'physical_weak_delta_real': float(delta.real), 'true_weak_delta_real': float(truth_delta.real),
        'physical_weak_delta_imag': float(delta.imag), 'true_weak_delta_imag': float(truth_delta.imag),
        'physical_contrast_abs_error': float(abs(delta-truth_delta)),
        'iou_core': iou(candidate_mask, target_mask),
        'location_mm': localization_error, 'core_radius_mm': float(core_radius_mm),
        'location_in_core_radii': localization_error/core_radius_mm,
        'physical_contrast_relative_error': float(normalized_delta) if target_mask.any() else 0.,
    }


def region_oracles(target, row, output):
    contrast = target['contrast'] - (target['bath']-BATH)[:, None, None]
    basis = basis_matrix()
    parameters = []
    for i, z in enumerate(target['parameters']):
        fit = lsq_linear(basis, z.ravel(), bounds=(0, (10, 5.8, .70)[i]),
                         max_iter=40, tol=1e-6, lsmr_tol='auto')
        parameters.append((basis @ fit.x).reshape(N_IMAGE, N_IMAGE))
    solvable = np.array(parameters)
    errors = {}
    for law in ('flat', 'single', 'dual'):
        cols = columns(law)
        # Isolate pure-region spectral mismatch without geometry or additive bath.
        host = target['host_law']
        core = target['core_law']
        level = {}
        for name, parameters in [('wall', host), ('weak', core)]:
            real0, delta, tau, sigma = parameters
            physical = (real0 + delta/(1-2j*np.pi*F_HZ*tau*1e-12)
                        + 1j*sigma/(2*np.pi*F_HZ*EPS0))
            if name == 'wall':
                physical -= target['bath']
            matr = np.vstack((cols.real, cols.imag))
            v = np.r_[physical.real, physical.imag]
            bounds = ([0]*cols.shape[1], [10/4]+[5.8/3]*(cols.shape[1]-2)+[.70/.20])
            x = lsq_linear(matr, v, bounds=bounds, tol=1e-12).x
            # Pure-phase spectral oracle uses the same upper peak and total pole caps.
            if len(x)>2 and (3*np.sum(x[1:-1]) > 5.8 or 4*x[0]+3*np.sum(x[1:-1]) > 10):
                limit=np.zeros((2,len(x)))
                limit[0,1:-1]=3
                limit[1,:-1]=3
                limit[1,0]=4
                objective=lambda p: .5*np.sum((matr@p-v)**2)
                gradient=lambda p: matr.T@(matr@p-v)
                constrained=minimize(objective,x,jac=gradient,bounds=list(zip(*bounds)),
                                     constraints=[LinearConstraint(limit,0,[5.8,10])],
                                     method='SLSQP',options={'ftol':1e-12})
                if not constrained.success:
                    raise RuntimeError('Bounded pure-phase oracle failed')
                x=constrained.x
            cand = cols @ x
            level[name] = {'relative_spectral': relative(cand, physical),
                           'rms_absolute': float(np.linalg.norm(physical-cand)/np.sqrt(len(ALL)))}
        errors[law] = level
    # Representation-only upper reference for spectra: no positive or physical chart restriction.
    coef = lstsq(basis.toarray(), contrast.reshape(len(ALL), -1).T, cond=1e-10,
                       lapack_driver='gelsy')[0]
    recon = (basis @ coef).T.reshape(len(ALL), N_IMAGE, N_IMAGE)
    _, predicted, center, _ = weak_features(recon[SCORE_F])
    ref = field_geometry(recon, target, target['core'] >= .5, predicted, center)
    return {'id': row['id'], 'positive': row['positive'], 'host_index': row['host_index'],
            'phys_spectral': errors, 'true_wall_parameters': target['host_law'].tolist(),
            'true_weak_parameters': target['core_law'].tolist(), 'gap_degrees': int(target['gap_degrees']),
            'hard': bool(target['hard']), 'relative_spatial_spectra': relative(recon, contrast),
            'spatial_iou_using_detector': ref['iou_core'], 'spatial_weak_rms': ref['weak_complex_rms'],
            'parameter_representation_l2': relative(solvable, target['parameters'])}


def scoring_wave():
    wave = NinePointTM(N_IMAGE, SIDE, F_HZ, SOURCE_XY, RECEIVER_XY, BATH, **PML)
    for i in ALL:
        wave._geometry(i)
    return wave


def score_case(row, by_id, reference, public, predictions, thresholds, timing):
    target = dict(np.load(reference/f"{row['id']}_material.npz", allow_pickle=False))
    reference_oracle = region_oracles(target, row, None)
    rows, fields, ports = [], {}, {}
    wave = scoring_wave()
    for name in VIEW_NAMES:
        score_observation(row, by_id, name, target, wave, private=reference, public=public,
                          predictions=predictions, thresholds=thresholds, all_rows=rows,
                          hold_predictions=ports, hold_fields=fields, timing=timing)
    return rows, reference_oracle, ports, fields


def inference(public, reference, predictions, protocol, output, workers):
    audit_start = time()
    seal = sealed_records(predictions, 'blind')
    if protocol.stat().st_mtime >= seal['start_unix_s']:
        raise ValueError('Threshold freeze must predate online start')
    thresholds = json.loads(protocol.read_text())['data']
    output.mkdir(exist_ok=False, parents=True)
    targets = json.loads((reference/'labels.json').read_text())
    if len(targets) != 22 or sum(row['positive'] for row in targets) != 16:
        raise ValueError('Invalid independent cohort size or class split')
    row_groups = {}
    for row in targets:
        row_groups.setdefault(row['host_index'], []).append(row['positive'])
    if len(row_groups) != 16 or sum(len(group) == 2 and sum(group) == 1
                                     for group in row_groups.values()) != 6:
        raise ValueError('Invalid matched-negative design')
    acq = json.loads((reference/'acquisition_receipt.json').read_text())
    with np.load(predictions/seal['records'][0], allow_pickle=False) as sample:
        frozen_budget = float(json.loads(str(sample['receipt']))['budget_s'])
    if frozen_budget != seal['wall_budget_s']:
        raise ValueError('Arm and protocol budgets differ')
    all_rows, oracle = [], []
    by_id = {row['id']: row for row in targets}
    hold_predictions, hold_fields = {}, {}
    tasks = [(row, by_id, reference, public, predictions, thresholds, seal['timing']) for row in targets]
    completed = {}
    if workers == 1:
        for index, task in enumerate(tasks):
            completed[index] = score_case(*task)
            print(f'offline audit scored {len(completed)}/{len(tasks)}', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(score_case, *task):ix for ix,task in enumerate(tasks)}
            for done in as_completed(pending):
                completed[pending[done]] = done.result()
                print(f'offline audit scored {len(completed)}/{len(tasks)}', flush=True)
    for index in range(len(tasks)):
        rows, reference_oracle, ports, fields = completed[index]
        all_rows.extend(rows)
        oracle.append(reference_oracle)
        hold_predictions.update(ports)
        hold_fields.update(fields)
    with (output/'signed_scores.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=all_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    as_json(output/'spatial_and_material_model_oracles.json', oracle)
    np.savez_compressed(output/'held_predictions.npz', **hold_predictions)
    np.savez_compressed(output/'held_model_internal.npz', **hold_fields)
    as_json(output/'summary.json', bootstrap(all_rows))
    as_json(output/'OFFLINE_RECEIPT.json',
            {'scorer_start_unix_s': audit_start, 'seal_unix_s': seal['seal_unix_s'],
             'scoring_wall_s':time()-audit_start,
             'after_seal': audit_start > seal['seal_unix_s'], 'n_records': len(all_rows),
             'independent_hosts': 16, 'matched_negatives': 6,
             'max_generating_equation_residual': max(v['maximum_relative_residual']
                 for run in acq['linear_solver'].values() for v in run.values()),
             'private_acquisition_wall_s': acq['wall_s'], 'selected_physical_model': 'same NinePoint operator',
             'clean_held_source_count': len(HELD_S), 'clean_held_receiver_count': len(HELD_R)})


def score_observation(row, by_id, name, target, wave, private, public, predictions, thresholds,
                      all_rows, hold_predictions, hold_fields, timing):
    tag, cluster = row['id'], row['host_index']
    train_source, train_receiver, dose, _ = view(name)
    twin = next((r['id'] for r in by_id.values()
                 if r['host_index'] == cluster and r['positive'] != row['positive']), None)
    with np.load(private/f'{tag}_{name}.npz', allow_pickle=False) as v:
        obs = dict(v)
    with np.load(public/f'{tag}_{name}.npz', allow_pickle=False) as v:
        train = v['train']
    if twin:
        with np.load(private/f'{twin}_{name}.npz', allow_pickle=False) as p:
            twin_noise_units = np.sqrt(2)*np.linalg.norm(
                (obs['clean_train']-p['clean_train'])/obs['true_noise_rms'][:, None, None])
    else:
        twin_noise_units = np.nan
    noise_abs = np.linalg.norm(obs['train_noise'])
    drift_noise = np.linalg.norm(obs['empty_drift'])/max(noise_abs, 1e-30)
    denom_clean = np.linalg.norm(obs['clean_train'])
    for arm in ARMS:
        key = f'{tag}_{name}_{arm}'
        with np.load(predictions/f'{key}.npz', allow_pickle=False) as p:
            fit = dict(p)
        receipt = json.loads(str(fit['receipt']))
        if not (0 <= receipt['candidate_s'] <= receipt['budget_s']):
            raise ValueError(f'Out-of-time sealed candidate {key}')
        # Re-solve with the same nominal inverse operator at unseen source AND receiver coordinates.
        tick = perf_counter()
        full_ports, field = wave.forward(fit['contrast']+BATH, return_fields=True)
        held_time = perf_counter()-tick
        full_ports *= dose
        field = field[:, :, :, HELD_S]
        ports = full_ports[np.ix_(ALL, HELD_R, HELD_S)]
        hold_predictions[key] = ports.astype(np.complex64)
        source_idx = np.ix_(ALL, train_receiver, HELD_S)
        receiver_idx = np.ix_(ALL, HELD_R, train_source)
        hold_predictions[key+'_source_only'] = full_ports[source_idx].astype(np.complex64)
        hold_predictions[key+'_receiver_only'] = full_ports[receiver_idx].astype(np.complex64)
        clean_source = target['clean_full'][source_idx]*dose
        clean_receiver = target['clean_full'][receiver_idx]*dose
        # Keep for secondary scoring and exact shape audit. Full states are reproducible on demand.
        if name == 'full05' and arm in ('flat', 'single', 'dual', 'dual_staged'):
            hold_fields[key] = field.astype(np.complex64)
        score = float(fit['score'])
        threshold = thresholds[name][arm]['threshold']
        area = target['core'] >= .5
        geometry = field_geometry(fit['contrast'], target, area, fit['candidate_mask'], fit['candidate_center'])
        true_field = target['held_internal']
        internal = np.moveaxis(field, -1, 1)-true_field
        support_core = target['core_template'][None, None, :, :]
        support_wall = target['shell'][None, None, :, :]
        weak_field_error = (np.sqrt(np.sum(np.abs(internal)**2*support_core))
                            / max(1e-30, np.sqrt(np.sum(np.abs(true_field)**2*support_core))))
        wall_field_error = (np.sqrt(np.sum(np.abs(internal)**2*support_wall))
                            / max(1e-30, np.sqrt(np.sum(np.abs(true_field)**2*support_wall))))
        param_rmse = {}
        regions = {'wall': target['shell'], 'weak': target['core_template'],
                   'background': np.maximum(1-target['shell']-target['core'],0)}
        for j, param in enumerate(('einf','sum_poles','sigma')):
            for region, mask in regions.items():
                param_rmse[f'{param}_{region}_rmse'] = (root_mean_square(
                    fit['params'][j]-target['parameters'][j], mask) if len(fit['params']) else np.nan)
        pred = fit['train_prediction']
        all_rows.append({'id': tag, 'cluster': cluster, 'positive': int(row['positive']),
                         'view': name, 'arm': arm, 'hard': int(target['hard']),
                         'gap_degrees': int(target['gap_degrees']), 'score': score,
                         'threshold': threshold, 'detected': int(score >= threshold),
                         **geometry, **param_rmse, 'iou_gated': geometry['iou_core'] if score >= threshold else
                         float(not row['positive']), 'weak_internal_field_relative': float(weak_field_error),
                         'shell_internal_field_relative': float(wall_field_error),
                         'field_held_clean': relative(ports, obs['clean_held']),
                         'field_held_noisy': relative(ports, obs['noisy_held']),
                         'field_held_source_only_clean': relative(full_ports[source_idx], clean_source),
                         'field_held_receiver_only_clean': relative(full_ports[receiver_idx], clean_receiver),
                         **{f'held_clean_f{i}': v for i, v in enumerate(
                             norm_by_band(ports-obs['clean_held'])/norm_by_band(obs['clean_held']))},
                         **{f'held_source_only_clean_f{i}': v for i,v in enumerate(
                             norm_by_band(full_ports[source_idx]-clean_source)/norm_by_band(clean_source))},
                         **{f'held_receiver_only_clean_f{i}': v for i,v in enumerate(
                             norm_by_band(full_ports[receiver_idx]-clean_receiver)/norm_by_band(clean_receiver))},
                         'field_train_noisy': relative(pred, train),
                         'field_train_clean': relative(pred, obs['clean_train']),
                         'realized_train_relative_noise': float(noise_abs/denom_clean),
                         'absolute_drift_over_noise': float(drift_noise),
                         'paired_known_hypothesis_d': float(twin_noise_units),
                         'wall_s': receipt['wall_s'], 'cpu_s': receipt['cpu_s'], 'candidate_s': receipt['candidate_s'],
                         'factors': receipt['factors'],
                         'accepted_updates': sum(m.get('accepted',0) for m in receipt['stages']),
                         'homogeneous_candidate': int(not np.any(fit['contrast'])),
                         'hop_latest_band_audited': (int(receipt['stages'][len(ALL)]['complete'])
                                                     if arm=='hop' else 0),
                         'hop_alternate_global_is_homogeneous': (int(not np.any(fit['hop_global_choice']))
                                                                 if arm=='hop' else 0),
                         'staged_accepted_low': receipt['stages'][0]['accepted'] if arm=='dual_staged' else 0,
                         'staged_accepted_joint': receipt['stages'][1]['accepted'] if arm=='dual_staged' else 0,
                         'staged_shell_soft_pixels': receipt['shell_soft_pixels'],
                         'source_rhs': receipt['source_rhs'],
                         'transpose_rhs': receipt['ordinary_transpose_rhs'],
                         'held_predictions_wall_s': held_time,
                         'worker_setup_s_allocated': receipt['shared_worker_setup_s']/receipt['worker_task_count'],
                         'input_load_wall_s': receipt['public_input_load_s'],
                         'overrun_s': receipt['overrun_s'],
                         'output_emission_s': timing[key+'.npz']['emission_s'],
                         'all_required_wall_s': timing[key+'.npz']['all_required_wall_s']})


def binomial_interval(hits, n):
    low = float(beta.ppf(.025, hits, n-hits+1)) if hits else 0.
    high = float(beta.ppf(.975, hits+1, n-hits)) if hits < n else 1.
    return [low, high]


def auc_pairs(array, a):
    x = array[a, 0]
    y = array[a, 1]
    y = y[np.isfinite(y)]
    if not len(y):
        return np.nan
    return float(np.mean((x[:, None] > y).astype(float) + .5*(x[:, None] == y)))


def bootstrap(rows):
    hosts = np.arange(16)
    draws = np.random.default_rng(2102026).integers(0, 16, (BOOTSTRAPS, 16))
    summary = {'bootstrap_reps': BOOTSTRAPS, 'unit': 'independent host, linked core-positive and core-negative',
               'by_view': {}, 'within_host_auc_paired': {}, 'contrasts': {}}
    continuous = ('relative_material', 'weak_complex_rms', 'weak_complex_relative', 'iou_core', 'iou_gated',
                  'physical_contrast_abs_error', 'physical_contrast_relative_error',
                  'physical_weak_delta_real', 'true_weak_delta_real',
                  'location_mm', 'location_in_core_radii', 'weak_internal_field_relative', 'shell_internal_field_relative',
                  'field_held_clean', 'field_held_noisy', 'field_held_source_only_clean',
                  'field_held_receiver_only_clean', 'field_train_clean', 'field_train_noisy',
                  'wall_s', 'cpu_s', 'factors', 'candidate_s', 'worker_setup_s_allocated',
                  'all_required_wall_s', 'output_emission_s', 'accepted_updates', 'staged_accepted_low',
                  'staged_accepted_joint', 'staged_shell_soft_pixels',
                  'held_predictions_wall_s', 'realized_train_relative_noise')
    samples = {}
    score_views = {}
    alarm_views = {}
    for name in VIEW_NAMES:
        summary['by_view'][name] = {}
        summary['contrasts'][name] = {}
        for arm in ARMS:
            selected = [r for r in rows if r['view'] == name and r['arm'] == arm]
            pos = sorted([r for r in selected if r['positive']], key=lambda r: r['cluster'])
            neg = [r for r in selected if not r['positive']]
            score = np.full((16, 2), np.nan)
            for record in selected:
                score[record['cluster'], int(not record['positive'])] = record['score']
            false_pos = sum(r['detected'] for r in neg)
            true_pos = sum(r['detected'] for r in pos)
            score_views[name, arm] = score
            alarm_views[name, arm] = {r['id'] for r in selected if not r['positive'] and r['detected']}
            pair_mask = np.isfinite(score[:, 1])
            pair_wins = float(np.mean((score[pair_mask, 0] > score[pair_mask, 1])
                                     + .5*(score[pair_mask, 0] == score[pair_mask, 1])))
            auc_draws = np.array([auc_pairs(score, draw) for draw in draws])
            table = {'roc_auc': auc_pairs(score, hosts), 'roc_auc_95': np.nanpercentile(auc_draws, [2.5, 97.5]).tolist(),
                     'paired_host_win_rate': pair_wins, 'false_pos': false_pos, 'false_pos_n': len(neg),
                     'fpr': false_pos/len(neg), 'fpr_95_exact': binomial_interval(false_pos, len(neg)),
                     'true_pos': true_pos, 'true_pos_n': len(pos), 'tpr': true_pos/len(pos),
                     'tpr_95_exact': binomial_interval(true_pos, len(pos))}
            pack = {}
            for key in continuous:
                vals = np.array([r[key] for r in pos])
                table[key] = {'mean': float(vals.mean()), 'median': float(np.median(vals)),
                              'mean_95': np.percentile(vals[draws].mean(axis=1), [2.5, 97.5]).tolist()}
                pack[key] = (vals.mean(), vals[draws].mean(axis=1))
            samples[name, arm] = {'roc_auc': (table['roc_auc'], auc_draws), **pack}
            summary['by_view'][name][arm] = table
        comparisons = [('dual', a) for a in ('flat', 'hop', 'independent', 'single')]
        comparisons += [('dual_staged', 'dual')]
        for a, b in comparisons:
            delta = {}
            for key in ('roc_auc', 'weak_complex_rms', 'iou_core', 'iou_gated',
                        'physical_contrast_abs_error', 'field_held_clean'):
                va, da = samples[name, a][key]
                vb, db = samples[name, b][key]
                delta[key] = {'delta': float(va-vb), 'ci_95': np.nanpercentile(da-db, [2.5, 97.5]).tolist()}
            summary['contrasts'][name][f'{a}_minus_{b}'] = delta
    summary['four_view_equal_weight'] = {}
    summary['four_view_equal_weight_contrasts'] = {}
    for arm in ARMS:
        means = {}
        member_vals = {}
        pooled_score = np.mean([score_views[name, arm] for name in VIEW_NAMES],axis=0)
        pooled_auc = auc_pairs(pooled_score, hosts)
        pooled_samples = np.array([auc_pairs(pooled_score, draw) for draw in draws])
        samples['four_equal',arm,'roc_auc'] = (pooled_auc, pooled_samples)
        means['roc_auc'] = {'mean':pooled_auc, 'ci_95':np.nanpercentile(pooled_samples,[2.5,97.5]).tolist()}
        any_alarm = len(set.union(*(alarm_views[name,arm] for name in VIEW_NAMES)))
        means['any_view_fpr'] = {'hits':any_alarm, 'n':6, 'rate':any_alarm/6,
                                 'exact_95':binomial_interval(any_alarm,6)}
        for key in samples[VIEW_NAMES[0],arm]:
            if key == 'roc_auc':
                continue
            matched = [samples[name,arm][key] for name in VIEW_NAMES]
            v = np.mean([p[0] for p in matched])
            simulated = np.mean([p[1] for p in matched], axis=0)
            member_vals[key] = np.array([np.mean([r[key] for r in rows
                if r['positive'] and r['cluster']==host and r['arm']==arm]) for host in hosts])
            means[key] = {'mean':float(v), 'median_host_mean':float(np.median(member_vals[key])),
                          'ci_95':np.nanpercentile(simulated, [2.5,97.5]).tolist()}
            samples['four_equal',arm,key] = (v, simulated)
        summary['four_view_equal_weight'][arm] = means
    comparisons = [('dual', a) for a in ('flat','hop','independent','single')]
    comparisons += [('dual_staged','dual')]
    for a, b in comparisons:
        result = {}
        for key in ('roc_auc','weak_complex_rms','iou_core','iou_gated',
                    'physical_contrast_abs_error','physical_contrast_relative_error',
                    'location_in_core_radii','field_held_clean','field_held_source_only_clean',
                    'field_held_receiver_only_clean'):
            va, da = samples['four_equal',a,key]
            vb, db = samples['four_equal',b,key]
            result[key] = {'delta':float(va-vb), 'ci_95':np.nanpercentile(da-db,[2.5,97.5]).tolist()}
        summary['four_view_equal_weight_contrasts'][f'{a}_minus_{b}'] = result
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    cal = sub.add_parser('calibrate')
    for key in ('sealed', 'reference', 'output'):
        cal.add_argument(key, type=Path)
    cal.add_argument('--hop-supplement', type=Path)
    sc = sub.add_parser('blind')
    for key in ('public', 'reference', 'sealed', 'protocol', 'output'):
        sc.add_argument(key, type=Path)
    sc.add_argument('--workers', type=int, default=1)
    o = p.parse_args()
    if o.command == 'calibrate':
        frozen_thresholds(o.sealed, o.reference, o.output, o.hop_supplement)
    else:
        inference(o.public, o.reference, o.sealed, o.protocol, o.output, o.workers)
