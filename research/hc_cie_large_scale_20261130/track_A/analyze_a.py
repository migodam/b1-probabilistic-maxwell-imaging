"""Track A analysis of paid receipts and explicitly sealed scores.

The default mode can inspect timings and original training-port audits.
Pass --sealed before passing score or material data from offline evaluation.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from large_data import ARMS as LAYOUTS
from large_data import SCALES, STRESS_PEAKS, _atomic_json, _json_ready, band_plan, load_offline
from report_tables_a import write_tables
from run_a import jobs, parse_values, paths


METHODS = ('soft_cie', 'vl_cie', 'fh_cie', 'fh_vl_cie')
PANELS = ('development', 'main', 'sampling', 'contrast')
DEFAULT_INDICES = {'development': '0', 'main': '0:12', 'sampling': '0:12', 'contrast': '0:4'}
NAMES = {'soft_cie': 'Soft-CIE', 'vl_cie': 'VL-CIE', 'fh_cie': 'FH-CIE',
         'fh_vl_cie': 'FH-VL-CIE', 'helmholtz9': 'Helmholtz 9-point',
         'helmholtz5': 'Helmholtz 5-point', 'periodic_gmres': 'Periodic GMRES',
         'fft_bicgstab': 'FFT BiCGSTAB', 'dense_lu': 'Dense LU'}
COLORS = dict(zip(NAMES, ('#687380', '#e88323', '#2674ad', '#9b3991',
                         '#237656', '#7c99c1', '#ed894b', '#9b3991', '#687380')))
NAMES['helmholtz9_support'] = 'Helmholtz 9-point with support elimination'
COLORS['helmholtz9_support'] = '#006e9d'
SCORE_METRICS = (
    'rel_l2', 'int_l2', 'bg_l2', 'iou', 'nrmse',
    'held_source_seen_rx_clean', 'held_source_seen_rx_noisy',
    'held_source_common_rx_clean', 'held_source_common_rx_noisy',
    'coarse_truth_held_source_seen_rx_clean', 'coarse_truth_held_source_common_rx_clean',
    'raw_rel_l2', 'raw_int_l2', 'raw_bg_l2', 'raw_iou',
    'raw_held_source_seen_rx_clean', 'raw_held_source_common_rx_clean',
    'hop_rel_l2', 'hop_int_l2', 'hop_bg_l2', 'hop_iou',
    'selected_train_res', 'wall_s', 'CPU_s', 'device_stream_elapsed_s',
    'wall_with_prediction_write_s', 'selected_wall_s', 'updates', 'peak_torch_allocated_bytes',
    'FFT_2D', 'LU', 'GMRES_iterations', 'GMRES_iteration_rhs', 'state_audits', 'reused_adjoint_factors',
    'realized_training_noise',
)
PAIR_METRICS = ('success', *SCORE_METRICS[:10], 'raw_rel_l2', 'raw_int_l2', 'raw_bg_l2',
                'raw_iou', 'hop_rel_l2', 'hop_iou', 'selected_train_res', 'wall_s',
                'FFT_2D', 'LU', 'GMRES_iteration_rhs')
CLOCK_MATERIAL_METRICS = ('rel_l2', 'int_l2', 'bg_l2', 'iou')
METHOD_PAIRS = (('fh_vl_cie', 'fh_cie'), ('vl_cie', 'soft_cie'),
                ('fh_cie', 'soft_cie'), ('fh_vl_cie', 'vl_cie'))
BOOTSTRAP_SEED = 2026113058
BOOTSTRAP_REPEATS = 10000


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def numeric(value):
    if isinstance(value, (bool, int, float, np.number)) and np.isfinite(value):
        return float(value)
    return None


def csv_value(word):
    if word == '':
        return None
    if word in ('True', 'False'):
        return word == 'True'
    try:
        return int(word)
    except ValueError:
        try:
            return numeric(float(word))
        except ValueError:
            return word


def read_scores(roots, panel):
    result = {}
    for root in roots:
        path = root if root.is_file() and root.stem == panel else root / f'{panel}.csv'
        if not path.is_file():
            continue
        with path.open(newline='', encoding='utf-8') as file:
            for raw in csv.DictReader(file):
                score = {name: csv_value(value) for name, value in raw.items()}
                task = tuple(score[name] for name in ('case_id', 'side', 'sampling', 'arm'))
                if task in result and result[task][0] != score:
                    raise ValueError(f'Different scores for the same view {task}')
                result[task] = score, path.parent
    return result


def prediction_paths(roots, task):
    matches = [paths(directory, *task) for directory in roots]
    matches = [(prediction if prediction.is_file() else None, receipt if receipt.is_file() else None)
               for prediction, receipt in matches]
    complete = [(p, r) for p, r in matches if p is not None and r is not None]
    if complete:
        first = complete[0]
        for _, receipt in complete[1:]:
            if receipt.read_bytes() != first[1].read_bytes():
                raise ValueError(f'Different prediction receipts for the same view {task}')
        return first
    return next(iter((p, r) for p, r in matches if p is not None or r is not None), (None, None))


def object_id(case_id):
    return case_id.split('__')[0].split('_p')[0]


def scale_of(case_id):
    return int(case_id.split('__')[1][:-1])


def view_title(case_id, side):
    material = object_id(case_id).rsplit('_', 1)[-1]
    return f'{scale_of(case_id)}λ · {side}² · Material {material}'


def stage_depths(high):
    return {event['stage'].removesuffix('_exit'): event['optical_depth']
            for event in high.get('events', []) if 'optical_depth' in event}


def summarize_run(record):
    high = record['high']
    stages = stage_depths(high)
    selected = high.get('selected') or {}
    raw = high.get('before_polish') or {}
    events = high['events']
    audits = [e for e in events if 'qualified' in e]
    phase = selected.get('phase') or {}
    anchor = next((e for e in events if e['stage'] == 'hop_affine_current'), {})
    hop = next((e for e in events if e['stage'] == 'hop_warm_material'), {})
    air = next((e for e in events if e['stage'] == 'air' and 'array_index' in e), {})
    low = (record.get('low') or {}).get('selected') or {}
    return dict(
        selected_stage=selected.get('stage'), selected_optical_depth=stages.get(selected.get('stage')),
        selected_nonzero_material=selected.get('solve_method') not in (None, 'exact_air'),
        raw_stage=raw.get('stage'), raw_optical_depth=stages.get(raw.get('stage')),
        max_original_residual=selected.get('max_original_residual'),
        selected_phase=phase, warm_material_phase=hop.get('phase'),
        warm_material_train_res=hop.get('train_res'),
        warm_material_paid_phi=hop.get('phi') if 'array_index' in hop else None,
        air_paid_phi=air.get('phi'),
        low_selected_train_res=low.get('train_res'), low_selected_paid_wall=low.get('paid_wall'),
        selected_train_res=selected.get('train_res'), selected_phi=selected.get('phi'),
        paid_positive_depth_audits=sum(e.get('array_index') is not None and
                                      stages.get(e['stage'], 0) > 0 for e in events),
        completed_depth_updates={e['stage'].removesuffix('_exit'): dict(
            optical_depth=e['optical_depth'], updates=e.get('stage_updates'), paid_wall=e.get('paid_wall'))
            for e in events if 'optical_depth' in e},
        audit_outcomes=dict(paid=sum('array_index' in e for e in audits),
                            unqualified=sum(not e['qualified'] for e in audits),
                            time_rejected=sum(e.get('accepted_time') is False for e in audits)),
        **{key: anchor.get(key) for key in ('original_affine_state_defect',
            'projected_counterfactual_current_relative_error',
            'projected_counterfactual_port_relative_error', 'projected_counterfactual_state_defect')})


def timed_trajectory(record, offline):
    events = [e for e in record['high']['events'] if 'array_index' in e]
    lookup = {(e['paid_wall'], e['stage']): e for e in offline} if offline is not None else {}
    if offline is not None and (len(lookup) != len(offline) or len(events) != len(offline)):
        raise ValueError('The sealed candidate scores do not match the original paid audit count')
    points = []
    for event in events:
        point = {name: event.get(name) for name in ('stage', 'paid_wall', 'paid_cpu', 'array_index',
                                                   'updates', 'incumbent', 'phi', 'train_res',
                                                   'max_original_residual', 'phase')}
        point['eligible'] = (
            event.get('qualified') is True and event.get('accepted_time') is True
            and event['paid_wall'] <= record['budget_s']
            and event.get('low_recheck', {}).get('pass', True) is True
        )
        matched = lookup.get((event['paid_wall'], event['stage']))
        if offline is not None and (matched is None or any(matched[k] != event[k] for k in ('phi', 'train_res'))):
            raise ValueError('The sealed candidate score differs from its original audit receipt')
        for name in ('rel_l2', 'int_l2', 'bg_l2', 'iou', 'nrmse'):
            point[name] = (matched or {}).get(name)
        points.append(point)
    return points


def collect(panel, planned, prediction_roots, scores):
    rows, trajectories, artifacts = [], [], {}
    for task in planned:
        case, side, sampling, arm = task
        scale = scale_of(case)
        ports = band_plan(scale, SCALES[scale]['electrical'][-1])['layouts'][sampling]
        nt, nr = map(len, ports)
        row = dict(panel=panel, case_id=case, material_cluster=object_id(case), scale=scale,
                   side=side, sampling=sampling, arm=arm, nt=nt, nr=nr,
                   tx_over_two_ka=nt/(2*np.pi*scale), success=None, qualified=None)
        if panel == 'contrast':
            row['peak'] = float(case.split('_p')[1].split('__')[0])
        prediction, receipt_path = prediction_paths(prediction_roots, task)
        scored, score_root = scores.get(task, (None, None))
        if scored is not None and (prediction is None or receipt_path is None):
            raise ValueError(f'Score has no corresponding sealed prediction bundle {task}')
        if receipt_path is None:
            row['status'] = 'prediction_without_receipt' if prediction else 'missing_prediction'
        else:
            record = read_json(receipt_path)
            if any(row[key] != record[key] for key in ('case_id', 'side', 'sampling', 'arm', 'nt', 'nr')):
                raise ValueError(f'Prediction metadata differs from frozen acquisition {task}')
            # A receipt alone is still counted as an incomplete prediction bundle.
            row.update({key: record.get(key) for key in ('budget_s', 'wall_s', 'CPU_s', 'device',
                'device_stream_elapsed_s', 'selected_wall_s', 'stop_reason', 'wall_with_prediction_write_s')})
            row.update(qualified=record.get('accepted'), settings=record.get('settings'),
                       updates=record['high']['updates'], **summarize_run(record))
            organic_status = 'unscored' if record.get('accepted') else 'unqualified_original'
            row['status'] = organic_status if prediction is not None else 'missing_prediction_archive'
            row['success'] = False if prediction is not None and not record.get('accepted') else None
            if prediction is not None:
                artifacts[task] = prediction
            offline = None
            if scored is not None:
                if scored.get('qualified') != record.get('accepted'):
                    raise ValueError(f'Scored qualification does not match the original audit {task}')
                row.update(scored)
                row['status'] = 'scored' if row['qualified'] else 'scored_unqualified_original'
                held = score_root/'heldout'/prediction.with_suffix('.json').name
                if held.is_file():
                    proof = read_json(held)
                    offline = proof.get('paid_material_trajectory')
                    row['heldout_proof_included'] = True
                else:
                    row['heldout_proof_included'] = False
            trajectory = timed_trajectory(record, offline)
            if trajectory or offline is not None:
                trajectories.append(dict(panel=panel, case_id=case, side=side, sampling=sampling,
                                         arm=arm, device=row['device'], settings=row['settings'],
                                         budget_s=row['budget_s'], scored=offline is not None,
                                         selected_index=(record['high']['selected'] or {}).get('array_index'),
                                         points=trajectory))
        if row.get('success') is not None and not isinstance(row['success'], bool):
            raise ValueError(f'Score success must be declared True or False {task}')
        rows.append(row)
    return rows, trajectories, artifacts


def distribution(values):
    x = np.array([number for value in values if (number := numeric(value)) is not None])
    if not x.size:
        return dict(n=0, mean=None, median=None, q25=None, q75=None, minimum=None, maximum=None)
    q25, q75 = np.quantile(x, [.25, .75])
    return dict(n=int(x.size), mean=float(x.mean()), median=float(np.median(x)),
                q25=float(q25), q75=float(q75), minimum=float(x.min()), maximum=float(x.max()))


def grouped(rows, *keys):
    cells = defaultdict(list)
    for row in rows:
        cells[tuple(row[key] for key in keys)].append(row)
    return cells


def clustered_ci(values_by_material):
    material_means = [float(np.mean(values)) for _, values in sorted(values_by_material.items())]
    n = len(material_means)
    if n == 0:
        return dict(independent_n=0, mean=None, ci95=None)
    values = np.asarray(material_means)
    seed = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = seed.choice(values, size=(BOOTSTRAP_REPEATS, n), replace=True).mean(axis=1) if n > 1 else None
    return dict(independent_n=n, mean=float(values.mean()),
                ci95=None if sampled is None else np.quantile(sampled, [.025, .975]).tolist())


def success_summary(rows):
    known = [r for r in rows if r.get('success') is not None]
    successes = sum(r['success'] for r in known)
    expected = len(rows)
    by_object = grouped(rows, 'material_cluster')
    lower, upper = [], []
    for object_rows in by_object.values():
        decided = [r['success'] for r in object_rows if r.get('success') is not None]
        lower.append(sum(decided) / len(object_rows))
        upper.append((sum(decided)+len(object_rows)-len(decided)) / len(object_rows))
    budgets = sorted({row['budget_s'] for row in rows if numeric(row.get('budget_s')) is not None})
    complete = expected == len(known)
    primary = (clustered_ci({key[0]: [r['success'] for r in members] for key, members in by_object.items()})
               if complete and len(budgets) <= 1 else dict(independent_n=len(by_object), mean=None, ci95=None))
    exact = None
    if complete and len(budgets) <= 1 and expected == len(by_object):
        from scipy.stats import beta
        exact = [float(beta.ppf(.025, successes, expected-successes+1)) if successes else 0.,
                 float(beta.ppf(.975, successes+1, expected-successes)) if successes < expected else 1.]
    return dict(planned_rows=expected, decided_rows=len(known), successes=successes,
                missing_rows=expected-len(known), independent_planned=len(by_object), complete=complete,
                known_failure_rows=len(known)-successes, observed_rate=successes/len(known) if known else None,
                cluster_completion_bounds=[float(np.mean(lower)), float(np.mean(upper))],
                wall_budget_s=budgets, common_wall_budget=len(budgets) <= 1,
                primary=primary, one_view_per_material_exact_ci95=exact,
                status_counts=dict(Counter(r['status'] for r in rows)))


def sampling_summary(rows):
    result = []
    for keys in (('scale', 'side', 'sampling', 'arm'), ('scale', 'sampling', 'arm')):
        for group, members in sorted(grouped(rows, *keys).items()):
            example = members[0]
            label = dict(zip(keys, group))
            result.append(dict(label, nt=example['nt'], nr=example['nr'],
                               tx_over_two_ka=example['tx_over_two_ka'],
                               fixed_full_rx=example['sampling'] != 'legacy_12x24',
                               **success_summary(members)))
    return result


def same_contract(treatment, control):
    if treatment.get('budget_s') is None or control.get('budget_s') is None:
        return None
    if treatment['budget_s'] != control['budget_s'] or treatment.get('device') != control.get('device'):
        return False
    if treatment.get('settings') is None or control.get('settings') is None:
        return None
    return treatment['settings'] == control['settings']


def pair_values(pairs, metric):
    values, grouped_observed = [], defaultdict(list)
    for treatment, control, match in pairs:
        t, c = numeric(treatment.get(metric)), numeric(control.get(metric))
        if match is not True or t is None or c is None:
            continue
        favored_high = metric == 'success' or metric.endswith('iou')
        delta = t-c if favored_high else c-t
        values.append(delta)
        grouped_observed[treatment['material_cluster']].append(delta)
    # Use all matched views for each included material in the reported interval.
    # A cohort-level result requires every scheduled pair. Partial estimates are descriptive.
    cluster = clustered_ci(grouped_observed)
    return dict(matched_with_metric=len(values), scheduled_pairs=len(pairs), **cluster,
                complete=len(values) == len(pairs),
                wins=sum(v > 1e-12 for v in values), ties=sum(abs(v) <= 1e-12 for v in values),
                losses=sum(v < -1e-12 for v in values), median_view_delta=distribution(values)['median'])


def make_pairs(rows, focus, control, *, between='arm'):
    keys = ('case_id', 'side', 'sampling') if between == 'arm' else ('case_id', 'side', 'arm')
    result = []
    for _, members in sorted(grouped(rows, *keys).items()):
        arms = {r[between]: r for r in members}
        if focus in arms and control in arms:
            t, c = arms[focus], arms[control]
            result.append((t, c, same_contract(t, c)))
    return result


def summarize_pairs(rows, arms, metrics, between='arm'):
    result = []
    for focus, control in arms:
        for scale in (None, *sorted({r['scale'] for r in rows})):
            scope = [row for row in rows if scale is None or scale == row['scale']]
            pairs = make_pairs(scope, focus, control, between=between)
            if not pairs:
                continue
            result.append(dict(treatment=focus, control=control, scale=scale,
                               scheduled_pairs=len(pairs),
                               individually_paired_materials=len({t['material_cluster'] for t, _, _ in pairs}),
                               equal_contract_pairs=sum(match is True for _, _, match in pairs),
                               mismatched_contract_pairs=sum(match is False for _, _, match in pairs),
                               unknown_contract_pairs=sum(match is None for _, _, match in pairs),
                               metrics={metric: pair_values(pairs, metric) for metric in metrics}))
    return result


def method_summary(rows):
    summary = []
    for keys in (('arm',), ('scale', 'side', 'arm')):
        for group, subset in sorted(grouped(rows, *keys).items()):
            summary.append(dict(zip(keys, group)) | dict(
                success=success_summary(subset),
                heldout_qualified_rows=sum(row.get('heldout_qualified') is True for row in subset),
                heldout_unqualified_rows=sum(row.get('heldout_qualified') is False for row in subset),
                metrics={k: distribution(r.get(k) for r in subset) for k in SCORE_METRICS},
                original_selected_stage_counts=dict(Counter(r.get('selected_stage') or 'unavailable' for r in subset)),
                selected_paid_positive_depth_rows=sum(numeric(r.get('selected_optical_depth')) is not None
                    and r['selected_optical_depth'] > 0 for r in subset),
                rows_with_paid_positive_depth=sum(r.get('paid_positive_depth_audits', 0) > 0 for r in subset),
                selected_nonzero_material_rows=sum(r.get('selected_nonzero_material') is True for r in subset)))
    return summary


def anchor_pair_details(rows, artifacts):
    detail = []
    for t, c, match in make_pairs(rows, 'fh_vl_cie', 'fh_cie'):
        result = dict(case_id=t['case_id'], scale=t['scale'], side=t['side'], sampling=t['sampling'],
                      matched=match, same_hop_material=None, relative_hop_material_difference=None)
        if artifacts and match is True:
            path_t = artifacts.get((t['case_id'], t['side'], t['sampling'], t['arm']))
            path_c = artifacts.get((c['case_id'], c['side'], c['sampling'], c['arm']))
            if path_t is not None and path_c is not None:
                with np.load(path_t, allow_pickle=False) as at, np.load(path_c, allow_pickle=False) as ac:
                    mt, mc = at['material_after_hop'], ac['material_after_hop']
                result.update(same_hop_material=bool(np.array_equal(mt, mc)),
                              nonzero_hop_material=bool(np.any(mt) and np.any(mc)),
                              relative_hop_material_difference=float(
                                  np.linalg.norm(mt-mc)/max(np.linalg.norm(mt), np.linalg.norm(mc), 1e-30)))
        for name, row in (('fh_vl_cie', t), ('fh_cie', c)):
            result[name] = {key: row.get(key) for key in ('low_selected_train_res', 'warm_material_train_res',
                'warm_material_phase', 'selected_phase', 'selected_stage', 'selected_optical_depth',
                'paid_positive_depth_audits', 'original_affine_state_defect',
                'projected_counterfactual_current_relative_error', 'projected_counterfactual_port_relative_error')}
        detail.append(result)
    return detail


def material_gate(row, prefix=''):
    whole, interior, iou = (numeric(row.get(prefix+key)) for key in ('rel_l2', 'int_l2', 'iou'))
    if whole is None or interior is None or iou is None:
        return None
    return whole <= .5 and interior <= .5 and iou >= .7


def endpoint_delta(treatment, control, prefix):
    keys = ('held_source_common_rx_clean', *CLOCK_MATERIAL_METRICS)
    values = {key: (numeric(treatment.get(prefix+key)), numeric(control.get(prefix+key))) for key in keys}
    if any(t is None or c is None for t, c in values.values()):
        return None
    return {key: t-c for key, (t, c) in values.items()}


def endpoint_joint_counts(pairs, period):
    """Count joint score changes using the same numerical tie floor as the paired tables."""
    delta = [row[period] for row in pairs if row[period] is not None]
    improved = [v for v in delta if v['held_source_common_rx_clean'] < -1e-12]
    # Orient the three primary material changes so that negative means improvement.
    geometry = [(v['rel_l2'], v['int_l2'], -v['iou']) for v in improved]
    return dict(scored=len(delta), field_improved=len(improved),
                field_and_all_material_improved=sum(max(g) < -1e-12 for g in geometry),
                field_improved_and_any_material_worsened=sum(max(g) > 1e-12 for g in geometry))


def matched_hop_evidence(rows, anchors, trajectories):
    """Identify positive-depth audited candidates and paired endpoint score changes."""
    def view(row):
        return row['case_id'], row['side'], row['sampling']

    by_arm = {(*view(row), row['arm']): row for row in rows}
    paid = {(*view(path), path['arm']): path['points'] for path in trajectories if path['scored']}
    records = []
    for anchor in anchors:
        if anchor['matched'] is not True:
            continue
        key = view(anchor)
        treatment, control = (by_arm[(*key, arm)] for arm in ('fh_vl_cie', 'fh_cie'))
        points = paid.get((*key, 'fh_vl_cie'))
        exposure = None
        if points is not None:
            depths = {stage: value['optical_depth'] for stage, value in
                      treatment['completed_depth_updates'].items()}
            positive = [point for point in points if depths.get(point['stage'], 0.) > 0.]
            if len(positive) != treatment['paid_positive_depth_audits']:
                raise ValueError(f'Positive-depth audits differ from the original receipt for {key}')
            warm_pass = material_gate(treatment, 'hop_')
            qualifying = [point['array_index'] for point in positive
                          if point['eligible'] and material_gate(point) is True]
            exposure = dict(audited_indices=[point['array_index'] for point in positive],
                            incumbent_indices=[point['array_index'] for point in positive if point['incumbent']],
                            material_qualified_indices=qualifying, warm_qualified=warm_pass,
                            new_positive_depth_recovery=(bool(qualifying) and not warm_pass
                                                         if warm_pass is not None else None),
                            before_polish_stage=treatment['raw_stage'],
                            before_polish_depth=treatment['raw_optical_depth'],
                            selected_stage=treatment['selected_stage'],
                            selected_depth=treatment['selected_optical_depth'])
        records.append({k: anchor[k] for k in ('case_id', 'scale', 'side', 'sampling',
                                              'same_hop_material', 'relative_hop_material_difference')}
                       | dict(material_cluster=treatment['material_cluster'],
                              before_polish=endpoint_delta(treatment, control, 'raw_'),
                              selected=endpoint_delta(treatment, control, ''), positive_depth=exposure))
    groups = []
    for (scale, side), cell in sorted(grouped(records, 'scale', 'side').items()):
        for scope, pairs in (('all', cell), ('identical_warm', [r for r in cell if r['same_hop_material'] is True])):
            exposures = [r['positive_depth'] for r in pairs if r['positive_depth'] is not None]
            groups.append(dict(scale=scale, side=side, scope=scope, pairs=len(pairs),
                               independent_materials=len({r['material_cluster'] for r in pairs}),
                               before_polish=endpoint_joint_counts(pairs, 'before_polish'),
                               selected=endpoint_joint_counts(pairs, 'selected'),
                               depth_receipts=len(exposures),
                               positive_depth_audits=sum(len(r['audited_indices']) for r in exposures),
                               positive_depth_incumbents=sum(len(r['incumbent_indices']) for r in exposures),
                               paths_with_positive_depth_incumbent=sum(bool(r['incumbent_indices']) for r in exposures),
                               positive_depth_material_qualified=sum(len(r['material_qualified_indices'])
                                                                    for r in exposures),
                               paths_with_new_positive_depth_recovery=sum(r['new_positive_depth_recovery'] is True
                                                                         for r in exposures),
                               positive_before_polish=sum((r['before_polish_depth'] or 0.) > 0. for r in exposures),
                               positive_selected=sum((r['selected_depth'] or 0.) > 0. for r in exposures)))
    return dict(rows=records, by_grid=groups, delta='FH-VL-CIE minus FH-CIE')


def contrast_summary(rows):
    return [dict(scale=scale, side=side, arm=arm, peak=peak, **success_summary(members),
                 metrics={key: distribution(row.get(key) for row in members)
                          for key in ('rel_l2', 'int_l2', 'bg_l2', 'iou', 'held_source_common_rx_clean',
                                      'wall_s', 'GMRES_iteration_rhs')},
                 per_material=[{k: row.get(k) for k in ('case_id', 'material_cluster', 'family', 'success',
                      'status', 'rel_l2', 'int_l2', 'bg_l2', 'iou', 'held_source_common_rx_clean', 'stop_reason')}
                               for row in members])
            for (scale, side, arm, peak), members in sorted(grouped(rows, 'scale', 'side', 'arm', 'peak').items())]


def contrast_paths(rows):
    """Keep each fixed material's adjacent tested changes in recovery."""
    fields = ('case_id', 'sampling', 'status', 'success', 'qualified', 'rel_l2', 'int_l2', 'bg_l2',
              'iou', 'held_source_common_rx_clean', 'stop_reason')
    paths = []
    for (scale, side, material), members in sorted(grouped(rows, 'scale', 'side', 'material_cluster').items()):
        family = next((row['family'] for row in members if row.get('family')), None)
        arms = {}
        for (arm,), observations in sorted(grouped(members, 'arm').items()):
            at_peak = {row['peak']: row for row in observations}
            if len(at_peak) != len(observations) or set(at_peak)-set(STRESS_PEAKS):
                raise ValueError(f'Duplicate or unexpected peak for {material}/{scale}/{side}/{arm}')
            levels = [dict(peak=peak, **{key: at_peak.get(peak, {}).get(key) for key in fields})
                      for peak in STRESS_PEAKS]
            lost, regained = [], []
            for lower, upper in zip(levels, levels[1:]):
                states = lower['success'], upper['success']
                if states == (True, False):
                    lost.append([lower['peak'], upper['peak']])
                elif states == (False, True):
                    regained.append([lower['peak'], upper['peak']])
            arms[arm] = dict(levels=levels, recovery_lost=lost, recovery_gained=regained)
        paths.append(dict(scale=scale, side=side, material_cluster=material, family=family, arms=arms))
    return paths


def sampling_warm_starts(rows, artifacts):
    result = []
    for (case, side, arm), members in sorted(grouped(rows, 'case_id', 'side', 'arm').items()):
        warm = {}
        for row in members:
            layout = row['sampling']
            path = artifacts.get((case, side, layout, arm))
            if path is not None:
                with np.load(path, allow_pickle=False) as prediction:
                    warm[layout] = prediction['material_after_hop']
        reference = warm.get('tx12_full_rx')
        if reference is None:
            continue
        for row in members:
            layout = row['sampling']
            if layout == 'tx12_full_rx' or layout not in warm:
                continue
            candidate = warm[layout]
            result.append(dict(case_id=case, side=side, arm=arm, sampling=layout, scale=row['scale'],
                               relative_warm_material_difference=float(np.linalg.norm(candidate-reference)/
                                   max(np.linalg.norm(candidate), np.linalg.norm(reference), 1e-30)),
                               identical_warm_material=bool(np.array_equal(candidate, reference)),
                               warm_rel_l2=row.get('hop_rel_l2'), warm_int_l2=row.get('hop_int_l2'),
                               warm_iou=row.get('hop_iou'), success=row.get('success')))
    return result


def warm_recovery_transitions(rows):
    """Count material recovery at high frequency relative to its sealed entry state."""
    hopping = [row for row in rows if row['arm'] in ('fh_cie', 'fh_vl_cie')]
    result = []
    for (scale, side, layout, arm), members in sorted(
            grouped(hopping, 'scale', 'side', 'sampling', 'arm').items()):
        cases = {key: [] for key in ('retained', 'new_recovery', 'lost_recovery', 'both_failed', 'unknown')}
        for row in members:
            before = [numeric(row.get('hop_'+key)) for key in ('rel_l2', 'int_l2', 'iou')]
            after = row.get('success')
            if after is None or any(value is None for value in before):
                state = 'unknown'
            else:
                first = before[0] <= .5 and before[1] <= .5 and before[2] >= .7
                state = {
                    (True, True): 'retained', (False, True): 'new_recovery',
                    (True, False): 'lost_recovery', (False, False): 'both_failed',
                }[first, after]
            cases[state].append(row['case_id'])
        result.append(dict(scale=scale, side=side, sampling=layout, arm=arm, expected=len(members),
                           counts={key: len(ids) for key, ids in cases.items()}, case_ids=cases))
    return result


def warm_target_strata(rows):
    """Describe material outcomes by the paid, public, original warm-vs-air comparison."""
    hopping = [row for row in rows if row['arm'] in ('fh_cie', 'fh_vl_cie')]
    result = []
    for (scale, side, layout, arm), members in sorted(
            grouped(hopping, 'scale', 'side', 'sampling', 'arm').items()):
        groups = {state: [] for state in ('below_air', 'at_or_above_air', 'missing_warm_or_air_audit')}
        for row in members:
            warm, air = numeric(row.get('warm_material_paid_phi')), numeric(row.get('air_paid_phi'))
            if warm is None or air is None:
                state = 'missing_warm_or_air_audit'
            else:
                state = 'below_air' if warm < air else 'at_or_above_air'
            groups[state].append(dict(case_id=row['case_id'], warm_phi=warm, air_phi=air,
                                      terminal_l2=row.get('rel_l2'), success=row.get('success'),
                                      runaway=row.get('runaway')))
        result.append(dict(scale=scale, side=side, sampling=layout, arm=arm,
                           groups={state: dict(rows=len(items),
                                               decided=sum(r['success'] is not None for r in items),
                                               successes=sum(r['success'] is True for r in items),
                                               runaways=sum(r['runaway'] is True for r in items),
                                               cases=items)
                                   for state, items in groups.items()}))
    return result


def recovery_trace(row, trajectory):
    if trajectory is None or not trajectory['scored'] or row['success'] is None:
        return None
    points = sorted(trajectory['points'], key=lambda p: (p['paid_wall'], p['array_index']))
    if len({point['array_index'] for point in points}) != len(points):
        raise ValueError(f"Duplicate candidate index for {row['case_id']}")
    first_eligible, first_selected, selected_point = None, None, None
    selected_pass, ever_pass = False, False
    deltas, material_points = [], []
    for point in points:
        passes = material_gate(point)
        if passes is None:
            return None
        if passes:
            material_points.append(point)
        next_ever = ever_pass or (point['eligible'] and passes)
        is_incumbent = point['eligible'] and (
            selected_point is None or point['phi'] < selected_point['phi'])
        if point['incumbent'] != is_incumbent:
            raise ValueError(f"Recorded objective selection differs from chronological replay for {row['case_id']}")
        if is_incumbent:
            selected_point = point
        next_selected = passes if is_incumbent else selected_pass
        if not ever_pass and next_ever:
            first_eligible = point
        if first_selected is None and next_selected:
            first_selected = point
        if (next_selected, next_ever) != (selected_pass, ever_pass):
            deltas.append((point['paid_wall'], int(next_selected)-int(selected_pass),
                           int(next_ever)-int(ever_pass)))
        selected_pass, ever_pass = next_selected, next_ever
    index = selected_point['array_index'] if selected_point is not None else None
    if index != trajectory['selected_index'] or selected_pass != row['success']:
        raise ValueError(f"Replayed terminal material or selection differs for {row['case_id']}")

    def describe(point):
        return None if point is None else {
            key: point[key] for key in ('stage', 'paid_wall', 'array_index', 'phi', 'rel_l2', 'int_l2', 'iou')}

    return dict(case_id=row['case_id'], paid_candidates=len(points),
                material_pass_points=len(material_points),
                eligible_material_pass_points=sum(point['eligible'] for point in material_points),
                first_eligible_recovery=describe(first_eligible), first_incumbent_recovery=describe(first_selected),
                selected_recovery_at_end=selected_pass, recovery_changes=deltas)


def recovery_over_time(rows, trajectories):
    def view(row):
        return tuple(row[key] for key in ('case_id', 'side', 'sampling', 'arm'))

    by_view = {view(path): path for path in trajectories}
    keys = ('scale', 'side', 'sampling', 'arm')
    if rows and rows[0]['panel'] == 'contrast':
        keys += ('peak',)
    results = []
    for key, members in sorted(grouped(rows, *keys).items()):
        runs = [trace for row in members if (trace := recovery_trace(row, by_view.get(view(row)))) is not None]
        complete = len(runs) == len(members)
        caps = {numeric(row.get('budget_s')) for row in members}
        curve = []
        cap = next(iter(caps)) if len(caps) == 1 else None
        if complete and cap is not None:
            changes = defaultdict(lambda: [0, 0])
            for run in runs:
                for time, selected, eligible in run['recovery_changes']:
                    changes[time][0] += selected
                    changes[time][1] += eligible
            curve.append(dict(wall_s=0.0, selected=0, attained=0))
            current, attained = 0, 0
            for time, delta in sorted(changes.items()):
                current += delta[0]
                attained += delta[1]
                curve.append(dict(wall_s=time, selected=current, attained=attained))
            if curve[-1]['wall_s'] < cap:
                curve.append(dict(wall_s=cap, selected=current, attained=attained))
        results.append(dict(zip(keys, key), planned=len(members), verified=len(runs), budget_s=cap,
                            paid_candidates=sum(run['paid_candidates'] for run in runs),
                            recovered=int(sum(run['selected_recovery_at_end'] for run in runs)),
                            first_recovery_from_hop=sum(
                                (run['first_eligible_recovery'] or {}).get('stage') == 'hop_warm_material'
                                for run in runs),
                            recovery_discarded=sum(run['first_eligible_recovery'] is not None
                                                   and not run['selected_recovery_at_end'] for run in runs),
                            curve=curve, runs=runs))
    return results


def unique_recovery_counts(panels):
    planned, runs = set(), {}
    for panel in panels.values():
        planned.update((row['case_id'], row['side'], row['sampling'], row['arm']) for row in panel['rows'])
        for group in panel['recovery_over_paid_time']:
            for run in group['runs']:
                key = (run['case_id'], group['side'], group['sampling'], group['arm'])
                if runs.setdefault(key, run) != run:
                    raise ValueError(f'One overlapping run has different sealed candidate traces for {key}')
    failed_runs = [run for run in runs.values() if not run['selected_recovery_at_end']]
    return dict(planned_views=len(planned), verified_views=len(runs),
                paid_candidates=sum(run['paid_candidates'] for run in runs.values()),
                successful_views=len(runs)-len(failed_runs),
                first_recovery_from_hop=sum((run['first_eligible_recovery'] or {}).get('stage') == 'hop_warm_material'
                                            for run in runs.values()),
                failed_views=len(failed_runs),
                paid_candidates_in_failed_views=sum(run['paid_candidates'] for run in failed_runs),
                failed_views_with_eligible_recovery=sum(run['first_eligible_recovery'] is not None
                                                       for run in failed_runs))


def nondominated(points):
    """Minimize cost and error, keeping only strictly improving attained errors."""
    frontier, best = [], float('inf')
    for cost, error, item in sorted(points, key=lambda p: p[:2]):
        if error < best:
            frontier.append(item)
            best = error
    return frontier


def common_clock_accuracy(rows, trajectories):
    """Replay currently deliverable material scores at equal paid times within a grid."""
    traces = {(path['case_id'], path['side'], path['arm']): path for path in trajectories
              if path['scored'] and path['sampling'] == 'compliant'}
    comparisons = []
    compliant = (row for row in rows if row['sampling'] == 'compliant')
    for (scale, side), members in sorted(grouped(compliant, 'scale', 'side').items()):
        cases = sorted({row['case_id'] for row in members})
        arm_order = [arm for arm in METHODS if any(row['arm'] == arm for row in members)]
        by_arm = {arm: [] for arm in arm_order}
        caps = {numeric(row.get('budget_s')) for row in members}
        cap = next(iter(caps)) if len(caps) == 1 else None
        for row in members:
            path = traces.get((row['case_id'], side, row['arm']))
            if not path:
                continue
            selected = tuple(sorted((p for p in path['points'] if p['incumbent'] and p['eligible']),
                                    key=lambda p: (p['paid_wall'], p['array_index'])))
            if not selected or any(numeric(p.get(key)) is None for p in selected for key in CLOCK_MATERIAL_METRICS):
                continue
            final = selected[-1]
            if (final['array_index'] != path['selected_index'] or not all(
                    np.isclose(final[key], row[key], rtol=0., atol=1e-12) for key in CLOCK_MATERIAL_METRICS)):
                raise ValueError(f"Common-clock terminal score does not replay for {row['case_id']} / {row['arm']}")
            by_arm[row['arm']].append((tuple(p['paid_wall'] for p in selected), selected))
        availability = {arm: dict(materials=len(paths),
                                  first_all_s=max((times[0] for times, _ in paths), default=None)
                                  if len(paths) == len(cases) else None)
                        for arm, paths in by_arm.items()}
        result = dict(scale=scale, side=side, planned_materials=len(cases), budget_s=cap,
                      availability=availability, common_ready_s=None, curves={}, frontier=[], checkpoints=[])
        comparisons.append(result)
        if cap is None or any(item['first_all_s'] is None for item in availability.values()):
            continue
        ready = max(item['first_all_s'] for item in availability.values())
        result['common_ready_s'] = ready
        checkpoints = sorted({ready, cap, *(f*cap for f in (.5, .75) if f*cap >= ready)})
        for arm, streams in by_arm.items():
            ticks = sorted({*checkpoints, *(t for clock, _ in streams for t in clock if ready < t < cap)})
            curve = []
            for time in ticks:
                selected = [points[bisect_right(clock, time)-1] for clock, points in streams]
                curve.append(dict(wall_s=time, median={key: float(np.median([p[key] for p in selected]))
                                                       for key in CLOCK_MATERIAL_METRICS}))
            result['curves'][arm] = curve
        result['frontier'] = nondominated([
            (point['wall_s'], point['median']['rel_l2'], dict(arm=arm, **point))
            for arm, curve in result['curves'].items() for point in curve
        ])
        medians_by_time = {arm: {point['wall_s']: point['median'] for point in curve}
                           for arm, curve in result['curves'].items()}
        result['checkpoints'] = [dict(wall_s=time, methods={arm: medians[time] for arm, medians in medians_by_time.items()})
                                 for time in checkpoints]
    return comparisons


def fixed_material_timing(nine, comparison):
    for row in (nine, comparison):
        if not np.isclose(row['total_wall_s'], row['setup_wall_s'] + row['pair_wall_s'],
                          rtol=1e-12, atol=1e-12):
            raise ValueError(f"Cold pair timing does not close for {row['id']} / {row['method']}")
    setup = nine['setup_wall_s'] - comparison['setup_wall_s']
    pair = comparison['pair_wall_s'] - nine['pair_wall_s']
    paid_cold = comparison['total_wall_s'] - nine['total_wall_s']
    factor = None
    if (comparison['method'].startswith('helmholtz') and
            nine['factor_setup_wall_s'] is not None and comparison['factor_setup_wall_s'] is not None):
        factor = nine['factor_setup_wall_s'] - comparison['factor_setup_wall_s']
    nine_warm, compared_warm = (row['first_warm_wall_s'] for row in (nine, comparison))
    warm_pair = two_pair_gain = two_pair_speedup = None
    if nine_warm is not None and compared_warm is not None:
        warm_pair = compared_warm - nine_warm
        two_pair_gain = paid_cold + warm_pair
        two_pair_speedup = ((comparison['total_wall_s'] + compared_warm)
                            / (nine['total_wall_s'] + nine_warm))
    return dict(id=nine['id'], scale=nine['scale'], side=nine['side'], nt=nine['nt'], nr=nine['nr'],
                cohort=nine['cohort'], hardware=nine['hardware'], contract=nine['contract'],
                comparison=comparison['method'], nine_minus_comparison_setup_s=setup,
                nine_minus_comparison_numerical_factor_s=factor,
                nine_minus_comparison_other_setup_s=None if factor is None else setup-factor,
                comparison_minus_nine_first_pair_s=pair, comparison_minus_nine_cold_total_s=paid_cold,
                comparison_minus_nine_first_warm_pair_s=warm_pair, comparison_minus_nine_two_pairs_s=two_pair_gain,
                measured_two_pair_speedup_nine=two_pair_speedup,
                cold_closure_difference_s=paid_cold - (pair - setup))


def analyze_a2(roots):
    raw, result = [], []
    for root in roots:
        requested = root/'rows' if (root/'rows').is_dir() else root
        for path in sorted(requested.glob('*.json')):
            entry = read_json(path)
            if 'observation' in entry and 'hardware' in entry and 'contract' in entry:
                raw.append(entry)
    by_contract, seen = defaultdict(list), {}
    for row in raw:
        obs = row['observation']
        key = (obs['id'], obs['side'], obs['tx_count'],
               json.dumps(row['hardware'], sort_keys=True), json.dumps(row['contract'], sort_keys=True),
               json.dumps(obs, sort_keys=True))
        method_key = (*key, row['method'])
        if method_key in seen:
            if row != seen[method_key]:
                raise ValueError(f"Conflicting A2 runs for {obs['id']}/{obs['side']}/{row['method']}")
            continue
        seen[method_key] = row
        cold = row.get('cold') or {}
        fwd, adj = cold.get('forward') or {}, cold.get('adjoint') or {}
        setup = row.get('setup') or {}
        fres, ares = fwd.get('max_relative_residual'), adj.get('max_relative_residual')
        fcost, acost = fwd.get('cost') or {}, adj.get('cost') or {}
        memory_entries = [task.get(key) or {} for task in (setup, fcost, acost)
                          for key in ('memory', 'device_memory', 'memory_end')]
        memory = [v for m in memory_entries if isinstance(m, dict)
                  for k, v in m.items() if k == 'torch_peak_allocated_bytes' and numeric(v) is not None]
        counts = Counter()
        for task in (setup, fcost, acost):
            counts.update(task.get('counts') or {})
        item = dict(id=obs['id'], cohort=obs['cohort'], scale=obs['scale'], side=obs['side'],
                    nt=obs['tx_count'], nr=obs['rx_count'], method=row['method'], status=row['status'],
                    qualified=row['qualified'], hardware=row['hardware'], contract=row['contract'],
                    backend=setup.get('backend'), total_wall_s=row.get('cold_total_wall_seconds'),
                    benchmark_wall_s=row.get('benchmark_wall_seconds'),
                    total_cpu_s=row.get('cold_total_cpu_seconds'), pair_wall_s=cold.get('wall_seconds'),
                    setup_wall_s=setup.get('wall_seconds'), forward_wall_s=fcost.get('wall_seconds'),
                    adjoint_wall_s=acost.get('wall_seconds'), factor_nonzeros=setup.get('factor_nonzeros'),
                    factor_setup_wall_s=setup.get('numerical_factor_wall_seconds'),
                    forward_cuda_stream_s=fcost.get('cuda_stream_elapsed_seconds'),
                    adjoint_cuda_stream_s=acost.get('cuda_stream_elapsed_seconds'),
                    forward_max_original_residual=fres, adjoint_max_original_residual=ares,
                    worst_original_residual=max(fres, ares) if fres is not None and ares is not None else None,
                    forward_qualified_rhs=fwd.get('qualified_rhs'), adjoint_qualified_rhs=adj.get('qualified_rhs'),
                    forward_max_iterations=max(fwd.get('iterations') or [], default=None),
                    adjoint_max_iterations=max(adj.get('iterations') or [], default=None),
                    peak_torch_allocated_bytes=max(memory, default=None),
                    cudss_memory_estimates_bytes=setup.get('cudss_memory_estimates_bytes'),
                    counts=dict(counts),
                    warm_wall_s=[trial['wall_seconds'] for trial in row.get('warm', []) if trial['qualified']],
                    first_warm_wall_s=(row['warm'][0]['wall_seconds']
                                       if row.get('warm') and row['warm'][0]['qualified'] else None),
                    unavailable_reason=row.get('error'), dense_estimated_peak_bytes=setup.get('dense_estimated_peak_bytes'),
                    dense_budget_bytes=setup.get('dense_budget_bytes'))
        result.append(item)
        by_contract[key].append(item)
    groups, grid_rows, grid_speedups, cost_balance = [], defaultdict(list), defaultdict(list), []
    for group, members in sorted(by_contract.items()):
        base = members[0]
        block = (base['cohort'], base['scale'], base['side'], base['nt'], base['nr'], group[3], group[4])
        grid_rows[block].extend(members)
        qualified = [(r['total_wall_s'], r['worst_original_residual'], r['method']) for r in members
                     if r['qualified'] and r['total_wall_s'] is not None and r['worst_original_residual'] is not None]
        nine = next((r for r in members if r['method'] == 'helmholtz9'), None)
        speedups = {}
        if nine and nine['qualified'] and nine['total_wall_s']:
            speedups = {r['method']: r['total_wall_s']/nine['total_wall_s'] for r in members
                        if r['qualified'] and r['method'] != 'helmholtz9' and r['total_wall_s'] is not None}
            cost_balance.extend(fixed_material_timing(nine, r) for r in members if r['method'] in speedups)
        for method, ratio in speedups.items():
            grid_speedups[(block, method)].append(ratio)
        groups.append(dict(id=group[0], side=group[1], nt=group[2],
                           hardware=base['hardware'], contract=base['contract'],
                           qualified_frontier=nondominated(qualified), status={r['method']: r['status'] for r in members},
                           cold_total_speedup_9pt=speedups))
    summaries = []
    paired_keys = ('total_wall_s', 'total_cpu_s', 'setup_wall_s', 'forward_wall_s', 'adjoint_wall_s',
                   'forward_max_iterations', 'adjoint_max_iterations', 'worst_original_residual')
    for block, members in sorted(grid_rows.items()):
        cohort, scale, side, nt, nr, _, _ = block
        for (method,), subset in sorted(grouped(members, 'method').items()):
            accepted = [r for r in subset if r['qualified']]
            ratios = np.asarray(grid_speedups[(block, method)])
            interval = None
            if ratios.size > 1:
                rng = np.random.default_rng(BOOTSTRAP_SEED)
                resampled = rng.choice(ratios, size=(BOOTSTRAP_REPEATS, ratios.size))
                interval = np.quantile(np.median(resampled, axis=1), (.025, .975)).tolist()
            summaries.append(dict(cohort=cohort, scale=scale, side=side, nt=nt, nr=nr, method=method,
                                  hardware=subset[0]['hardware'], contract=subset[0]['contract'],
                                  observations=len(subset), qualified=len(accepted),
                                  status_counts=dict(Counter(r['status'] for r in subset)),
                                  cold_attempt_wall=distribution(r['total_wall_s'] for r in subset),
                                  qualified_metrics={key: distribution(r[key] for r in accepted) for key in paired_keys},
                                  warm_pair_wall=distribution(w for r in accepted for w in r['warm_wall_s']),
                                  torch_peak_bytes=distribution(r['peak_torch_allocated_bytes'] for r in subset),
                                  cold_speedup_nine_point=distribution(ratios),
                                  cold_speedup_median_bootstrap_ci95=interval))
    return dict(rows=result, matched_groups=groups, grid_summary=summaries, fixed_material_timing=cost_balance,
                status_counts=dict(Counter(r['status'] for r in result)))


def save_figure(fig, directory, name):
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(directory/f'{name}.{ext}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_aperture(source, output):
    import matplotlib.pyplot as plt

    rows = read_json(source)['rows']
    endpoint = [row for row in rows if row['scale'] == row['electrical']]
    fig, (tx, rx) = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True, layout='constrained')
    for scale, color, marker in zip(sorted({row['scale'] for row in endpoint}),
                                    ('#006e9d', '#ad4e00', '#7e4084'), ('o', 's', '^'), strict=True):
        group = [row for row in endpoint if row['scale'] == scale]
        by_tx = sorted((row for row in group if row['arm'] != 'legacy_12x24'),
                       key=lambda row: row['tx_over_two_ka'])
        tx.plot([row['tx_over_two_ka'] for row in by_tx],
                [row['tx']['retained_energy_fraction'] for row in by_tx], c=color, marker=marker,
                linewidth=1.4, markersize=5, label=f'{scale}λ')
        bounds = [next(row for row in group if row['arm'] == arm) for arm in ('legacy_12x24', 'compliant')]
        rx.plot([row['rx']['count']/row['two_ka'] for row in bounds],
                [row['rx']['retained_energy_fraction'] for row in bounds], c=color, marker=marker,
                linewidth=1.2, markersize=5)
    for ax in (tx, rx):
        ax.axvline(1., color='#92969b', linewidth=.9, ls='--')
        ax.grid(axis='y', alpha=.22)
    tx.set(xlabel=r'$N_{Tx}/(2ka)$', ylabel='Retained squared projection energy', title='Transmit angles')
    rx.set(xlabel=r'$N_{Rx}/(2ka)$', title='24 versus 64–96 receivers', ylim=(.12, 1.03))
    tx.legend(loc='lower right', frameon=False)
    fig.suptitle('Angular coverage in the disclosed support disk')
    save_figure(fig, output, 'A1_geometric_angular_coverage')


def plot_sampling(summary, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if not any(row['decided_rows'] for row in summary):
        return
    for method in sorted({row['arm'] for row in summary}):
        plot_method = [row for row in summary if row['arm'] == method]
        for by_grid in (False, True):
            view = [row for row in plot_method if ('side' in row) == by_grid]
            cells = sorted(grouped(view, 'scale', 'side' if by_grid else 'arm').items())
            if not cells:
                continue
            fig, axes = plt.subplots(1, len(cells), squeeze=False, figsize=(max(4.55, 3.8*len(cells)), 4.35),
                                     sharey=True, layout='constrained')
            for ax, ((scale, label), chunk) in zip(axes.ravel(), cells):
                title = f'{scale}λ / {label}²' if by_grid else f'{scale}λ'
                plot_sampling_cell(ax, chunk, title, by_grid)
            axes[0, 0].set_ylabel('Material recovery rate')
            fig.suptitle(f'{NAMES[method]} sampling response')
            symbols = [Line2D([], [], color='#2674ad', marker='o', markersize=5, label='Full receive ring'),
                       Line2D([], [], color='#e88323', marker='D', markersize=6, markerfacecolor='none',
                              linestyle='none', label='24 receivers')]
            interval = 'Exact 95% intervals' if by_grid else '95% material bootstrap intervals'
            fig.legend(handles=symbols, loc='outside lower center', ncols=2, frameon=False,
                       title=interval, title_fontsize=8, fontsize=8)
            suffix = '_by_grid' if by_grid else ''
            save_figure(fig, output, f'A1_sampling_{method}{suffix}')


def plot_sampling_cell(ax, chunk, title, by_grid):
    fixed = sorted((row for row in chunk if row['fixed_full_rx']), key=lambda r: r['tx_over_two_ka'])
    line = [(r['tx_over_two_ka'], r['primary']['mean']) for r in fixed]
    if line:
        x, y = zip(*line)
        ax.plot(x, [v if v is not None else np.nan for v in y], color='#2674ad', linewidth=1.5)
    for row in chunk:
        x, primary = row['tx_over_two_ka'], row['primary']
        lo, hi = row['cluster_completion_bounds']
        color, marker = ('#2674ad', 'o') if row['fixed_full_rx'] else ('#e88323', 'D')
        if primary['mean'] is None:
            y = (lo + hi)/2
            ax.vlines(x, lo, hi, color=color, alpha=.7, linewidth=2)
            ax.scatter(x, y, facecolors='white', edgecolors=color, marker=marker, zorder=3)
        else:
            y = primary['mean']
            interval = row['one_view_per_material_exact_ci95'] if by_grid else primary['ci95']
            if interval is not None:
                lo, hi = interval
                ax.vlines(x, lo, hi, color=color, linewidth=1.6)
            if row['fixed_full_rx']:
                ax.scatter(x, y, c=color, marker=marker, zorder=3, s=27)
            else:
                ax.scatter(x, y, facecolors='none', edgecolors=color, marker=marker, zorder=4, s=62)
    ax.axvline(1., color='#899197', linestyle='--', linewidth=1)
    ax.set(title=title, xlabel=r'$N_{Tx}/(2ka)$', ylim=(-.035, 1.035), xlim=(.14, 1.37))
    ax.grid(axis='y', alpha=.25)


def plot_methods(rows, output, panel):
    import matplotlib.pyplot as plt
    metrics = (('rel_l2', 'Full material relative L2'), ('int_l2', 'Interior relative L2'),
               ('bg_l2', 'Background L2 / truth norm'), ('iou', 'Intersection over union'),
               ('held_source_seen_rx_clean', 'Unseen Tx at training Rx'),
               ('held_source_common_rx_clean', 'Unseen Tx at common full Rx'))
    method_rows = {a: [row for row in rows if row['arm'] == a] for a in METHODS}
    if not any(numeric(row.get('rel_l2')) is not None for row in rows):
        return
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.6), layout='constrained')
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        for i, arm in enumerate(METHODS):
            clustered = grouped(method_rows[arm], 'material_cluster')
            values = []
            for members in clustered.values():
                z = [n for row in members if (n := numeric(row.get(metric))) is not None]
                if z:
                    values.append(float(np.mean(z)))
            if not values:
                continue
            jitter = np.linspace(-.085, .085, len(values))
            ax.scatter(i+jitter, values, s=16, color=COLORS[arm], alpha=.65)
            ax.hlines(np.median(values), i-.19, i+.19, colors=COLORS[arm], linewidth=2.7)
        ax.set(xticks=range(4), xticklabels=('Soft', 'VL', 'FH', 'FH–VL'), title=title)
        ax.grid(axis='y', alpha=.22)
    fig.suptitle(f'{panel.title()} cohort — each dot is one material, averaged across available views')
    save_figure(fig, output, f'A3_{panel}_material_and_heldout')


def plot_recovery_over_time(recovery, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    by_grid = grouped([row for row in recovery if row['sampling'] == 'compliant'], 'scale', 'side')
    cells = [(grid, rows) for grid, rows in sorted(by_grid.items())
             if all(row['curve'] for row in rows) and len({row['budget_s'] for row in rows}) == 1]
    if not cells:
        return
    columns = min(3, len(cells))
    fig, axes = plt.subplots((len(cells)+columns-1)//columns, columns, squeeze=False,
                             figsize=(4.1*columns, 3.35*((len(cells)+columns-1)//columns)+.65),
                             sharey=True, layout='constrained')
    maximum = max(point['attained']/row['planned'] for _, rows in cells
                  for row in rows for point in row['curve'])
    arms, attained_differs = set(), False
    styles = {'soft_cie': 's', 'vl_cie': 'D', 'fh_cie': 'o', 'fh_vl_cie': '^'}
    for ax, ((scale, side), rows) in zip(axes.ravel(), cells):
        for row in rows:
            arm = row['arm']
            arms.add(arm)
            n, curve = row['planned'], row['curve']
            seconds = [point['wall_s'] for point in curve]
            selected = [point['selected']/n for point in curve]
            attained = [point['attained']/n for point in curve]
            if selected != attained:
                ax.step(seconds, attained, where='post', color=COLORS[arm], linestyle='--', alpha=.65)
                attained_differs = True
            ax.step(seconds, selected, where='post', color=COLORS[arm], marker=styles[arm],
                    markersize=4, linewidth=1.45)
        ax.set(xlabel='Paid wall time (s)', ylabel='Material recovery',
               title=f'{scale}λ / {side}² · {rows[0]["planned"]} materials',
               ylim=(-.012, max(.21, min(1.08, 1.1*maximum))))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_locator(MultipleLocator(.05 if maximum <= .25 else .10))
        ax.grid(alpha=.23)
    for ax in axes.ravel()[len(cells):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=COLORS[arm], marker=styles[arm], label=NAMES[arm]) for arm in METHODS if arm in arms]
    if attained_differs:
        handles.append(Line2D([], [], color='#555555', linestyle='--', label='Eligible pool, offline bound'))
    fig.legend(handles=handles, loc='outside upper center', frameon=False, ncols=len(handles), fontsize=8.5)
    fig.supxlabel('Recovery of the candidate selected by the original objective in each executed run', fontsize=9)
    save_figure(fig, output, 'A3_recovery_over_paid_time')


def plot_common_clock_accuracy(comparisons, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cells = [cell for cell in comparisons if cell['curves']]
    if not cells:
        return
    columns = min(3, len(cells))
    lines = (len(cells)+columns-1)//columns
    fig, axes = plt.subplots(lines, columns, squeeze=False, sharey=True,
                             figsize=(4.1*columns, 3.05*lines+.65), layout='constrained')
    styles = dict(zip(METHODS, ('-', '--', '-.', ':')))
    used = set()
    for axis, cell in zip(axes.ravel(), cells):
        for arm, curve in cell['curves'].items():
            used.add(arm)
            seconds = [p['wall_s'] for p in curve]
            error = [p['median']['rel_l2'] for p in curve]
            axis.step(seconds, error, where='post', color=COLORS[arm], linestyle=styles[arm], linewidth=1.8)
        frontier = cell['frontier']
        axis.scatter([p['wall_s'] for p in frontier], [p['median']['rel_l2'] for p in frontier],
                     facecolors='white', edgecolors='#202931', s=19, linewidth=.75, zorder=4)
        ready, cap = cell['common_ready_s'], cell['budget_s']
        axis.axvline(ready, color='#737c85', linestyle=':', linewidth=1.)
        axis.set(title=f'{cell["scale"]}λ / {cell["side"]}² · {cell["planned_materials"]} materials',
                 xlabel='Paid wall time (s)', ylabel='Median full-material L2', xlim=(0., 1.04*cap))
        axis.grid(alpha=.22)
    for axis in axes.ravel()[len(cells):]:
        axis.set_visible(False)
    handles = [Line2D([], [], color=COLORS[arm], linestyle=styles[arm], label=NAMES[arm])
               for arm in METHODS if arm in used]
    handles.append(Line2D([], [], marker='o', markerfacecolor='white', color='#202931', linestyle='none',
                          markersize=4, label='Nondominated time–L2 points'))
    fig.legend(handles=handles, loc='outside upper center', frameon=False, ncols=len(handles), fontsize=8.5)
    fig.supxlabel('Each curve starts when all methods have an audited estimate for every material.', fontsize=9)
    save_figure(fig, output, 'A3_common_clock_material_l2')


def plot_contrast(rows, output):
    import matplotlib.pyplot as plt
    if not any(numeric(row.get('rel_l2')) is not None for row in rows):
        return
    for (scale, side), members in sorted(grouped(rows, 'scale', 'side').items()):
        roster = sorted(grouped(members, 'material_cluster').items())
        fig, axes = plt.subplots(1, len(roster), squeeze=False, sharey=True,
                                 figsize=(3.35*len(roster), 3.45), layout='constrained')
        for ax, (ident, pair) in zip(axes.ravel(), roster):
            for arm in sorted({row['arm'] for row in pair}):
                ordered = {row['peak']: row for row in pair if row['arm'] == arm}
                y = [(value if (value := numeric(ordered.get(p, {}).get('rel_l2'))) is not None else np.nan)
                     for p in STRESS_PEAKS]
                if np.isfinite(y).any():
                    ax.plot(STRESS_PEAKS, y, 'o-', color=COLORS[arm], label=NAMES[arm], linewidth=1.3)
                for peak, value in zip(STRESS_PEAKS, y):
                    if np.isfinite(value) and ordered[peak].get('success') is True:
                        ax.scatter(peak, value, marker='o', s=80, facecolors='none',
                                   edgecolors=COLORS[arm], linewidths=1)
            family = next((r['family'] for r in pair if r.get('family')), None)
            ax.set(title=family.replace('_', ' ') if family else ident, xlabel='Declared contrast peak',
                   xticks=STRESS_PEAKS)
            ax.grid(axis='y', alpha=.22)
        axes[0, 0].set_ylabel('Full material relative L2')
        for ax in axes.ravel():
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, loc='best')
                break
        fig.suptitle(f'Contrast sweep — {scale}λ / {side}²  (ringed points meet all recovery criteria)')
        save_figure(fig, output, f'A3_contrast_{scale}l_n{side}')


def contrast_material_figure(series, artifacts, data, output):
    """Show the complete closed contrast sweep for one material and grid."""
    arms = list(series['arms'])
    levels = [series['arms'][arm]['levels'] for arm in arms]
    closed = ('scored', 'scored_unqualified_original')
    if any(point['status'] not in closed for sweep in levels for point in sweep):
        return None
    import matplotlib.pyplot as plt

    side = series['side']
    fig, axes = plt.subplots(1+len(arms), len(STRESS_PEAKS), squeeze=False, sharex=True, sharey=True,
                             figsize=(9.7, 2.42*(1+len(arms))), layout='constrained')
    colors = dict(origin='lower', extent=(-.5, .5, -.5, .5), interpolation='nearest',
                  vmin=0., vmax=20., cmap='cividis')
    for column, reference in enumerate(levels[0]):
        image = axes[0, column].imshow(load_offline(data, reference['case_id'], side).material.reshape(side, side),
                                       **colors)
        axes[0, column].set_title(rf'Peak $\chi = {reference["peak"]:g}$')
    axes[0, 0].set_ylabel('Reference')
    for line, (arm, sweep) in enumerate(zip(arms, levels, strict=True), 1):
        axes[line, 0].set_ylabel(NAMES[arm])
        for column, point in enumerate(sweep):
            task = point['case_id'], side, point['sampling'], arm
            axis = axes[line, column]
            with np.load(artifacts[task], allow_pickle=False) as prediction:
                axis.imshow(prediction['material'].reshape(side, side), **colors)
            metrics = [numeric(point[name]) for name in ('rel_l2', 'iou', 'held_source_common_rx_clean')]
            whole, iou, held = ['—' if metric is None else f'{metric:.3f}' for metric in metrics]
            text = f'L2 {whole} · IoU {iou}\nHeld-out {held}' if point['qualified'] else 'Original solve unqualified'
            axis.set_xlabel(text, fontsize=8.5)
    for axis in axes.ravel():
        axis.set(xticks=[], yticks=[])
    fig.colorbar(image, ax=axes.ravel().tolist(), fraction=.026, label=r'Material contrast $\chi$')
    scale, material = series['scale'], series['material_cluster']
    family = (series['family'] or material).replace('_', ' ')
    fig.suptitle(f'{scale}λ / {side}² · {family} · {material.rsplit("_", 1)[-1]}')
    stem = f'A3_contrast_material_{material}_{scale}l_n{side}'
    save_figure(fig, output, stem)
    return f'figures/{stem}'


def plot_a2(analysis, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter
    plot = [r for r in analysis['rows'] if r['total_wall_s'] is not None
            and r['worst_original_residual'] is not None and r['total_wall_s'] > 0]
    if not plot:
        return
    # Separate device, underlying host and fixed solver contract in every displayed comparison.
    keys = defaultdict(list)
    for row in plot:
        keys[(json.dumps(row['hardware'], sort_keys=True), json.dumps(row['contract'], sort_keys=True))].append(row)
    for index, device_group in enumerate(keys.values(), 1):
        views = sorted(grouped(device_group, 'scale', 'side').items())
        ncols = min(3, len(views))
        nrows = (len(views)+ncols-1)//ncols
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(4.35*ncols, 3.45*nrows+.6),
                                 sharex=True, sharey=True, layout='constrained')
        for panel, (ax, ((scale, side), view)) in enumerate(zip(axes.ravel(), views)):
            tolerance = view[0]['contract']['options']['rtol']
            ax.axhline(tolerance, linestyle='--', linewidth=1, color='#92969b')
            for arm in sorted({r['method'] for r in view}):
                chunk = [r for r in view if r['method'] == arm]
                for flag, marker in ((True, 'o'), (False, 'x')):
                    y = [r for r in chunk if r['qualified'] == flag]
                    if y:
                        ax.scatter([r['total_wall_s'] for r in y],
                                   [max(r['worst_original_residual'], 1e-17) for r in y], marker=marker,
                                   s=28, alpha=.73, c=COLORS[arm], label=NAMES[arm] if flag or not any(
                                       r['qualified'] for r in chunk) else None)
            ax.set(title=f'{scale}λ / {side}² / {view[0]["nt"]} Tx')
            if panel+ncols >= len(views):
                ax.set_xlabel('Cold setup + forward + adjoint (s)')
                ax.tick_params(labelbottom=True)
            ax.grid(alpha=.19)
        for ax in axes.ravel()[len(views):]:
            ax.set_visible(False)
        axes[0, 0].set(xscale='log', yscale='log')
        clock_axis = axes[0, 0].xaxis
        clock_axis.set_major_locator(LogLocator(base=10, subs=(1., 2., 5.)))
        clock_axis.set_major_formatter(StrMethodFormatter('{x:g}'))
        clock_axis.set_minor_formatter(NullFormatter())
        fig.supylabel('Worst relative Maxwell residual')
        labelled = {}
        for ax in axes.ravel():
            handles, labels = ax.get_legend_handles_labels()
            labelled.update(zip(labels, handles))
        fig.legend(list(labelled.values()), list(labelled), ncols=min(3, len(labelled)), fontsize=8,
                   loc='outside lower center', frameon=False)
        hardware = device_group[0]['hardware']
        hardware_name = hardware.get('gpu', hardware['device'].upper())
        fig.suptitle(f'Original Maxwell solve pairs on {hardware_name}    (× unqualified)')
        save_figure(fig, output, f'A2_solve_cost_residual_{index:02d}')


def plot_a2_cost_balance(analysis, output):
    import matplotlib.pyplot as plt

    pairs = [row for row in analysis['fixed_material_timing']
             if row['comparison'] == 'helmholtz5' and row['cohort'] == 'main']
    by_grid = defaultdict(list)
    for row in pairs:
        key = (row['scale'], row['side'], row['nt'],
               json.dumps(row['hardware'], sort_keys=True), json.dumps(row['contract'], sort_keys=True))
        by_grid[key].append(row)
    if not by_grid:
        return
    columns = min(3, len(by_grid))
    fig, axes = plt.subplots((len(by_grid)+columns-1)//columns, columns, squeeze=False,
                             figsize=(4.1*columns,3.4*((len(by_grid)+columns-1)//columns)+.55),
                             layout='constrained')
    for ax, ((scale, side, nt, _, _), rows) in zip(axes.ravel(), sorted(by_grid.items())):
        x = [row['nine_minus_comparison_setup_s'] for row in rows]
        y = [row['comparison_minus_nine_first_pair_s'] for row in rows]
        cold = sum(row['comparison_minus_nine_cold_total_s'] > 0 for row in rows)
        with_repeat = [row['comparison_minus_nine_two_pairs_s'] for row in rows
                       if row['comparison_minus_nine_two_pairs_s'] is not None]
        ax.scatter(x, y, color=COLORS['helmholtz9'], alpha=.75, s=34, edgecolors='white', linewidth=.5)
        ax.axline((0.,0.), slope=1., color='#556068', linestyle='--', linewidth=1., label='Cold break-even')
        repeats = (f'After one repeat {sum(g > 0 for g in with_repeat)}/{len(with_repeat)} faster'
                   if with_repeat else 'No qualified repeat comparison')
        ax.set_title(f'{scale}λ / {side}² · {nt} Tx\nCold {cold}/{len(rows)} faster · {repeats}',
                     fontsize=10.5)
        ax.set(xlabel='Additional 9-point setup (s)', ylabel='First forward + adjoint time saved (s)')
        ax.grid(alpha=.22)
    for ax in axes.ravel()[len(by_grid):]:
        ax.set_visible(False)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', frameon=False, fontsize=8.5)
    save_figure(fig, output, 'A2_sparse_setup_and_pair_savings')


def material_figure(rows, artifacts, data, output, label, case, side):
    import matplotlib.pyplot as plt
    chosen = [r for r in rows if r['case_id'] == case and r['side'] == side and r['sampling'] == 'compliant'
              and r.get('status') in ('scored', 'scored_unqualified_original')]
    members = {r['arm']: r for r in chosen}
    arms = [arm for arm in METHODS if arm in members and (case, side, 'compliant', arm) in artifacts]
    if not arms:
        return
    truth = load_offline(data, case, side).material
    uppers = {members[arm].get('settings', {}).get('upper') for arm in arms if members[arm].get('settings')}
    if not uppers or None in uppers:
        uppers.discard(None)
        uppers.add(20.)
    vmax = max(uppers)
    fig, axes = plt.subplots(2, 1+len(arms), squeeze=False, figsize=(2.65*(len(arms)+1), 4.9),
                             layout='constrained')
    kwargs = dict(origin='lower', extent=(-.5, .5, -.5, .5), interpolation='nearest',
                  vmin=0., vmax=vmax, cmap='cividis')
    image = axes[0, 0].imshow(truth.reshape(side, side), **kwargs)
    axes[0, 0].set_title('Pixel-averaged reference')
    axes[1, 0].axis('off')
    for i, arm in enumerate(arms, 1):
        row = members[arm]
        with np.load(artifacts[(case, side, 'compliant', arm)], allow_pickle=False) as archive:
            for j, key in enumerate(('material', 'material_before_polish')):
                axes[j, i].imshow(archive[key].reshape(side, side), **kwargs)
        value = row.get('rel_l2')
        suffix = f'\nL2 {value:.3f}' if numeric(value) is not None else ''
        axes[0, i].set_title(NAMES[arm]+suffix)
    for ax in axes.ravel():
        ax.set(xticks=(-.5, 0, .5), yticks=(-.5, 0, .5))
        ax.tick_params(labelsize=8)
    axes[0, 0].set_ylabel('Selected')
    axes[1, 1].set_ylabel('Before polish')
    fig.colorbar(image, ax=axes[:, :], fraction=.024, label=r'Material contrast $\chi$')
    fig.suptitle(view_title(case, side))
    save_figure(fig, output, f'A3_material_{label}_{case}_n{side}')


def plot_trajectory(trajectories, output, label, case, side):
    import matplotlib.pyplot as plt
    subset = [t for t in trajectories if t['case_id'] == case and t['side'] == side
              and t['sampling'] == 'compliant']
    if not subset:
        return None
    comparable = len({(t['device'], t['budget_s'], json.dumps(t['settings'], sort_keys=True))
                      for t in subset}) == 1
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.15), layout='constrained')
    summaries = {}
    for ax, field, ylabel in zip(axes, ('train_res', 'rel_l2'),
                                ('Relative error at observed ports', 'Full material relative L2')):
        points = []
        for row in subset:
            arm, color = row['arm'], COLORS[row['arm']]
            available = [p for p in row['points'] if numeric(p['paid_wall']) is not None
                         and numeric(p.get(field)) is not None]
            if not available:
                continue
            ax.scatter([p['paid_wall'] for p in available], [p[field] for p in available],
                       s=14, color=color, alpha=.38)
            selected = [p for p in available if p.get('incumbent')]
            if selected:
                ax.step([p['paid_wall'] for p in selected], [p[field] for p in selected], where='post',
                        marker='o', markersize=3, color=color, linewidth=1.2, label=NAMES[arm])
            points.extend((p['paid_wall'], p[field], dict(arm=arm, stage=p['stage'], wall_s=p['paid_wall'],
                          value=p[field], online_incumbent=p.get('incumbent'))) for p in available)
        if points and comparable:
            front = nondominated(points)
            ax.plot([f['wall_s'] for f in front], [f['value'] for f in front], '--', color='#171a21',
                    linewidth=.9, alpha=.75)
            summaries[field] = front
        elif not points:
            ax.text(.5, .5, 'Scores unavailable', transform=ax.transAxes, ha='center', va='center')
        ax.set(xlabel='Elapsed paid wall time (s)', ylabel=ylabel)
        ax.grid(alpha=.22)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc='best', fontsize=8)
    fig.suptitle(f'{view_title(case, side)} — paid candidates and selected solutions')
    caption = 'Dashes show attained cost–error frontiers.' if comparable else 'Runs have different timed contracts.'
    fig.text(.5, -.03, caption+' Material scores were computed after sealing.',
             ha='center', fontsize=9)
    save_figure(fig, output, f'A3_paid_trajectory_{label}_{case}_n{side}')
    return dict(case_id=case, side=side, label=label, matched_timing_contract=comparable,
                attained_frontiers=summaries)


def examples_for(rows, requested):
    if requested:
        return [('requested', *requested)]
    pairs = [(t, c) for t, c, match in make_pairs(rows, 'fh_vl_cie', 'fh_cie') if match is True
             and numeric(t.get('rel_l2')) is not None and numeric(c.get('rel_l2')) is not None]
    fixed = sorted({(r['case_id'], r['side']) for r in rows
                    if r.get('selected_stage') is not None and r['sampling'] == 'compliant'})
    result = [('first_audited_view', *fixed[0])] if fixed else []
    successes = sorted({(r['case_id'], r['side']) for r in rows
                        if r.get('success') is True and r['sampling'] == 'compliant'})
    if successes:
        result.append(('first_recovery', *successes[0]))
    tested = [r for r in rows if r['arm'] == 'fh_vl_cie' and r['sampling'] == 'compliant'
              and numeric(r.get('rel_l2')) is not None]
    worst = max(tested, key=lambda r: r['rel_l2'], default=None)
    if worst and worst['rel_l2'] > 1.5:
        result.append(('largest_FHVL_runaway', worst['case_id'], worst['side']))
    if pairs:
        t, c = max(pairs, key=lambda p: p[1]['rel_l2']-p[0]['rel_l2'])
        if c['rel_l2'] > t['rel_l2'] + 1e-12:
            result.append(('largest_FHVL_gain', t['case_id'], t['side']))
        t, c = min(pairs, key=lambda p: p[1]['rel_l2']-p[0]['rel_l2'])
        if c['rel_l2'] < t['rel_l2'] - 1e-12:
            result.append(('largest_FHVL_loss', t['case_id'], t['side']))
    unique = {}
    for label, case, side in result:
        unique.setdefault((case, side), label)
    return [(label, case, side) for (case, side), label in unique.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', action='append', default=[], type=Path,
                        help='Prediction root with predictions/ and receipts/; repeat for separate batches')
    parser.add_argument('--scores', action='append', default=[], type=Path,
                        help='Sealed score root or panel CSV; repeat to combine disjoint score exports')
    parser.add_argument('--a2', action='append', default=[], type=Path,
                        help='A2 root with raw rows/; repeat across separately timed devices or settings')
    parser.add_argument('--aperture', type=Path, help='Truth-free angle projection receipt from large_data.py spans')
    parser.add_argument('--data', type=Path, help='Dataset root used only for sealed material figures')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sealed', action='store_true', help='Authorize reading already sealed offline scores')
    parser.add_argument('--panels', default='main,sampling,contrast')
    parser.add_argument('--indices', help='Comma-separated IDs or start:end ranges, for a declared subset')
    parser.add_argument('--scales', default='6,8,10')
    parser.add_argument('--sides', default='')
    parser.add_argument('--methods', help='Optional subset of run_a methods')
    parser.add_argument('--example', help='Use a specific observation and side for figures, CASE_ID:SIDE')
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    panels = tuple(panel for panel in args.panels.split(',') if panel)
    methods = tuple(args.methods.split(',')) if args.methods else ()
    if set(panels) - set(PANELS) or set(methods) - set(METHODS):
        parser.error('Unknown cohort panel or inversion method')
    if (args.scores or args.data) and not args.sealed:
        parser.error('Offline scores and truth require --sealed')
    if args.scores and not args.predictions:
        parser.error('Sealed scoring analysis also requires its immutable prediction bundles')
    requested = None
    if args.example:
        case, side = args.example.rsplit(':', 1)
        requested = case, int(side)
    curves, figures = [], []
    a2 = analyze_a2(args.a2)
    summary = dict(independent_unit='material geometry; frequencies, grids and contrasts are paired',
                   bootstrap=dict(seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPEATS,
                       interval='equal-weight material cluster percentile; partial estimates describe available pairs',
                       boundary_note='A bootstrap on identical observed outcomes is degenerate. Single-view binomial intervals are also reported.'),
                   scores_sealed=args.sealed, panels={}, a2=a2,
                   causal_limits=[
                       'Matched wall budgets compare whole policies; timed runs can reach different iterations and audit availability.',
                       'A selected audit at positive optical depth is an original lossless check of a candidate generated in that stage.',
                       'Polished or inherited candidates do not have an identifiable final generation depth in the receipt.',
                       'Principal-angle phase energy and coverage cannot identify phase winding or prove that cycle skipping was avoided.',
                       'A warm-start material mismatch limits attribution to virtual absorption alone. Exact warm-material matches are descriptive.',
                       'Material and held-out scores are offline and do not enter selection or the training-port clock.',
                   ])
    output = args.out/'figures'
    if not args.no_figures:
        import matplotlib
        matplotlib.use('Agg')
        matplotlib.rcParams.update({'font.size': 10.5, 'pdf.fonttype': 42, 'axes.spines.top': False,
                                    'axes.spines.right': False, 'figure.dpi': 130})
        plot_a2(a2, output)
        plot_a2_cost_balance(a2, output)
        if args.aperture:
            plot_aperture(args.aperture, output)
    for panel in panels:
        intended = tuple(jobs(panel, parse_values(args.indices or DEFAULT_INDICES[panel]),
                              parse_values(args.scales), parse_values(args.sides), methods))
        rows, paid, artifacts = collect(panel, intended, args.predictions, read_scores(args.scores, panel))
        curves.extend(paid)
        report = dict(planned=len(rows), scored=sum(row['status'].startswith('scored') for row in rows),
                      independent_materials=len({r['material_cluster'] for r in rows}),
                      status_counts=dict(Counter(row['status'] for row in rows)), rows=rows)
        if args.sealed:
            report['warm_recovery_transitions'] = warm_recovery_transitions(rows)
            report['warm_original_target_strata'] = warm_target_strata(rows)
            report['recovery_over_paid_time'] = recovery_over_time(rows, paid)
            if panel == 'main':
                report['common_clock_accuracy'] = common_clock_accuracy(rows, paid)
        if panel == 'sampling':
            report['curves'] = sampling_summary(rows)
            report['warm_starts'] = sampling_warm_starts(rows, artifacts) if args.sealed else []
            report['paired'] = summarize_pairs(rows, tuple((layout, 'tx12_full_rx') for layout in LAYOUTS
                if layout != 'tx12_full_rx'), ('success', 'rel_l2', 'int_l2', 'bg_l2', 'iou',
                                               'held_source_common_rx_clean'), between='sampling')
            if not args.no_figures:
                plot_sampling(report['curves'], output)
        else:
            report['method_summary'] = method_summary(rows)
            report['paired'] = summarize_pairs(rows, METHOD_PAIRS, PAIR_METRICS)
            report['anchor_pairs'] = anchor_pair_details(rows, artifacts if args.sealed else {})
            if panel == 'main' and args.sealed:
                report['matched_hop_evidence'] = matched_hop_evidence(rows, report['anchor_pairs'], paid)
            if panel == 'contrast':
                report['sweep'] = contrast_summary(rows)
                report['contrast_paths'] = contrast_paths(rows)
                if not args.no_figures:
                    plot_contrast(rows, output)
                    if args.data:
                        for path in report['contrast_paths']:
                            path['figure'] = contrast_material_figure(path, artifacts, args.data, output)
            elif not args.no_figures:
                plot_methods(rows, output, panel)
                if panel == 'main' and args.sealed:
                    plot_recovery_over_time(report['recovery_over_paid_time'], output)
                    plot_common_clock_accuracy(report['common_clock_accuracy'], output)
                for label, case, side in examples_for(rows, requested):
                    if args.data:
                        material_figure(rows, artifacts, args.data, output, label, case, side)
                    result = plot_trajectory(paid, output, label, case, side)
                    if result is not None:
                        figures.append(result)
        summary['panels'][panel] = report
    summary['trajectory_figures'] = figures
    if args.sealed:
        summary['unique_recovery_over_paid_time'] = unique_recovery_counts(summary['panels'])
    _atomic_json(args.out/'PAID_TRAJECTORIES.json', _json_ready(curves))
    _atomic_json(args.out/'RESULTS_SUMMARY.json', _json_ready(summary))
    if args.sealed or a2['rows']:
        write_tables(summary, args.out/'TABLES_A_ZH.md')
    print(f'ANALYZED {sum(v["planned"] for v in summary["panels"].values())} planned inversions and '
          f'{len(a2["rows"])} A2 receipts → {args.out}', flush=True)


if __name__ == '__main__':
    main()
