"""Recompute blinding inputs, warning scores, grouped cutoff, and test ROC."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from oracle import close_feedback, grid_centers

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results'
NPORT = 8
OFF = ~np.eye(NPORT, dtype=bool)
IDENTITY = np.eye(NPORT)
DRIVE = IDENTITY[:, :3]


def z_of(raw):
    s = 0.5 * (raw + np.swapaxes(raw, -2, -1))
    den = np.swapaxes(IDENTITY - s, -2, -1)
    num = np.swapaxes(IDENTITY + s, -2, -1)
    return 50. * np.swapaxes(np.linalg.solve(den, num), -2, -1)


def s_of(z):
    return np.linalg.solve(z + 50 * IDENTITY, z - 50 * IDENTITY)


def reestimate_unlabeled(calibration_path, observed_path, score_path):
    with (np.load(calibration_path) as cal, np.load(observed_path) as ob, np.load(score_path) as saved):
        zero = z_of(cal['blank'])
        library = z_of(cal['library']) - zero[:, None]
        repeat_difference = z_of(cal['blank_repeats'])[:, 1] - zero[1]
        floor = 4 * np.percentile(np.linalg.norm(repeat_difference[:, OFF], axis=1), 95)
        matched, held, gamma = ob['matched'], ob['held'], ob['holdout_gamma'][1]
        fit_scores, selected, raw_scores, direct_holdout = [], [], [], []
        for i, pair in enumerate(matched):
            z = z_of(pair)
            delta = z - zero
            reference = int(np.argmin(np.linalg.norm(library[0][:, OFF] - delta[0][OFF], axis=1)))
            selected.append(reference)
            approx = library[1, reference]
            scale = max(np.linalg.norm(approx[OFF]), floor)
            fit_scores.append(np.linalg.norm((delta[1] - approx)[OFF]) / scale)

            null_z = zero[1].copy()
            null_z[~OFF] = z[1][~OFF]
            predict_z = null_z.copy()
            predict_z[OFF] += approx[OFF]
            # The loaded states here only predict already sampled raw measurements.
            guess = close_feedback(s_of(predict_z), gamma, DRIVE)[:3]
            null = close_feedback(s_of(null_z), gamma, DRIVE)[:3]
            same = close_feedback((pair[1] + pair[1].T) / 2, gamma, DRIVE)[:3]
            observed = held[i, 1]
            raw_scores.append(np.linalg.norm(guess - observed) / max(np.linalg.norm(guess - null), floor / 100))
            direct_holdout.append(np.linalg.norm(same - observed) / np.linalg.norm(observed))

        assert np.array_equal(ob['id'], saved['id'])
        return {
            'n_modules': int(len(fit_scores)),
            'prototype_assignments_exactly_equal': bool(np.array_equal(selected, saved['prototype'])),
            'floor_ohm': float(floor),
            'floor_difference_ohm': float(floor - saved['blank_floor_ohm']),
            'score_max_abs_difference': float(np.max(abs(np.array(fit_scores) - saved['score']))),
            'raw_holdout_task_score_max_abs_difference': float(np.max(abs(np.array(raw_scores) - saved['raw_task']))),
            'same_network_holdout_score_max_abs_difference': float(np.max(abs(np.array(direct_holdout) - saved['same_network']))),
            'main_score_uses_matched_data_only': True,
        }


def read_scoring(directory, split):
    with (directory / f'{split}_offline_labels.csv').open() as stream:
        labels = list(csv.DictReader(stream))
    with np.load(directory / f'{split}_scores.npz') as estimates:
        order = {k: idx for idx, k in enumerate(estimates['id'])}
        assert set(order) == {row['id'] for row in labels}
        permutation = [order[row['id']] for row in labels]
        return (labels, np.array([row['warning'] == '1' for row in labels]),
                {name: estimates[name][permutation] for name in ('score', 'raw_task', 'same_network')})


def classifier(y, probabilities, threshold):
    mark = probabilities >= threshold
    tp, tn = int(np.count_nonzero(mark & y)), int(np.count_nonzero(~mark & ~y))
    fp, fn = int(np.count_nonzero(mark & ~y)), int(np.count_nonzero(~mark & y))
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    negatives = np.sort(probabilities[~y])
    positives = probabilities[y]
    above_ties = np.searchsorted(negatives, positives, side='right')
    below_ties = np.searchsorted(negatives, positives, side='left')
    auc = float((above_ties + below_ties).sum() / (2 * len(negatives) * len(positives))) if len(negatives) and len(positives) else None
    return {'auc': auc, 'sensitivity': sens, 'specificity': spec, 'accuracy': (tp + tn) / len(y),
            'balanced_accuracy': 0.5 * (sens + spec) if sens is not None and spec is not None else None,
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}


def optimize_threshold(y, score):
    t = np.r_[np.unique(score), np.nextafter(max(score), np.inf)]
    predict = score[:, None] >= t
    sens = predict[y].mean(axis=0)
    spec = (~predict[~y]).mean(axis=0)
    winner = np.lexsort((t, sens, (sens + spec) / 2))[-1]
    return t[winner]


def development(directory):
    receipt = json.loads((directory / 'threshold_frozen.json').read_text())
    labels, y, scores = read_scoring(directory, 'dev')
    score = scores['score']
    groups = np.array([row['group'] for row in labels])
    grouped = np.unique(groups)
    all_marks = np.zeros(len(labels), bool)
    for i in range(4):
        which = np.isin(groups, grouped[i::4])
        t = optimize_threshold(y[~which], score[~which])
        all_marks[which] = score[which] >= t
        assert receipt['folds'][i]['threshold'] == t
        assert np.array_equal(receipt['folds'][i]['held_groups'], grouped[i::4])
    decision = classifier(y, all_marks, .5)
    assert all(decision[name] == receipt['out_of_fold_decisions'][name] for name in ('tp', 'tn', 'fp', 'fn'))
    final_t = float(optimize_threshold(y, score))
    assert final_t == receipt['fixed_cutoff']
    return {'fixed_threshold': final_t, 'n_distinct_development_assemblies': len(grouped),
            'grouped_fold_membership_and_thresholds_agree': True, 'out_of_fold_counts_agree': True}


def held_out(directory, threshold):
    labels, y, scores = read_scoring(directory, 'test')
    probabilities = scores['score']
    receipt = json.loads((directory / 'test_metrics.json').read_text())
    with np.load(directory / 'test_scores_decisions.npz') as decisions:
        by_id = dict(zip(decisions['id'], decisions['warning']))
        assert decisions['cutoff'].item() == threshold
        assert np.array_equal([by_id[row['id']] for row in labels], probabilities >= threshold)
    score = classifier(y, probabilities, threshold)
    assert all(abs(receipt[key] - value) < 2e-14 for key, value in score.items())
    groups = np.array([row['group'] for row in labels])
    ids = np.unique(groups)
    diagnostic = np.array([np.flatnonzero(groups == group) for group in ids])
    rng = np.random.default_rng(602842)
    draw = rng.integers(len(ids), size=(2000, len(ids)))
    keys = ('auc', 'sensitivity', 'specificity', 'balanced_accuracy')
    bootstrap = []
    for group_draw in draw:
        indices = diagnostic[group_draw].ravel()
        result = classifier(y[indices], probabilities[indices], threshold)
        bootstrap.append([result[key] for key in keys])
    limits = np.percentile(bootstrap, [2.5, 97.5], axis=0).T
    assert np.max(abs(limits - [receipt['bootstrap95'][key] for key in keys])) < 2e-14
    grades = np.array([row['grade'] for row in labels])
    r = np.array([float(row['rho']) for row in labels])
    for group in receipt['grade']:
        subset = grades == group['grade']
        assert len(set(groups[subset])) == subset.sum() == len(ids)
        assert np.max(abs(np.percentile(r[subset], [10, 50, 90]) - group['rho_p10_p50_p90'])) < 2e-13
        assert abs(group['positive_fraction'] - y[subset].mean()) < 2e-14
    baseline = {name: classifier(y, values, threshold)['auc'] for name, values in scores.items() if name != 'score'}
    assert max(abs(value - receipt['baselines_auc'][name]) for name, value in baseline.items()) < 2e-14
    return {'n_distinct_test_assemblies': len(ids), 'n_rows': len(labels), 'fixed_threshold': threshold,
            'main_metrics': score, 'bootstrap_ci': dict(zip(keys, limits.tolist())), 'baseline_aucs': baseline,
            'sealed_decisions_exact': True, 'all_grade_statistics_exact': True}


def material_controls(directory):
    source = json.loads((directory / 'task_material_summary.json').read_text())
    with (directory / 'test_offline_labels.csv').open() as stream:
        labels = list(csv.DictReader(stream))
    with (np.load(directory / 'test_scores.npz') as selected, np.load(directory / 'test_offline_arrays.npz') as material,
          np.load(directory / 'calibration.npz') as cal):
        by_id = dict(zip(selected['id'], selected['prototype']))
        assert np.array_equal([row['id'] for row in labels], material['id'])
        bank, truth = cal['material'], material['target_material']
        estimate = bank[[by_id[row] for row in material['id']]]
        grades = np.array([row['grade'] for row in labels])
        region = np.linalg.norm(grid_centers(32), axis=1) <= source['background_region_radius_m']
        inside = truth > source['truth_support_threshold']
        background = region & ~inside
        error = (estimate - truth)**2
        scores = [np.sqrt(np.sum(error * mask, axis=1) / mask.sum(axis=1)) for mask in (inside, background)]
        scores.append(np.linalg.norm(estimate - truth, axis=1) / np.linalg.norm(truth, axis=1))
        keys = ('target_rmse_median', 'in_roi_background_rmse_median', 'relative_l2_median')
        row_accuracy = []
        for values in source['grades']:
            grade = grades == values['grade']
            median = [float(np.median(v[grade])) for v in scores]
            difference = float(np.max(abs(np.array(median) - [values[key] for key in keys])))
            row_accuracy.append({'grade': values['grade'], 'n': int(grade.sum()),
                                 **dict(zip(keys, median)), 'max_difference': difference})
        return row_accuracy


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--output', type=Path, default=HERE / 'diagnostic_audit.json')
    args = parser.parse_args()
    d = args.results
    with threadpool_limits(1):
        result = {'development': development(d), 'online_replay': {}}
        for split in ('dev', 'test'):
            if (d / f'{split}_scores.npz').exists():
                result['online_replay'][split] = reestimate_unlabeled(
                    d / 'calibration.npz', d / f'{split}_observed.npz', d / f'{split}_scores.npz')
        if (d / 'test_metrics.json').exists():
            result['test'] = held_out(d, result['development']['fixed_threshold'])
        if (d / 'task_material_summary.json').exists():
            result['material_controls'] = material_controls(d)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
