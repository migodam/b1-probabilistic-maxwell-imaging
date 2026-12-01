"""Replay known-shape original-frequency restarts within each recorded selective path's CPU time."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import process_time_ns, sleep

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from microscope import OFFSETS, Regions, near, objective
from stage_model import build_operator


class BudgetReached(Exception):
    pass


def timed_restarts(op, reading, seed, limits, seconds):
    started = process_time_ns()
    cap = int(seconds * 1e9)
    audits, restarts = [], []
    value = objective(op, 'original', 0., reading)

    def elapsed():
        return process_time_ns() - started

    for offset in OFFSETS:
        if elapsed() >= cap:
            break
        coordinate = np.clip(seed + offset * limits, 0., limits)
        if any(np.array_equal(coordinate, run['start']) for run in restarts):
            continue
        run = {'start': coordinate.tolist(), 'calls': 0, 'status': ''}
        restarts.append(run)

        def charged(x):
            if elapsed() >= cap or run['calls'] >= 24:
                raise BudgetReached
            loss, gradient = value(x)
            run['calls'] += 1
            # The original-model residual already is the paid physical audit.
            audit = {'x': x.tolist(), 'original': float(loss), 'restart': len(restarts)-1}
            audits.append(audit)
            paid = elapsed()
            audit.update(paid_ns=paid, eligible=paid <= cap)
            if paid > cap:
                raise BudgetReached
            return loss, gradient

        try:
            optimized = minimize(charged, coordinate, method='L-BFGS-B', jac=True,
                                 bounds=list(zip(np.zeros(2), limits, strict=True)),
                                 options={'maxiter': 24, 'maxls': 20, 'ftol': 1e-11, 'gtol': 2e-7})
            run['status'] = str(optimized.message)
        except BudgetReached:
            run['status'] = 'CPU cap' if elapsed() >= cap else '24 original-wave trials'
    actual_ns = elapsed()
    eligible = [i for i, row in enumerate(audits) if row['eligible']]
    chosen = min(eligible, key=lambda i: audits[i]['original']) if eligible else None
    return dict(cap_ns=cap, actual_ns=actual_ns, audits=audits, restarts=restarts,
                selected=chosen, available=len(eligible),
                hit=bool(chosen is not None and near(audits[chosen]['x'])))


def prepare(stage, observation, microscope):
    with np.load(stage/'public'/f'{observation}.npz') as public:
        reading = public['Y']
        model = build_operator(int(public['n']), float(public['width']), float(public['k']),
                               public['tx_angles'], public['rx_xy'], float(public['incident_scale']))
    with np.load(stage/'private'/f'{microscope["case"]}.npz') as private:
        modes = private['modes']
    op = Regions.from_stage(model, modes, np.flatnonzero(modes.any(axis=1)))

    return op, reading


def replay(stage, observation, microscope, source_data):
    op, reading = prepare(stage, observation, microscope)
    routes = []
    for seed_id, row in enumerate(microscope['trajectories']):
        seed = np.array(row['seed'])
        result = timed_restarts(op, reading, seed, np.asarray(microscope['limits']), row['selective']['cpu_s'])
        result.update(seed_id=seed_id, seed=seed.tolist(), selective_hit=row['selective']['hit'],
                      equal_calls_hit=row['equal_work']['hit'], selective_calls=row['selective']['total_calls'],
                      equal_calls=row['equal_work']['total_calls'], equal_calls_cpu=row['equal_work']['cpu_s'])
        routes.append(result)
    if len(routes) != 25:
        raise ValueError(f'{observation} has {len(routes)} starts')
    hits = dict(microscope['hits'], paid_cpu=sum(v['hit'] for v in routes))
    return dict(source_sha256=hashlib.sha256(source_data).hexdigest(), case=microscope['case'],
                aperture=microscope['aperture'], hits=hits, seeds=routes)


def grouped_gate(values, manifest):
    names = ('original', 'full_space', 'free_complex', 'selective', 'equal_work', 'paid_cpu')
    grouped = defaultdict(list)
    for row in values.values():
        family = manifest['specimen_family'][row['case']]
        grouped[family].append([row['hits'][key] for key in names])
    parent = {key: dict(zip(names, np.mean(rows, axis=0).tolist(), strict=True))
              for key, rows in grouped.items()}
    mean = {key: float(np.mean([row[key] for row in parent.values()])) / 25 for key in names}
    joint = (mean['selective'] >= mean['original'] + .12 - 1e-12 and
             mean['selective'] >= max(mean[key] for key in ('full_space', 'free_complex', 'paid_cpu')) - 1e-12 and
             any(parent[key]['selective'] >= parent[key]['paid_cpu'] + 3 - 1e-12
                 for key in ('closed_shell', 'open_cavity')))
    return dict(average_hit_fraction=mean, mean_hits_per_25_by_parent=parent,
                strict_cpu_variant_passed=bool(joint))


def atomic(path, data):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as temporary:
        name = Path(temporary.name)
        try:
            json.dump(data, temporary, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            temporary.write('\n')
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    try:
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def audit_existing(stage, output, manifest):
    report = json.loads(output.read_text())
    ids = [row['observation_id'] for row in manifest['observations']]
    if set(report['observations']) != set(ids):
        raise ValueError('Archive does not contain the full observation set')
    total_trials = 0
    maximum_defect = 0.
    for observation in ids:
        microscope = json.loads((stage/'microscope'/f'{observation}.json').read_text())
        op, reading = prepare(stage, observation, microscope)
        physical = objective(op, 'original', 0., reading)
        stored = report['observations'][observation]
        if len(stored['seeds']) != 25:
            raise ValueError(f'{observation} does not contain 25 starts')
        for row, reference in zip(stored['seeds'], microscope['trajectories'], strict=True):
            np.testing.assert_array_equal(row['seed'], reference['seed'])
            if row['cap_ns'] != int(reference['selective']['cpu_s'] * 1e9):
                raise ValueError(f'{observation} selective reference CPU changed')
            audits = row['audits']
            elapsed = np.asarray([v['paid_ns'] for v in audits], dtype=np.int64)
            if np.any(np.diff(elapsed) < 0) or np.any(elapsed > row['actual_ns']):
                raise ValueError(f'{observation} invalid audit chronology')
            allowed = np.flatnonzero(elapsed <= row['cap_ns'])
            np.testing.assert_array_equal(allowed, [i for i, v in enumerate(audits) if v['eligible']])
            if len(allowed) != row['available']:
                raise ValueError(f'{observation} incorrect eligible count')
            selected = min(allowed, key=lambda i: audits[i]['original']) if allowed.size else None
            if selected != row['selected']:
                raise ValueError(f'{observation} original-frequency cutoff selection changed')
            if selected is not None:
                winner = audits[selected]
                coord = np.array(winner['x'])
                expected, _ = physical(coord)
                maximum_defect = max(maximum_defect, abs(expected - winner['original']))
                np.testing.assert_allclose(expected, winner['original'], rtol=1e-10, atol=1e-12)
                if bool(near(coord)) != row['hit']:
                    raise ValueError(f'{observation} changed success label')
            total_trials += len(audits)
        if stored['hits']['paid_cpu'] != sum(row['hit'] for row in stored['seeds']):
            raise ValueError(f'{observation} inconsistent hit count')
    gate = grouped_gate(report['observations'], manifest)
    if any(report['summary'][k] != value for k, value in gate.items()):
        raise ValueError('Paired material-level gate changed')
    print(f'{len(ids)} observations, {25*len(ids)} CPU caps, {total_trials} time-stamped trials; '
          f'max winning physical-objective defect {maximum_defect:g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wait', action='store_true', help='wait for all known-shape trajectories')
    parser.add_argument('--audit-only', action='store_true', help='verify existing archived choices, CPU caps and winning original residuals')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.stage/'manifest.json').read_text())
    observations = [row['observation_id'] for row in manifest['observations']]
    progress = args.output.with_name(args.output.stem + '.progress.json')
    run = dict(cost='single-thread process CPU, setup excluded for both; completed original-wave residual+Jacobian per trial; up to 24 trials per restart; include rejected and in-flight trials',
               solver='same L-BFGS-B, original data and ordered offsets as the call-matched microscope', observations={})
    with threadpool_limits(limits=1):
        if args.audit_only:
            audit_existing(args.stage, args.output, manifest)
            return
        while len(run['observations']) != len(observations):
            added = False
            for observation in observations:
                source = args.stage/'microscope'/f'{observation}.json'
                if observation in run['observations'] or not source.exists():
                    continue
                content = source.read_bytes()
                row = replay(args.stage, observation, json.loads(content), content)
                run['observations'][observation] = row
                added = True
                print(observation, row['hits'], flush=True)
                atomic(progress, run)
            if len(run['observations']) == len(observations):
                break
            if not args.wait:
                print('Waiting for', set(observations) - run['observations'].keys())
                return
            if not added:
                sleep(3)
    run['summary'] = grouped_gate(run['observations'], manifest)
    rows = [seed for view in run['observations'].values() for seed in view['seeds']]
    run['summary'].update(paths=len(rows), without_audit=sum(row['selected'] is None for row in rows),
                          max_eligible_overrun_ns=max(a['paid_ns'] - row['cap_ns'] for row in rows
                                                       for a in row['audits'] if a['eligible']),
                          max_inflight_overrun_ns=max(row['actual_ns'] - row['cap_ns'] for row in rows))
    atomic(args.output, run)
    print(run['summary'], flush=True)


if __name__ == '__main__':
    main()
