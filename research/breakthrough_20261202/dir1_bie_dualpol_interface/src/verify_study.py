"""Independently replay DIR1 TRAIN selection and, after release, offline scoring."""

import argparse
from collections import Counter, defaultdict
import fcntl
from functools import lru_cache
import json
from math import ceil, comb
from pathlib import Path
from statistics import median
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import label
from scipy.spatial import cKDTree
from scipy.special import betaincinv, hankel1
from shapely import contains_xy, prepare
from shapely.geometry import Polygon
from shapely.validation import explain_validity


TASK = Path(__file__).resolve().parents[1]
WORKSPACE = TASK.parents[2]
POLS = ('tm', 'te')
PIXELS = ('soft_cie', 'nie', 'dbim')
METHODS = ('bie', *PIXELS)
BIE_REVISION = 'bie_dense_spline_v2'
PLANE_KEYS = {'k0', 'source_kind', 'incident_directions', 'receiver_points', 'roi',
              'epsilon_bounds', 'train_tm', 'train_te', 'sigma_tm', 'sigma_te'}
FRESNEL = {
    'F01A': ('2001_iop_17_6_301', 'dielTM_dec8f', 36, 72, .72, .76, .16),
    'F01B': ('2001_iop_17_6_301', 'twodielTM_8f', 36, 72, .72, .76, .16),
    'F05A': ('2005_iop_21_6_S09', 'FoamDielInt', 8, 360, 1.67, 1.67, .15),
    'F05B': ('2005_iop_21_6_S09', 'FoamDielExt', 8, 360, 1.67, 1.67, .15),
    'F05C': ('2005_iop_21_6_S09', 'FoamTwinDiel', 18, 360, 1.67, 1.67, .15),
}


def read_json(path):
    return json.loads(path.read_text())


def read_arrays(path):
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, name):
    require(np.array_equal(actual, expected), f'{name}: arrays differ')


def close(actual, expected, name):
    if actual is None or expected is None:
        require(actual is None and expected is None, f'{name}: {actual} != {expected}')
        return
    if not np.allclose(actual, expected, rtol=2e-10, atol=1e-12):
        raise ValueError(f'{name}: {actual} != {expected}')


def energy(values):
    return float(np.sum(np.abs(values)**2, dtype=np.float64))


def relative(prediction, truth):
    return (energy(prediction - truth) / max(energy(truth), np.finfo(float).tiny))**.5


def train_metric(bundle, observation, pols):
    numerator, denominator = 0., 0.
    relative_by_pol = {}
    for pol in pols:
        values = observation[f'train_{pol}']
        mask = observation.get(f'mask_{pol}', np.ones(values.shape, dtype=bool))
        predicted = bundle[f'train_prediction_{pol}']
        require(values.dtype == predicted.dtype == np.complex128,
                f'{pol} TRAIN and prediction are not both complex double precision')
        require(predicted.shape == values.shape and np.isfinite(predicted).all(),
                f'malformed {pol} audit prediction')
        values, predicted = values[mask], predicted[mask]
        sigma_sq = float(observation[f'sigma_{pol}'])**2
        numerator += energy(predicted - values) / sigma_sq
        denominator += energy(values) / sigma_sq
        relative_by_pol[pol] = relative(predicted, values)
    return .5 * numerator / denominator, numerator, relative_by_pol


def input_keys(alias, data):
    if alias.startswith(('H', 'N')):
        equal(sorted(data), sorted(PLANE_KEYS), 'online NPZ fields')
        equal(data['source_kind'], 'plane', 'plane input source kind')
        return
    pols = ('tm',) if alias.startswith('F01') else POLS
    keys = {'k0', 'source_kind', 'source_positions', 'receiver_points', 'roi',
            'epsilon_bounds', 'wavelength_m'}
    keys.update(f'{field}_{pol}' for pol in pols for field in ('train', 'mask', 'sigma', 'source_gains'))
    equal(sorted(data), sorted(keys), 'online NPZ fields')
    equal(data['source_kind'], 'point', 'point input source kind')
    for pol in pols:
        require(np.all(data[f'train_{pol}'][~data[f'mask_{pol}']] == 0),
                f'{pol} TRAIN exposes a value outside its fit mask')


def audit_lane(folder, obs, arm, budget, revision):
    trace = read_json(folder / 'trace.json')
    method, mode = arm.rsplit('_', 1)
    pols = ('tm',) if mode == 'tm' else POLS
    require(trace['method'] == method and trace['wall_budget_s'] == budget and
            trace['polarizations'] == [p.upper() for p in pols], 'trace lane contract changed')
    if method == 'bie':
        require(trace.get('method_revision') == revision,
                f'BIE trace revision {trace.get("method_revision")} differs from {revision}')
    close(trace['epsilon_bounds'], obs['epsilon_bounds'], 'material bounds')
    require(0 <= trace['cpu_actual_s'] <= trace['wall_actual_s'] + .1,
            'unexpected process CPU versus wall time')
    archive_files = {int(p.stem): p for p in (folder / 'candidates').glob('[0-9][0-9][0-9][0-9].npz')}
    counted = Counter()
    archive_events = set()
    eligible = []
    for event in trace['events']:
        require(0 <= event['wall_start_s'] <= event['wall_end_s'] <= trace['wall_actual_s'],
                'event clock outside arm trace')
        if event['kind'] == 'geometry_rejected':
            counted['geometry_rejected'] += 1
            reason = event['reason']
            if any(cause in reason for cause in ('dense spline', 'dense nesting', 'exact self-crossing',
                    'between-sample spline bound', 'spline segments unresolved')):
                counted['dense_guard_rejected'] += 1
        if event['kind'] not in ('physical_audit', 'audit_failed'):
            continue
        serial = event['serial']
        if event['kind'] == 'audit_failed':
            counted['failed'] += 1
            require(serial not in archive_files, f'failed audit {serial} has a candidate archive')
            continue
        completed = event['audit_completed_wall_s']
        require(event['wall_start_s'] <= completed <= event['wall_end_s'],
                f'audit {serial} completion outside event clock')
        residuals = event.get('algebra_relative_residual', event.get('state_residuals', {}))
        solved = set(residuals) == {p.upper() for p in pols} and all(
            v is not None and 0 <= v <= trace['state_residual_limit'] for v in residuals.values())
        on_time = solved and completed <= budget and event['objective'] is not None
        require(event['eligible'] is on_time, f'audit {serial} has incorrect eligibility')
        counted['eligible' if on_time else 'late' if completed > budget else 'failed'] += 1
        if serial not in archive_files:
            require(not on_time and method != 'bie', f'completed audit {serial} missing candidate')
            continue
        archive_events.add(serial)
        archive = read_arrays(archive_files[serial])
        if method == 'bie':
            version = archive.get('method_revision')
            recorded_revision = str(version.item()) if version is not None else None
            require(recorded_revision == revision, f'audit {serial} archive revision differs')
            if revision == BIE_REVISION:
                loops, defects = dense_geometry(archive, obs)
                require(not defects, f'audit {serial} archived BIE geometry is invalid: {defects}')
                counted['dense_archives_checked'] += 1
                counted['dense_interfaces_checked'] += loops
        close(float(archive['audit_wall_s']), completed, f'audit {serial} archive time')
        require(bool(archive['eligible']) is on_time, f'archive {serial} eligibility differs')
        equal(sorted(k for k in archive if k.startswith('train_prediction_')),
              sorted(f'train_prediction_{p}' for p in pols), 'archive prediction channels')
        objective, loss, per_pol = train_metric(archive, obs, pols)
        close(objective, float(archive['objective']), f'audit {serial} archived objective')
        close(objective, event['objective'], f'audit {serial} traced objective')
        if method == 'bie':
            close(loss, float(archive['whitened_squared']), f'audit {serial} saved whitened loss')
            close(loss, event['whitened_squared'], f'audit {serial} traced whitened loss')
            for pol, value in per_pol.items():
                close(value, event['relative_noisy_train'][pol.upper()], f'audit {serial} {pol} error')
            improved = not eligible or objective < min(row[0] for row in eligible)
            require(event['selected'] is (on_time and improved), f'audit {serial} best-so-far flag')
        counted['arrays_replayed'] += 1
        if on_time:
            eligible.append((objective, serial, completed))
    require(set(archive_files) == archive_events, 'candidate archives with no physical audit event')
    deadlines = sorted({t for t in (10, 20, 30, budget) if t <= budget})
    equal([row['wall_budget_s'] for row in trace['prefixes']], deadlines, 'prefix deadlines')
    winner = None
    for deadline, prefix in zip(deadlines, trace['prefixes'], strict=True):
        legal = [row for row in eligible if row[2] <= deadline]
        winner = min(legal, default=(None, None, None))
        require(prefix['audits'] == len(legal) and prefix['selected_audit'] == winner[1],
                f'{deadline} s prefix is not its best eligible candidate')
        close(prefix['selected_objective'], winner[0], f'{deadline} s prefix objective')
        close(prefix['selected_wall_s'], winner[2], f'{deadline} s prefix time')
    objective, serial, completed = winner
    require(trace['selected_audit'] == serial, 'final selection differs from the final prefix')
    close(trace['selected_objective'], objective, 'final selection objective')
    close(trace['selected_wall_s'], completed, 'final selection time')
    chosen_path = folder / 'selected.npz'
    require(chosen_path.is_file() == (serial is not None), 'selected archive presence differs')
    if chosen_path.is_file():
        chosen, candidate = read_arrays(chosen_path), read_arrays(archive_files[serial])
        require(int(chosen['selected_audit']) == serial, 'selected archive names a different serial')
        equal(sorted(set(chosen) - {'selected_audit'}), sorted(set(candidate) - {'selected_audit'}),
              'selected archive fields')
        for key in candidate:
            equal(chosen[key], candidate[key], f'final archive copied {key}')
    return dict(counted), {key: trace[key] for key in ('selected_audit', 'selected_wall_s',
                 'stop', 'cpu_actual_s', 'wall_actual_s', 'wall_budget_s')}


def read_ledger(run):
    with (run / 'matrix_ledger.jsonl').open() as ledger:
        fcntl.flock(ledger, fcntl.LOCK_SH)
        rows = [json.loads(line) for line in ledger]
    rows_by_case = defaultdict(list)
    blocks = {}
    for row in rows:
        if row['kind'] == 'block_start':
            blocks[row['block']] = row
        if 'alias' in row:
            rows_by_case[row['alias']].append(row)
    return blocks, rows_by_case


def audit_ledger(events, trace, arm, input_path, blocks, revision):
    end = next(row for row in reversed(events) if row['kind'] == 'arm_end' and row['arm'] == arm)
    case = [row for row in events if row['block'] == end['block']]
    start = next(row for row in reversed(case) if row['kind'] == 'arm_start' and row['arm'] == arm)
    startup, = [row for row in case if row['kind'] == 'case_shared_startup']
    plan, = [row for row in case if row['kind'] == 'case_plan']
    launch, = [row for row in case if row['kind'] == 'case_process_start']
    block = blocks[end['block']]
    recorded_input = Path(start['path'])
    require(end['exit_code'] == 0 and tuple(recorded_input.parts[-2:]) == tuple(input_path.parts[-2:]),
            'lane did not execute its explicit TRAIN file successfully')
    expected_revision = revision if arm.startswith('bie_') else None
    require(start.get('method_revision') == end.get('method_revision') == expected_revision,
            'process ledger contains the wrong method revision')
    require(start['pid'] == startup['pid'] and startup['startup_wall_s'] >= 0 and
            startup['startup_cpu_s'] >= 0 and start['cache_reset_wall_s'] >= 0,
            'missing case startup or cache reset timing')
    equal(start['wall_budget_s'], trace['wall_budget_s'], 'ledger budget')
    require(plan['arms'][start['order_in_case']] == arm and arm in block['arms'], 'lane order differs')
    limits = ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS',
              'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
    require(all(block['thread_limits'].get(key) == '1' for key in limits), 'unmatched BLAS limits')
    require(len(launch['active_other_cases']) < block['max_active_cases'],
            'more concurrent cases than block declaration')
    for trace_key, ledger_key in (('wall_actual_s', 'solver_wall_s'), ('cpu_actual_s', 'solver_cpu_s'),
                                  ('selected_audit', 'selected_audit')):
        close(trace[trace_key], end[ledger_key], f'ledger {trace_key}')
    require(trace['stop'] == end['stop'] and end['process_wall_s'] >= trace['wall_actual_s'],
            'process and solver termination accounting differs')
    return dict(block=end['block'], order=start['order_in_case'], process_wall=end['process_wall_s'],
                case_startup_wall=startup['startup_wall_s'], case_startup_cpu=startup['startup_cpu_s'],
                cache_reset_wall=start['cache_reset_wall_s'], case_other_active=len(launch['active_other_cases']),
                load_at_arm_start=start['mac_load'])


def audit_transport_retry(case, partial, dispatch, events, observation):
    arm, budget = dispatch['arm'], dispatch['wall_budget_s']
    before = [row for row in events if row['recorded_utc'] <= dispatch['recorded_utc']]
    relevant = [row for row in before if row['kind'] == 'arm_end' and row['arm'] == arm]
    require(relevant and relevant[-1]['exit_code'] != 0, 'retry lacks original failed paid arm')
    original = relevant[-1]
    require(not (partial / 'trace.json').is_file(), 'transport failure unexpectedly has a committed trace')
    failure = (partial / 'process.log').read_text()
    require('is not JSON serializable' in failure, 'preserved attempt lacks its serialization traceback')
    error_line = next(line for line in reversed(failure.splitlines()) if 'is not JSON serializable' in line)
    successful = [row for row in events if row['recorded_utc'] > dispatch['recorded_utc'] and
                  row['kind'] == 'arm_end' and row['arm'] == arm and row['exit_code'] == 0]
    require(len(successful) == 1, 'retry lacks a unique successful paid arm')
    retried = successful[0]
    starts = [row for row in events if row['kind'] == 'arm_start' and row['arm'] == arm and
              row['block'] in {original['block'], retried['block']}]
    require(len(starts) == 2 and all(s['wall_budget_s'] == budget for s in starts) and
            starts[0]['path'] == starts[1]['path'], 'retry changed the TRAIN file or budget')
    pols = ('tm',) if arm.endswith('_tm') else POLS
    estimates = []
    for archive in sorted((partial / 'candidates').glob('*.npz')):
        candidate = read_arrays(archive)
        objective, loss, _ = train_metric(candidate, observation, pols)
        close(objective, float(candidate['objective']), f'{archive.stem} original attempt objective')
        close(loss, float(candidate['whitened_squared']), f'{archive.stem} original attempt loss')
        time = float(candidate['audit_wall_s'])
        on_time = time <= budget
        require(bool(candidate['eligible']) == on_time, 'preserved attempt eligibility disagrees with clock')
        loops, defects = dense_geometry(candidate, observation)
        require(not defects, f'{archive.stem} preserved attempt has invalid geometry: {defects}')
        estimates.append((int(archive.stem), objective, time, on_time, loops))
    require(estimates, 'no saved complex predictions in preserved attempt')
    deadlines = sorted({v for v in (10, 20, 30, budget) if v <= budget})
    prefixes = []
    for time in deadlines:
        eligible = [entry for entry in estimates if entry[3] and entry[2] <= time]
        winner = min(eligible, key=lambda entry: (entry[1], entry[0]), default=(None, None, None))
        prefixes.append(dict(wall_budget_s=time, selected=winner[0], objective=winner[1], selected_wall_s=winner[2]))
    selected = read_arrays(partial / 'selected.npz')
    previous = prefixes[-1]
    require(int(selected['selected_audit']) == previous['selected'], 'original selected candidate differs')
    close(float(selected['audit_wall_s']), previous['selected_wall_s'], 'original selected completed wall')
    close(float(selected['objective']), previous['objective'], 'original selected objective')
    original_candidate = read_arrays(partial / 'candidates' / f"{previous['selected']:04d}.npz")
    for key in original_candidate:
        equal(selected[key], original_candidate[key], f'original selected array {key}')
    replay = read_json(case / arm / 'trace.json')
    require(replay['selected_audit'] == retried['selected_audit'], 'retry selected candidate disagrees with process')
    return dict(error=error_line, preserved_path=str(partial.relative_to(case.parent.parent)),
                original_block=original['block'], original_process_wall_s=original['process_wall_s'],
                original_saved=len(estimates), original_eligible=sum(row[3] for row in estimates),
                original_late=sum(not row[3] for row in estimates), original_prefixes=prefixes,
                original_dense_interfaces_checked=sum(row[4] for row in estimates),
                retry_dispatch=dispatch['recorded_utc'], other_active_at_dispatch=dispatch['active_other_cases'],
                retry_block=retried['block'], retry_process_wall_s=retried['process_wall_s'],
                retry_wall_budget_s=budget, retry_selected=replay['selected_audit'],
                retry_selected_wall_s=replay['selected_wall_s'], retry_objective=replay['selected_objective'],
                both_attempts_process_wall_s=original['process_wall_s']+retried['process_wall_s'])


def fresnel_from_raw(alias, raw_root, obs, released=False):
    year, name, nt, nr, tx_radius, rx_radius, side = FRESNEL[alias]
    wavelength = 299792458. / 4e9
    k = 2 * np.pi
    tx_deg, rx_deg = np.arange(nt)*360//nt, np.arange(nr)*360//nr
    angles = np.deg2rad(np.r_[tx_deg, rx_deg])
    unit = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    tu, ru = unit[:nt], unit[nt:]
    tx, rx = tx_radius / wavelength * tu, rx_radius / wavelength * ru
    pols = ('tm',) if alias.startswith('F01') else POLS
    target, empty, available = {}, {}, {}
    for pol in pols:
        filename = name + (pol.upper() if len(pols) == 2 else '') + '.exp'
        columns = None if released else (0, 1, 2, 5, 6)
        raw = np.loadtxt(raw_root / year / filename, usecols=columns)
        records = raw[raw[:, 2] == 4]
        i, j = records[:, :2].astype(int).T - 1
        require(len(set(zip(i, j))) == len(records), 'duplicate raw Fresnel physical port')
        empty[pol] = np.full((nt, nr), np.nan + 1j*np.nan)
        empty[pol][i, j] = records[:, -2] - 1j*records[:, -1]
        available[pol] = np.isfinite(empty[pol])
        if released:
            target[pol] = np.full((nt, nr), np.nan + 1j*np.nan)
            target[pol][i, j] = (records[:, 3] - records[:, 5]) - 1j*(records[:, 4] - records[:, 6])
            available[pol] &= np.isfinite(target[pol])
    have = np.logical_and.reduce(list(available.values()))
    same_radius = tx_radius == rx_radius
    source_held = np.arange(nt) % (2 if same_radius else 3) == 1
    if same_radius:
        receiver_held = ((rx_deg >= 239) & (rx_deg < 306) & (rx_deg % 3 == 0)
                         & ~np.isin(rx_deg, tx_deg))
        receiver_train = (rx_deg % 5 == 1) & ~np.isin(rx_deg, tx_deg[source_held]) & ~receiver_held
    else:
        receiver_held = np.arange(nr) % 3 == 1
        receiver_train = ~receiver_held
    masks, used = {}, set()
    split = (('double', source_held, receiver_held), ('source', source_held, receiver_train),
             ('receiver', ~source_held, receiver_held), ('train', ~source_held, receiver_train))
    for label_name, src_group, rec_group in split:
        mask = np.zeros_like(have)
        for i, j in np.argwhere(have & src_group[:, None] & rec_group[None, :]):
            orbit = tuple(sorted((tx_deg[i], rx_deg[j]))) if same_radius else (i, j)
            if orbit not in used:
                mask[i, j] = True
                used.add(orbit)
        masks[label_name] = mask
    fit = masks['train']
    has_tx, has_rx = fit.any(axis=1), fit.any(axis=0)
    equal(obs['source_positions'], tx[has_tx], 'point TRAIN source positions')
    equal(obs['receiver_points'], rx[has_rx], 'point TRAIN receiver positions')
    close(obs['roi'], np.array([-side, side, -side, side]) / (2*wavelength), 'measured ROI')
    close(obs['wavelength_m'], wavelength, 'Fresnel wavelength')
    close(obs['k0'], k, 'Fresnel wavenumber')
    equal(obs['epsilon_bounds'], [1., 8.], 'measured material box')
    if same_radius:
        seen_angles = np.union1d(tx_deg[has_tx], rx_deg[has_rx])
        held_angles = np.union1d(tx_deg[masks['double'].any(axis=1)], rx_deg[masks['double'].any(axis=0)])
        require(not np.intersect1d(seen_angles, held_angles).size, 'double-held physical angles are visible')
    dv = rx[None, :, :] - tx[:, None, :]
    dist = np.sqrt(np.sum(dv**2, axis=-1))
    step = np.where(dist > 1e-14, dist, 1.)
    radial_alignment = np.sum(dv * ru[None, :, :], axis=-1) / step
    separation_deg = np.abs(((rx_deg[None, :] - tx_deg[:, None]) % 360) - 180)
    calibration, gains_all = {}, {}
    for pol in pols:
        kernel = (1j/4 * hankel1(0, k*step) if pol == 'tm' else
                  -radial_alignment/4 * hankel1(1, k*step))
        kernel[dist <= 1e-14] = 0.
        gains, errors, residual, sourcewise = [], [], [], []
        for i in range(nt):
            permitted = np.flatnonzero(np.isfinite(empty[pol][i]) & (separation_deg[i] <= 18))
            held = permitted[::3]
            used_to_fit = np.setdiff1d(permitted, held)
            basis = kernel[i, used_to_fit]
            gain = np.sum(np.conj(basis) * empty[pol][i, used_to_fit]) / energy(basis)
            predicted, actual = gain*kernel[i, held], empty[pol][i, held]
            error = relative(predicted, actual)
            residual.extend(predicted-actual)
            errors.append(error)
            gains.append(gain)
            sourcewise.append({'source': i, 'fit': used_to_fit.tolist(), 'validation': held.tolist(),
                               'validation_relative': error})
        gains_all[pol] = np.asarray(gains)
        scale = (energy(residual) / (2*len(residual)))**.5
        fit_values = target[pol][fit] if released else obs[f'train_{pol}'][obs[f'mask_{pol}']]
        sigma = max(scale, .05 * (energy(fit_values) / (2*int(fit.sum())))**.5)
        close(gains_all[pol][has_tx], obs[f'source_gains_{pol}'], f'{pol} gain from empty channels')
        close(sigma, float(obs[f'sigma_{pol}']), f'{pol} TRAIN sigma')
        sub = np.ix_(has_tx, has_rx)
        equal(fit[sub], obs[f'mask_{pol}'], f'{pol} TRAIN-only mask')
        if released:
            equal(np.where(fit[sub], target[pol][sub], 0.), obs[f'train_{pol}'], f'{pol} raw target TRAIN values')
        calibration[pol] = dict(empty_validation_absolute_scale=scale, sigma_real_component=sigma,
                                median_empty_validation_relative=median(errors), sourcewise=sourcewise)
    clean = {f'truth_{p}': np.where(have, value, 0.) for p, value in target.items()}
    return masks, clean, calibration, gains_all


def online_snapshot(run, data_run, groups, raw_root, revision):
    blocks, ledger = read_ledger(run)
    traces, timing, fresnel, issues, missing, retries = {}, {}, {}, {}, [], {}
    counts = defaultdict(Counter)
    aliases = {path.stem for path in (data_run / 'online_input').glob('*.npz')}
    planned = {name for block in blocks.values() for name in block['aliases']}
    for alias in sorted(aliases | planned):
        if alias[0] not in groups:
            continue
        try:
            source = data_run / 'online_input' / f'{alias}.npz'
            data = read_arrays(source)
            input_keys(alias, data)
            if alias in FRESNEL:
                fresnel[alias] = fresnel_from_raw(alias, raw_root, data)[2]
        except (KeyError, OSError, ValueError) as error:
            issues[alias] = str(error)
            continue
        budget = 30 if alias.startswith('N') else 45
        modes = ('tm', 'dual') if 'train_te' in data else ('tm',)
        for method in METHODS:
            for mode in modes:
                arm = f'{method}_{mode}'
                key = f'{alias}/{arm}'
                folder = run / 'online_predictions' / alias / arm
                logged = any(row['kind'] == 'arm_end' and row['arm'] == arm for row in ledger[alias])
                if not (folder / 'trace.json').is_file() or not logged:
                    missing.append(key)
                    continue
                try:
                    used, trace = audit_lane(folder, data, arm, budget, revision)
                    wall = audit_ledger(ledger[alias], trace, arm, source, blocks, revision)
                    traces[key] = trace
                    timing[key] = wall
                    counts[alias[0]].update(dict(used, arms=1, selected=int(trace['selected_audit'] is not None)))
                except (KeyError, OSError, StopIteration, ValueError) as error:
                    issues[key] = str(error)
        case = run / 'online_predictions' / alias
        for dispatch in (row for row in ledger[alias] if row['kind'] == 'transport_retry_dispatch'):
            arm = dispatch['arm']
            key = f'{alias}/{arm}'
            if key not in traces:
                continue
            try:
                moved = next(row for row in ledger[alias] if row['kind'] == 'preserved_incomplete_output' and
                             row['arm'] == arm and row['recorded_utc'] > dispatch['recorded_utc'])
                retries[key] = audit_transport_retry(case, case / Path(moved['path']).name, dispatch,
                                                     ledger[alias], data)
            except (KeyError, OSError, StopIteration, ValueError) as error:
                issues[key] = str(error)
    expected = {'H': 40, 'F': 32, 'N': 512}
    remaining = {group: expected[group]-counts[group]['arms'] for group in groups}
    return dict(expected_bie_revision=revision, counts={g: dict(c) for g, c in counts.items() if c},
                traces=traces, timing=timing, transport_retries=retries,
                remaining_arms=remaining, timing_summary=summarize_timing(traces, timing),
                fresnel_calibration=fresnel, errors=issues, pending=missing,
                observed_active_limits={name: row['max_active_cases'] for name, row in blocks.items()})


def summarize_timing(traces, timing):
    groups = defaultdict(list)
    for key, trace in traces.items():
        alias, method = key.split('/')
        groups[f'{alias[0]}/{method}'].append((trace, timing[key]))
    result = {}
    for key, records in groups.items():
        values = defaultdict(list)
        for trace, ledger in records:
            values['selected_physics_wall_s'].append(trace['selected_wall_s'])
            values['solver_wall_s'].append(trace['wall_actual_s'])
            values['solver_cpu_s'].append(trace['cpu_actual_s'])
            values['process_wall_s'].append(ledger['process_wall'])
            values['solver_cpu_fraction'].append(trace['cpu_actual_s']/trace['wall_actual_s'])
            values['wall_overrun_s'].append(max(0, trace['wall_actual_s']-trace['wall_budget_s']))
            values['process_cache_reset_s'].append(ledger['cache_reset_wall'])
            values['one_min_system_load'].append(ledger['load_at_arm_start'][0])
        stats = {}
        for name, samples in values.items():
            defined = [sample for sample in samples if sample is not None]
            stats[name] = [min(defined), median(defined), max(defined)] if defined else None
        result[key] = dict(arms=len(records), minimum_median_maximum=stats,
                           stops=dict(Counter(tr['stop'] for tr, _ in records)))
    return result


def compare_values(actual, expected, context):
    if isinstance(expected, dict):
        for key, value in expected.items():
            require(key in actual, f'{context}/{key} is missing')
            compare_values(actual[key], value, f'{context}/{key}')
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f'{context} list length differs')
        for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
            compare_values(got, want, f'{context}/{index}')
    elif isinstance(expected, (str, bool)):
        require(actual == expected, f'{context}: {actual} != {expected}')
    else:
        close(actual, expected, context)


def validate_reference(group, specimen, reference, observations, raw_root):
    alias = specimen['id']
    if group == 'F':
        masks, clean, calibration, gains = fresnel_from_raw(alias, raw_root, observations[alias], released=True)
        compare_values(specimen['calibration'], calibration, f'{alias} point-source calibration')
        modes = {'double': 'double_hold', 'source': 'source_hold', 'receiver': 'receiver_hold',
                 'train': 'train_mask'}
        for mode, mask in masks.items():
            equal(reference[modes[mode]], mask, f'{alias} {mode} mask')
            require(specimen['counts'][mode] == int(mask.sum()), f'{alias} {mode} mask count')
        for key, value in clean.items():
            equal(reference[key], value, f'{alias} {key} from original file')
        for pol, value in gains.items():
            close(reference[f'source_gains_{pol}'], value, f'{alias} {pol} all source gains')
        return {key: value for key, value in masks.items() if key != 'train'}, None
    if group == 'H':
        original = WORKSPACE / '.artifacts' / 'base_polarization_20261202' / 'run'
        for pol, identity in zip(POLS, specimen['raw_ids'], strict=True):
            producer = read_arrays(original / 'offline' / f'{identity}.npz')
            noisy = read_arrays(original / 'obs' / f'{identity}.npz')
            equal(reference[f'truth_{pol}'], producer['clean'].T, f'{alias} {pol} reference complex field')
            equal(observations[alias][f'train_{pol}'], noisy['y'].T, f'{alias} {pol} original TRAIN values')
            close(observations[alias][f'sigma_{pol}'], (energy(producer['noise']) /
                  (2*producer['noise'].size))**.5, f'{alias} {pol} TRAIN weight')
            theta, receivers = producer['theta'], producer['rx_xy']
            directions = np.column_stack((np.cos(theta), np.sin(theta)))
            equal(reference['incident_directions'], directions, f'{alias} {pol} source directions')
            equal(reference['receiver_points'], receivers, f'{alias} {pol} receiver positions')
            equal(observations[alias]['incident_directions'], directions[producer['tx_train']],
                  f'{alias} {pol} source TRAIN directions')
            equal(observations[alias]['receiver_points'], receivers[producer['rx_train']],
                  f'{alias} {pol} receiver TRAIN positions')
            for key, name in (('tx_hold', 'tx_out'), ('rx_hold', 'rx_out'),
                              ('train_tx', 'tx_train'), ('train_rx', 'rx_train')):
                values = reference[key]
                equal(np.flatnonzero(values) if key.endswith('_hold') else values, producer[name],
                      f'{alias} {pol} {key} from original file')
        src, rec = reference['tx_hold'], reference['rx_hold']
        masks = dict(double=src[:, None] & rec[None, :], source=src[:, None] & ~rec[None, :],
                     receiver=~src[:, None] & rec[None, :])
        equal(masks['double'], reference['double_hold'], 'historical double mask')
        return masks, None
    require(len(specimen['observations']) == 4, f'{alias} is not a four-condition specimen')
    tx_idx = np.arange(36)
    rx_idx = np.arange(72)
    both = (tx_idx[:, None] % 3 == 2) & (rx_idx[None, :] % 3 == 2)
    equal(reference['double_hold'], both, 'fresh double mask')
    equal(reference['tx_hold'], tx_idx % 3 == 2, 'fresh source hold vector')
    equal(reference['rx_hold'], rx_idx % 3 == 2, 'fresh receiver hold vector')
    for key, index, radius in (('incident_directions', tx_idx, 1.), ('receiver_points', rx_idx, 8.)):
        angle = 2*np.pi*index/len(index)
        close(reference[key], radius*np.stack((np.cos(angle), np.sin(angle)), axis=1), f'fresh {key}')
    close(reference['k0'], 2*np.pi, 'fresh wavenumber')
    equal(reference['roi'], [-3.15, 3.15, -3.15, 3.15], 'common fresh ROI')
    diameter = specimen['geometry']['diameter_waves']
    require(2 <= diameter <= 5, 'fresh object outside intended electrical size range')
    require(all(eps == 1 or 3 <= eps <= 8 for eps in
                (curve['epsilon'] for curve in specimen['geometry']['loops'])), 'fresh contrast outside generator box')
    rng = np.random.default_rng(np.random.SeedSequence([specimen['generator_seed'], specimen['seed_index'], 8169]))
    draws = {pol: rng.standard_normal(both.shape) + 1j*rng.standard_normal(both.shape) for pol in POLS}
    fine_errors = defaultdict(dict)
    found = set()
    for view in specimen['observations']:
        name, aperture, fraction = view['id'], view['aperture'], view['relative_noise']
        found.add((aperture, fraction))
        expected_name = f'{alias}_{aperture[0]}{int(100*fraction):02d}'
        require(name == expected_name, f'{name} disagrees with its aperture/noise contract')
        data = observations[name]
        equal(data['roi'], reference['roi'], 'fresh TRAIN ROI')
        equal(data['epsilon_bounds'], [1., 8.], 'fresh TRAIN material box')
        expected = [index[index % 3 == 0] if aperture == 'full' else
                    index[(index % 3 != 2) & ((360.*index/len(index)+90) % 360 < 180)]
                    for index in (tx_idx, rx_idx)]
        tx, rx = expected
        equal(view['tx'], tx, 'fresh source TRAIN identifiers')
        equal(view['rx'], rx, 'fresh receiver TRAIN identifiers')
        equal(data['incident_directions'], reference['incident_directions'][tx], 'fresh source TRAIN directions')
        equal(data['receiver_points'], reference['receiver_points'][rx], 'fresh receiver TRAIN coordinates')
        require(len(tx) == 12 and len(rx) == 24 and view['train_count'] == 288,
                'fresh port count changed')
        take = np.ix_(tx, rx)
        for pol in POLS:
            truth, coarse = reference[f'truth_{pol}'], reference[f'coarser_{pol}']
            noise = reference[f'noise_{name}_{pol}']
            equal(data[f'train_{pol}'], truth[take] + noise, f'{name} {pol} noisy TRAIN values')
            close((energy(noise)/energy(truth[take]))**.5, fraction, f'{name} {pol} noise norm')
            draw = draws[pol][take]
            scaled = draw * fraction * (energy(truth[take])/energy(draw))**.5
            close(noise, scaled, f'{name} {pol} independent circular complex draw')
            close(data[f'sigma_{pol}'], (energy(noise)/(2*noise.size))**.5, f'{name} {pol} TRAIN weight')
            fine_errors[pol][f'{aperture}_train'] = relative(coarse[take], truth[take])
            fine_errors[pol]['full'] = relative(coarse, truth)
            fine_errors[pol]['double'] = relative(coarse[both], truth[both])
    require(found == {(p, q) for p in ('full', 'half') for q in (.05, .1)}, 'missing fresh conditions')
    compare_values(specimen['convergence'], fine_errors, f'{alias} independent-grid convergence')
    target = max(entry['full'] for entry in fine_errors.values()) <= .01
    require(target == specimen['reference_target_passed'], 'fresh reference tolerance status differs')
    require(all(value <= 1e-8 for value in specimen['fine']['residual'].values()),
            'fresh independent linear state failed residual limit')
    return {'double': both}, dict(reference_target_passed=target, convergence=dict(fine_errors),
                                  reference_levels=len(specimen['convergence_history']))


def audit_ports(arrays, reference, masks, observation, selection, held_archive=None):
    any_mask = np.logical_or.reduce(list(masks.values()))
    src = np.flatnonzero(any_mask.any(axis=1))
    rec = np.flatnonzero(any_mask.any(axis=0))
    ports = np.ix_(src, rec)
    equal(arrays['eval_source_indices'], src, 'scored source indices')
    equal(arrays['eval_receiver_indices'], rec, 'scored receiver indices')
    pols = [p for p in POLS if f'truth_{p}' in reference]
    scores, refined = {}, {}
    if held_archive is not None:
        equal(held_archive['selected_audit'], selection['selected_audit'], 'unseen archive candidate')
        equal(held_archive['tx_indices'], src, 'unseen archive source indices')
        equal(held_archive['rx_indices'], rec, 'unseen archive receiver indices')
        close(held_archive['source_coordinates'], reference['incident_directions'][src],
              'unseen archive source coordinates')
        close(held_archive['receiver_points'], reference['receiver_points'][rec],
              'unseen archive receiver coordinates')
        for pol in pols:
            equal(held_archive[f'prediction_{pol}'], arrays[f'prediction_{pol}'],
                  f'unseen {pol} archive and scored complex predictions')
    for mode, mask in masks.items():
        select = mask[ports]
        equal(arrays[f'mask_{mode}'], select, f'{mode} saved mask')
        for pol in pols:
            truth = reference[f'truth_{pol}'][ports]
            estimate = arrays[f'prediction_{pol}']
            require(truth.dtype == estimate.dtype == np.complex128,
                    f'{pol} held-out archive is not complex double precision')
            require(estimate.shape == truth.shape and np.isfinite(estimate).all(),
                    f'malformed held-out {pol} predictions')
            scores[f'{mode}_{pol}'] = relative(estimate[select], truth[select])
            if held_archive is not None and mode == 'double':
                coarse = reference[f'coarser_{pol}'][ports]
                scores[f'double_at_prior_grid_{pol}'] = relative(estimate[select], coarse[select])
            if f'refined_{pol}' in arrays:
                value = arrays[f'refined_{pol}']
                require(value.dtype == np.complex128 and value.shape == truth.shape and np.isfinite(value).all(),
                        f'malformed refined complex double-precision {pol} predictions')
                scores[f'refine_discrepancy_{pol}'] = relative(estimate, value)
                refined[f'{mode}_{pol}'] = relative(value[select], truth[select])
        scores[mode] = (sum(scores[f'{mode}_{p}']**2 for p in pols) / len(pols))**.5
        if all(f'{mode}_{p}' in refined for p in pols):
            refined[mode] = (sum(refined[f'{mode}_{p}']**2 for p in pols) / len(pols))**.5
    if held_archive is not None:
        scores['double_at_prior_grid'] = (sum(scores[f'double_at_prior_grid_{p}']**2 for p in pols)
                                          / len(pols))**.5
    trained = [pol for pol in pols if f'train_prediction_{pol}' in selection]
    for pol, value in train_metric(selection, observation, trained)[2].items():
        scores[f'train_{pol}'] = value
    return scores, refined


def raster_coordinates(roi, n):
    scale = (np.arange(n) + .5) / n
    return roi[0] + (roi[1]-roi[0])*scale, roi[2] + (roi[3]-roi[2])*scale


def polygon_decoder(contours, epsilon, parents, geometry_defects=None):
    polygons = tuple(Polygon(nodes) for nodes in contours)
    for index, piece in enumerate(polygons):
        if not piece.is_valid:
            reason = explain_validity(piece)
            require(geometry_defects is not None, f'invalid private reference curve: {reason}')
            geometry_defects.append(dict(interface=index, dense_samples=len(contours[index]), reason=reason))
        prepare(piece)
    depth = []
    for parent in parents:
        traversed = set()
        while parent:
            require(1 <= parent <= len(parents) and parent not in traversed,
                    'invalid archived material nesting')
            traversed.add(parent)
            parent = parents[parent-1]
        depth.append(len(traversed))
    order = sorted(range(len(polygons)), key=depth.__getitem__)
    if geometry_defects is not None:
        for right, piece in enumerate(polygons):
            if not piece.is_valid:
                continue
            other_pieces = [(left, other) for left, other in enumerate(polygons) if left != right and other.is_valid]
            for left, other in other_pieces:
                if left < right and other.boundary.intersects(piece.boundary):
                    geometry_defects.append(dict(interface=right, other_interface=left,
                                                 reason='distinct interface traces intersect'))
            containers = [(other.area, left+1) for left, other in other_pieces if other.contains(piece)]
            actual_parent = min(containers, default=(0., 0))[1]
            if actual_parent != parents[right]:
                geometry_defects.append(dict(interface=right, reason='dense geometry has a different direct parent',
                                             inferred_parent=actual_parent, archived_parent=int(parents[right])))

    def evaluate(x, y):
        x, y = np.broadcast_arrays(x, y)
        values = np.ones(x.shape)
        for j in order:
            values[contains_xy(polygons[j], x, y)] = epsilon[j+1]
        return values

    return evaluate


def positions(xy, roi, shape):
    origin = np.asarray(roi)[[0, 2]]
    width = np.asarray(roi)[[1, 3]] - origin
    return np.floor((np.asarray(xy)-origin)/width*np.array(shape[::-1])).astype(int).T


def selected_decoder(arm, candidate, roi):
    epsilon = candidate['epsilon']
    if arm.startswith('bie_'):
        offsets, nodes, parent, panels = (candidate[k] for k in ('offsets', 'points', 'parent', 'panels'))
        require(offsets[0] == 0 and offsets[-1] == len(nodes) and np.isfinite(nodes).all(),
                'invalid BIE node range')
        require(len(parent) == len(panels) == len(epsilon)-1 == len(offsets)-1 and epsilon[0] == 1,
                'inconsistent BIE node topology')
        contours = []
        for j, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            polynomial = CubicSpline(np.arange(hi-lo+1, dtype=float), np.r_[nodes[lo:hi], nodes[lo:lo+1]],
                                     bc_type='periodic', axis=0)
            visits = max(12, ceil(384/(hi-lo))) * (hi-lo)
            contours.append(polynomial(np.arange(visits, dtype=float) * (hi-lo)/visits))
            require(panels[j] >= hi-lo, 'panel array is smaller than the archived control polygon')
        defects = []
        decoder = polygon_decoder(contours, epsilon, parent, defects)
        return decoder, len(contours), defects
    require(epsilon.ndim == 2 and epsilon.shape[0] == epsilon.shape[1], 'invalid pixel node shape')

    def evaluate(x, y):
        ny, nx = epsilon.shape
        ix = np.floor((x-roi[0]) / (roi[1]-roi[0]) * nx).astype(int)
        iy = np.floor((y-roi[2]) / (roi[3]-roi[2]) * ny).astype(int)
        valid = (0 <= ix) & (ix < nx) & (0 <= iy) & (iy < ny)
        return np.where(valid, epsilon[iy.clip(0, ny-1), ix.clip(0, nx-1)], 1.)

    return evaluate, 0, []


def dense_geometry(candidate, observation):
    eps = candidate['epsilon']
    lo, hi = observation['epsilon_bounds']
    require(np.isfinite(eps).all() and np.all(lo <= eps) and np.all(eps <= hi),
            'BIE archived geometry uses a material outside the shared box')
    _, loops, defects = selected_decoder('bie_tm', candidate, observation['roi'])
    return loops, defects


def outside_labels(tags):
    return {int(number) for edge in [tags[0], tags[-1], tags[:, 0], tags[:, -1]] for number in edge}


def labels_at(points, tags, roi):
    ix, iy = positions(points, roi, tags.shape)
    valid = (ix >= 0) & (ix < tags.shape[1]) & (iy >= 0) & (iy < tags.shape[0])
    values = np.zeros(len(ix), dtype=int)
    values[valid] = tags[iy[valid], ix[valid]]
    return values


def overlap(estimate, truth):
    return int(np.count_nonzero(estimate & truth)) / max(1, int(np.count_nonzero(estimate | truth)))


def disconnected_bodies(support, centers, roi, threshold):
    tags, _ = label(support)
    recovered = labels_at(centers, tags, roi)
    unique = set(recovered) - {0}
    counts = np.bincount(tags.ravel())
    false = sum(j not in unique and int(count) >= threshold for j, count in enumerate(counts) if j)
    return dict(true_components=len(centers), recovered_centers=int(np.count_nonzero(recovered)),
                recovered_components=len(unique), false_bodies=false)


def lattice_boundary(support, roi):
    pad = np.pad(support, 1, constant_values=False)
    interior = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    iy, ix = np.nonzero(support & ~interior)
    x, y = raster_coordinates(roi, len(support))
    return np.column_stack((x[ix], y[iy]))


def fresh_shape(geometry, fitted, actual, roi, x, y):
    support, true_support = fitted >= 2.75, actual >= 2.75
    common = {'support_iou': overlap(support, true_support)}
    family = geometry['family']
    if family == 'closed_shell':
        cavities = [loop for loop in geometry['loops'] if loop['epsilon'] == 1.]
        tags, _ = label(~support)
        occupied = labels_at([row['seed'] for row in cavities], tags, roi)
        closed = len(set(occupied) - outside_labels(tags) - {0})
        fractions = [float(np.mean(fitted[contains_xy(Polygon(row['points']), x[None, :],
                                                                 y[:, None])] <= 1.6)) for row in cavities]
        return dict(common, enclosed=closed, true_cavities=len(cavities), cavity_air_fractions=fractions,
                    success=closed == len(cavities) and min(fractions) >= .80 and common['support_iou'] >= .45)
    if family == 'open_cavity':
        tags, _ = label(~support)
        air, gap, outside = labels_at([geometry['landmarks'][key] for key in
                                      ('air_center', 'opening_center', 'exterior_sample')], tags, roi)
        connected, same = bool(air and air in outside_labels(tags)), bool(air and air == gap)
        return dict(common, cavity_connected_to_exterior=connected, opening_is_air=bool(gap),
                    cavity_opening_same=same, cavity_probe_reaches_exterior_sample=bool(air and air == outside),
                    success=connected and bool(gap) and same and common['support_iou'] >= .55)
    if family == 'angular':
        found, target = (lattice_boundary(mask, roi) for mask in (support, true_support))
        distance = None
        if len(found) and len(target):
            distances = np.r_[cKDTree(target).query(found)[0], cKDTree(found).query(target)[0]]
            distance = float(np.quantile(distances, .90))
        return dict(common, boundary_bidirectional_p90=distance, corner_count=len(geometry['loops'][0]['points']),
                    success=distance is not None and distance <= .10 and common['support_iou'] >= .65)
    require(family == 'separated', f'unexpected new family {family}')
    area = (roi[1]-roi[0]) * (roi[3]-roi[2]) / fitted.size
    separated = disconnected_bodies(support, geometry['landmarks']['centers'], roi, ceil(.01/area))
    return dict(common, **separated, success=separated['recovered_components'] == separated['true_components']
                and not separated['false_bodies'] and common['support_iou'] >= .45)


@lru_cache(maxsize=1)
def historical_geometry():
    # Use the original dataset's analytic specimen definitions only.
    sys.path.insert(0, str(WORKSPACE / 'research' / 'base_polarization_20261202'))
    try:
        import materials
    finally:
        sys.path.pop(0)
    return materials


def historical_shape(shape, fitted, evaluate, roi, x, y):
    geometry = historical_geometry()
    if shape == 'shell':
        cavity = geometry.polygon_mask(x[None, :], y[:, None], geometry.CAVITY)
        sample = fitted[cavity]
        point = np.mean(geometry.CAVITY, axis=0)[None, :]
        result = dict(cavity_air_fraction=float(np.mean(sample <= 1.6)),
                      cavity_chi_rms=energy(sample-1)**.5 / len(sample)**.5)
        for threshold, name in ((1.6, 'air'), (3.7, 'low')):
            tags, _ = label(fitted <= threshold)
            number = labels_at(point, tags, roi)[0]
            closed = bool(number and number not in outside_labels(tags))
            result.update({f'enclosed_{name}': closed, f'cavity_iou_{name}': overlap(tags == number, cavity)
                           if closed else 0.})
        result['success'] = result['enclosed_low'] and result['cavity_air_fraction'] >= .80
        return result
    if shape == 'corner_gap':
        t = np.linspace(.12, .88, 171)[:, None]
        paths = []
        for rectangle in geometry.STRIPS:
            left, right = (rectangle[[0, 3]].mean(axis=0), rectangle[[1, 2]].mean(axis=0))
            paths.append(left + t*(right-left))
        a, b = [evaluate(*path.T) >= 3.9 for path in paths]
        air = evaluate(*np.mean(paths, axis=0).T) <= 1.6
        got = float(np.mean(a & b & air))
        return dict(air_fraction=float(air.mean()), strip_core_fraction=float((a.mean()+b.mean())/2),
                    gap_and_strips_fraction=got, success=got >= .50)
    if shape == 'sparse':
        counts = disconnected_bodies(fitted >= 2.75, [row[:2] for row in geometry.DISKS], roi, 4)
        return dict(counts, success=counts['recovered_components'] == 4 and not counts['false_bodies'])
    return {}


def ground_decoder(group, specimen):
    if group == 'H':
        material = historical_geometry()
        return lambda x, y: 1 + material.contrast(specimen['shape'], x, y)
    loops = specimen['geometry']['loops']
    return polygon_decoder([row['points'] for row in loops], [1.]+[row['epsilon'] for row in loops],
                           [row['parent'] for row in loops])


def audit_material(group, arm, candidate, roi, arrays, specimen, actual_512, actual_1024):
    evaluator, loops, defects = selected_decoder(arm, candidate, roi)
    x, y = raster_coordinates(roi, 512)
    fitted = evaluator(x[None, :], y[:, None])
    equal(arrays['x'], x, 'material plot x coordinates')
    equal(arrays['y'], y, 'material plot y coordinates')
    equal(arrays['reconstructed_epsilon'], fitted, 'reconstruction directly from archived nodes')
    if group == 'F':
        require('truth_epsilon' not in arrays, 'Fresnel material truth unexpectedly assigned')
        return {}, defects
    equal(arrays['truth_epsilon'], actual_512, 'material directly from private contours')
    if group == 'H':
        shape = historical_shape(specimen['shape'], fitted, evaluator, roi, x, y)
    else:
        shape = fresh_shape(specimen['geometry'], fitted, actual_512, roi, x, y)
    dx, dy = raster_coordinates(roi, 1024)
    dense = evaluator(dx[None, :], dy[:, None])
    inside = actual_1024 >= (1.225 if specimen.get('shape') == 'gaussian' else 1.01)
    diff = dense - actual_1024
    background = diff[~inside]
    all_energy = energy(actual_1024-1)
    metrics = dict(material=(energy(diff)/all_energy)**.5,
                   inside=relative(dense[inside]-1, actual_1024[inside]-1),
                   background=(energy(background)/all_energy)**.5,
                   background_rms=(energy(background)/len(background))**.5,
                   material_grid512=relative(fitted-1, actual_512-1), contours_count=loops,
                   eps_min=float(dense.min()), eps_max=float(dense.max()))
    return metrics | shape, defects


def sign_result(values):
    n = len(values)
    if not n:
        return None
    ordered = sorted(values)
    coverage = [1 - 2*sum(comb(n, j) for j in range(rank))/2**n for rank in range(n//2+1)]
    rank = max(j for j, value in enumerate(coverage) if value >= .95)
    wins = sum(item > 1e-12 for item in ordered)
    losses = sum(item < -1e-12 for item in ordered)
    unequal = wins+losses
    probability = (min(1., 2*sum(comb(unequal, j) for j in range(min(wins, losses)+1))/2**unequal)
                   if unequal else None)
    win_interval = ([float(betaincinv(wins, losses+1, .025)) if wins else 0.,
                     float(betaincinv(wins+1, losses, .975)) if losses else 1.] if unequal else None)
    return dict(n=n, median=median(ordered), low=ordered[rank-1] if rank else None,
                high=ordered[-rank] if rank else None, rank=[rank, n-rank+1] if rank else None,
                nominal_confidence=.95, actual_coverage=coverage[rank] if rank else None,
                wins=wins, losses=losses, ties=n-unequal, ordered=ordered, exact_sign_p=probability,
                exact_win_interval=win_interval)


def numeric_pair(values, alias, metric, mode, comparator):
    built = values.get(f'{alias}/bie_{mode}', {}).get(metric)
    options = [f'{p}_{mode}' for p in PIXELS] if comparator == 'pixel_envelope' else [
        'bie_tm' if comparator == 'bie_tm' else f'{comparator}_{mode}']
    scores = {arm: values.get(f'{alias}/{arm}', {}).get(metric) for arm in options}
    if built is None or None in scores.values():
        return None
    winning = min(scores, key=scores.get)
    best = scores[winning]
    delta = best-built
    return dict(baseline=best, bie=built, difference=delta, relative=delta/best if best else None,
                method='bie_tm' if winning == 'bie_tm' else winning.rsplit('_', 1)[0])


def fresh_summary(specimens, values):
    comparators = ('pixel_envelope', *PIXELS, 'bie_tm')
    endpoints = ('material', 'double')
    per_specimen, families = [], {}
    for item in specimens:
        family = item['geometry']['family']
        aliases = [row['id'] for row in item['observations']]
        flags = []
        for alias in aliases:
            fits = {arm: values.get(f'{alias}/{arm}', {}).get('success') for arm in
                    ('bie_dual', 'bie_tm', *(f'{p}_dual' for p in PIXELS))}
            pixels = [fits[f'{p}_dual'] for p in PIXELS]
            flags.append(dict(alias=alias, bie=fits['bie_dual'], bie_tm=fits['bie_tm'],
                              baseline=any(pixels) if None not in pixels else None))
        family_row = families.setdefault(family, dict(specimens=0, successes=0, bi_count=0,
                                          pixel_count=0, tm_count=0, known_conditions=0, net_new=0))
        family_row['specimens'] += 1
        family_row['successes'] += int(sum(flag['bie'] is True for flag in flags) >= 3)
        for flag in flags:
            for count, arm in (('bi_count', 'bie'), ('tm_count', 'bie_tm'), ('pixel_count', 'baseline')):
                family_row[count] += int(flag[arm] is True)
            if flag['bie'] is not None and flag['baseline'] is not None:
                family_row['known_conditions'] += 1
                family_row['net_new'] += int(flag['bie'])-int(flag['baseline'])
        comparisons = {}
        for comparator in comparators:
            details = {}
            for metric in endpoints:
                pairs = [numeric_pair(values, a, metric, 'dual', comparator) for a in aliases]
                complete = None not in pairs
                d = [pair['difference'] for pair in pairs if pair is not None]
                pct = [pair['relative'] for pair in pairs if pair is not None]
                details[metric] = dict(condition_pairs=pairs, complete=complete,
                                       difference=sum(d)/len(aliases) if complete else None,
                                       relative=sum(pct)/len(aliases) if complete and None not in pct else None)
            comparisons[comparator] = details
        per_specimen.append(dict(id=item['id'], family=family, conditions=aliases, shape=flags,
                                 comparisons=comparisons))
    summaries = {}
    for comparator in comparators:
        summaries[comparator] = {}
        for metric in endpoints:
            matched = [item['comparisons'][comparator][metric] for item in per_specimen]
            summaries[comparator][metric] = {'absolute': sign_result([p['difference'] for p in matched
                                                          if p['difference'] is not None]),
                                              'relative': sign_result([p['relative'] for p in matched
                                                          if p['relative'] is not None])}
    numeric = all(row['absolute'] and row['absolute']['n'] == 16 and row['absolute']['low'] > 0
                  and row['relative'] and row['relative']['median'] >= .10
                  for row in summaries['pixel_envelope'].values())
    morphology = len(families) == 4 and all(row['specimens'] == 4 and row['successes'] >= 3 and
                                          row['known_conditions'] == 16 for row in families.values())
    morphology = morphology and sum(row['net_new'] for row in families.values()) > 0
    conditions = {}
    for suffix in ('f05', 'f10', 'h05', 'h10'):
        matching = [row for item in per_specimen for row in item['shape'] if row['alias'].endswith('_'+suffix)]
        details = {metric: [numeric_pair(values, row['alias'], metric, 'dual', 'pixel_envelope')
                            for row in matching] for metric in endpoints}
        conditions[suffix] = {}
        for metric, pairs in details.items():
            defined = [row for row in pairs if row is not None]
            conditions[suffix][metric] = dict(paired_difference=sign_result([row['difference'] for row in defined]),
                                             bie_median=median(row['bie'] for row in defined) if defined else None,
                                             pixel_median=median(row['baseline'] for row in defined) if defined else None)
        conditions[suffix]['morphology'] = dict(dual_bie=sum(row['bie'] is True for row in matching),
                                               tm_bie=sum(row['bie_tm'] is True for row in matching),
                                               best_pixel=sum(row['baseline'] is True for row in matching))
    return dict(specimen_pairs=per_specimen, summaries=summaries, shape_by_family=families,
                condition_summaries=conditions,
                both_numeric_pass=numeric, shape_pass=morphology, qualifies=numeric and morphology)


def historical_summary(specimens, values):
    checks = []
    for specimen in specimens:
        alias, shape = specimen['id'], specimen['shape']
        row = dict(id=alias, shape=shape)
        for mode in ('tm', 'dual'):
            scores = {key: numeric_pair(values, alias, key, mode, 'pixel_envelope')
                      for key in ('material', 'double')}
            success = values.get(f'{alias}/bie_{mode}', {}).get('success')
            row[mode] = {'metrics': scores, 'shape': success, 'joint': success is True and all(
                p is not None and p['relative'] is not None and p['relative'] >= .10 for p in scores.values())}
        checks.append(row)
    required = [row['dual']['joint'] for row in checks if row['shape'] in ('shell', 'corner_gap', 'sparse')]
    return dict(specimens=checks, qualifies=len(required) == 3 and all(required))


def offline_snapshot(run, data_run, groups, raw_root, online):
    output = dict(counts={}, released={}, scores={}, refined_scores={}, references={}, summaries={},
                  geometry_defects={}, admissible_geometry_sensitivity={}, errors={}, pending=[])
    for group in groups:
        marker = run / f'SEALED_PREDICTIONS_{group}.json'
        if not marker.is_file():
            output['pending'].append(str(marker.name))
            continue
        seal = read_json(marker)
        spec_count, obs_count, arm_count = {'H': (5, 5, 40), 'F': (5, 5, 32), 'N': (16, 64, 512)}[group]
        require(seal['group'] == group and not seal['missing'] and seal['observation_count'] == obs_count and
                seal.get('bie_revision') == online['expected_bie_revision'],
                f'{group} is not a complete release')
        seal_index = {f"{row['acquisition']}/{row['method']}_{row['mode']}": row for row in seal['lanes']}
        require(len(seal_index) == seal['complete'] and len(seal_index)+len(seal['no_candidate']) == arm_count,
                f'{group} sealed arm count changed')
        manifest_name = {'H': 'historical', 'F': 'fresnel', 'N': 'cohort'}[group]
        specimens = read_json(data_run / 'sealed' / f'{manifest_name}.json')
        require(len({item['id'] for item in specimens}) == len(specimens) == spec_count,
                f'{group} independent specimen count changed')
        if group == 'N':
            require(len({item['seed_index'] for item in specimens}) == spec_count,
                    'fresh material seeds are not independent specimen IDs')
            require(Counter(item['geometry']['family'] for item in specimens) ==
                    {'closed_shell': 4, 'open_cavity': 4, 'angular': 4, 'separated': 4},
                    'fresh family count changed')
        counts = Counter(released_arms=len(seal_index), no_candidate=len(seal['no_candidate']))
        output['released'][group] = seal['epoch_utc']
        records = {}
        for specimen in specimens:
            identity = specimen['id']
            relevant = [row['id'] for row in specimen['observations']] if group == 'N' else [identity]
            try:
                reference = read_arrays(data_run / 'sealed' / f'{identity}_all.npz')
                observations = {name: read_arrays(data_run / 'online_input' / f'{name}.npz') for name in relevant}
                masks, extra = validate_reference(group, specimen, reference, observations, raw_root)
                if extra is not None:
                    output['references'][identity] = extra
                roi = observations[relevant[0]]['roi']
                expected = (None, None)
                if group != 'F':
                    truth = ground_decoder(group, specimen)
                    x, y = raster_coordinates(roi, 512)
                    dx, dy = raster_coordinates(roi, 1024)
                    expected = truth(x[None, :], y[:, None]), truth(dx[None, :], dy[:, None])
                counts['private_reference_objects'] += 1
            except (KeyError, OSError, ValueError) as error:
                output['errors'][identity] = str(error)
                continue
            for key in sorted(k for k in seal_index if k.split('/')[0] in relevant):
                alias, arm = key.split('/')
                path = run / 'scored' / alias / arm
                if not (path / 'metrics.json').is_file():
                    output['pending'].append(key)
                    continue
                try:
                    trace = online['traces'][key]
                    fixed = seal_index[key]
                    require(fixed['selected_audit'] == trace['selected_audit'] and fixed['stop'] == trace['stop']
                            and fixed['selected_wall_s'] == trace['selected_wall_s'], 'selected lane changed after seal')
                    values = read_json(path / 'metrics.json')
                    require('error' not in values, f"primary scorer error: {values.get('error')}")
                    compare_values(values, trace, f'{key} scoring timing')
                    arrays = read_arrays(path / 'arrays.npz')
                    selected = read_arrays(run / 'online_predictions' / alias / arm / 'selected.npz')
                    held = read_arrays(run / 'held_predictions' / alias / f'{arm}.npz') if group == 'N' else None
                    metrics, refined = audit_ports(arrays, reference, masks, observations[alias], selected, held)
                    close(float(selected['k0']), float(reference['k0']), 'selected original-frequency state')
                    material, defects = audit_material(group, arm, selected, roi, arrays, specimen, *expected)
                    metrics.update(material)
                    compare_values(values, metrics, key)
                    records[key] = metrics
                    if defects:
                        output['geometry_defects'][key] = defects
                        counts['geometry_invalid_arms'] += 1
                    if refined:
                        output['refined_scores'][key] = refined
                    counts['scored_arms'] += 1
                    if held is not None:
                        counts['unseen_archives_verified'] += 1
                except (KeyError, OSError, ValueError) as error:
                    output['errors'][key] = str(error)
        output['scores'].update(records)
        output['counts'][group] = dict(counts)
        if group == 'N':
            output['summaries']['cohort'] = fresh_summary(specimens, records)
            per_specimen = []
            for specimen in specimens:
                pairs = [numeric_pair(records, item['id'], 'double_at_prior_grid', 'dual', 'pixel_envelope')
                         for item in specimen['observations']]
                if None not in pairs:
                    per_specimen.append(dict(id=specimen['id'], difference=sum(row['difference'] for row in pairs)/4,
                                             relative=sum(row['relative'] for row in pairs)/4))
            output['prior_grid_sensitivity'] = dict(
                specimen_pairs=per_specimen,
                absolute=sign_result([row['difference'] for row in per_specimen]),
                relative=sign_result([row['relative'] for row in per_specimen]))
        elif group == 'H':
            output['summaries']['historical'] = historical_summary(specimens, records)
        admissible = {key: record for key, record in records.items() if key not in output['geometry_defects']}
        if len(admissible) < len(records) and group == 'N':
            output['admissible_geometry_sensitivity']['cohort'] = fresh_summary(specimens, admissible)
        elif len(admissible) < len(records) and group == 'H':
            output['admissible_geometry_sensitivity']['historical'] = historical_summary(specimens, admissible)
    compared = run / 'scored' / 'comparisons.json'
    if compared.is_file():
        primary = read_json(compared)
        for name, replay in output['summaries'].items():
            group = 'N' if name == 'cohort' else 'H'
            count = output['counts'][group]
            if count.get('scored_arms', 0) != count['released_arms'] or name not in primary:
                continue
            if group == 'N' and (primary['n_scored'] < count['released_arms'] or
                                 not primary[name].get('condition_summaries')):
                continue
            try:
                compare_values(primary[name], replay, name)
                count['primary_summary_verified'] = True
            except (KeyError, ValueError) as error:
                output['errors'][name] = str(error)
    return output


def write_json(path, values):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=TASK / 'run')
    parser.add_argument('--data-run', type=Path, help='shared acquisition root when replaying archived output')
    parser.add_argument('--groups', default='HNF')
    parser.add_argument('--raw-fresnel', type=Path,
                        default=WORKSPACE / 'research' / 'delegated' / 'a2_literature' / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--revision', choices=('v1', BIE_REVISION), default=BIE_REVISION)
    parser.add_argument('--offline', action='store_true',
                        help='score only groups with a released SEALED_PREDICTIONS marker')
    args = parser.parse_args()
    require(set(args.groups) <= set('HNF') and args.groups, 'groups must come from HNF')
    revision = None if args.revision == 'v1' else args.revision
    data_run = args.data_run or args.run
    result = {'online': online_snapshot(args.run, data_run, args.groups, args.raw_fresnel, revision)}
    if args.offline:
        result['offline'] = offline_snapshot(args.run, data_run, args.groups, args.raw_fresnel, result['online'])
    output = args.output or args.run / 'independent_study' / (
        ('offline_' if args.offline else 'online_') + args.groups + '.json')
    write_json(output, result)
    print(json.dumps({'online_counts': result['online']['counts'], 'online_errors': result['online']['errors'],
                      'online_remaining': result['online']['remaining_arms'],
                      'offline': result.get('offline', {}).get('counts'), 'receipt': str(output)},
                     ensure_ascii=False, indent=2), flush=True)
    return int(bool(result['online']['errors'] or result.get('offline', {}).get('errors')))


if __name__ == '__main__':
    sys.exit(main())
