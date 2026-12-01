"""Compute material and independent original-frequency port scores from frozen runs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial import QhullError

from track_paths import AUSTRIA_HOLDOUT, FRESH, PART1, PART2_DATA, ROSTER
from part1_io import read_json, save_npz, write_json
from cpu_reference import score_material
from heldout import score_generated, score_measured
from multiband_data import load_offline
from run_track import output_paths, public_case
from score_part1 import known_truth, table
from score_part2 import ScoreOptions, evaluate_holdout


def read_sealed(run):
    contract = read_json(run / 'RUN_RECEIPT.json')
    if contract['status'] != 'SEALED_ALL_OUTCOMES':
        raise ValueError('All online outcomes must be sealed before scoring')
    rows = {row['id']: row for row in read_json(ROSTER)['observations']}
    planned = [rows[key] for key in contract['observations']]
    failures = {tuple(row) for row in contract['failed']}
    for row in planned:
        for arm in contract['arms']:
            prediction, receipt = output_paths(run, row['id'], arm)
            if (row['id'], arm) in failures:
                assert read_json(run / 'failures' / receipt.name)['status'] == 'FAILED_SEALED'
            elif not (prediction.is_file() and read_json(receipt)['status'] == 'SEALED'):
                raise ValueError(f'Unsealed {row["id"]} {arm}')
    return contract, planned, failures


def eligible(row):
    return (row['qualified'] and row['within_wall_budget'] and
            row.get('selection_eligible', True) and row.get('phi') is not None)


def transforms(counts):
    return sum(value for key, value in counts.items() if key.endswith('_2D_transforms'))


def count_at(row):
    return row.get('selection_ready_counts') or row.get('cumulative_counts')


def _dose_count_correction(record):
    if record['arm'] != 'vl_soft_cie' or not record.get('dose'):
        return
    for row in record['audits']:
        counts = count_at(row)
        if row['step'] > 0 and counts is not None and 'dose_Green_FFT_2D_transforms' not in counts:
            counts['offline_exact_VL_dose_2D_transforms'] = 1 + 2*record['train_geometry']['source_count']


def pick(record, wall, fft=None):
    pool = [row for row in record['audits'] if eligible(row) and row['public_eligible_wall_s'] <= wall]
    if fft is not None:
        pool = [row for row in pool if count_at(row) is not None and transforms(count_at(row)) <= fft]
    return min(pool, key=lambda row: (row['phi'], row['public_eligible_wall_s']), default=None)


def _objects(binary, min_area):
    labels, k = ndimage.label(binary)
    return int(np.count_nonzero(np.bincount(labels.ravel(), minlength=k+1)[1:] >= min_area))


def topology_reference(truth, shape):
    level = .5 * float(truth.max())
    t = truth.reshape(shape) > level
    t_hole = ndimage.binary_fill_holes(t) & ~t
    min_area = max(4, int(.003*np.count_nonzero(t)))
    th, tc = _objects(t_hole, min_area), _objects(t, min_area)
    gap = None
    if tc >= 2:
        pixels = np.indices(t.shape).reshape(2, -1).T
        try:
            hull = ConvexHull(np.argwhere(t))
            equations = hull.equations
            interior = np.all(pixels @ equations[:, :2].T + equations[:, 2] <= 1e-10, axis=1).reshape(t.shape)
            gap = interior & ~ndimage.binary_fill_holes(t)
        except QhullError:
            pass
    return level, t_hole, gap, min_area, th, tc


def topology(material, reference):
    level, t_hole, gap, min_area, th, tc = reference
    p = material.reshape(t_hole.shape) > level
    p_hole = ndimage.binary_fill_holes(p) & ~p
    ph, pc = _objects(p_hole, min_area), _objects(p, min_area)
    union = np.count_nonzero(p_hole | t_hole)
    hole_iou = np.count_nonzero(p_hole & t_hole) / union if union else 1.
    false_fill = np.count_nonzero(p & t_hole) / np.count_nonzero(t_hole) if np.any(t_hole) else None
    gap_filled = float(np.count_nonzero(gap & p) / np.count_nonzero(gap)) if gap is not None and np.any(gap) else None
    return dict(pred_components=pc, truth_components=tc, pred_holes=ph, truth_holes=th,
                hole_iou=float(hole_iou), filled_true_hole=false_fill, filled_gap=gap_filled,
                topology_match=(pc, ph) == (tc, th))


def _reference(row):
    if row['measured']:
        return None, None, {}
    key = row['id']
    if row['origin'] == 'part2':
        truth = load_offline(PART2_DATA, row['object_id'], row['side'])
        band = next(b for b in truth.bands if b.electrical == 6)
        provenance = truth.provenance
        family = provenance.get('family') or provenance.get('shape_family')
        return truth.material.ravel(), band, dict(shape_family=family, fine_side=256)
    if row['group'] == 'austria':
        return np.asarray(known_truth(key, PART1 / 'sealed')).ravel(), AUSTRIA_HOLDOUT / (key+'.npz'), {
            'shape_family':'Austria', 'fine_side':150}
    parent = FRESH if row['origin'] == 'fresh' else PART1
    block = row['block']
    sealed = parent / 'sealed'
    if row['origin'] != 'fresh':
        sealed = sealed / block
    reference = sealed / (row['object_id']+'.npz')
    attrs = read_json(reference.with_suffix('.json'))
    with np.load(reference, allow_pickle=False) as data:
        m = data['material_coarse'].ravel()
    return m, reference, dict(shape_family=attrs['recipe']['family'],
        fine_side=attrs.get('design', attrs['recipe'])['fine'],
        support_diameter_wavelengths=attrs['fine_support_diameter_in_wavelengths'],
        born_field_departure=attrs['relative_field_departure_born'])


def _held(row, case, material, reference, output, tag):
    if row['origin'] == 'part2':
        opts = ScoreOptions(PART2_DATA, output, output, 'cpu', 'scipy', False, 280, 48)
        prediction, audit = evaluate_holdout(material, row['side'], reference, opts)
        metrics = dict(held_field_res=audit.get('held_source_common_rx_clean'),
            held_large_noisy=audit.get('held_source_common_rx_noisy'),
            held_field_state_res=audit.get('max_original_residual'), held_offline_wall_s=audit['wall_seconds'],
            held_offline_CPU_s=audit['cpu_seconds'], held_qualified=audit['qualified'])
        arrays = None if prediction is None else dict(held_pred=prediction,
            held_mask=np.ones_like(prediction, dtype=bool), held_source_ids=reference.heldout_index,
            held_receiver_ids=reference.rx_index)
        write_json(output / 'holdout_audits' / (tag+'.json'), audit)
    elif row['measured']:
        metrics, arrays = score_measured(row['id'], material)
        metrics['held_qualified'] = True
    else:
        metrics, arrays = score_generated(case, material, reference)
        metrics['held_qualified'] = True
    if arrays is not None:
        save_npz(output / 'heldout_predictions' / (tag+'.npz'), **arrays)
    return metrics


def _score(args):
    row, run, out, contract, failures = args
    started, cpu = perf_counter(), process_time()
    key = row['id']
    result_path = out / 'per_observation' / (key+'.json')
    if result_path.is_file():
        return read_json(result_path)
    case = public_case(row)
    truth, reference, attrs = _reference(row)
    topology_labels = topology_reference(truth, case.shape) if truth is not None else None
    result = {}
    records = {}
    trajectories = []
    for arm in contract['arms']:
        if (key, arm) not in failures:
            _, receipt = output_paths(run, key, arm)
            records[arm] = read_json(receipt)
            _dose_count_correction(records[arm])
    allocation = min((record['nominal_wall_s'] for record in records.values()), default=0.)
    common = min(allocation, min((record['online_wall_s'] for record in records.values()), default=0.))
    last_counts = []
    for record in records.values():
        paid = [count_at(c) for c in record['audits'] if eligible(c) and c['public_eligible_wall_s'] <= allocation]
        valid = [transforms(counts) for counts in paid if counts is not None]
        if valid:
            last_counts.append(max(valid))
    fft = min(last_counts) if len(last_counts) == len(records) and last_counts else None
    modes = dict(allocated=(allocation, None), matched_wall=(common, None))
    if fft is not None:
        modes['matched_fft'] = (allocation, fft)
    for arm in contract['arms']:
        record = records.get(arm)
        base = dict(id=key, arm=arm, group=row['group'], object_id=row['object_id'], measured=row['measured'],
                    inverse_side=case.shape[0], wavelengths=case.k0*case.roi_L/(2*np.pi),
                    channels=row['channels'], matched_wall_cap_s=common, matched_fft_cap=fft, **attrs)
        if record is None:
            for mode in modes:
                result[arm, mode] = dict(base, mode=mode, status='FAILED_SEALED')
            continue
        raw_fft = transforms(record['counts'])
        dose_recovery = max((count_at(c) or {}).get('offline_exact_VL_dose_2D_transforms', 0)
                            for c in record['audits'])
        base.update(online_wall_s=record['online_wall_s'], online_CPU_s=record['online_CPU_s'],
                    updates=record['updates'], stop_reason=record['stop_reason'],
                    audited_candidates=len(record['audits']), FFT_2D=raw_fft+dose_recovery,
                    raw_FFT_2D=raw_fft, offline_VL_dose_FFT_2D_addition=dose_recovery,
                    LU=record['counts'].get('LU', 0), selected_solver_index=record['best_index'])
        file, _ = output_paths(run, key, arm)
        with np.load(file, allow_pickle=False) as data:
            materials = data['candidate_chi']
        if len(materials) != len(record['audits']):
            raise ValueError(f'Mismatched audit arrays for {key} {arm}')
        entries = {}
        fields = {}
        for cand, material in zip(record['audits'], materials, strict=True):
            i = cand['candidate_index']
            info = dict(id=key, arm=arm, group=row['group'], object_id=row['object_id'],
                candidate_index=i, step=cand['step'], stage=cand['stage'], phi=cand['phi'],
                train_res=cand['train_res'], qualified=cand['qualified'], eligible=eligible(cand),
                online_wall_s=cand['online_wall_s'], public_eligible_wall_s=cand['public_eligible_wall_s'],
                max_state_relres=cand['max_state_relres'], proposal=cand.get('proposal'),
                stone_family=cand.get('family'), background_index=cand.get('background_index'),
                cells_decreased=cand.get('signed_cells_decrease'), cells_increased=cand.get('signed_cells_increase'))
            if truth is not None:
                format_metrics = score_material(material, truth)
                format_metrics.update(topology(material, topology_labels))
                format_metrics['high_quality'] = bool(format_metrics['rel_l2'] <= .5 and
                    format_metrics['int_l2'] <= .5 and format_metrics['iou'] >= .7)
                entries[i] = format_metrics
                info.update(format_metrics)
            trajectories.append(info)
        for mode, (limit, fft_limit) in modes.items():
            chosen = pick(record, limit, fft_limit)
            if chosen is None:
                result[arm, mode] = dict(base, mode=mode, status='NO_ELIGIBLE_AT_BUDGET')
                continue
            i = chosen['candidate_index']
            if i not in fields and mode != 'matched_fft':
                tag = f'{key}__{arm}__candidate_{i:03}'
                try:
                    fields[i] = _held(row, case, materials[i], reference, out, tag)
                except (RuntimeError, ValueError, OSError) as error:
                    fields[i] = dict(held_qualified=False, held_error=f'{type(error).__name__}: {error}')
                fields[i]['held_prediction_tag'] = tag
            if mode == 'allocated' and i != record['best_index']:
                raise ValueError(f'Allocated selection disagrees with sealed winner {key} {arm}: {i} != {record["best_index"]}')
            result[arm, mode] = dict(base, mode=mode, status='SCORED', candidate_index=i,
                selected_step=chosen['step'], selected_stage=chosen['stage'],
                selected_wall_s=chosen['public_eligible_wall_s'], train_res=chosen['train_res'],
                phi=chosen['phi'], state_res=chosen['max_state_relres'],
                **entries.get(i, {}), **fields.get(i, {}))
    payload = dict(id=key, rows=list(result.values()), trajectories=trajectories,
                   scorer_wall_s=perf_counter()-started, scorer_CPU_s=process_time()-cpu)
    write_json(result_path, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    started, cpu = perf_counter(), process_time()
    contract, planned, failures = read_sealed(args.run)
    tasks = [(row, args.run, args.out, contract, failures) for row in planned]
    answers = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(_score, task): task[0]['id'] for task in tasks}
        for future in as_completed(pending):
            packet = future.result()
            answers[packet['id']] = packet
            print(f'Scored {len(answers)}/{len(tasks)} {packet["id"]}', flush=True)
    ordered = [answers[row['id']] for row in planned]
    rows = [row for packet in ordered for row in packet['rows']]
    table(args.out / 'SCORES.csv', rows)
    table(args.out / 'TRAJECTORIES.csv', [row for packet in ordered for row in packet['trajectories']])
    write_json(args.out / 'SCORING_RECEIPT.json', dict(status='SCORED', methods=contract['arms'],
        observations=len(tasks), rows=len(rows), wall_s=perf_counter()-started,
        parent_CPU_s=process_time()-cpu, worker_CPU_s=sum(row['scorer_CPU_s'] for row in ordered),
        worker_wall_s=sum(row['scorer_wall_s'] for row in ordered)))


if __name__=='__main__':
    main()
