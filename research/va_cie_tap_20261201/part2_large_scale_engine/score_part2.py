"""Score sealed Part 2 reconstructions against independent materials and transmitters."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from functools import lru_cache
from io import StringIO
from itertools import product
import json
from math import isqrt, pi
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

import assets  # Locate the inherited modules.
from cie_band import METHODS
from cpu_reference import score_material
from large_data import DOMAIN_SIZE, RTOL_FINE, _atomic, _atomic_json, _atomic_npz, _json_ready
from large_data import make_kernel, pixel_average, port_model
from large_helmholtz import BackendUnavailable
from multiband_data import FINE_SIDE, SCHEDULES, VIEWS, cases, load_offline
from volume_engine import VolumeEngine


@dataclass(frozen=True)
class Route:
    observation: str
    scale: int
    side: int
    schedule: str
    method: str

    def path(self, root):
        return root / self.observation / f'{self.side}sq' / self.schedule / self.method


@dataclass(frozen=True)
class ScoreOptions:
    data: Path
    predictions: Path
    output: Path
    device: str
    backend: str
    stage_holdout: bool
    maxiter: int
    restart: int


ROUTE_FIELDS = (
    'budget_seconds', 'run_wall_seconds', 'run_cpu_seconds', 'actual_route_wall_seconds',
    'actual_route_cpu_seconds', 'shared_prefix_wall_seconds', 'shared_prefix_cpu_seconds',
    'port_setup_wall_seconds', 'end_to_end_wall_seconds_before_json', 'device_peak',
)
FORMULA = dict(whole_l2='||prediction-truth|| / ||truth||',
               interior_l2='||prediction-truth|| on truth > 0.1 peak / ||truth|| on same region',
               background_l2='||prediction-truth|| outside interior / ||truth||',
               iou='intersection / union of prediction and truth above 0.5 truth peak')
SELECTED_STATES = ('selected', 'shared_1lambda')


def _stamp(frequency):
    return f'f{frequency:g}_'


def relative(prediction, reference):
    return float(np.linalg.norm(prediction - reference) / max(np.linalg.norm(reference), 1e-300))


def write_csv(path, rows):
    columns = tuple(dict.fromkeys(key for row in rows for key in row))
    data = StringIO(newline='')
    writer = csv.DictWriter(data, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    _atomic(path, lambda file: file.write(data.getvalue().encode('utf-8')))


def _sealed_record(route, root):
    stem = route.path(root)
    record = json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
    frequencies = SCHEDULES[route.scale][route.schedule]
    if (record['observation'] != route.observation or record['scale'] != route.scale
            or record['side'] != route.side or record['schedule'] != route.schedule
            or record['method'] != route.method or tuple(record['frequencies']) != frequencies
            or tuple(stage['frequency'] for stage in record['stages']) != frequencies):
        raise ValueError(f'Prediction receipt does not identify the planned route: {stem}')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as archive:
        for index, stage in enumerate(record['stages']):
            stamp = _stamp(stage['frequency'])
            keys = (stamp + 'material', stamp + 'prediction')
            has_arrays = all(key in archive for key in keys)
            if stage['status'] == 'shared_1lambda' and index != 0:
                raise ValueError(f'A shared prefix appears after the first frequency: {stem}')
            if has_arrays != (stage['status'] in SELECTED_STATES) or (not has_arrays and any(
                    key in archive for key in keys)):
                raise ValueError(f'Prediction archive contradicts the stage receipt: {stem}, {stamp}')
        prefix = None
        if record['stages'][0]['status'] == 'shared_1lambda':
            prefix = (archive['f1_material'], archive['f1_prediction'])
    if (record['status'] == 'selected') != (record['stages'][-1]['status'] == 'selected'):
        raise ValueError(f'Prediction receipt contradicts its terminal stage: {stem}')
    if record['status'] == 'selected' and record['stages'][-1]['side'] != route.side:
        raise ValueError(f'Terminal stage uses a different grid from the requested view: {stem}')
    return record, prefix


@lru_cache(maxsize=4)
def _heldout_model(side, frequency, tx, rx, device):
    from large_data import angles

    B, S = port_model(side, frequency, angles(tx), angles(rx))
    kernel = make_kernel(side, frequency)
    return (torch.as_tensor(B, device=device), torch.as_tensor(S, device=device), kernel)


def _synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_holdout(material, side, band, options):
    """Use the original lossless VIE with the same support-reduced VolumeEngine."""
    device = options.device
    _synchronize(device)
    started, cpu_started = perf_counter(), process_time()
    source_count = len(band.heldout_index)
    proof = dict(qualified=False, limit=RTOL_FINE, n_tx=source_count, n_rx=len(band.rx_index),
                 device=device, backend=options.backend)
    prediction = engine = None
    try:
        if source_count != 16:
            raise ValueError(f'The held-out source axis must have 16 directions, got {source_count}')
        if not np.any(material):
            prediction = np.zeros_like(band.y_holdout_clean)
            proof.update(qualified=True, solve_method='exact_air', max_original_residual=0.,
                         source_relative_residual=[0.] * source_count)
        else:
            B, S, kernel = _heldout_model(
                side, band.electrical, tuple(band.heldout_index), tuple(band.rx_index), device)
            engine = VolumeEngine(
                kernel, (side, side), material, k=2*pi*band.electrical/DOMAIN_SIZE,
                side_length=DOMAIN_SIZE, radius=DOMAIN_SIZE/(side*pi**.5), method='helmholtz9',
                device=device, backend=options.backend, reduce_to_support=True)
            proof['setup'] = engine.setup_ledger
            wave = engine.solve_forward(B, rtol=RTOL_FINE, maxiter=options.maxiter,
                                        restart=options.restart)
            residual = wave.source_relative_residual.detach().cpu().numpy()
            converged = (wave.converged and residual.shape == (source_count,)
                         and bool(np.isfinite(residual).all()) and bool((residual <= RTOL_FINE).all()))
            proof.update(qualified=converged, solve=wave.ledger, solve_method='VolumeEngine',
                         max_original_residual=float(residual.max()),
                         source_relative_residual=residual.tolist(),
                         source_inner_iterations=wave.source_iterations.detach().cpu().tolist())
            projected = (S @ wave.solution).detach().cpu().numpy()
            if np.isfinite(projected).all():
                prediction = projected
            else:
                proof.update(qualified=False, failure_reason='nonfinite_heldout_prediction')
            if not converged:
                proof['failure_reason'] = 'original_source_residual_failed'
    except (BackendUnavailable, RuntimeError, OSError, ValueError) as error:
        proof.update(failure_reason=f'{type(error).__name__}: {error}', qualified=False)
        if 'setup' not in proof and hasattr(error, 'ledger'):
            proof['setup'] = error.ledger
    finally:
        if engine is not None:
            engine.close()
        _synchronize(device)
        proof.update(wall_seconds=perf_counter() - started, cpu_seconds=process_time() - cpu_started)
    if proof['qualified']:
        proof.update(held_source_common_rx_clean=relative(prediction, band.y_holdout_clean),
                     held_source_common_rx_noisy=relative(prediction, band.y_holdout_noisy))
    return prediction, proof


def _stage_arrays(stage, archive, public, offline_band):
    stamp = _stamp(stage['frequency'])
    selected = stage['selected_index']
    material = archive[stamp + 'material'].ravel()
    prediction = archive[stamp + 'prediction']
    candidate_materials = archive[stamp + 'candidate_materials']
    candidate_predictions = archive[stamp + 'candidate_prediction']
    Y, mask = public[stamp + 'Y'], public[stamp + 'mask']
    tx, rx = offline_band.master_tx_index, offline_band.master_rx_index
    side = isqrt(material.size)
    if (side**2 != material.size or side != stage['side'] or not np.isfinite(material).all()
            or np.iscomplexobj(material) or (material < 0).any()
            or prediction.shape != Y.shape or not np.isfinite(prediction).all()
            or mask.shape != Y.shape or not np.array_equal(Y, offline_band.noisy)
            or not np.array_equal(public[stamp + 'tx_index'], tx)
            or not np.array_equal(public[stamp + 'rx_index'], rx)
            or ('tx_index' in stage and stage['tx_index'] != tx.tolist())
            or ('rx_index' in stage and stage['rx_index'] != rx.tolist())):
        raise ValueError('Selected arrays do not match the sealed grid or training observations')
    if (not isinstance(selected, int) or not 0 <= selected < min(len(candidate_materials), len(candidate_predictions))
            or not np.array_equal(material, candidate_materials[selected].ravel())
            or not np.array_equal(prediction, candidate_predictions[selected])):
        raise ValueError('Selected arrays differ from the selected candidate index')
    actual_train = relative(prediction[mask], Y[mask])
    if not np.isclose(actual_train, stage['selected_train_residual'], rtol=1e-9, atol=1e-11):
        raise ValueError('Committed training residual differs from the saved complex prediction')
    return material, actual_train


def _stage_score(stage, terminal, archive, public, truth, references, options, arrays):
    frequency = stage['frequency']
    stamp = _stamp(frequency)
    row = {key: stage.get(key) for key in (
        'frequency', 'side', 'status', 'selected_index', 'selected_phi', 'selected_train_residual',
        'stage_wall_seconds', 'stage_cpu_seconds', 'deadline_seconds', 'tx', 'rx', 'counts')}
    if stage['status'] not in SELECTED_STATES:
        row['failure_reason'] = stage['status']
        return row
    band = next(band for band in truth.bands if band.electrical == frequency)
    try:
        material, actual_train = _stage_arrays(stage, archive, public, band)
    except (KeyError, ValueError, TypeError, IndexError) as error:
        row.update(failure_reason=str(error), status='invalid_selection')
        return row
    side = stage['side']
    if side not in references:
        fine = isqrt(truth.material.size)
        references[side] = pixel_average(truth.material, fine, side)
    row.update(score_material(material, references[side]),
               air=not bool(np.any(material)), recomputed_train_residual=actual_train,
               tx=len(band.master_tx_index), rx=len(band.master_rx_index))
    if terminal or options.stage_holdout:
        prediction, proof = evaluate_holdout(material, side, band, options)
        row['holdout'] = proof
        arrays[stamp + 'heldout_tx_index'] = band.heldout_index
        arrays[stamp + 'heldout_rx_index'] = band.rx_index
        if prediction is not None:
            key = 'holdout_prediction' if proof['qualified'] else 'unqualified_holdout_prediction'
            arrays[stamp + key] = prediction
    return row


def _row_base(route, record):
    return dict(case_id=route.observation, scale=route.scale, side=route.side, schedule=route.schedule,
                method=route.method, reconstruction_device=record.get('device'),
                reconstruction_status=record.get('status'),
                **{field: record.get(field) for field in ROUTE_FIELDS})


def _score_route(route, record, public, truth, references, options):
    started, cpu_started = perf_counter(), process_time()
    row = _row_base(route, record)
    row.update(family=truth.provenance['family'],
               cohort=truth.provenance['exposure'], peak=truth.provenance['discrete_fine_peak'])
    stem = route.path(options.predictions)
    arrays = {}
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as archive:
        stages = [_stage_score(stage, frequency == route.scale, archive, public, truth,
                               references, options, arrays)
                  for frequency, stage in zip(record['frequencies'], record['stages'], strict=True)]
    terminal = stages[-1]
    row.update(terminal_frequency=terminal['frequency'], terminal_status=terminal['status'],
               terminal_selected=terminal['status'] == 'selected',
               terminal_train_residual=terminal.get('recomputed_train_residual'),
               air=terminal.get('air'),
               **{metric: terminal.get(metric) for metric in ('rel_l2', 'int_l2', 'bg_l2', 'nrmse', 'iou')})
    row['historical_quality'] = bool(row['terminal_selected'] and row['rel_l2'] <= .5 and row['iou'] >= .7)
    row['success'] = bool(row['historical_quality'] and row['int_l2'] <= .5)
    row['runaway'] = bool(row['terminal_selected'] and row['rel_l2'] > 1.5)
    proof = terminal.get('holdout', {})
    row.update(heldout_qualified=bool(proof.get('qualified')),
               held_source_common_rx_clean=proof.get('held_source_common_rx_clean'),
               held_source_common_rx_noisy=proof.get('held_source_common_rx_noisy'),
               heldout_max_original_residual=proof.get('max_original_residual'),
               heldout_wall_seconds=proof.get('wall_seconds'), heldout_cpu_seconds=proof.get('cpu_seconds'),
               failure_reason=terminal.get('failure_reason', proof.get('failure_reason')))
    row['success_and_holdout_qualified'] = row['success'] and row['heldout_qualified']
    output = route.path(options.output)
    _atomic_npz(output.with_suffix('.npz'), **arrays)
    row.update(score_wall_seconds=perf_counter()-started, score_cpu_seconds=process_time()-cpu_started)
    _atomic_json(output.with_suffix('.json'), _json_ready(dict(row, stages=stages)))
    return row, stages


def _worker_settings():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def _score_group(task):
    options, group = task
    case_id = group[0][0].observation
    truth = load_offline(options.data, case_id, FINE_SIDE)
    references = {}
    path = options.data / 'online' / f'{case_id}.npz'
    with np.load(path, allow_pickle=False) as public:
        return [_score_route(route, record, public, truth, references, options)
                for route, record in group]


def score_sealed(planned, options, workers):
    missing = [route for route in planned
               if not all(route.path(options.predictions).with_suffix(suffix).is_file()
                          for suffix in ('.json', '.npz'))]
    if missing:
        raise ValueError(f'{len(missing)}/{len(planned)} routes are unsealed, first {missing[0]}')
    grouped, prefixes = {}, {}
    for route in planned:
        try:
            record, prefix = _sealed_record(route, options.predictions)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f'Invalid sealed prediction at {route.path(options.predictions)}: {error}') from error
        previous = prefixes.setdefault(route.observation, prefix)
        if ((previous is None) != (prefix is None)
                or (previous is not None and not all(np.array_equal(a, b)
                                                     for a, b in zip(previous, prefix, strict=True)))):
            raise ValueError(f'Sealed shared 1λ arrays differ across routes for {route.observation}')
        grouped.setdefault(route.observation, []).append((route, record))
    work = [(options, group) for group in grouped.values()]
    if workers == 1 or len(work) == 1:
        _worker_settings()
        for item in work:
            yield from _score_group(item)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(work)), mp_context=get_context('spawn'),
                                 initializer=_worker_settings) as pool:
            for rows in pool.map(_score_group, work):
                yield from rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cohort', choices=('development', 'main', 'fresh', 'exposed'), required=True)
    parser.add_argument('--case', nargs='+')
    parser.add_argument('--views', nargs='+', choices=('6:96', '6:128', '8:128'))
    parser.add_argument('--schedules', nargs='+', choices=('dense', 'sparse'), default=('dense', 'sparse'))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--backend', choices=('scipy', 'cudss'), default='scipy')
    parser.add_argument('--maxiter', type=int, default=320)
    parser.add_argument('--restart', type=int, default=48)
    parser.add_argument('--stage-holdout', action='store_true')
    args = parser.parse_args()
    if min(args.workers, args.maxiter, args.restart) < 1:
        parser.error('workers, maxiter and restart must be positive')
    if args.out.resolve() == args.predictions.resolve() or args.predictions.resolve() in args.out.resolve().parents:
        parser.error('Scoring output must be outside the sealed prediction tree')
    selected = cases(args.cohort)
    if args.case and set(args.case) - {case.id for case in selected}:
        parser.error('Case selection contains IDs outside the selected cohort')
    planned = [Route(case.id, case.scale, side, schedule, method)
               for case in selected if not args.case or case.id in args.case
               for side in VIEWS[case.scale] if not args.views or f'{case.scale}:{side}' in args.views
               for schedule, method in product(dict.fromkeys(args.schedules), dict.fromkeys(args.methods))]
    if not planned:
        parser.error('No routes match the selected scope')
    options = ScoreOptions(args.data, args.predictions, args.out, args.device, args.backend,
                           args.stage_holdout, args.maxiter, args.restart)
    started = perf_counter()
    rows, stage_rows = [], []
    for row, stages in score_sealed(planned, options, args.workers):
        rows.append(row)
        common = {key: row[key] for key in ('case_id', 'cohort', 'scale', 'schedule', 'method')}
        for stage in stages:
            metrics = {key: value for key, value in stage.items() if key not in ('counts', 'holdout')}
            heldout = stage.get('holdout', {})
            stage_rows.append(dict(common, reconstruction_side=row['side'], **metrics,
                                   heldout_qualified=heldout.get('qualified'),
                                   holdout_clean=heldout.get('held_source_common_rx_clean'),
                                   holdout_noisy=heldout.get('held_source_common_rx_noisy')))
        print(row['case_id'], row['side'], row['schedule'], row['method'],
              f"L2={row['rel_l2']} IoU={row['iou']} held={row['held_source_common_rx_clean']}", flush=True)
    write_csv(args.out / 'metrics.csv', rows)
    write_csv(args.out / 'frequency_metrics.csv', stage_rows)
    summary = dict(cohort=args.cohort, planned=len(planned), scored=len(rows),
                   selected=sum(row['terminal_selected'] for row in rows),
                   successful=sum(row['success'] for row in rows),
                   heldout_qualified=sum(row['heldout_qualified'] for row in rows),
                   stage_holdout=args.stage_holdout, original_tolerance=RTOL_FINE, workers=args.workers,
                   score_wall_seconds=perf_counter()-started,
                   per_route_cpu_sum_seconds=sum(row['score_cpu_seconds'] for row in rows),
                   metrics=FORMULA)
    _atomic_json(args.out / 'SCORE_SUMMARY.json', summary)


if __name__ == '__main__':
    main()
