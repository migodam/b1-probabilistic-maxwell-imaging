"""Run the public-observation matrix and seal every paired outcome."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import multiprocessing as mp
import platform
from pathlib import Path
from shutil import copy2
import sys
from time import perf_counter, process_time
import traceback

import numpy as np

from track_paths import FRESH, HERE, PART1, PART2, ROSTER, TAP
from part1_io import read_json, save_npz, write_json
from campaign_inputs import load_case
from public_part2 import load_part2_case


BASELINES = ('hard_cie', 'nie', 'soft_cie', 'vl_soft_cie', 'som', 'dbim')
INTERVENTIONS = ('carve', 'carve_air', 'carve_affine', 'carve_linear', 'carve_no_refresh')
WITNESS_OBJECTS = frozenset(('va1_hold_005', 'Austria-one-template',
                             'part2_main_0000__6l', 'ca1_confirm_000', 'dielTM_dec8f'))


def public_case(row):
    if row['origin'] == 'part2':
        case = load_part2_case(row['object_id'], side=row['side'])
    else:
        base = FRESH if row['origin'] == 'fresh' else PART1 / 'inputs'
        case = load_case(row['id'], bundle=base / row['bundle'])
    if case.id != row['id'] or int(case.mask.sum()) != row['channels']:
        raise ValueError(f'Public observation contract mismatch for {row["id"]}')
    if np.any(case.Y[~case.mask]):
        raise ValueError('Public excluded channels must be zero-filled')
    return case


def output_paths(out, observation, arm):
    stem = out / 'predictions' / f'{observation}__{arm}'
    return stem.with_suffix('.npz'), stem.with_suffix('.json')


def _frozen_code(directory, source=HERE):
    local = ['solver.py', 'carve_physics.py', 'baseline_adapter.py', 'public_part2.py',
             'run_track.py', 'track_paths.py', 'carve_refinements.py', 'carve_policy.py']
    if (HERE / 'carve_policy.py').is_file():
        local += ['carve_policy.py']
    if not directory.exists():
        directory.mkdir(parents=True)
        for name in local:
            candidates = (source / name, source.parent / 'replay_dependencies' / name)
            capture = next((path for path in candidates if path.is_file()), None)
            if capture is not None:
                copy2(capture, directory / name)
    manifest = {f'local/{file.name}': sha256(file.read_bytes()).hexdigest()
                for file in sorted(directory.glob('*.py'))}
    upstream = (PART1 / 'engine/shared.py', PART1 / 'engine/va_cie.py', PART1 / 'dose.py',
                PART2 / 'volume_engine.py', PART2 / 'inverse_physics.py',
                TAP / 'gpu_solver.py', TAP / 'campaign_inputs.py', TAP / 'physics_avl_cie.py')
    manifest.update({f'upstream/{file.name}': sha256(file.read_bytes()).hexdigest() for file in upstream})
    return manifest


def _runner_modules(snapshot):
    sys.path.insert(0, str(snapshot))
    import torch
    import baseline_adapter
    import solver

    torch.set_num_threads(1)
    return baseline_adapter, solver


def _wall_cap(case, setting):
    if case.n >= 9216:
        return setting['wall_large']
    if case.n >= 2304:
        return setting['wall_medium']
    return setting['wall_small']


def _run_one(case, row, arm, setting, engines, load_time, out):
    pred, receipt = output_paths(out, row['id'], arm)
    if pred.is_file() and receipt.is_file() and read_json(receipt)['status'] == 'SEALED':
        return 'reused'
    failure = out / 'failures' / receipt.name
    if failure.is_file():
        return 'failed'
    started, cpu = perf_counter(), process_time()
    try:
        baseline, solver = engines
        module = baseline if arm in BASELINES else solver
        nominal = _wall_cap(case, setting)
        budget = solver.Budget(per_stage=setting['updates'], audit_stride=setting['audit_stride'],
            wall_limit_s=max(.001, nominal-load_time[0]), save_physical_state=setting['witness'],
            background_fraction=setting['background_fraction'])
        selected, record, arrays = module.run(case, arm, budget=budget, device='cpu',
                                               revision=setting['revision'])
        for candidate in record['audits']:
            candidate['online_wall_s'] = float(candidate['elapsed_wall_s'] + load_time[0])
            ready = candidate.get('selection_ready_wall_s')
            elapsed = candidate['elapsed_wall_s']
            candidate['public_eligible_wall_s'] = float(max(elapsed, ready or elapsed) + load_time[0])
        embedded = arrays.pop('candidate_physical_current', None)
        index = record['best_index']
        if embedded is not None and index is not None:
            arrays['selected_current'] = embedded[index]
        if selected is not None:
            arrays['material'] = selected
        before_save = perf_counter()
        save_npz(pred, **arrays)
        record.update(status='SEALED', nominal_wall_s=nominal, input_wall_s=load_time[0],
            input_CPU_s=load_time[1], online_wall_s=record['wall_s']+load_time[0],
            online_CPU_s=record['CPU_s']+load_time[1], save_wall_s=perf_counter()-before_save,
            actual_job_wall_s=perf_counter()-started, actual_job_CPU_s=process_time()-cpu,
            observation_id=row['id'], group=row['group'], object_id=row['object_id'],
            original_forward_grid_cells=case.n, train_channels=row['channels'],
            train_geometry=dict(frequency=float(case.k0), shape=list(case.shape), lower=case.lower,
                                upper=case.upper, source_count=case.ns, receiver_count=case.nr))
        write_json(receipt, record)
        estimate = record.get('phi')
        print(f'{row["id"]} {arm} {record["online_wall_s"]:.2f}s, '
              f'{record["updates"]} updates, best {estimate}', flush=True)
        return 'sealed'
    except Exception as error:
        write_json(failure, dict(status='FAILED_SEALED', observation=row['id'], arm=arm,
            wall_s=perf_counter()-started, cpu_s=process_time()-cpu, failure=str(error),
            traceback=traceback.format_exc()))
        print(f'{row["id"]} {arm} failed: {error}', flush=True)
        return 'failed'


def _worker(args):
    row, shift, out, snapshot, setting = args
    started, cpu = perf_counter(), process_time()
    engines = _runner_modules(snapshot)
    begin, read_cpu = perf_counter(), process_time()
    case = public_case(row)
    io_cost = perf_counter()-begin, process_time()-read_cpu
    setting = dict(setting, witness=(row['group'] == 'development' and case.n < 9216) or
                   (row['object_id'] in WITNESS_OBJECTS and (row['group'] != 'austria' or
                    row['id'] == 'austria_eps4_400MHz')))
    arms = setting['arms']
    order = arms[shift:] + arms[:shift]
    cell = {arm: _run_one(case, row, arm, setting, engines, io_cost, out) for arm in order}
    return dict(id=row['id'], order=order, arms=cell, wall_s=perf_counter()-started, cpu_s=process_time()-cpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subset', choices=('development', 'confirmation', 'refresh_confirm'))
    parser.add_argument('revision')
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--wall', type=float, nargs=3, required=True, metavar=('SMALL', 'MEDIUM', 'LARGE'))
    parser.add_argument('--updates', type=int, required=True)
    parser.add_argument('--audit-stride', type=int, required=True)
    parser.add_argument('--background-fraction', type=float, default=.25)
    parser.add_argument('--code-from', type=Path, default=HERE)
    parser.add_argument('--arms', nargs='+', default=BASELINES+INTERVENTIONS)
    parser.add_argument('--ids', nargs='+')
    args = parser.parse_args()
    started, cpu = perf_counter(), process_time()
    out = args.out.resolve()
    if args.subset != 'development' and args.ids is not None:
        parser.error('Confirmation requires the complete roster')
    if len(set(args.arms)) != len(args.arms) or args.workers < 1 or min(args.wall) <= 0:
        parser.error('Require distinct arms, positive wall and positive worker count')
    roster = read_json(ROSTER)['observations']
    if args.subset == 'refresh_confirm':
        rows = [row for row in roster if row['group']=='fresh']
    else:
        rows = [row for row in roster if (row['group']=='development')==(args.subset=='development')]
    if args.ids is not None:
        rows = [row for row in rows if row['id'] in args.ids]
        if {row['id'] for row in rows} != set(args.ids):
            parser.error('An observation does not belong to this development roster')
    setting = dict(subset=args.subset, revision=args.revision, workers=args.workers, arms=list(args.arms),
                   updates=args.updates, audit_stride=args.audit_stride, background_fraction=args.background_fraction,
                   wall_small=args.wall[0], wall_medium=args.wall[1], wall_large=args.wall[2],
                   device='cpu', platform=platform.platform(), python=platform.python_version(),
                   roster_sha256=sha256(ROSTER.read_bytes()).hexdigest(),
                   observations=[row['id'] for row in rows])
    snapshot = out / 'code'
    setting['code_sha256'] = _frozen_code(snapshot, args.code_from.resolve())
    config = out / 'RUN_START.json'
    if config.is_file() and read_json(config) != setting:
        raise RuntimeError(f'Frozen configuration changed in {config}')
    write_json(config, setting)
    # Keep the methods sequential within each paired observation. Rotate their order across objects.
    work = [(row, i % len(args.arms), out, snapshot, setting) for i, row in enumerate(rows)]
    outcomes = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        pending = {pool.submit(_worker, task): task[0]['id'] for task in work}
        for future in as_completed(pending):
            ledger = future.result()
            outcomes[ledger['id']] = ledger
            write_json(out / 'jobs' / (ledger['id']+'.json'), ledger)
    failed = [(row['id'], arm) for row, arm in product(rows, args.arms)
              if outcomes[row['id']]['arms'][arm] == 'failed']
    write_json(out / 'RUN_RECEIPT.json', dict(setting, status='SEALED_ALL_OUTCOMES',
        pairs=len(rows)*len(args.arms), failed=failed, wall_s=perf_counter()-started,
        parent_CPU_s=process_time()-cpu, summed_worker_CPU_s=sum(row['cpu_s'] for row in outcomes.values()),
        summed_worker_wall_s=sum(row['wall_s'] for row in outcomes.values())))
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
