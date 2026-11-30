"""Sequential Track C runners and a separate, seal-checked offline evaluator."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from time import perf_counter, process_time
import traceback

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import numpy as np

from eval_inputs import (
    COHORTS, RANDOM_PARENT, TAP_ROOT, SUPPLEMENT_BUNDLE, describe_public, dump_json,
    load_public, observations,
)

ARMS = ('soft_cie', 'avl_repaired', 'avl_cie_net')
STAGE_STEPS = 300
AUDIT_STRIDE = 50
GAMMA = 10.0
PUBLIC_SCHEMA = 'hc_cie_track_c_public_v2'
SEAL_SCHEMA = 'hc_cie_track_c_prediction_seal_v2'


def request_paths(directory, key, arm, backend):
    base = Path(directory) / f'{key}__{arm}__{backend}'
    return base.with_suffix('.json'), base.with_suffix('.npz')


def save_prediction(directory, key, arm, backend, case, output, timing, additional=None):
    """Write training-qualified material, optional intermediate arrays, and its receipt."""
    result = dict(output)
    arrays = {k: result.pop(k) for k in tuple(result) if isinstance(result[k], np.ndarray)}
    value = np.asarray(arrays['material'])
    if value.size != case.n or np.iscomplexobj(value) or not np.isfinite(value).all():
        raise ValueError('Invalid material shape or nonfinite material')
    if np.min(value) < case.lower-2e-6 or np.max(value) > case.upper+2e-6:
        raise ValueError('Material outside public box')
    if not np.isfinite(result['phi']) or not np.isfinite(result['train_res']):
        raise ValueError('Only predictions with finite training audits may be sealed')
    if not result.get('selected_audit_qualified') and not any(
            audit.get('qualified') and audit.get('phi') == result['phi'] for audit in result.get('audits', ())):
        raise ValueError('Selected candidate lacks a qualified original-physics audit')
    receipt, prediction = request_paths(directory, key, arm, backend)
    prediction.parent.mkdir(parents=True, exist_ok=True)
    temporary = prediction.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(prediction)
    result.update(timing, **(additional or {}), arm=arm, backend=backend, obs_key=key,
                  case_id=case.case_id, side=case.shape[0], tx=case.ns, rx=case.nr,
                  channels=int(case.mask.sum()), suite=case.suite, cohort=case.cohort,
                  measured=case.measured, public_observation=describe_public(key, case),
                  prediction_fields=sorted(arrays), prediction_bytes=prediction.stat().st_size,
                  selected_audit_qualified=True)
    dump_json(receipt, result)
    return result


def _run_case(case, arm, torch, device, use_graph, weights):
    from physics_avl_cie import Budget, run_timed

    dtype = torch.complex64
    budget = Budget(per_stage=STAGE_STEPS, audit_stride=AUDIT_STRIDE, gamma=GAMMA, use_graph=use_graph)
    if arm == 'soft_cie':
        return run_timed(case, arm, device=device, dtype=dtype, budget=budget)
    if arm == 'avl_repaired':
        from repair_dr import run_unified_timed
        return run_unified_timed(case, arm, device=device, dtype=dtype, budget=budget)
    if arm == 'avl_cie_net':
        from cascade_unet import run_learned_timed
        return run_learned_timed(case, arm, weights, device=device, dtype=dtype, gamma=GAMMA)
    raise ValueError(f'Unsupported historical baseline {arm}')


def _strict_case(key, args):
    case = load_public(key, args.bundle)
    if args.entries[key] != describe_public(key, case):
        raise ValueError(f'Public observation layout changed after freeze: {key}')
    return case


def _file_record(path):
    stat = path.stat()
    return dict(name=path.name, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _check_pair(directory, key, arm, backend, entry):
    rec, pred = request_paths(directory, key, arm, backend)
    row = json.loads(rec.read_text(encoding='utf-8'))
    if (row['obs_key'], row['arm'], row['backend'], row['public_observation'], row['prediction_bytes']) != (
            key, arm, backend, entry, pred.stat().st_size):
        raise ValueError(f'Receipt and prediction layout mismatch: {rec}')
    if not row.get('selected_audit_qualified'):
        raise ValueError(f'No qualified selected audit: {rec}')
    with np.load(pred, allow_pickle=False) as data:
        if sorted(data.files) != row['prediction_fields'] or 'material' not in data.files:
            raise ValueError(f'Incomplete prediction fields: {pred}')
        material = data['material']
        if (material.size != np.prod(entry['shape']) or np.iscomplexobj(material) or
                not np.isfinite(material).all() or float(material.min()) < entry['bounds'][0]-2e-6 or
                float(material.max()) > entry['bounds'][1]+2e-6):
            raise ValueError(f'Invalid sealed material: {pred}')
    return row, dict(obs_key=key, arm=arm, receipt=_file_record(rec), prediction=_file_record(pred))


def solve(args):
    import torch
    # CUDA frozen neural correctors use the historical graph choice. CPU uses
    # the same Torch math and original training-port scoring, without graphs.
    before_device = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device('cpu' if args.backend == 'torch_cpu' else 'cuda')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        torch.cuda.init()
        torch.cuda.synchronize(device)
    startup_wall = perf_counter()-before_device
    if 'avl_cie_net' in args.arms:
        record = json.loads((args.weights / 'WEIGHTS_FROZEN.json').read_text(encoding='utf-8'))
        if (record['physics_backbone'], record['gamma'], record['train_materials'], record['validation_materials'],
                record['parameters_per_learned_arm']) != ('avl_repaired', GAMMA, 1536, 192, 237826):
            raise ValueError('Expected the historical frozen TAP network archive')
        weights_record = _file_record(args.weights / 'avl_cie_net.pt')
    new = 0
    errors = 0
    for index, key in enumerate(args.ids):
        offset = (index + args.order_offset) % len(args.arms)
        seq = args.arms[offset:] + args.arms[:offset]
        for ordinal, arm in enumerate(seq):
            rp, pp = request_paths(args.out, key, arm, args.backend)
            if rp.is_file() and pp.is_file():
                old, _ = _check_pair(args.out, key, arm, args.backend, args.entries[key])
                if (old.get('per_stage'), old.get('audit_stride'), old.get('gamma')) != (STAGE_STEPS, AUDIT_STRIDE, GAMMA):
                    raise ValueError(f'Refusing stale cached output {rp}')
                continue
            started, cpu_start = perf_counter(), process_time()
            try:
                case = _strict_case(key, args)
                input_wall = perf_counter()-started
                result = _run_case(case, arm, torch, device, args.backend == 'cuda_graph', args.weights)
                timing = dict(core_wall_s=result['wall_s'], core_CPU_s=result['CPU_s'],
                              input_wall_s=input_wall, wall_s=perf_counter()-started,
                              CPU_s=process_time()-cpu_start, startup_s_if_first=startup_wall if new == 0 else 0.,
                              order=list(seq), order_position=ordinal)
                saved = save_prediction(args.out, key, arm, args.backend, case, result, timing, dict(
                    per_stage=STAGE_STEPS, audit_stride=AUDIT_STRIDE, gamma=GAMMA,
                    precision='fp32', dispatcher_workers=1, host_platform=platform.platform(),
                    torch_version=torch.__version__,
                    host_processor=(torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine()),
                    weights_archive=(weights_record if arm == 'avl_cie_net' else None),
                ))
                new += 1
                print(f'{key} {arm} steps={saved["updates"]} phi={saved["phi"]:.8g} wall={saved["wall_s"]:.3f}s',
                      flush=True)
            except Exception as error:
                errors += 1
                failure_path = args.out / 'failures' / rp.name
                attempt = len(list(failure_path.parent.glob(f'{rp.stem}*')))
                failure_path = failure_path.with_name(f'{rp.stem}.attempt{attempt:03d}.json')
                dump_json(failure_path, dict(
                    obs_key=key, arm=arm, backend=args.backend, error=str(error), traceback=traceback.format_exc(),
                    wall_s=perf_counter()-started, CPU_s=process_time()-cpu_start,
                ))
                print(f'FAILED {key} {arm}: {error}', flush=True)
                if args.fail_fast:
                    raise
    return bool(errors)


def seal(args):
    if args.seal.exists():
        raise FileExistsError(f'Final prediction seal already exists: {args.seal}')
    files = []
    for key in args.ids:
        for arm in args.arms:
            _, file_info = _check_pair(args.out, key, arm, args.backend, args.entries[key])
            files.append(file_info)
    dump_json(args.seal, dict(schema=SEAL_SCHEMA, files=files, backend=args.backend, arms=args.arms,
                             public_manifest=_file_record(args.manifest), timestamp=datetime.now(timezone.utc).isoformat()))


def score(args):
    sealed = json.loads(args.seal.read_text(encoding='utf-8'))
    if sealed['schema'] != SEAL_SCHEMA or sealed['public_manifest'] != _file_record(args.manifest):
        raise ValueError('Public manifest and prediction seal differ')
    expected = {(key, arm) for key in args.ids for arm in args.arms}
    actual = {(row['obs_key'], row['arm']) for row in sealed['files']}
    if expected != actual or len(actual) != len(sealed['files']) or sealed['backend'] != args.backend:
        raise ValueError('Unsealed or mismatched prediction cohort')
    for row in sealed['files']:
        _, files = _check_pair(args.out, row['obs_key'], row['arm'], args.backend, args.entries[row['obs_key']])
        if files != row:
            raise ValueError(f'Sealed prediction file record changed: {files["prediction"]["name"]}')

    # Offline source is imported only after verifying the entire requested prediction seal.
    from campaign_inputs import load_truth
    from cpu_reference import score_material
    from eval_all_benchmarks import score_measured, write_csv

    rows = []
    primary_failures = 0
    proof_dir = args.scores.parent / 'heldout_predictions'
    for item in sealed['files']:
        key = item['obs_key']
        receipt, pred = args.out / item['receipt']['name'], args.out / item['prediction']['name']
        row = json.loads(receipt.read_text(encoding='utf-8'))
        descriptor = args.entries[key]
        with np.load(pred, allow_pickle=False) as bundle:
            variants = {slot: np.asarray(bundle[field], dtype=np.float64).reshape(-1)
                        for slot, field in (('', 'material'), ('terminal_', 'material_final'),
                                            ('raw_', 'material_raw'), ('short_', 'material_physics_only'),
                                            ('first_', 'material_first_network'), ('middle_', 'material_middle_physics'),
                                            ('stage0_', 'material_stage0'))
                        if field in bundle.files}
        if descriptor['measured']:
            scored = []
            for slot, material in variants.items():
                metrics = next((metrics for previous, metrics in scored if np.array_equal(previous, material)), None)
                if metrics is None:
                    started = perf_counter()
                    try:
                        metrics = score_measured(key, material, proof_dir / pred.name if not slot else None)
                    except (ValueError, RuntimeError, FloatingPointError, OSError) as error:
                        metrics = dict(offline_score_error=str(error), offline_score_wall_s=perf_counter()-started)
                        failure_dir = args.scores.parent / 'scoring_failures'
                        dump_json(failure_dir / f'{pred.stem}.{slot or "selected"}.json',
                                  dict(obs_key=key, arm=item['arm'], slot=slot, error=str(error),
                                       traceback=traceback.format_exc(), wall_s=perf_counter()-started))
                    scored.append((material, metrics))
                row.update({slot+k: v for k, v in metrics.items()})
            source_only = descriptor['evaluation'].endswith('only')
            if 'offline_score_error' in row:
                primary_failures += 1
                row['held_source_status'] = 'failed_offline_state'
                row['held_receiver_status'] = 'unavailable_archive_contract' if source_only else 'failed_offline_state'
            else:
                row['held_source_status'] = 'recorded'
                row['held_receiver_status'] = ('recorded' if 'held_receiver_res' in row else 'unavailable_archive_contract')
            if source_only:
                row['held_source_reciprocity_status'] = ('reported_separately' if 'held_source_reciprocal_res' in row
                                                        else 'failed_offline_state')
            else:
                row['held_source_reciprocity_status'] = 'balanced_contract'
        else:
            truth = load_truth(RANDOM_PARENT.get(key, key))
            host = .1 if key.startswith(('r13_', 'r14_')) else 0.
            for slot, material in variants.items():
                row.update({slot+k: v for k, v in score_material(material, truth, host).items()})
        row['material_unit'] = descriptor['material_unit']
        rows.append(row)
        print(f'SCORED {key} {item["arm"]}', flush=True)
    write_csv(args.scores, rows)
    return bool(primary_failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('solve', 'seal', 'score'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, default=SUPPLEMENT_BUNDLE)
    parser.add_argument('--weights', type=Path, default=TAP_ROOT / 'weights')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--backend', choices=('torch_cpu', 'cuda_graph'), required=True)
    parser.add_argument('--arms', type=lambda s: tuple(s.split(',')), default=ARMS)
    parser.add_argument('--ids', type=lambda s: tuple(s.split(',')))
    parser.add_argument('--suite', choices=('archive', 'all', 'arrays', 'random_missing', 'fresnel', *COHORTS))
    parser.add_argument('--seal', type=Path)
    parser.add_argument('--scores', type=Path)
    parser.add_argument('--order-offset', type=int, default=0)
    parser.add_argument('--fail-fast', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if manifest.get('schema') != PUBLIC_SCHEMA:
        parser.error('Expected a Track C public manifest')
    args.entries = {row['obs_key']:row for row in manifest['observations']}
    args.ids = args.ids or (observations(args.suite) if args.suite else tuple(args.entries))
    if len(args.ids) != len(set(args.ids)) or not set(args.ids) <= args.entries.keys():
        parser.error('Requested observations must be unique and frozen in the public manifest')
    if len(args.arms) != len(set(args.arms)) or not args.arms or any(not arm for arm in args.arms):
        parser.error('Required distinct arm names')
    if args.action == 'solve':
        if not set(args.arms) <= set(ARMS):
            parser.error('The built-in solver accepts only historical arms')
        return solve(args)
    if args.seal is None:
        parser.error('Seal and score actions require --seal')
    if set(args.ids) != args.entries.keys() or not set(ARMS) < set(args.arms):
        parser.error('Final seal and scoring require the full manifest, all baseline arms, and candidate arms')
    if args.action == 'seal':
        seal(args)
    else:
        if args.scores is None:
            parser.error('The separate offline action requires --scores')
        return score(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
