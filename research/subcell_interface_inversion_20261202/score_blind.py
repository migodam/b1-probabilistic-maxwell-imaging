"""Audit frozen online trajectories and replay physical decoders on the independent FVM."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import groupby
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from study_data import OLD_RUN, RUN, read_arrays, score_partitions, score_ports
from anatomy import evaluate

from acquire import FINE, dump, rel, save
from fine import Fine
from materials import cell_geometry
from preflight import write_table


TIME_LIMITS = (5., 15., 45.)
SOLVE_LIMIT = 1e-8
PRIMARY_ARMS = {
    'pulse32_cie_i', 'pulse32_dbim', 'rt032_cie_i', 'rt032_dbim',
    'pulse64_dbim', 'subcell32_aniso_dbim', 'subcell32_iso_dbim',
}
STARTS = ('constant', 'born')


def audit_choices(summary, arrays, y):
    scores = np.linalg.norm((arrays['audit_predictions'] - y).reshape(len(summary['audits']), y.size), axis=1)
    scores /= np.linalg.norm(y)
    good = []
    for i, (entry, score) in enumerate(zip(summary['audits'], scores, strict=True)):
        assert np.isclose(entry['train_rel'], score, rtol=3e-12, atol=3e-15)
        qualified = bool(np.isfinite(score) and np.isfinite(entry['solution_residual'])
                         and entry['solution_residual'] <= SOLVE_LIMIT)
        assert entry['physical_qualified'] == qualified
        if qualified:
            good.append(i)
    assert arrays['audit_parameters'].shape[0] == len(summary['audits'])
    assert np.isfinite(arrays['audit_parameters']).all()
    assert np.all((arrays['audit_parameters'] >= -1e-12) & (arrays['audit_parameters'] <= 6.5 + 1e-12))
    for keys, suffix in [(('wall_s',), 'wall'), (('cpu_s',), 'cpu'),
                         (('wall_s', 'cpu_s'), 'wall_and_cpu')]:
        for cutoff in TIME_LIMITS:
            allowed = [i for i in good if all(summary['audits'][i][k] <= cutoff for k in keys)]
            correct = min(allowed, key=lambda i: (summary['audits'][i]['train_rel'], i), default=None)
            assert summary['choices'][suffix][str(cutoff)] == correct
            name = f'selected_{suffix}_{cutoff:g}s_'
            if correct is not None:
                assert np.array_equal(arrays[name + 'parameters'], arrays['audit_parameters'][correct])
                assert np.array_equal(arrays[name + 'training_prediction'], arrays['audit_predictions'][correct])
            else:
                assert name + 'parameters' not in arrays


def prepare(run):
    mapped = json.loads((run / 'private/observation_index.json').read_text())
    ledgers, chosen, prefixes = [], [], []
    for alias, ident in sorted(mapped.items()):
        te = ident['pol'] == 'TE'
        arms = PRIMARY_ARMS if te else {arm for arm in PRIMARY_ARMS if not arm.startswith('rt0') and '_iso_' not in arm}
        blind = read_arrays(run / 'blind' / f'{alias}.npz')
        arm_candidates = {}
        actual_fees = {}
        for arm in sorted(arms):
            for start in STARTS:
                path = run / 'online' / alias / f'{arm}__{start}.json'
                summary = json.loads(path.read_text())
                arrays = read_arrays(path.with_suffix('.npz'))
                assert summary['synthetic'] is False
                assert (summary['id'], summary['polarization'], summary['arm'], summary['start']) == (
                    alias, ident['pol'], arm, start)
                assert np.array_equal(arrays['training_y'], blind['y'])
                audit_choices(summary, arrays, blind['y'])
                details = dict(alias=alias, shape=ident['shape'], pol=ident['pol'], id=ident['id'], method=arm,
                               start=start, stop=summary['stop'], iterations=summary['completed_iterations'],
                               wall_s=summary['total']['wall_s'], cpu_s=summary['total']['cpu_s'],
                               total_candidates=len(summary['audits']),
                               qualified_candidates=sum(item['physical_qualified'] for item in summary['audits']))
                ledgers.append(details)
                actual_fees.setdefault(arm, []).append((details['wall_s'], details['cpu_s']))
                for metric in ('wall', 'cpu'):
                    for cutoff in TIME_LIMITS:
                        index = summary['choices'][metric][str(cutoff)]
                        prefix = dict(alias=alias, id=ident['id'], shape=ident['shape'], pol=ident['pol'],
                                      method=arm, start=start, metric=metric, allocated_s=cutoff,
                                      audit_available=index is not None)
                        if index is None:
                            prefixes.append(prefix)
                            continue
                        label = f'selected_{metric}_{cutoff:g}s_'
                        audit = summary['audits'][index]
                        prefix.update(audit_index=index, train_noisy_coarse=audit['train_rel'],
                                      wall_s=audit['wall_s'], cpu_s=audit['cpu_s'],
                                      physical_residual=audit['solution_residual'])
                        prefixes.append(prefix)
                        candidate = dict(**{key: details[key] for key in ('alias', 'shape', 'pol', 'id', 'method', 'start')},
                                         n=summary['n'], metric=metric, budget_s=cutoff, index=index,
                                         path=str(path.relative_to(run)), label=label, train_noisy_coarse=audit['train_rel'],
                                         candidate_wall_s=audit['wall_s'], candidate_cpu_s=audit['cpu_s'])
                        if arm.startswith('subcell'):
                            nodes = arrays[label + 'amplitude_nodes']
                            initial_nodes = arrays['initial_amplitude_nodes']
                            candidate.update(amplitude_node_min=float(nodes.min()), amplitude_node_max=float(nodes.max()),
                                             amplitude_node_change_rms=float(np.sqrt(np.mean((nodes-initial_nodes)**2))))
                        options = arm_candidates.setdefault((arm, metric, cutoff), [])
                        options.append(candidate)
                        if metric == 'wall' and (cutoff == 45 or start == 'born'):
                            chosen.append({**candidate, 'allocation': start, 'allocated_s': cutoff,
                                           'actual_campaign_wall_s': details['wall_s'],
                                           'actual_campaign_cpu_s': details['cpu_s']})
        for (arm, metric, cutoff), options in arm_candidates.items():
            time_key = f'candidate_{metric}_s'
            best = min(options, key=lambda sample: (sample['train_noisy_coarse'], sample[time_key]))
            fee = actual_fees[arm]
            chosen.append({**best, 'allocation': 'paired_starts', 'allocated_s': 2*cutoff,
                           'actual_campaign_wall_s': sum(r[0] for r in fee),
                           'actual_campaign_cpu_s': sum(r[1] for r in fee)})
    return ledgers, chosen, prefixes


def physical_decoder(row, stored, parameters):
    if not row['method'].startswith('subcell'):
        return cell_geometry(parameters[row['label'] + 'mean_chi'])
    from interface import Interface

    config = stored['subcell_config']
    coefficient_refine = int(config['refine']) * int(config.get('wave_options', {}).get('moments', 1))
    interface = Interface(n=stored['n'], refine=coefficient_refine,
                          **config.get('interface_options', {}))
    evaluate_material = interface.material_field(parameters[row['label'] + 'phi'],
                                                 parameters[row['label'] + 'amplitude'])
    return lambda x, y: (evaluate_material(x, y),)


@lru_cache(maxsize=1)
def fine_model():
    return Fine(FINE)


def score_candidate(job):
    run, prior, row = job
    folder = run / 'fine_selected' / row['alias']
    name = f"{row['method']}__{row['start']}__audit{row['index']:04d}"
    path = folder / f'{name}.json'
    if path.exists() and path.with_suffix('.npz').exists():
        return json.loads(path.read_text())
    summary_path = run / row['path']
    record = json.loads(summary_path.read_text())
    p = read_arrays(summary_path.with_suffix('.npz'))
    decode = physical_decoder(row, record, p)
    fine = fine_model()
    ref = read_arrays(prior / 'offline' / f"{row['id']}.npz")
    if row['method'].startswith('subcell'):
        collection = {'shape_fn': decode}
    else:
        collection = {'cell_m': p[row['label'] + 'mean_chi']}
    timing = perf_counter()
    _, scattered, stats = fine.solve_case(row['pol'], ref['theta'], **collection)
    y = fine.ports(row['pol'], scattered, ref['rx_xy'], ref['rx_pol'])
    if not np.isfinite(y).all() or not np.isfinite(stats['residual']) or stats['residual'] > SOLVE_LIMIT:
        raise ValueError(f"The independent fine solver did not qualify the ports for {row['alias']} {row['method']}")
    stats['full_wall'] = perf_counter() - timing
    area, img = evaluate(row['shape'], decode)
    cf = score_ports(y-ref['clean'], ref['clean'], ref)
    coarse_train = p[row['label'] + 'training_prediction']
    train_ix = score_partitions(ref)['train']
    expected = ref['clean'][train_ix] + ref['noise']
    assert np.array_equal(expected, p['training_y'])
    flat = dict(**{f'fine_{k}': v for k, v in cf.items()}, **area,
                train_noisy_fine=rel(y[train_ix]-expected, expected), fine_wall=stats['full_wall'],
                fine_residual=stats['residual'], fine_unknowns=stats['unknowns'], raw_data=str(path.relative_to(run)))
    save(path.with_suffix('.npz'), fine_y=y, training_y=expected, native_y=coarse_train, **img)
    dump(path, flat)
    print(f"{row['shape']} {row['pol']} {row['method']} {row['start']} a{row['index']}: "
          f"both {cf['both']:.2%}, material {area['material_L2']:.2%}", flush=True)
    return flat


def unique_key(row):
    return row['alias'], row['method'], row['start'], row['index']


def primary(row):
    return row['allocation'] == 'born' and row['metric'] == 'wall' and row['budget_s'] == 45.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=OLD_RUN)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    tracks, winners, prefixes = prepare(args.run)
    write_table(args.run / 'stage1b_online_ledger.csv', tracks)
    write_table(args.run / 'stage1b_native_prefixes.csv', prefixes)
    dump(args.run / 'stage1b_online_audit.json',
         dict(total_lanes=len(tracks), total_audits=sum(r['total_candidates'] for r in tracks), finalists=winners))
    groups = [list(group) for _, group in groupby(sorted(winners, key=unique_key), key=unique_key)]
    groups.sort(key=lambda group: not any(map(primary, group)))
    number_primary = sum(any(map(primary, group)) for group in groups)
    jobs = [(args.run, args.prior, group[0]) for group in groups]
    combined = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for finished, (group, result) in enumerate(zip(groups, pool.map(score_candidate, jobs), strict=True), 1):
            combined.extend({**choice, **result} for choice in group)
            if finished == number_primary:
                primary_rows = [record for record in combined if primary(record)]
                write_table(args.run / 'stage1b_primary.csv', primary_rows)
                dump(args.run / 'stage1b_primary.json', dict(prefixes=primary_rows))
    write_table(args.run / 'stage1b_independent.csv', combined)
    dump(args.run / 'stage1b_independent.json', dict(unique_fine_scored=len(jobs), prefixes=combined))


if __name__ == '__main__':
    main()
