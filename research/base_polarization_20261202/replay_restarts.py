"""Replay selected offline basin moves with the independent fine-grid operator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from acquire import FINE, dump, obs_id, rel, save
from experiment import key, load
from fine import Fine
from preflight import independent, port_sets, score_ports, write_table


def one(task):
    out, shape, pol, state, precise = task
    layout = key((shape, pol, 24, state, 'pulse'))
    path = out/'scored'/layout
    obs = load(out/'offline'/f'{obs_id(shape,pol)}.npz')
    fit = load(out/'obs'/f'{obs_id(shape,pol)}.npz')['y']
    reference = obs['clean']
    masks = port_sets(obs)
    vec = load(out/'review'/'ellipse_basin_arrays.npz') if precise else load(path/'predictions.npz')
    model = Fine(FINE)
    saved, rows, costs = {}, [], []
    for label in ('noisy_continue', 'noisy_projection'):
        material = vec[f'{label}_polished_m'] if precise else load(path/f'{label}.npz')['m']
        y, cost, _ = independent(model, pol, obs['theta'], obs['rx_xy'], obs['rx_pol'], material)
        yc = vec[f'{label}_polished_full_ports'] if precise else vec[f'{label}_y']
        summary = dict(shape=shape, pol=pol, state=state, n=24, start=label,
                       train_noisy_coarse=rel(yc[masks['train']]-fit, fit),
                       train_noisy_fine=rel(y[masks['train']]-fit, fit))
        summary.update({f'fine_{k}': v for k, v in score_ports(y-reference, reference, masks).items()})
        summary.update({f'coarse_{k}': v for k, v in score_ports(yc-reference, reference, masks).items()})
        rows.append(summary)
        saved.update({f'{label}_fine_y': y, f'{label}_coarse_y': yc, f'{label}_material': material})
        costs.append(cost)
    name = 'precise_replay' if precise else 'restart_replay'
    save(out/'review'/f'{layout}_{name}.npz', clean=reference, **saved)
    return dict(rows=rows, costs=costs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--exact-ellipse', action='store_true')
    args = p.parse_args()
    cases = [('ellipse', 'TM', 'pulse')]
    if not args.exact_ellipse:
        cases.append(('shell', 'TM', 'pulse'))
    tasks = [(args.run, s, pol, state, args.exact_ellipse) for s, pol, state in cases]
    with ProcessPoolExecutor(max_workers=2) as pool:
        done = list(pool.map(one, tasks))
    file = 'ellipse_precise_fine' if args.exact_ellipse else 'restarter_independent'
    write_table(args.run/'review'/f'{file}.csv', [r for v in done for r in v['rows']])
    dump(args.run/'review'/f'{file}.json', dict(cases=done))


if __name__ == '__main__':
    main()
