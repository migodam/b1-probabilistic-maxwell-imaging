"""Resolve near-interface scalar reconstructions in the independent fine solver."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from study_data import OLD_RUN, RUN, read_arrays, score_partitions
from anatomy import evaluate
from interface import Interface

from acquire import FINE, dump, save
from fine import Fine
from preflight import write_table
from judge import load_rows


def vector_decomp(native, independent, truth, ref):
    totals = {}
    for part, take in score_partitions(ref).items():
        scale = np.linalg.norm(truth[take])
        delta_m = (independent[take] - truth[take]) / scale
        delta_s = (native[take] - independent[take]) / scale
        total = (native[take] - truth[take]) / scale
        cross = 2 * float(np.vdot(delta_m, delta_s).real)
        material, state, combined = map(lambda values: float(np.linalg.norm(values)), (delta_m, delta_s, total))
        totals.update({f'material_{part}': material, f'closure_state_{part}': state,
                       f'total_{part}': combined, f'cross_{part}': cross,
                       f'squared_identity_abs_{part}': abs(combined**2 - material**2 - state**2 - cross)})
    return totals


def run_case(job):
    prior, folder, dest, row = job
    key = row['variant']
    target = dest / f'{key}.json'
    projected = read_arrays(folder / f'{key}.npz')
    if target.exists() and target.with_suffix('.npz').exists():
        stored = read_arrays(target.with_suffix('.npz'))
        unchanged = all(k in stored and np.array_equal(stored[k], projected[source]) for k, source in
                        (('native', 'y'), ('phi', 'phi'), ('amplitude', 'amplitude')))
        if unchanged:
            import json
            return json.loads(target.read_text())
    original = read_arrays(prior / 'offline' / f"{row['obs_id']}.npz")
    n = len(projected['phi'])
    coefficient_refine = int(row['refine']) * int(row.get('moments', '1'))
    material = Interface(n=n, refine=coefficient_refine, ramp_width=.05)
    epsilon = material.material_field(projected['phi'], projected['amplitude'])

    def decode(x, y):
        return (epsilon(x, y),)

    solver = Fine(FINE)
    timing = perf_counter()
    _, ss, diagnostics = solver.solve_case(row['pol'], original['theta'], shape_fn=decode)
    fine = solver.ports(row['pol'], ss, original['rx_xy'], original['rx_pol'])
    fine_wall = perf_counter() - timing
    material_metrics, images = evaluate(row['shape'], decode)
    decomposition = vector_decomp(projected['y'], fine, original['clean'], original)
    details = dict(shape=row['shape'], pol=row['pol'], id=row['obs_id'], variant=key,
                   fine_ppw=FINE, fine_wall_s=fine_wall, fine_residual=diagnostics['residual'],
                   **material_metrics, **decomposition)
    save(target.with_suffix('.npz'), native=projected['y'], phi=projected['phi'], amplitude=projected['amplitude'],
         independent=fine, clean=original['clean'],
         delta_material=fine-original['clean'], delta_closure_and_state=projected['y']-fine, **images)
    dump(target, details)
    print(f"{key} fine material {decomposition['material_train']:.3%} / {decomposition['material_both']:.3%}, "
          f"coarse total {decomposition['total_train']:.3%}", flush=True)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=OLD_RUN)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--folder', required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    folder, out = args.run / args.folder, args.run / 'fine_projected_subcell'
    rows = [r for r in load_rows(folder / 'forward_oracle.csv') if r['variant'].endswith(args.tag + '_four_by_four')]
    if not rows:
        parser.error('The requested configuration has no eligible rows')
    jobs = [(args.prior, folder, out, row) for row in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, jobs))
    write_table(args.run / f'fine_projected_{args.tag}.csv', results)
    dump(args.run / f'fine_projected_{args.tag}.json', results)


if __name__ == '__main__':
    main()
