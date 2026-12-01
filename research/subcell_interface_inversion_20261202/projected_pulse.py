"""Measure the pure projected-material error with the prior independent FVM."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from study_data import OLD_RUN, RUN, read_arrays, repeatable_threads, score_ports

from acquire import FINE, dump, obs_id, rel, save
from fine import Fine
from materials import SHAPES, moments
from preflight import write_table


def compute(case):
    old_run, run, shape, pol, n = case
    ident = obs_id(shape, pol)
    stem = run / 'stage1a_fine_pulse' / f'{ident}_n{n}'
    receipt = stem.with_suffix('.json')
    if receipt.exists() and stem.with_suffix('.npz').exists():
        from json import loads
        return loads(receipt.read_text())
    if n == 32:
        material = read_arrays(old_run / 'preflight' / f'{ident}.npz',
                               ('n32_pulse_material',))['n32_pulse_material']
    else:
        material = moments(shape, n, sub=32)['mean']
    ref = read_arrays(old_run / 'offline' / f'{ident}.npz')
    start, cpu = perf_counter(), process_time()
    fine = Fine(FINE)
    _, state, cost = fine.solve_case(pol, ref['theta'], cell_m=material)
    pred = fine.ports(pol, state, ref['rx_xy'], ref['rx_pol'])
    cost.update(full_wall=perf_counter() - start, full_cpu=process_time() - cpu)
    result = dict(id=ident, shape=shape, pol=pol, n=n, **score_ports(pred-ref['clean'], ref['clean'], ref))
    material_ref = moments(shape, n, sub=32)
    rms2 = np.mean(material**2 + material_ref['square'] - 2 * material * material_ref['mean'])
    result.update(material_L2=float(np.sqrt(max(rms2, 0) / np.mean(material_ref['square']))),
                  formulation='historical_fvm', material='projected_square_pulse', **cost)
    error_previous_grid = ref['clean_check'] - ref['clean']
    result['reference_grid_change_full'] = rel(error_previous_grid, ref['clean'])
    save(stem.with_suffix('.npz'), y=pred, material=material)
    dump(receipt, result)
    print(f"Fine {shape} {pol} pulse {n}: train {result['train']:.3%}, both {result['both']:.3%}, "
          f"wall {result['full_wall']:.2f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=OLD_RUN)
    parser.add_argument('--out', type=Path, default=RUN)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    units = [(args.prior, args.out, shape, pol, n) for shape in SHAPES
             for pol in ('TM', 'TE') for n in (32, 64)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(compute, units))
    write_table(args.out / 'stage1a_fine_pulse.csv', rows)
    dump(args.out / 'stage1a_fine_pulse.json', dict(rows=rows, threads=repeatable_threads()))


if __name__ == '__main__':
    main()
