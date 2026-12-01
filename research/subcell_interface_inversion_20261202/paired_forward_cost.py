"""Interleave cold 18×36 solves for the focal TE objects on one host."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import platform
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from study_data import OLD_RUN, ROOT, RUN, read_arrays, repeatable_threads, score_ports

from acquire import dump, obs_id, save
from forward import WaveSolver
from interface import Interface
from materials import K, SIDE
from preflight import write_table

import sys
sys.path.insert(0, str(ROOT))
from research.base_polarization_20261202.coarse import Coarse
from pulse_fft import PulseFFT


METHODS = ('pulse32', 'rt032', 'pulse64', 'tensor32')


def one(job):
    prior, run, shape, trial, method = job
    ident = obs_id(shape, 'TE')
    truth = read_arrays(prior / 'offline' / f'{ident}.npz')
    theta, xy, rp = [truth[k] for k in ('theta', 'rx_xy', 'rx_pol')]
    if method == 'tensor32':
        projected = read_arrays(run / 'forward_oracle_compact_all' /
                                f'{shape}_TE_r3_q2_m1_four_by_four.npz')
    else:
        n = 64 if method == 'pulse64' else 32
        projected = read_arrays(run / 'stage1a_fine_pulse' / f'{ident}_n{n}.npz')
    wall, cpu = perf_counter(), process_time()
    internal = {}
    if method == 'tensor32':
        wave = WaveSolver('TE', theta, xy, rp, n=32, refine=3, order=2, moments=1, exterior_h=.0625)
        interface = Interface(n=32, refine=3, ramp_width=.05)
        setup_wall, setup_cpu = perf_counter()-wall, process_time()-cpu
        coeff, _ = interface.coefficients(projected['phi'], projected['amplitude'], 'TE')
        decode_wall = perf_counter()-wall-setup_wall
        state = wave.solve(coeff)
        internal = state.stats
        unknowns = len(wave.active)
    else:
        kwargs = ('TE', n, SIDE, K, theta, xy, rp)
        if method == 'pulse64':
            model = PulseFFT(*kwargs)
            unknowns = n*n*2
        else:
            model = Coarse(*kwargs, method='rt0' if method == 'rt032' else 'pulse')
            unknowns = (n+1)**2 if method == 'rt032' else n*n*2
        setup_wall, setup_cpu = perf_counter()-wall, process_time()-cpu
        state = model.forward(projected['material'])
        decode_wall = 0.
        internal = getattr(model, 'stats', {})
    full_wall, full_cpu = perf_counter()-wall, process_time()-cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() != 'Darwin':
        peak *= 1024
    metrics = score_ports(state.y - truth['clean'], truth['clean'], truth)
    ok = np.isfinite(state.residual) and state.residual <= 1e-8
    if not ok:
        raise ValueError(f'Unqualified numerical solve in paired timing {shape} {method}')
    result = dict(shape=shape, pol='TE', method=method, trial=trial, cold_wall_s=full_wall,
                  cold_cpu_s=full_cpu, setup_wall_s=setup_wall, setup_cpu_s=setup_cpu, decode_wall_s=decode_wall,
                  remaining_solve_port_wall_s=full_wall-setup_wall-decode_wall, state_unknowns=unknowns,
                  peak_rss_bytes=peak, physical_residual=float(state.residual), internal=internal,
                  train=metrics['train'], both=metrics['both'],
                  below_5pct=bool(max(metrics['train'], metrics['both']) <= .05),
                  below_8pct=bool(max(metrics['train'], metrics['both']) <= .08))
    save(run / 'paired_cost_arrays' / f'{shape}_{method}_{trial}.npz', y=state.y, clean=truth['clean'])
    print(f'{shape} {method} {trial} {full_wall:.3f}s / {full_cpu:.3f} CPU s', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--prior', type=Path, default=OLD_RUN)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    shapes = ('shell', 'sparse', 'ellipse')
    jobs = []
    for repetition, index in product(range(args.repeats), range(len(shapes))):
        rotation = (index + repetition) % len(METHODS)
        order = METHODS[rotation:] + METHODS[:rotation]
        jobs.extend((args.prior, args.run, shapes[index], repetition, method) for method in order)
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as pool:
        rows = list(pool.map(one, jobs))
    summary = []
    for shape, method in product(shapes, METHODS):
        group = [r for r in rows if r['shape'] == shape and r['method'] == method]
        values = dict(shape=shape, method=method, train=group[0]['train'], both=group[0]['both'],
                      below_5pct=all(r['below_5pct'] for r in group), below_8pct=all(r['below_8pct'] for r in group))
        for metric in ('cold_wall_s', 'cold_cpu_s', 'setup_wall_s', 'remaining_solve_port_wall_s', 'peak_rss_bytes'):
            values[metric] = float(np.median([r[metric] for r in group]))
        summary.append(values)
    write_table(args.run / 'paired_forward_cost.csv', summary)
    dump(args.run / 'paired_forward_cost.json', dict(rows=rows, medians=summary, threads=repeatable_threads(),
                                                     process_policy='one new serial process per trial',
                                                     machine=platform.platform(), repeats=args.repeats))


if __name__ == '__main__':
    main()
