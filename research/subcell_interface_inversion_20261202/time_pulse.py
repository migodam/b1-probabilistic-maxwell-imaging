"""Measure old 32² and accelerated 64² open-space pulse baselines on one host."""

import argparse
import json
import platform
import resource
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np

from study_data import OLD_RUN, ROOT, RUN, read_arrays, repeatable_threads, score_ports

sys.path.insert(0, str(ROOT))
from acquire import dump, obs_id, rel, save
from materials import K, SHAPES, SIDE, moments
from preflight import write_table
from research.base_polarization_20261202.coarse import Coarse
from pulse_fft import PulseFFT


def repeat_pulse(run, old_run, shape, pol, n, mode, reps):
    ident = obs_id(shape, pol)
    name = f'{ident}_{mode}_{n}'
    array_path = run / 'stage1a_online_pulse' / f'{name}.npz'
    receipt = array_path.with_suffix('.json')
    if receipt.exists() and array_path.exists():
        return json.loads(receipt.read_text())
    prior_npz = old_run / 'preflight' / f'{ident}.npz'
    if n == 32:
        material = read_arrays(prior_npz, ('n32_pulse_material',))['n32_pulse_material']
    else:
        material = moments(shape, n, sub=32)['mean']
    ref = read_arrays(old_run / 'offline' / f'{ident}.npz')
    opts = (pol, n, SIDE, K, ref['theta'], ref['rx_xy'], ref['rx_pol'])
    timing, residual, predictions = [], [], []
    for _ in range(reps):
        wall, cpu = perf_counter(), process_time()
        if n == 64:
            model = PulseFFT(*opts)
        else:
            model = Coarse(*opts, method=mode)
        setup_wall, setup_cpu = perf_counter() - wall, process_time() - cpu
        solution = model.forward(material)
        inclusive_wall = perf_counter() - wall
        inclusive_cpu = process_time() - cpu
        metrics = getattr(model, 'stats', {})
        timing.append(dict(wall_s=inclusive_wall, cpu_s=inclusive_cpu, setup_wall_s=setup_wall,
                           setup_cpu_s=setup_cpu, forward_ports_wall_s=inclusive_wall - setup_wall,
                           forward_ports_cpu_s=inclusive_cpu - setup_cpu,
                           process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           work=metrics.copy()))
        residual.append(float(solution.residual))
        predictions.append(solution.y)
        del model, solution
    y = predictions[0]
    if n == 32:
        key = f'n32_pulse_{mode}_y_coarse'
        prior = read_arrays(prior_npz, (key,))[key]
        historical_match = rel(y-prior, prior)
        assert historical_match < 1e-11, historical_match
    else:
        historical_match = None
    errors = score_ports(y-ref['clean'], ref['clean'], ref)
    result = dict(id=ident, shape=shape, pol=pol, n=n, formulation=mode if n == 32 else 'pulse_fft',
                  state='open_space_vie', material_parameters=n*n,
                  state_dof=((n+1)**2 if mode == 'rt0' else n*n*(1 if pol == 'TM' else 2)),
                  rhs=len(ref['theta']), receivers=len(ref['rx_xy']), historical_match=historical_match,
                  repeats=timing, peak_process_rss_note='process lifetime high-water mark on Darwin',
                  physical_residual=max(residual), state_residual_qualified=bool(max(residual) <= 1e-8),
                  wall_s_median=float(np.median([r['wall_s'] for r in timing])),
                  cpu_s_median=float(np.median([r['cpu_s'] for r in timing])), **errors)
    save(array_path, y=y, y_repeats=np.asarray(predictions), material=material,
         residual=np.array(residual))
    dump(receipt, result)
    print(f"{shape} {pol} {n} {mode} {errors['train']:.3%} / {errors['both']:.3%}, "
          f"{result['wall_s_median']:.3f}s, residual {max(residual):.1e}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=OLD_RUN)
    parser.add_argument('--out', type=Path, default=RUN)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    cases = [(s, p, n, mode) for s in SHAPES for p in ('TM', 'TE')
             for n, mode in [(32, 'pulse'), *((32, 'rt0'),) * (p == 'TE'), (64, 'pulse')]]
    rows = [repeat_pulse(args.out, args.prior, *case, args.repeats) for case in cases]
    output_names = ('repeats',)
    write_table(args.out / 'stage1a_online_pulse.csv', [{k: v for k, v in r.items() if k not in output_names}
                                                     for r in rows])
    dump(args.out / 'stage1a_online_pulse.json', dict(rows=rows, threads=repeatable_threads(),
                                                    machine=platform.platform(), repetitions=args.repeats))


if __name__ == '__main__':
    main()
