"""Fit only the public acquisition arrays. Scoring is a separate program."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from acquire import HERE, save_npz
from design import MAIN_SNR
from forward import build
from inverse import material_vna, native, virtual_vna


class EmptyCalibratedModel:
    """A fixed empty-fixture impedance offset; the material tangent is unchanged."""

    def __init__(self, model, offset):
        self.model, self.offset = model, offset
        self.shape, self.ports = model.shape, model.ports

    def forward(self, x, jac=False):
        z, j = self.model.forward(x, jac=jac)
        return z + self.offset, j


def fit_schedule(metadata, phase='all'):
    for label, data in metadata['conditions'].items():
        if data['type'] == 'full':
            main = label in (f'full_s{MAIN_SNR}', 'full_matched')
            methods = ['full_vna']
        elif 'ron' in data and label.startswith(('p2_r', 'p4_r')):
            main = False
            methods = ['native']
        elif data['type'] == 'static':
            main = True
            methods = ['static']
        elif label.endswith(('_k10', '_k30', '_k60', '_known')):
            main = True
            methods = ['native', 'virtual']
            if data['k'] == 30:
                methods += ['stale', 'uncorrected']
        else:
            main = True
            methods = ['native']
        if phase != 'all' and (phase == 'main') != main:
            continue
        for method in methods:
            for i in range(6):
                yield label, method, i


def initialize(kind, evidence, checkpoints, max_nfev):
    global STATE, THREAD_LIMIT
    THREAD_LIMIT = threadpool_limits(limits=1)
    public = np.load(evidence/f'legal_{kind}.npz', allow_pickle=False)
    legal = {key: public[key] for key in public.files}
    public.close()
    metadata = json.loads((evidence/f'fit_contract_{kind}.json').read_text())
    model = build(kind)
    zero = np.zeros_like(legal['z_empty_coarse'])
    models = {'fine': EmptyCalibratedModel(model, legal['z_empty_fine']-legal['z_empty_coarse']),
              'same': EmptyCalibratedModel(model, zero)}
    STATE = legal, metadata, models, checkpoints, max_nfev


def _serializable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def fit_one(job):
    label, method, i = job
    legal, metadata, models, path, max_nfev = STATE
    settings = metadata['conditions'][label]
    filename = path/f'{label}__{method}__{i:02d}.npz'
    if filename.is_file():
        return job, 'cached', 0.
    grid = settings['grid']
    model = models[grid if method != 'uncorrected' else 'same']
    raw = legal[f'{label}_raw'][i]
    sigma_model = 0. if method == 'uncorrected' else settings['model_sigma']
    sigma = np.hypot(settings['thermal_sigma'], sigma_model)
    fit_options = dict(x0=.12, bounds=(0., 4.), prior=.75, smooth_prior=.55,
                       max_nfev=max_nfev, max_seconds=35.)
    if method == 'full_vna':
        result = material_vna(model, raw, sigma=sigma, **fit_options)
    else:
        p = settings['n_active']
        active = legal[f'p{p}_active']
        gamma = legal[f'{label}_gamma']
        blank = None if method == 'stale' else {
            'S': _blank_s(legal, grid),
            'gamma': legal[f'{label}_gamma_blank'],
            'data': legal[f'{label}_blank'][i],
            'sigma': settings['blank_sigma'],
        }
        inverse = virtual_vna if method == 'virtual' else native
        if method == 'virtual':
            fit_options.update(stage1_nfev=48)
        result = inverse(model, active, gamma, raw, sigma=sigma, regime=1 if method == 'stale' else 2,
                         blank=blank, **fit_options)
    arrays = {key: result[key] for key in ('x', 'S', 'prediction', 'log_d')}
    meta = {key: result[key] for key in ('success', 'stop', 'nfev', 'data_sse', 'seconds', 'trace')}
    meta['fit_sigma'] = sigma
    if 'stage1' in result:
        s1 = result['stage1']
        for key in ('S', 'prediction', 'log_d', 'singular_values', 'gauge_signs'):
            arrays[f'virtual_{key}'] = s1[key]
        skip = ('S', 'prediction', 'log_d', 'singular_values', 'gauge_signs',
                'covariance_factor', 'gls_whitener', 'score_offset')
        meta['stage1'] = {key: value for key, value in s1.items() if key not in skip}
        meta['gls_sse'] = result['gls_sse']
    arrays['receipt'] = json.dumps(meta, default=_serializable, ensure_ascii=False)
    if not all(np.isfinite(value).all() for key, value in arrays.items() if key != 'receipt'):
        raise ArithmeticError(f'nonfinite prediction {job}')
    save_npz(filename, arrays)
    return job, meta['stop'], result['seconds']


def _blank_s(legal, grid):
    from network import z_to_s
    suffix = 'fine' if grid == 'fine' else 'coarse'
    return z_to_s(legal[f'z_empty_{suffix}'])[0]


def run(kind, evidence, work, phase, workers, max_nfev):
    start = perf_counter()
    metadata = json.loads((evidence/f'fit_contract_{kind}.json').read_text())
    path = work/kind
    path.mkdir(exist_ok=True, parents=True)
    jobs = list(fit_schedule(metadata, phase))
    bootstrap = (kind, evidence, path, max_nfev)
    if workers == 1:
        initialize(*bootstrap)
        results = map(fit_one, jobs)
        for j, result in enumerate(results, 1):
            if j == len(jobs) or j % 12 == 0:
                print(kind, phase, f'{j}/{len(jobs)}', result, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=bootstrap) as pool:
            for j, result in enumerate(pool.map(fit_one, jobs), 1):
                if j == len(jobs) or j % 12 == 0:
                    print(kind, phase, f'{j}/{len(jobs)}', result, flush=True)
    print(kind, phase, 'total scheduled', len(jobs), 'wall_s', round(perf_counter()-start, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['te', '3d', 'all'], default='all')
    parser.add_argument('--phase', choices=['main', 'hardware', 'all'], default='all')
    parser.add_argument('--evidence', type=Path, default=HERE/'evidence')
    parser.add_argument('--work', type=Path,
                        default=HERE.parents[1]/'.artifacts'/HERE.name/'checkpoints_frozen')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--max-nfev', type=int, default=45)
    args = parser.parse_args()
    for kind in ('te', '3d') if args.kind == 'all' else (args.kind,):
        run(kind, args.evidence, args.work, args.phase, args.workers, args.max_nfev)


if __name__ == '__main__':
    main()
