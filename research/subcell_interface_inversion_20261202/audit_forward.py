"""Forward-only audit against sealed 109-point TM/TE port arrays."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import lsq_linear

from forward import WaveSolver
from interface import Interface

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / '.artifacts' / 'base_polarization_20261202' / 'run'
sys.path.append(str(HERE.parent / 'base_polarization_20261202'))
from acquire import obs_id
from fine import sample_fields
from materials import SHAPES, contrast


def amplitude_basis(n, levels=4):
    coordinate = (n - 1) * np.arange(levels) / (levels-1)
    line = np.column_stack([np.interp(np.arange(n), coordinate, level) for level in np.eye(levels)])
    return np.kron(line, line)


def oracle(shape, n=32, samples=64):
    axis = (2*(np.arange(n*samples)+.5)/(n*samples))-1
    chi = contrast(shape, axis[None, :], axis[:, None]).reshape(n, samples, n, samples)
    mean = chi.mean(axis=(1, 3))
    if shape == 'gaussian':
        fraction = mean / 2.25
        full = np.full_like(fraction, 2.25)
    else:
        fraction = (chi > 0).mean(axis=(1, 3))
        full = np.divide(mean, fraction, out=np.zeros_like(mean), where=fraction > 0)
    basis = amplitude_basis(n)
    fit = lsq_linear(fraction.ravel()[:, None] * basis, mean.ravel(), bounds=(0., 6.5), tol=1e-13)
    smooth = (basis @ fit.x).reshape(n, n)
    return fraction, full, smooth, fit.x.reshape(4, 4)


def relative(y, ref):
    return float(np.linalg.norm(y-ref)/np.linalg.norm(ref))


def selections(saved):
    return {'full': np.ix_(np.arange(len(saved['rx_xy'])), np.arange(len(saved['theta']))),
            'train': np.ix_(saved['rx_train'], saved['tx_train']),
            'new_tx': np.ix_(saved['rx_train'], saved['tx_out']),
            'new_rx': np.ix_(saved['rx_out'], saved['tx_train']),
            'both': np.ix_(saved['rx_out'], saved['tx_out'])}


def sample_roi(wave, state, coefficients, shape, pol, sample_count=64):
    # Identical Cartesian queries across native orders and independent FVM.
    # Avoid coinciding with weak-element edges when evaluating gradients.
    axis = (np.arange(sample_count)+.371)/sample_count*2.-1.
    xx, yy = np.meshgrid(axis, axis)
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    source_ids = [2, 5, 8]
    scalar, electric, displacement = wave.sample_fields(state, coefficients, xy, source_ids)
    eps = 1. + contrast(shape, xy[:, 0], xy[:, 1])
    with np.load(BASE / 'fields' / f'{obs_id(shape, pol)}.npz') as field:
        ref_e, ref_d = sample_fields(pol, field['axis'], field['total'][:, :, source_ids], xy, eps)
    data = dict(sample_xy=xy, sample_source_ids=source_ids, native_scalar=scalar, native_e=electric, native_d=displacement,
                reference_e=ref_e, reference_d=ref_d)
    inside = eps > (1.225 if shape == 'gaussian' else 1.01)
    errors = dict()
    for key, native, reference in [('E', electric, ref_e), ('D', displacement, ref_d)]:
        for name, mask in [('full', np.ones(len(xy), dtype=bool)), ('inside', inside), ('background', ~inside)]:
            errors[f'state_error_{key}_{name}'] = relative(native[mask], reference[mask])
    return data, errors


def run(output, variants, polarizations, shapes, modes, ramp_width=.05, exterior_h=None, sample=False):
    output.mkdir(exist_ok=True, parents=True)
    receipts = []
    for pol in polarizations:
        initial = np.load(BASE / 'offline' / f'{obs_id(shapes[0], pol)}.npz')
        for refine, order, moments in variants:
            w = WaveSolver(pol, initial['theta'], initial['rx_xy'], initial['rx_pol'], refine=refine, order=order, moments=moments, exterior_h=exterior_h)
            model = Interface(refine=refine*moments, ramp_width=ramp_width)
            for shape in shapes:
                phi, full, smooth, levels = oracle(shape)
                saved = np.load(BASE / 'offline' / f'{obs_id(shape, pol)}.npz')
                reference = saved['clean']
                for mode in modes:
                    amplitude = smooth if mode.startswith('four_by_four') else full
                    start = perf_counter(), process_time()
                    if mode.endswith('isotropic') and pol == 'TE':
                        inverse_mean = 1/model.coefficients(phi, amplitude, 'TM')[0]
                        coeff = np.stack((inverse_mean, inverse_mean, np.zeros_like(inverse_mean)), axis=-1)
                    else:
                        coeff = model.coefficients(phi, amplitude, pol)[0]
                    state = w.solve(coeff)
                    total_wall, total_cpu = perf_counter()-start[0], process_time()-start[1]
                    pred = state.y
                    selected = selections(saved)
                    errors = {f'err_{name}': relative(pred[ix], reference[ix]) for name, ix in selected.items()}
                    tag = f'{shape}_{pol}_r{refine}_q{order}_m{moments}_{mode}'
                    field_arrays, field_errors = sample_roi(w, state, coeff, shape, pol) if sample else ({}, {})
                    np.savez_compressed(output / f'{tag}.npz', y=pred, delta=pred-reference, ref=reference,
                                        phi=phi, amplitude=amplitude, amplitude_nodes=levels, coeff=coeff, **field_arrays)
                    line = dict(variant=tag, obs_id=obs_id(shape, pol), shape=shape, pol=pol,
                                refine=refine, mode=mode, ramp_width=ramp_width, setup_wall_s=w.setup_stats['wall_s'],
                                setup_cpu_s=w.setup_stats['cpu_s'], solve_decode_wall_s=total_wall,
                                solve_decode_cpu_s=total_cpu, **errors, **field_errors, **state.stats)
                    receipts.append(line)
                    print(f'{tag} train {errors["err_train"]:.3%} both {errors["err_both"]:.3%} '
                          f'time {total_wall:.3f}s states {state.stats["unknowns"]}', flush=True)
    with (output / 'forward_oracle.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=receipts[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(receipts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', default=['1:1', '1:2', '2:1', '2:2'])
    parser.add_argument('--polarizations', nargs='+', default=['TE', 'TM'])
    parser.add_argument('--shapes', nargs='+', default=list(SHAPES))
    parser.add_argument('--modes', nargs='+', default=['known_levels', 'four_by_four', 'isotropic'])
    parser.add_argument('--ramp-width', type=float, default=.05)
    parser.add_argument('--exterior-h', type=float)
    parser.add_argument('--sample', action='store_true')
    args = parser.parse_args()
    variants = [tuple(map(int, v.split(':'))) for v in args.variants]
    variants = [v + (1,) if len(v) == 2 else v for v in variants]
    run(args.output, variants,
        args.polarizations, args.shapes, args.modes, args.ramp_width, args.exterior_h, args.sample)


if __name__ == '__main__':
    main()
