"""Compute sealed independent full-wave reference port matrices."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from geometry import FREQUENCIES, NAMES, REFERENCE, REFINEMENT, material


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / '.artifacts' / HERE.name


def reference_directory(run, dim, n):
    return run / 'sealed' / f'reference_d{dim}_n{n}'


def engine_class(dim):
    if dim == 2:
        from te_engine import Engine
    else:
        from vector_engine import Engine
    return Engine


def run_references(dim, n, destination, index, frequencies):
    Engine = engine_class(dim)
    output = reference_directory(destination, dim, n)
    output.mkdir(parents=True, exist_ok=True)
    for band in frequencies:
        freq = FREQUENCIES[band]
        todo = [(i, output / f'{i:02d}_{band}.npz') for i in index]
        todo = [(i, path) for i, path in todo if not path.exists()]
        if not todo:
            continue
        t0 = perf_counter()
        engine = Engine(n, freq, kind='reference')
        seconds_setup = perf_counter() - t0
        zb = engine.z_b
        for i, path in todo:
            t1 = perf_counter()
            dz, _, stats = engine.solve(material(dim, i))
            seconds = perf_counter() - t1
            z = zb + dz
            residual = float(stats['residual'])
            reciprocity = np.linalg.norm(z-z.T) / np.linalg.norm(z)
            conductance = np.linalg.eigvalsh((z+z.conj().T)/2)[0]
            if not np.isfinite(z).all() or residual > 1e-6 or reciprocity > 3e-6 or conductance <= 0:
                raise ArithmeticError(f'd{dim} n{n} f{freq} material {i}: residual {residual}, '
                                      f'reciprocity {reciprocity}, conductance {conductance}')
            tmp = path.with_suffix('.part.npz')
            np.savez_compressed(tmp, z=z, zb=zb, dz=dz, seconds=seconds, setup_seconds=seconds_setup,
                                residual=residual, reciprocity=reciprocity, frequency=freq,
                                conductance=conductance, stats=json.dumps(stats, default=str))
            tmp.replace(path)
            print(f'd{dim} n{n} f{freq:.2f} {i+1} {NAMES[dim][i]} {seconds:.3f} s '
                  f'res={residual:.2e} rec={reciprocity:.2e}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dimension', type=int, choices=(2,3), required=True)
    p.add_argument('--refined', action='store_true')
    p.add_argument('--bands', type=int, nargs='+', choices=(0,1,2), default=(0,1,2))
    p.add_argument('--indices', type=int, nargs='+')
    p.add_argument('--run', type=Path, default=RUN)
    args = p.parse_args()
    d = args.dimension
    run_references(d, (REFINEMENT if args.refined else REFERENCE)[d], args.run,
                   args.indices if args.indices else range(len(NAMES[d])), args.bands)


if __name__ == '__main__':
    main()
