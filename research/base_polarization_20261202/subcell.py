"""Forward-only boundary reconstruction from offline cell fractions and known levels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import sobel

from acquire import CHECK, FINE, dump, obs_id, save
from fine import Fine
from materials import SIDE, contrast
from preflight import port_sets, score_ports, write_table


LEVELS = {'shell': [5.4], 'corner_gap': [4.8, 5.8], 'sparse': [3.5, 4.2, 5.2, 5.8]}
N = 32


def fitted_boundary(shape, n=N, sub=32):
    """One planar interface per partial cell and known region, without fitting ports."""
    h = SIDE/n
    fine = ((np.arange(n * sub) + .5)/(n * sub) - .5)*SIDE
    exact = contrast(shape, fine[None, :], fine[:, None])
    fractions, normals, thresholds = [], [], []
    for contrast_level in LEVELS[shape]:
        fraction = np.isclose(exact, contrast_level, atol=1e-12).reshape(n, sub, n, sub).mean(axis=(1, 3))
        dx = -sobel(fraction, axis=1, mode='constant')
        dy = -sobel(fraction, axis=0, mode='constant')
        norm = np.hypot(dx, dy)
        nx = np.divide(dx, norm, out=np.ones_like(dx), where=norm > 1e-12)
        ny = np.divide(dy, norm, out=np.zeros_like(dy), where=norm > 1e-12)
        a = h*np.maximum(abs(nx), abs(ny))
        b = h*np.minimum(abs(nx), abs(ny))
        edge_fraction = b/(2*a)
        offset = np.where(fraction < edge_fraction, np.sqrt(2*a*b*fraction),
                          np.where(fraction > 1-edge_fraction, a+b-np.sqrt(2*a*b*(1-fraction)),
                                   a*fraction + b/2)) - (a+b)/2
        fractions.append(fraction)
        normals.append(np.stack((nx, ny)))
        thresholds.append(offset)
    fractions, normals, thresholds = np.asarray(fractions), np.asarray(normals), np.asarray(thresholds)

    def evaluate(x, y):
        ix = np.floor((x/SIDE + .5)*n).astype(int)
        iy = np.floor((y/SIDE + .5)*n).astype(int)
        valid = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        ix = ix.clip(0, n-1)
        iy = iy.clip(0, n-1)
        dx = x - h*(ix+.5-n/2)
        dy = y - h*(iy+.5-n/2)
        m = np.zeros(np.broadcast_shapes(x.shape, y.shape))
        for level, frac, uv, threshold in zip(LEVELS[shape], fractions, normals, thresholds, strict=True):
            f = frac[iy, ix]
            region = ((f > 0) & (uv[0, iy, ix]*dx+uv[1, iy, ix]*dy <= threshold[iy, ix])) | (f == 1.)
            m = np.where(valid & region, level, m)
        return (1. + m,)

    reconstructed = evaluate(fine[None, :], fine[:, None])[0] - 1
    l2 = float(np.linalg.norm(exact-reconstructed) / np.linalg.norm(exact))
    arrays = dict(fractions=fractions, normals=normals, thresholds=thresholds, exact=exact,
                  reconstructed=reconstructed, axis=fine, levels=LEVELS[shape])
    return evaluate, l2, arrays


def one(item):
    out, shape, pol = item
    name = obs_id(shape, pol)
    receipt = out / 'subcell' / f'{name}.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    fn, material_error, arrays = fitted_boundary(shape)
    with np.load(out / 'offline' / f'{name}.npz') as field:
        geometry = [field[k] for k in ['theta', 'rx_xy', 'rx_pol']]
        g = port_sets(field)
        costs, entries = [], []
        for pitch, ref in [(CHECK, field['clean_check']), (FINE, field['clean'])]:
            fine = Fine(pitch)
            _, scattered, stats = fine.solve_case(pol, geometry[0], shape_fn=fn)
            pred = fine.ports(pol, scattered, *geometry[1:])
            costs.append(stats)
            arrays[f'y{pitch}'] = pred
            entries.append(dict(shape=shape, pol=pol, n=N, pitch=pitch, material_rel=material_error,
                                **score_ports(pred-ref, ref, g)))
    save(out / 'subcell' / f'{name}.npz', **arrays)
    data = dict(entries=entries, costs=costs)
    dump(receipt, data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        done = list(pool.map(one, [(args.output, s, p) for s in LEVELS for p in ('TM', 'TE')]))
    write_table(args.output / 'subcell_matrix.csv', [r for j in done for r in j['entries']])
    dump(args.output / 'subcell_preflight.json', dict(solve_results=done))


if __name__ == '__main__':
    main()
