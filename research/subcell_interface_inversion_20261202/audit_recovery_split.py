"""Independently integrate the smoothed interface for the two TE entrance cases."""

import csv
import json

import numpy as np
from scipy.ndimage import sobel
from scipy.optimize import brentq

from audit_projection_split import HERE, OLD, RUN, Fine, contrast, decompose, partitions


def area_below(z, first, second):
    """CDF of the projection of a uniform square; each segment is quadratic."""
    a, b = max(first, second), min(first, second)
    if not b:
        return np.clip(.5 + z/a, 0., 1.)
    low = -abs(z) + (a+b)/2
    value = np.where(low < b, np.maximum(0., low)**2/(2*a*b), (low-b/2)/a)
    return np.where(z < 0., value, 1.-value)


def mean_ramp(offset, first, second, width):
    # Integrate the clipped area along the independent uniform ramp variable.
    # Two-point Gauss is exact on every quadratic segment.
    lo, hi = offset-width/2, offset+width/2
    corners = np.array([(-first-second)/2, (first-second)/2, (second-first)/2,
                        (first+second)/2])
    knots = np.sort(np.r_[lo, corners[(lo < corners) & (corners < hi)], hi])
    half = np.diff(knots)/2
    middle = (knots[1:] + knots[:-1])/2
    x = half/np.sqrt(3.)
    return float(half @ (area_below(middle-x, first, second) +
                         area_below(middle+x, first, second))/width)


def smooth_material(phi, amp):
    n = len(phi)
    g = -np.stack([sobel(phi, axis=i, mode='constant')/8 for i in (1, 0)], axis=-1)
    sq = np.sum(g**2, axis=-1)
    width = .05*np.sqrt(sq+.025**2)
    v = np.clip((sq-2e-16)/(6e-16), 0., 1.)
    weight = sq/(sq+.025**2) * v**2 * (3-2*v)
    offset = np.zeros_like(phi)
    mixed = (phi > 0) & (phi < 1) & (weight > 0)
    for j, i in zip(*np.nonzero(mixed), strict=True):
        a, b = abs(g[j, i])
        w, f = width[j, i], phi[j, i]
        limit = (a+b+w)/2
        offset[j, i] = brentq(lambda d: mean_ramp(d, a, b, w)-f, -limit, limit, xtol=1e-14)

    def evaluate(x, y):
        x, y = np.broadcast_arrays(x, y)
        u, v = (x+1) * n/2, (y+1) * n/2
        ix, iy = np.floor(u).astype(int), np.floor(v).astype(int)
        valid = (ix >= 0) & (iy >= 0) & (ix < n) & (iy < n)
        ix, iy = ix.clip(0, n-1), iy.clip(0, n-1)
        dist = offset[iy, ix] - g[iy, ix, 0] * (u-ix-.5) - g[iy, ix, 1] * (v-iy-.5)
        ramp = np.clip(.5 + dist/width[iy, ix], 0., 1.)
        f = phi[iy, ix]
        sub = f + np.where(mixed[iy, ix], weight[iy, ix]*(ramp-f), 0.)
        return (1 + np.where(valid, amp[iy, ix]*sub, 0.),)

    return evaluate


def main():
    target = HERE / 'evidence'
    target.mkdir(exist_ok=True)
    summary, vectors = {}, {}
    for name in ('shell', 'sparse'):
        with np.load(next((OLD / 'offline').glob(f'*_{name}_TE_*.npz'))) as reference:
            truth = reference['clean']
            dirs = [('compact', 'forward_oracle_compact'), ('wide', 'forward_oracle_smooth_r3_full'),
                    ('ordered', 'forward_oracle_moment_frozen')]
            versions = {}
            for group, dirname in dirs:
                files = sorted((RUN / dirname).glob(f'{name}*four_by_four.npz'))
                with (RUN / dirname / 'forward_oracle.csv').open() as stream:
                    receipts = {row['variant']: row for row in csv.DictReader(stream)}
                for path in files:
                    with np.load(path) as pack:
                        f, a = pack['phi'], pack['amplitude']
                        if versions:
                            assert np.array_equal(f, phi) and np.array_equal(a, amplitude)
                        phi, amplitude = f, a
                        assert np.array_equal(pack['ref'], truth)
                        versions[f'{group}_{path.stem}'] = (pack['y'], receipts[path.stem])
            field = smooth_material(phi, amplitude)
            fvm = Fine(109)
            _, scat, cost = fvm.solve_case('TE', reference['theta'], shape_fn=field)
            replay = fvm.ports('TE', scat, reference['rx_xy'], reference['rx_pol'])
            vectors[name+'_material'] = replay-truth
            axis = (np.arange(1024)+.5)/512 - 1
            reconstruction = field(axis[None, :], axis[:, None])[0] - 1
            exact = contrast(name, axis[None, :], axis[:, None])
            case = dict(continuous_l2=float(np.linalg.norm(reconstruction-exact)/np.linalg.norm(exact)),
                        replay_cost=cost, variants={})
            for label, (port, receipt) in versions.items():
                rows = {key: decompose(port, replay, truth, ix)
                        for key, ix in partitions(reference).items()}
                for k, col in [('train','err_train'),('both','err_both'),('full','err_full')]:
                    assert abs(rows[k]['total']-float(receipt[col])) < 2e-12
                case['variants'][label] = rows
                vectors[label + '_state'] = port-replay
                if label.startswith('compact'):
                    print(name, rows['train'], rows['both'], flush=True)
            compact = next(x[0] for k, x in versions.items() if k.startswith('compact'))
            wide = next(x[0] for k, x in versions.items() if k.startswith('wide'))
            case['compact_minus_wide_over_truth'] = {
                key: float(np.linalg.norm((compact-wide)[ix])/np.linalg.norm(truth[ix]))
                for key, ix in partitions(reference).items()}
            summary[name] = case
    np.savez_compressed(target / 'astra_recovery_split.npz', **vectors)
    (target / 'astra_recovery_split.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
