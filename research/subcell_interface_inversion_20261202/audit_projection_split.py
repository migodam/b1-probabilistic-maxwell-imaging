"""Recompute the pilot's material/state port split with an independent PLIC decoder."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import sobel


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / '.artifacts/base_polarization_20261202/run'
RUN = ROOT / '.artifacts/subcell_interface_inversion_20261202/run'
sys.path.append(str(HERE.parent / 'base_polarization_20261202'))
from fine import Fine
from materials import contrast


def cut_area(normal, distance):
    """Area of the square cut by n·x <= d, from its actual clipped polygon."""
    corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    polygon = []
    for end, start in zip(corners, np.roll(corners, 1, axis=0), strict=True):
        a, b = start @ normal - distance, end @ normal - distance
        if (a <= 0) != (b <= 0):
            polygon.append(start + a / (a-b) * (end-start))
        if b <= 0:
            polygon.append(end)
    if len(polygon) < 3:
        return 0.
    x, y = np.array(polygon).T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def physical_field(f, amplitude, diffuse):
    n = len(f)
    g = -np.stack([sobel(f, axis=i, mode='constant') / 8 for i in (1, 0)], axis=-1)
    magnitude = np.linalg.norm(g, axis=-1)
    offset = np.zeros_like(f)
    mixed = (f > 0) & (f < 1) & (magnitude > 0)
    for j, i in zip(*np.nonzero(mixed), strict=True):
        direction = g[j, i]
        right = .5 * np.abs(direction).sum()
        left = -right
        for _ in range(48):
            middle = (left + right) / 2
            if cut_area(direction, middle) < f[j, i]:
                left = middle
            else:
                right = middle
        offset[j, i] = (left + right) / 2
    weight = magnitude**2 / (magnitude**2 + .025**2) if diffuse else np.ones_like(f)

    def evaluate(x, y):
        x, y = np.broadcast_arrays(x, y)
        u, v = (x + 1) * (n/2), (y + 1) * (n/2)
        ix, iy = np.floor(u).astype(int), np.floor(v).astype(int)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        ix, iy = ix.clip(0, n-1), iy.clip(0, n-1)
        amount = f[iy, ix]
        nx, ny = g[iy, ix, 0], g[iy, ix, 1]
        side = nx * (u-ix-.5) + ny * (v-iy-.5) <= offset[iy, ix]
        amount = amount + np.where(mixed[iy, ix], weight[iy, ix]*(side-amount), 0.)
        return (1 + np.where(ok, amplitude[iy, ix] * amount, 0.),)

    return evaluate


def partitions(data):
    return {
        'train': np.ix_(data['rx_train'], data['tx_train']),
        'source': np.ix_(data['rx_train'], data['tx_out']),
        'receiver': np.ix_(data['rx_out'], data['tx_train']),
        'both': np.ix_(data['rx_out'], data['tx_out']),
        'full': np.s_[:, :],
    }


def decompose(coarse, replay, truth, ix):
    norm = np.linalg.norm(truth[ix])
    geometry = (replay-truth)[ix] / norm
    propagation = (coarse-replay)[ix] / norm
    total = (coarse-truth)[ix] / norm
    inner = float(2*np.vdot(geometry, propagation).real)
    m, s, t = map(lambda x: float(np.linalg.norm(x)), (geometry, propagation, total))
    return dict(material=m, propagation_and_closure=s, total=t, twice_inner=inner,
                squared_balance_abs=abs(t*t-m*m-s*s-inner))


def main():
    target = HERE / 'evidence'
    target.mkdir(parents=True, exist_ok=True)
    paths = RUN / 'forward_oracle_initial'
    report = {}
    vectors = {}
    for name in ('shell', 'sparse'):
        with np.load(next((OLD / 'offline').glob(f'*_{name}_TE_*.npz'))) as ref:
            truth = ref['clean']
            for r in (1, 2):
                key = f'{name}_r{r}'
                with np.load(paths / f'{name}_TE_r{r}_q1_four_by_four.npz') as pilot:
                    f, amp = pilot['phi'], pilot['amplitude']
                field = physical_field(f, amp, diffuse=r > 1)
                fine = Fine(109)
                _, scat, cost = fine.solve_case('TE', ref['theta'], shape_fn=field)
                replay = fine.ports('TE', scat, ref['rx_xy'], ref['rx_pol'])
                vectors[key + '_material'] = replay - truth
                axis = (np.arange(1024) + .5)/512 - 1
                tr = contrast(name, axis[None, :], axis[:, None])
                display = field(axis[None, :], axis[:, None])[0] - 1
                by_order = {}
                for q in (1, 2):
                    with np.load(paths / f'{name}_TE_r{r}_q{q}_four_by_four.npz') as pilot:
                        coarse = pilot['y']
                        assert np.array_equal(pilot['phi'], f) and np.array_equal(pilot['amplitude'], amp)
                        assert np.array_equal(pilot['ref'], truth)
                    vectors[key + f'_q{q}_state'] = coarse - replay
                    by_order[f'q{q}'] = {label: decompose(coarse, replay, truth, ix)
                                        for label, ix in partitions(ref).items()}
                report[key] = dict(continuous_l2=float(np.linalg.norm(display-tr)/np.linalg.norm(tr)),
                                   fields=by_order, replay_cost=cost)
                print(key, by_order['q2']['train'], by_order['q2']['both'], flush=True)
    np.savez_compressed(target / 'astra_initial_split.npz', **vectors)
    (target / 'astra_initial_split.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
