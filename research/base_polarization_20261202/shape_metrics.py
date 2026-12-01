"""Score closed cavities, the narrow gap, and separated bodies on frozen maps."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from acquire import obs_id
from experiment import key, load
from materials import CAVITY, DISKS, SIDE, STRIPS, polygon_mask
from preflight import write_table


def evaluate(shape, m):
    n = round(m.size ** .5)
    h = SIDE/n
    grid = m.reshape(n, n)

    def at(points):
        cells = np.floor((points / SIDE + .5)*n).astype(int).clip(0, n-1)
        return grid[cells[:, 1], cells[:, 0]]

    if shape == 'shell':
        axis = (np.arange(12*n)+.5)*SIDE/(12*n) - SIDE/2
        X, Y = np.meshgrid(axis, axis)
        cavity = polygon_mask(X, Y, CAVITY)
        sampled = at(np.column_stack((X[cavity], Y[cavity])))
        # A cavity is enclosed only if the centroid is low and disconnected
        # from all four edges under both strict-air and half-height thresholds.
        cx, cy = np.mean(CAVITY, axis=0)
        ix, iy = np.floor((np.array([cx, cy])/SIDE+.5)*n).astype(int)
        result = dict(cavity_air_fraction=float((sampled <= .6).mean()))
        for value, tag in [(.6, 'air'), (2.7, 'low')]:
            tags, _ = label(grid <= value)
            boundary = np.unique(np.r_[tags[0], tags[-1], tags[:, 0], tags[:, -1]])
            component = tags[iy, ix]
            result[f'cavity_centroid_{tag}_enclosed'] = bool(component != 0 and component not in boundary)
        return result
    if shape == 'corner_gap':
        t = np.linspace(.12, .88, 171)
        lines = []
        for vertices in STRIPS:
            start = .5*(vertices[0]+vertices[3])
            end = .5*(vertices[1]+vertices[2])
            lines.append(start + t[:, None]*(end-start))
        centers = (lines[0]+lines[1])/2
        low = at(centers) <= .6
        high1, high2 = at(lines[0]) >= 2.9, at(lines[1]) >= 2.9
        return dict(gap_air_fraction=float(low.mean()), strip_core_fraction=float((high1.mean()+high2.mean())/2),
                    gap_and_strips_fraction=float(np.mean(low & high1 & high2)))
    if shape == 'sparse':
        tags, count = label(grid >= 1.75)
        points = np.array([(a, b) for a, b, *_ in DISKS])
        ix, iy = np.floor((points/SIDE+.5)*n).astype(int).T
        centers = tags[iy, ix]
        return dict(sparse_centers_high=int(np.count_nonzero(centers)),
                    sparse_centers_distinct=int(np.unique(centers[centers > 0]).size),
                    sparse_detected_components=int(count))
    raise ValueError(shape)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    args = p.parse_args()
    base = args.input
    rows = []
    for shape in ('shell', 'corner_gap', 'sparse'):
        for n in (24, 32):
            for pol in ('TM', 'TE'):
                with np.load(base/'preflight'/f'{obs_id(shape, pol)}.npz') as data:
                    pre = data[f'n{n}_pulse_material']
                rows.append(dict(shape=shape, pol=pol, n=n, source='projection', state='material', **evaluate(shape, pre)))
                for state in (('pulse', 'rt0') if pol == 'TE' else ('pulse',)):
                    loc = base/'scored'/key((shape, pol, n, state, 'pulse'))/'predictions.npz'
                    winning = load(loc)['winning_material']
                    rows.append(dict(shape=shape, pol=pol, n=n, source='online', state=state, **evaluate(shape, winning)))
    write_table(base/'shape_metrics.csv', rows)


if __name__ == '__main__':
    main()
