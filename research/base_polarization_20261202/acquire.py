"""Generate the paired observations and physically independent reference states."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from analytic_audit import disk_ports
from fine import Fine, crop_roi
from materials import CHI_MAX, K, NOISE, NOISE_SEED, SHAPES, SIDE, acquisition, geometry


FINE = 109
CHECK = 73


def obs_id(shape, pol):
    return f'bp2_20261202_{shape}_{pol}_pw18x36_train12x24_noise05'


def norm(value):
    return float(np.linalg.norm(value))


def rel(delta, reference):
    return norm(delta) / max(norm(reference), np.finfo(float).tiny)


def dump(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(path.suffix + '.partial')
    stage.write_text(json.dumps(values, indent=2, allow_nan=False, ensure_ascii=False) + '\n', encoding='utf-8')
    stage.replace(path)


def save(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix('.partial.npz')
    np.savez_compressed(stage, **values)
    stage.replace(path)


def acquire(item):
    out, shape, pol = item
    theta, xy, rx_pol, tx_train, rx_train = acquisition()
    ident = obs_id(shape, pol)
    receipt = out / 'acquisition' / f'{ident}.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    fn = geometry(shape)
    clean, costs = {}, {}
    for pitch in (CHECK, FINE):
        problem = Fine(pitch)
        total, scattered, stats = problem.solve_case(pol, theta, shape_fn=fn)
        clean[pitch] = problem.ports(pol, scattered, xy, rx_pol)
        costs[str(pitch)] = stats
        axis, fields = crop_roi(problem.axis, total)
        if pitch == FINE:
            save(out / 'fields' / f'{ident}.npz', axis=axis, total=fields, theta=theta,
                 material=fn(axis[None, :], axis[:, None])[0], pol=pol, k=K)
        del problem, total, scattered, fields
    tx_out = np.setdiff1d(np.arange(len(theta)), tx_train)
    rx_out = np.setdiff1d(np.arange(len(xy)), rx_train)
    train_ix, both_ix = np.ix_(rx_train, tx_train), np.ix_(rx_out, tx_out)
    train = clean[FINE][train_ix]
    rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, SHAPES.index(shape)]))
    noise = rng.normal(size=train.shape) + 1j * rng.normal(size=train.shape)
    noise *= NOISE * norm(train) / norm(noise)
    save(out / 'obs' / f'{ident}.npz', id=ident, pol=pol,
         y=train + noise, theta=theta[tx_train], rx_xy=xy[rx_train], rx_pol=rx_pol[rx_train],
         rx_train=rx_train, tx_train=tx_train, k=K, side=SIDE, eps_box=[1., 1. + CHI_MAX],
         relative_noise=NOISE)
    save(out / 'offline' / f'{ident}.npz', clean=clean[FINE], clean_check=clean[CHECK], noise=noise,
         theta=theta, rx_xy=xy, rx_pol=rx_pol, rx_train=rx_train, tx_train=tx_train,
         tx_out=tx_out, rx_out=rx_out)
    delta = clean[CHECK] - clean[FINE]
    result = dict(id=ident, shape=shape, pol=pol, costs=costs, fine_relative_full=rel(delta, clean[FINE]),
                  fine_relative_train=rel(delta[train_ix], train),
                  fine_relative_both=rel(delta[both_ix], clean[FINE][both_ix]), actual_noise=rel(noise, train))
    dump(receipt, result)
    return result


def cylinder(item):
    out, pitch, pol = item
    receipt = out / 'acquisition' / f'CIRCLE_{pol}_{pitch}.json'
    if receipt.exists():
        return json.loads(receipt.read_text())
    theta, xy, rx_pol, _, _ = acquisition()
    theta = theta[[0, 2, 5, 8, 9, 13]]
    radius, eps, center = .315, 4.65, (.12, -.07)

    def disk(x, y):
        return (1. + (eps - 1.) * ((x - center[0])**2 + (y - center[1])**2 <= radius**2),)

    solver = Fine(pitch)
    _, scattered, stats = solver.solve_case(pol, theta, shape_fn=disk)
    y = solver.ports(pol, scattered, xy, rx_pol)
    exact = disk_ports(pol, K, xy, theta, radius, eps, center=center, rx_pol=rx_pol)
    save(out / 'acquisition' / f'CIRCLE_{pol}_{pitch}.npz', estimate=y, exact=exact, theta=theta,
         rx_xy=xy, rx_pol=rx_pol)
    result = dict(pol=pol, pitch=pitch, relative=rel(y - exact, exact), **{'solver': stats})
    dump(receipt, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('run'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        evidence = list(pool.map(acquire, [(out, name, pol) for name in SHAPES for pol in ('TM', 'TE')]))
        checks = list(pool.map(cylinder, [(out, pitch, pol) for pitch in (CHECK, FINE) for pol in ('TM', 'TE')]))
    dump(out / 'acquisition.json', dict(study='base_polarization_20261202', fine=FINE, coarse_check=CHECK,
                                        numpy=np.__version__, scipy=scipy.__version__, machine=platform.platform(),
                                        observations=evidence, analytic_cylinder=checks))
    for e in evidence:
        print(f"{e['id']} reference mesh difference {e['fine_relative_full']:.3%}", flush=True)


if __name__ == '__main__':
    main()
