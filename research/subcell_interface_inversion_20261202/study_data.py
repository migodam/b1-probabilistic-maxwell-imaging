"""Adapt the ten frozen observations and preserve the online/offline boundary."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np


THIS = Path(__file__).resolve().parent
ROOT = THIS.parents[1]
OLD_CODE = THIS.parent / 'base_polarization_20261202'
OLD_RUN = ROOT / '.artifacts/base_polarization_20261202/run'
RUN = ROOT / '.artifacts/subcell_interface_inversion_20261202/run'
sys.path.append(str(OLD_CODE))

from acquire import dump, obs_id, rel, save
from materials import SHAPES


TRAIN_KEYS = (
    'id', 'pol', 'y', 'theta', 'rx_xy', 'rx_pol', 'rx_train', 'tx_train', 'k',
    'side', 'eps_box', 'relative_noise',
)


def read_arrays(path, required=None):
    with np.load(path, allow_pickle=False) as stored:
        keys = stored.files if required is None else required
        return {key: stored[key] for key in keys}


def score_partitions(record):
    rx, tx = record['rx_train'], record['tx_train']
    r_out, t_out = record['rx_out'], record['tx_out']
    return {
        'train': np.ix_(rx, tx), 'source': np.ix_(rx, t_out),
        'receiver': np.ix_(r_out, tx), 'both': np.ix_(r_out, t_out), 'full': np.s_[:, :],
    }


def score_ports(delta, reference, record):
    return {which: rel(delta[ix], reference[ix]) for which, ix in score_partitions(record).items()}


def make_inputs(old_run, run):
    cases = [(shape, pol) for shape in SHAPES for pol in ('TM', 'TE')]
    ordering = np.random.default_rng(202612020307).permutation(len(cases))
    index = {}
    checks = []
    for position, index_in_cases in enumerate(ordering, start=1):
        shape, pol = cases[index_in_cases]
        original = obs_id(shape, pol)
        alias = f'in_{position:02d}_{pol.lower()}'
        train = read_arrays(old_run / 'obs' / f'{original}.npz', TRAIN_KEYS)
        fine = read_arrays(old_run / 'offline' / f'{original}.npz')
        train_ix = score_partitions(fine)['train']
        assert train['id'].item() == original and train['pol'].item() == pol
        keys = {'theta': 'tx_train', 'rx_xy': 'rx_train', 'rx_pol': 'rx_train'}
        for axis, selector in keys.items():
            assert np.array_equal(train[axis], fine[axis][fine[selector]])
        for idx in ('tx_train', 'rx_train'):
            assert np.array_equal(train[idx], fine[idx])
            all_count = fine['clean'].shape[0 if idx == 'rx_train' else 1]
            other = fine[idx.replace('train', 'out')]
            assert np.array_equal(np.sort(np.r_[train[idx], other]), np.arange(all_count))
        exact = fine['clean'][train_ix]
        assert train['y'].shape == (24, 12)
        assert np.array_equal(train['y'], exact + fine['noise'])
        noise = rel(fine['noise'], exact)
        assert abs(noise - train['relative_noise'].item()) < 4e-15
        train['id'] = np.asarray(alias)
        dest = run / 'blind' / f'{alias}.npz'
        save(dest, **train)
        copied = read_arrays(dest)
        assert set(copied) == set(TRAIN_KEYS)
        assert all(np.array_equal(copied[key], train[key]) for key in train)
        index[alias] = dict(id=original, shape=shape, pol=pol)
        checks.append(dict(alias=alias, original=original, relative_noise=noise,
                           clean_73_to_109=score_ports(fine['clean_check'] - fine['clean'], fine['clean'], fine)))
    dump(run / 'private/observation_index.json', index)
    dump(run / 'private/acquisition_check.json', dict(cases=checks, online_keys=list(TRAIN_KEYS),
                                                     independent_materials=len(cases)//2))


def repeatable_threads():
    names = ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS',
             'MKL_NUM_THREADS', 'BLIS_NUM_THREADS')
    return {name: os.environ.get(name) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=OLD_RUN)
    parser.add_argument('--out', type=Path, default=RUN)
    args = parser.parse_args()
    make_inputs(args.prior, args.out)
    print(f'Ten training archives with independent scoring metadata at {args.out}', flush=True)


if __name__ == '__main__':
    main()
