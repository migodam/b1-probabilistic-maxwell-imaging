"""Release independently qualified anonymous input IDs, without revealing labels."""

import argparse
import json
from pathlib import Path
from time import time

import numpy as np

from prepare_observations import TASK, load, write


ALLOWED = {'k0','source_kind','incident_directions','receiver_points','roi',
           'epsilon_bounds','train_tm','train_te','sigma_tm','sigma_te'}


def preflight(root, record):
    alias=record['id']
    reference=load(root/'sealed'/f'{alias}_all.npz')
    if not all(cost<=1e-8 for cost in record['fine']['residual'].values()):
        raise ValueError(f'{alias} reference solve did not reach residual tolerance')
    if record.get('reference_target_passed') is None:
        if max(item['full'] for item in record['convergence'].values())>.01:
            return []
    authorized=[]
    for view in record['observations']:
        name=view['id']
        pack=load(root/'online_input'/f'{name}.npz')
        if set(pack)!=ALLOWED:
            raise ValueError(f'{name} carries unexpected source metadata')
        ids=np.ix_(view['tx'],view['rx'])
        if np.any(reference['tx_hold'][view['tx']]) or np.any(reference['rx_hold'][view['rx']]):
            raise ValueError(f'{name} contains a physically unseen endpoint')
        for key,index in (('incident_directions',view['tx']),('receiver_points',view['rx'])):
            if not np.array_equal(pack[key],reference[key][index]):
                raise ValueError(f'{name} port positions changed in packing')
        for pol in ('tm','te'):
            actual=reference[f'truth_{pol}'][ids]
            noise=reference[f'noise_{name}_{pol}']
            if not np.array_equal(pack[f'train_{pol}'],actual+noise):
                raise ValueError(f'{name} TRAIN differs from the frozen independent observation')
            if not np.isclose(np.linalg.norm(noise)/np.linalg.norm(actual),
                              view['relative_noise'],rtol=1e-12):
                raise ValueError(f'{name} noisy vector did not meet its declared norm')
        authorized.append(name)
    return authorized


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--run',type=Path,default=TASK/'run')
    root=args.parse_args().run
    records=[json.loads(path.read_text()) for path in sorted((root/'sealed').glob('N??.json'))]
    marker=root/'FRESH_READY.json'
    released=set(json.loads(marker.read_text())['ready_aliases']) if marker.is_file() else set()
    validated=set()
    for row in records:
        validated.update(preflight(root,row))
    if not released.issubset(validated):
        raise ValueError('An already released acquisition lost qualification.')
    if validated!=released:
        write(marker,dict(ready_aliases=sorted(validated),completed_all=len(validated)==64,
                          epoch_utc=time()))
    print(len(validated),'fresh TRAIN files qualified; newly released:',*sorted(validated-released))


if __name__=='__main__':
    main()
