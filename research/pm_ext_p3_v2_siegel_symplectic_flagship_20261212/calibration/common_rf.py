"""Common RF paths. Neither imaging inputs nor held-out labels are imported here."""
import os
for v in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
          'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import csv
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=Path(os.environ.get('V2_RF_STORE',ROOT/'.artifacts'/HERE.parent.name/HERE.name))
LEGAL=RUN/'legal'
PRED=RUN/'predictions'
GRAPHS=('ring','path','split','chord','stale')
FREQ=(.425,1,3,6)
MULTIPLIERS=(1,20)


def write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
        w.writeheader();w.writerows(rows)


def records():
    for dut in range(15):
        for f in FREQ:
            obs=f'array_n64_f{f:g}_dut{dut:02d}'
            yield obs,dut,f


def view(obs,graph,mult):
    return f'p3v2rf_{obs}__{graph}_x{mult}'


def conditions(data):
    for j,g in enumerate(GRAPHS):
        i=j if g!='stale' else 2
        for b,m in enumerate(MULTIPLIERS):
            y=np.concatenate((data['base_y'],data['bridge_y'][[j if g!='stale' else 0]]))
            w=np.concatenate((data['base_w'][b],data['bridge_w'][b,[i]]))
            yield g,m,y,w,data['target'][b],data['loads']
