"""Shared paths for C4. Only the acquisition process needs field geometry."""
import os
for variable in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS',
                 'MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=Path(os.environ.get('C4_EM_STORE',ROOT/'.artifacts'/HERE.parent.name/'em3d'))
LEGAL=RUN/'legal';END=RUN/'predictions';TRUTH=RUN/'truth';FIELDS=RUN/'fields'
ZREF=50.
PRIMARY=('coarse','fine','vertical')
GRIDS={'coarse':(1.,1.,.5),'fine':(.5,.5,.5),'vertical':(.5,.5,1./3)}
FREQ=(1.,2.5,4.)
CONFIG=('wall','slot','shift','spread')
CAL=('off','g','2g','label','bridge','series')
EXT=('hold_p','hold_q')
def case(g,f,variant):
    return 'c4_'+g+'_f'+f'{f:g}'.replace('.','p')+'_'+variant
def save_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=fields,lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read_csv(path):
    with path.open() as fp:return list(csv.DictReader(fp))
def load(path):
    with np.load(path,allow_pickle=False) as packet:return dict(packet)
def save(path,**payload):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as fp:np.savez_compressed(fp,**payload)
    tmp.replace(path)

# A separate output location lets archived arrays be replayed without touching tables.
TABLES=Path(os.environ.get('C4_EM_REPORT',HERE))
