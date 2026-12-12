"""Public configuration. No path to scoring keys is passed to any policy."""
import os,sys
from pathlib import Path
import numpy as np
U=Path(__file__).resolve().parent
P=U.parent/'pm_ext_p7_adaptive_codebook_20261212'
ROOT=U.parents[1]
W=Path(os.environ.get('P7V2_RUN',ROOT/'.artifacts'/U.name)).resolve()
os.environ['P7_RUN']=str(W)
sys.path.insert(0,str(P))
from settings import (TARGETS,POOL,SNRS,FIT_FREQS,UPPER,ACTIVE_UPPER,coded,load_states,SOURCE,
                      write_npz,write_json,budget)
# Parent imports may add the v1 folder ahead of v2. Resolve this study's tools first.
if str(U) in sys.path:sys.path.remove(str(U))
sys.path.insert(0,str(U))
V1=Path(os.environ.get('P7V1_RUN',ROOT/'.artifacts'/P.name)).resolve()
EV=U/'evidence'
SPARSE=tuple(f'sparse_{i:02d}' for i in range(1,7))
OBJECTS=TARGETS+SPARSE
KS=(8,12,16,24)
STATIC=('empty','random','network','archive')
ACTIVE=('serial','pipe')
STRESS=('sharp','biased','hard')
def arms(k):
    return ('empty','serial','network','pipe','random')+(('archive',)+STRESS if k==24 else ())
def source(name):
    assert name in OBJECTS
    return SOURCE if name in TARGETS else W/'sparse_open'
def key(name,snr,k,arm):
    return f'{name}_s{snr}_k{k}_{arm}'
def panel(name):
    return 'classic' if name in TARGETS else 'sparse'
def sessions():
    for k in (24,12,16,8):
        for i in range(6):
            for n in (TARGETS[i],SPARSE[i]):
                for snr in SNRS:
                    a=arms(k)
                    j=(OBJECTS.index(n)+SNRS.index(snr))%len(a)
                    for arm in a[j:]+a[:j]:
                        yield n,snr,k,arm
def base(snr,k):
    b=budget(snr,k,2*k,'empty')
    return b['dwell_s'],b['sigma']
def sigma_for(snr,d):
    return 10.**(-snr/20)/np.sqrt(2)*np.sqrt(.1/d)
def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)
def legal(name,snr,k,arm):
    return W/'legal'/(key(name,snr,k,arm)+'.npz')
def pred(name,snr,k,arm):
    return W/'pred'/(key(name,snr,k,arm)+'.npz')
def save_csv(path,rows):
    import csv
    rows=list(rows)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def csv_rows(path):
    import csv
    with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))

