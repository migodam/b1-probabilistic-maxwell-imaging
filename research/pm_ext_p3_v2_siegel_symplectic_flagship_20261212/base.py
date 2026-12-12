"""P3-v2 shared paths, physical conventions and deterministic numerical inputs."""
import os, sys, csv, json
from pathlib import Path
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
D=Path(__file__).resolve().parent
R=D.parents[1]
A=R/'.artifacts'
O=Path(os.environ.get('P3V2_OUT',A/D.name)).resolve()
E=Path(os.environ.get('P3V2_TABLES',D/'evidence')).resolve()
E.mkdir(parents=True,exist_ok=True)
O.mkdir(parents=True,exist_ok=True)
F=D/'figures'
F.mkdir(exist_ok=True)
HI='port_maxwell_highres_3d_benchmark_20261211'
Q='port_maxwell_highq_parasitic_20261209'
P='pm_ext_p3_manifold_riemannian_20261212'
H=A/HI
P1=A/P
Q1=A/Q
for folder in (HI, 'port_maxwell_parasitic_ceiling_break_20261209', Q):
    sys.path.append(str(D.parent/folder))
import numpy as np
from numpy.linalg import norm
from time import perf_counter,process_time
from contract import write_npz as save,write_json
def load(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    rows=list(rows)
    assert rows
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def sym(s):return (s+s.swapaxes(-1,-2))*.5
def mirror(s):return np.triu(s)+np.triu(s,1).swapaxes(-1,-2)
def flip(s,d):return d[...,None,:]*s*d[...,:,None]
def packed(z):return z[...,*np.triu_indices(z.shape[-1])]
def rel(a,b):return norm(a-b)/max(norm(b),1.e-30)
def rms(x):return norm(x)/np.sqrt(x.size)
def noise(rng,n,k):return rng.normal(size=(k,n,n))+1j*rng.normal(size=(k,n,n))
def mask(z):return ','.join(map(str,np.flatnonzero(z<0))) or '-'
def times():return perf_counter(),process_time()
def elapsed(t):return tuple(a-b for a,b in zip(times(),t))
