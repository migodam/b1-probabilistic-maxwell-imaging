"""RF experiments. Paths are relocatable relative to this tree."""
from pathlib import Path
import os,sys,time,json,csv
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
V=Path(__file__).resolve().parent
ROOT=V.parents[1]
R=V.parent
O=Path(os.environ.get('TMTT_RUN',ROOT/'.artifacts'/V.name)).resolve()
OUT=Path(os.environ.get('TMTT_TABLES',V/'evidence')).resolve()
OUT.mkdir(parents=True,exist_ok=True)
O.mkdir(exist_ok=True,parents=True)
os.environ.setdefault('MPLCONFIGDIR',str(O/'mpl'))
A=R/'pm_ext_p8_v2_causal_loewner_debye_breakthrough_20261212'
P=R/'pm_ext_p3_v2_siegel_symplectic_flagship_20261212'
K=R/'pm_ext_p4_v2_adaptive_norm_bae_20261212'
sys.path[:0]=[str(A),str(R/'port_maxwell_full_audit_remediation_20261211'),str(P/'calibration')]
import numpy as np
def tick():return np.array([time.perf_counter(),time.process_time()])
def norm(a):return np.linalg.norm(a,axis=(-1,-2))
def swap(x):return np.swapaxes(x,-2,-1)
def sym(x):return (x+swap(x))*.5
def rel(a,b):return norm(a-b)/np.maximum(norm(b),1e-30)
def cy(x):return 2*np.linalg.inv(x+np.eye(x.shape[-1]))-np.eye(x.shape[-1])
def wcsv(name,rows):
    p=OUT/name
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
def read(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def dump(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=1,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
def save(p,**kw):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.partial')
    with t.open('wb') as f:np.savez_compressed(f,**kw)
    t.replace(p)
