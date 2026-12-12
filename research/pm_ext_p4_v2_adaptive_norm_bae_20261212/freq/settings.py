"""P4 v2. Filesystem and thread controls without labels."""
from pathlib import Path
import csv, os, sys, json
from time import perf_counter, process_time
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
ROOT=RESEARCH.parent
UPSTREAM=RESEARCH/'port_maxwell_regime3_dispersive_closure_20261209'
P4=RESEARCH/'pm_ext_p4_noise_norm_bae_20261212'/'c_freq'
P8=RESEARCH/'pm_ext_p8_causal_loewner_debye_20261212'
WORK=Path(os.environ.get('PM_V2_FREQ_RUN',ROOT/'.artifacts'/HERE.parent.name/'freq')).resolve()
RESULTS=Path(os.environ.get('PM_V2_FREQ_TABLES',HERE/'results')).resolve()
os.environ.setdefault('MPLCONFIGDIR',str(WORK/'mpl'))
sys.path[:0]=[str(P4),str(P8),str(UPSTREAM)]
import numpy as np
def now():
    return np.array([perf_counter(),process_time()])
def savez(path, **d):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**d)
    tmp.replace(path)
def table(name, rows):
    RESULTS.mkdir(parents=True,exist_ok=True)
    with (RESULTS/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader(); w.writerows(rows)
