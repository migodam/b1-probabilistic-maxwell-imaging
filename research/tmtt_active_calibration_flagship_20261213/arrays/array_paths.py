"""Batch paths and archived CSV/NPZ storage. Import this before NumPy."""
import csv,os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[variable]='1'
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=Path(os.environ.get('TMTT_ARRAY_STORE',ROOT/'.artifacts'/HERE.parent.name/'arrays'))
LEGAL=RUN/'legal'
HIDDEN=RUN/'truth'
END=RUN/'predictions'
def read(p):
    with p.open() as fp:return list(csv.DictReader(fp))
def write(p,items):
    fields=list(dict.fromkeys(k for r in items for k in r))
    with p.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=fields,lineterminator='\n')
        w.writeheader();w.writerows(items)
def load(p):
    with np.load(p,allow_pickle=False) as z:return dict(z)
def save(p,data):
    import zipfile
    tmp=p.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name,a in data.items():
            with archive.open(name+'.npy','w',force_zip64=True) as f:
                np.lib.format.write_array(f,np.asarray(a),allow_pickle=False)
    tmp.replace(p)
