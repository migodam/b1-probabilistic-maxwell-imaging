"""Frozen input loader. Archived solvers are read-only and run locally."""
from pathlib import Path
import os,sys,json,csv,time
from multiprocessing import get_context
for k in ['OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
HOME=Path(__file__).resolve().parent
WORK=Path(os.getenv('PAPER_B_WORK',HOME.parents[1]/'.artifacts'/HOME.name)).resolve()
os.environ.setdefault('PB_EM_STORE',str(WORK/'em'))
DATA=Path(os.getenv('PAPER_B_TABLES',HOME/'data')).resolve()
FIG=Path(os.getenv('PAPER_B_FIG',HOME/'figures')).resolve()
for p in (DATA,FIG,WORK,WORK/'compute',WORK/'logs'):p.mkdir(parents=True,exist_ok=True)
os.environ.update(PB_SCR=str(WORK/'compute'),PB_OUT=str(WORK/'compute/cache'),PROJ_OUT=str(WORK/'compute/deriv'))
SRC=HOME/'src'/'paper_b_pltcm_robust_design_20261213'
sys.path.insert(0,str(SRC))
import common_b as cb
from common_b import d,h,v,la,np,safe,read
from fast import FastBox,fastmodel
import instrument as ins
designs=read(HOME/'locked/designs.json')
LAYOUTS=list(designs)
MAIN=['S1','R1','S2','S2*','G1','G2']
VV='Virtual VNA'
ARMS=[VV,*MAIN]
def label(n):return n.replace('*','star').replace(' ','_')
def geo(n):return designs[n]['geometry']
def plan(n,f,version='plan'):
    q=designs[n][version][str(float(f))]
    return tuple(np.array(q[k]) for k in ['codes','route','weights'])
def cfg(n,f,version='plan'):
    c,r,w=plan(n,f,version)
    return (*h.states(f,c,r),w,1.)
def model(n,f):return fastmodel(label(n),f,geo(n))
def seq(n,a):return f'{label(n)}_{a:02d}'
def legal(n,a):return WORK/'legal'/(seq(n,a)+'.npz')
def pred(n,a,j,method='zero',long=False):
    return WORK/('extended' if long else 'pred')/seq(n,a)/f'{j+1:02d}_{method}.npz'
def cases():return [(n,a) for a in range(11) for n in (LAYOUTS if a==0 else MAIN)]
def record(file,rows):
    rows=list(rows);assert rows
    path=DATA/file;path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as out:
        w=csv.DictWriter(out,list(rows[0]));w.writeheader();w.writerows(rows)
def pool(func,tasks,count):
    with get_context('spawn').Pool(int(count)) as w:
        for msg in w.imap_unordered(func,tasks,chunksize=1):
            if msg: print(time.strftime('%T'),msg,flush=True)
