"""Read-only P6 operator adapter; compile RWG under this study's private cache."""
from pathlib import Path
import sys,os,time,shutil,json,csv,platform
from itertools import product
for k in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
KERNEL=HERE.parent/'kernel'
SRC=HERE/'parent'
OUT=HERE/'results'
SCR=HERE.parents[2]/'.artifacts'/HERE.parent.name/'diagnosis'
RUNTIME=SCR/'runtime'
for path in [RUNTIME,OUT,HERE/'figures']:
    path.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(SCR/'font_cache')
os.environ['TMPDIR']=str(SCR)
for mod in ['rwg.py','rwg_kernel.cpp']:
    target=RUNTIME/mod
    if not target.exists() or target.read_bytes()!=(KERNEL/mod).read_bytes():
        shutil.copy2(KERNEL/mod,target)
sys.path[:0]=[str(RUNTIME),str(KERNEL)]
import numpy as np
import scipy
import scipy.linalg as la
from threadpoolctl import threadpool_limits
import inversion as old
import engine as e
_THREADS=threadpool_limits(limits=1)
SIG=e.SIG
CSIG=np.sqrt(2)*SIG
NAMES=('closed','mixed','cal')
CASES=tuple(f'pmpc09_3d_{i:02}' for i in range(1,7))
D=old.setup()
CAL=json.loads((KERNEL/'data'/'calibration.json').read_text())['chosen']
D['cal']=dict(D[CAL['layout']],active=list(map(int,CAL['active'].split('-'))),off=CAL['offset'])
METAL={'coarse':(6,10,1),'main':(8,14,2),'fine':(10,18,2)}
rms=e.rms
rel=e.rel
def read(path):
    with np.load(path,allow_pickle=False) as f:
        return {key:f[key] for key in f.files}
def tab(path,rows):
    with (OUT/path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def csvfile(path):
    with (OUT/path).open() as f: return list(csv.DictReader(f))
def summary(rows,key,vals):
    ids=list(dict.fromkeys(tuple(r[k] for k in key) for r in rows))
    res=[]
    for items in ids:
        group=[r for r in rows if tuple(r[k] for k in key)==items]
        res.append({**dict(zip(key,items)),'count':len(group),**{k:float(np.median([r[k] for r in group])) for k in vals}})
    return res
def now():
    return time.perf_counter(),time.process_time()
def cost(start):
    return dict(wall_s=time.perf_counter()-start[0],cpu_s=time.process_time()-start[1],peak_MiB=e.rss())
def receipt(label,start,**extras):
    data=dict(**extras,**cost(start),host=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,blas_threads=1)
    e.dump(OUT/(label+'_cost.json'),data)
    print(label,data,flush=True)
def parents():
    return read(KERNEL/'data'/'parents.npz')
def oldset(name):
    legal=read(SRC/f'{name}_legal.npz')
    assert tuple(legal['ids'])==CASES
    score=read(SRC/f'{name}_score.npz')
    estimate=read(SRC/(name+('_pred' if name=='cal' else '_main_pred')+'.npz'))
    n8=read(SRC/f'{name}_grid8.npz')
    return legal,score,estimate,n8
def physical(name):
    return CAL['layout'] if name=='cal' else name
def key(base,n,metal='main'):
    return SCR/f'{base}_{metal}_n{n}.npz'
def fixture(name,n=5,metal='main'):
    a=read(key(physical(name),n,metal))
    z=a['z']
    if name=='cal':
        p=D[name]['active']
        z[p,p]+=1j*CAL['d_active']
    return z,a['e'],a['g']
def waves(z,d):
    return old.upper(e.network(z,*old.oper(d))[0]),old.hold(z,d)
def evaluate(m,d,x):
    z,ec=e.material(*m,x.ravel())
    return waves(z,d)
def blank(m,d):
    return waves(m[0],d)
def project(x,n=5):
    return old.resample(x,n).ravel()
def prepare():
    start=now();rows=[]
    for name in NAMES[:2]:
        t=now()
        c=e.Chamber(D[name]['g'],*METAL['main'])
        for n in [5,6]:
            z,b,g=c.fields(n,True)
            np.savez(key(name,n),z=z,e=b,g=g)
            rows.append(dict(arm=name,volume=n,ndof=len(c.z),reproc=e.rel(c.z.T,c.z),**cost(t)))
        print(name,rows[-1],flush=True)
        del c
    tab('build.csv',rows)
    truth=parents()
    for name in NAMES:
        m,d=fixture(name,5),D[name]
        m6=fixture(name,6)
        legal,score,estimated,n8=oldset(name)
        active0,hidden0=blank(m,d)
        np.testing.assert_allclose(legal['blank'],active0,rtol=2e-9,atol=1e-11)
        np.testing.assert_allclose(score['held_empty'],hidden0,rtol=2e-9,atol=1e-11)
        w5=np.array([evaluate(m,d,project(x))[0] for x in truth['fine']])
        h5=np.array([evaluate(m,d,project(x))[1] for x in truth['fine']])
        w6,h6=zip(*(evaluate(m6,d,x) for x in truth['truth']))
        np.testing.assert_allclose(score['target'],w6,rtol=2e-9,atol=1e-11)
        np.testing.assert_allclose(score['held'],h6,rtol=2e-9,atol=1e-11)
        noise=legal['y']-score['target']
        np.testing.assert_allclose(noise,n8['y']-n8['target'],atol=1e-14)
        np.savez_compressed(OUT/f'{name}_train.npz',g5_clean=w5,g5_noise=w5+noise,g6_clean=score['target'],g6_noise=legal['y'])
        np.savez_compressed(OUT/f'{name}_reference5.npz',held=h5)
    ids=[]
    for name in NAMES:
        for k,obj in enumerate(CASES):
            for n in [5,6]:
                for kind in ['clean','noise']:
                    ids.append(dict(object=obj,id=f'{obj}/p6v2/diagnosis/{name}/n{n}_k20_3GHz/{kind}',
                            source=f'{obj}/p6/{name}/n6_k20_3GHz/fit',path=f'{name}_train.npz:g{n}_{kind}[{k}]',
                            role='counterfactual same-grid' if n==5 else ('archived' if kind=='noise' else 'archived simulator output')))
    tab('inputs.csv',ids)
    receipt('build',start)
if __name__=='__main__':prepare()
