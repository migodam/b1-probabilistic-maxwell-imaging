"""New prior only. Never import phantom constructors, read measurement or material files."""
import argparse,sys,time,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
WORK=Path(os.environ.get('PM_A_RUN',ROOT/'.artifacts'/HERE.name)).resolve()
sys.path.insert(0,str(HERE.parent/'port_maxwell_highres_3d_benchmark_20261211'))
from physics import Fixture,SIDE
M=12
SEED=46120261212
FREQ=(2.4,3.,3.6,4.2)
def draw(i,n):
    rng=np.random.default_rng(SEED+i)
    sub=(np.arange(n*4)+.5-2*n)*(SIDE/(4*n))
    p=np.stack(np.meshgrid(sub,sub,sub,indexing='ij'),-1).reshape(-1,3)
    value=np.zeros(len(p))
    for k in range(rng.integers(2,6)):
        center=rng.uniform(-.255,.255,3)
        axes=rng.uniform(.125,.285,3)
        rot=np.linalg.qr(rng.normal(size=(3,3)))[0]
        q=np.abs(((p-center)@rot)/axes)**rng.uniform(1.5,4)
        value=np.maximum(value,rng.uniform(1.1,3.8)*(q.sum(1)<1))
    def down(x,n):return x.reshape(n,2,n,2,n,2).mean((1,3,5)).ravel()
    fine=down(value,2*n)
    return down(fine,n),fine

def acquire(n,device):
    if device=='mps':
        from mps_physics import MPSFixture as Solver
    else: Solver=Fixture
    folder=WORK/'prior';folder.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter()
    xs=[draw(i,n) for i in range(M)]
    for k,f in enumerate(FREQ):
        dest=folder/f'grid{n}_band{k}.npz'
        if dest.exists():continue
        start=time.perf_counter(); cpu=time.process_time()
        a=Solver(n,f); b=Solver(2*n,f,fine=True)
        print(n,f,'setup',round(time.perf_counter()-start,3),flush=True)
        parts=[]
        for i,(xc,xf) in enumerate(xs):
            tic=time.perf_counter()
            part=folder/f'part_{n}_{k}_{i}.npz'
            if not part.exists():
                sc,_,_,ec=a.evaluate(xc)
                sf,_,_,ef=b.evaluate(xf)
                if not (max(ec,ef)<=1e-5 and np.isfinite([ec,ef]).all()):raise RuntimeError((ec,ef))
                np.savez(part,sc=sc,sf=sf,defect=[ec,ef],elapsed=time.perf_counter()-tic)
                print('sample',n,k,i,'defect %.3g s %.2f'%(max(ec,ef),time.perf_counter()-tic),flush=True)
            with np.load(part) as packet:parts.append(dict(packet))
        np.savez_compressed(dest,**{key:np.stack([p[key] for p in parts]) for key in parts[0]},
            frequency=f,n=n,device=device,seed=SEED+np.arange(M),total=time.perf_counter()-start,
            cpu=time.process_time()-cpu,rhs=[z.ledger['green_apply_rhs']+z.ledger['mps_cpu_c128_audit_rhs'] for z in (a,b)],
            fallback=[z.ledger['mps_cpu_fallback_calls'] for z in (a,b)])
        del a,b
    print('finished',n,round(time.perf_counter()-t,2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','mps'],default='mps')
    p.add_argument('--grids',type=int,nargs='+',default=[16,12])
    opts=p.parse_args()
    for n in opts.grids:acquire(n,opts.device)
