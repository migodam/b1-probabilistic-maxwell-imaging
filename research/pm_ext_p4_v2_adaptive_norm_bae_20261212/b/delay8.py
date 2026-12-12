"""Eight delay parameters only. Called after the primary solve, before opening any scores."""
from common import *
from structured import design_prior
from run import legal,output,fit,assemble,init
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
import argparse

def estimate(tab):
    F=len(tab)
    nom,_,_,bound,_=design_prior(F)
    freq=FREQ[:F,None,None]
    d=np.angle(tab/nom[:,None,:])
    w=1/bound[:,None,:]**2
    phi=(w*freq*d).sum(axis=(0,2))/(w*freq**2).sum(axis=(0,2))
    phi=np.clip(phi,-PHI,PHI)
    return tab*np.exp(-1j*freq*phi[None,:,None]),phi
def one(token,F):
    if output(token,F,'delay8').exists():return
    p=legal(token,F)
    setup=assemble(p)
    t=wall();c=cpu()
    tab=states(p['codes'],p['gamma'])
    g,phi=estimate(tab)
    setup['tables']['delay8']=g
    setup['tau']=phi
    setup['shared']['shared_wall']+=wall()-t
    setup['shared']['shared_cpu']+=cpu()-c
    s,n=fit(token,p,setup,'delay8')
    print('fit',token,F,'delay8',round(s,3),n,flush=True)
def run(workers):
    start=wall()
    assert (OUT/'seal.json').exists() and not (OUT/'seal8.json').exists()
    tasks=list(product(range(18),(1,3)))
    np.random.default_rng(2612129221).shuffle(tasks)
    if workers==1:
        init()
        for job in tasks:one(*job)
    else:
        with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
            todo=[pool.submit(one,*job) for job in tasks]
            for item in as_completed(todo):item.result()
    rows=[]
    for token,F in tasks:
        v=read(output(token,F,'delay8'))
        r=json.loads(v['receipt'].item())
        assert (r['token'],r['nfreq'],r['arm'])==(token,F,'delay8')
        assert np.isfinite(v['x']).all() and np.isfinite(v['prediction']).all()
        assert np.all((v['x']>=0)&(v['x']<=4)) and np.max(np.linalg.svd(v['S'],compute_uv=False))<=1.+1e-8
        assert r['nfev']<=45
        np.testing.assert_allclose(abs(v['gamma']),abs(legal(token,F)['gamma']),rtol=0,atol=1e-14)
        rows.append(r)
    write_csv(OUT/'fit/manifest8.csv',rows)
    write_json(OUT/'seal8.json',dict(n=36,nfreq=[1,3],arm='delay8',workers=workers,wall_s=wall()-start))
    print('sealed delay8',len(rows),wall()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3,choices=[1,2,3])
    run(p.parse_args().workers)
