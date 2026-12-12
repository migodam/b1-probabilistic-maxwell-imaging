"""Optional partition by whole matched groups. Final run combines two queues on one CPU host."""
import os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import run as solver
import delay8
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
import platform,argparse

FIRST={(10,1),(12,3),(17,3)}
def jobs(host):
    pairs=list(product(range(18),(1,3)))
    np.random.default_rng(2612129219).shuffle(pairs)
    return [t for t in pairs if (t in FIRST)==(host in ('xinan','replicate'))]

def validate(parts,arms):
    rows=[]
    for token,F in parts:
        for arm in arms:
            fit=read(solver.output(token,F,arm))
            r=json.loads(fit['receipt'].item())
            assert (token,F,arm)==(r['token'],r['nfreq'],r['arm'])
            assert np.isfinite(fit['x']).all() and np.all((fit['x']>=0)&(fit['x']<=4))
            assert np.isfinite(fit['prediction']).all() and fit['prediction'].shape==(F,20,4,4)
            assert fit['gamma'].shape==(F,20,8)
            assert np.max(np.linalg.svd(fit['S'],compute_uv=False))<=1+1e-8 and r['nfev']<=45
            if arm=='delay8':
                np.testing.assert_allclose(abs(fit['gamma']),abs(solver.legal(token,F)['gamma']),rtol=0,atol=1e-14)
            rows.append(r)
    return rows

def perform(host,workers):
    parts=jobs(host)
    if host=='xinan':
        validate(parts,solver.ARMS)
    elif hasattr(os,'nice'):
        os.nice(10)
    print('start',host,'workers',workers,'groups',parts,flush=True)
    t=wall()
    with ProcessPoolExecutor(max_workers=workers,initializer=solver.init) as pool:
        for method,arms,tag in [(solver.block,solver.ARMS,'primary'),(delay8.one,('delay8',),'extra')]:
            ti=wall()
            todo=[] if host=='xinan' and tag=='primary' else [pool.submit(method,*g) for g in parts]
            for future in as_completed(todo):future.result()
            rows=validate(parts,arms)
            details=dict(host=host,phase=tag,workers=workers,n=len(rows),groups=parts,
                         wall_s=wall()-ti,elapsed=wall()-t,python=sys.version,numpy=np.__version__,
                         scipy=scipy.__version__,machine=platform.processor())
            write_json(OUT/'fit'/f'{host}_{tag}.json',details)
            print('sealed shard',details,flush=True)

def merge():
    for tag,arms,name,manifest in [('primary',solver.ARMS,'seal.json','manifest.csv'),
                                 ('extra',('delay8',),'seal8.json','manifest8.csv')]:
        rows=[];timing={}
        for host in ('replicate','cloud'):
            part=jobs(host)
            info=json.loads((OUT/'fit'/f'{host}_{tag}.json').read_text())
            assert [tuple(x) for x in info['groups']]==part and info['host']==host and info['phase']==tag
            timing[host]=info
            rows.extend(dict(r,host='cloud',partition=host) for r in validate(part,arms))
        assert len({(q['token'],q['nfreq'],q['arm']) for q in rows})==len(rows)==36*len(arms)
        write_csv(OUT/'fit'/manifest,rows)
        write_json(OUT/name,dict(n=len(rows),tokens=18,nfreq=[1,3],arms=arms,hosts=timing))
        print('sealed',name,len(rows))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('host',choices=['cloud','xinan','replicate','merge'])
    ap.add_argument('--workers',type=int,choices=(1,2,3,4),default=3)
    args=ap.parse_args()
    if args.host=='merge':merge()
    else:perform(args.host,args.workers)
