"""Ablation of the position posterior, registered before open-domain scoring."""
from study import *
from run_open import digest
from batch import one
from time import perf_counter,process_time
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,argparse
def cases():
    for n in OBJECTS:
        for s in SNRS:yield n,s,24,'uniform'
def design(cache,s):
    d,sg=base(s,24)
    seq=cache[f'empty_{s}_24']
    g=cache['g']
    group=list(seq[:4]);weights=np.full(216,1/216)
    for _ in range(5):
        info=sg**2*cache['reg']+g[group].sum(0)
        for j in [x for x in seq if x not in group][:2]:
            group.append(j);info+=g[j]
        for _ in range(2):
            z=np.log1p(g/info)@weights
            z[group]=-np.inf
            j=int(z.argmax())
            group.append(j);info+=g[j]
    assert len(set(group))==len(group)==24
    return np.array(group)
def collect():
    from collect import Instrument,acquire
    cache=load(W/'cache.npz')
    rows=[]
    for s in SNRS:
        t0,c0=perf_counter(),process_time()
        ids=design(cache,s)
        rows.append(dict(snr=s,wall_s=perf_counter()-t0,cpu_s=process_time()-c0,ids=ids.tolist()))
        cache[f'network_{s}_24']=ids
        print(s,ids,len(set(ids)&set(cache[f'empty_{s}_24'])))
    write_json(W/'uniform.json',dict(books=rows))
    for a in cases():
        n,s,k,b=a
        z=acquire(cache,Instrument(n,s),s,k,'network')
        assert not len(z['round_s'])
        q=legal(*a)
        if not q.exists():write_npz(q,**z)
        old=load(q)
        for tag in ('y','sigma','codes','pool_id'):assert np.array_equal(old[tag],z[tag])
def solve(indices,jobs):
    tasks=[]
    for a in cases():
        if OBJECTS.index(a[0]) not in indices:continue
        p=pred(*a)
        q=W/'audit'/p.name
        if q.exists() and str(load(q)['sha256'])==digest(p):continue
        tasks.append((a,'both',2))
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for i,r in enumerate(as_completed([ex.submit(one,a) for a in tasks]),1):
            ok,msg=r.result();print(i,round(perf_counter()-t,2),msg,flush=True)
            assert ok
def seal(verify=False):
    files={};ok=0
    for a in cases():
        p=pred(*a);q=W/'audit'/p.name
        x=load(p);test=load(q);u=load(legal(*a))
        assert digest(p)==str(test['sha256']) and bool(test['audit_ok']) and x['max_resid']<=1.e-5
        assert np.array_equal(u['y'],x['input_y']) and np.array_equal(u['codes'],x['input_codes'])
        assert np.array_equal(np.broadcast_to(u['sigma'],(4,24)),x['input_sigma'])
        files[key(*a)]={part:digest(W/part/p.name) for part in ('legal','pred','audit')}
        ok+=int(x['converged'] and test['converged'])
    info=dict(complete=True,num=len(files),converged=ok,files=files)
    dst=W/'uniform_seal.json'
    if verify:assert info==json.loads(dst.read_text())
    else:write_json(dst,info)
    print('Uniform',len(files),'certified',ok)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('collect','solve','seal','verify'))
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--indices',nargs='+',type=int,default=range(12))
    args=parser.parse_args()
    if args.mode!='verify':assert not (W/'uniform_seal.json').exists()
    if args.mode=='collect':collect()
    elif args.mode=='solve':solve(args.indices,args.jobs)
    else:seal(args.mode=='verify')
