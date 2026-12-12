"""Produce the two-stage arms, retaining the original full-wave solver and checks."""
from common import *
import pilot
import reconstruct as r
from extend import extend_one
from time import perf_counter,process_time

def certificate(s,p,d):
    h=np.setdiff1d(np.arange(len(s)),c.ACTIVE)
    b=np.triu((s.conj()*p).real,1)
    b=b+b.T
    B=np.zeros((len(h)+1,len(h)+1))
    B[1:,1:]=b[np.ix_(h,h)]
    B[1:,0]=B[0,1:]=b[np.ix_(h,c.ACTIVE)].sum(axis=1)
    np.fill_diagonal(B,0)
    z=np.r_[1.,d[h]]
    L=np.diag(z*(B@z))-B
    vals=np.linalg.eigvalsh(L)
    return B,vals

def coupling(t,k,stage,which):
    g=inputs(t,k)[1]
    fp=O/('pilot' if which=='cayley' else 'pilot_siegel')/f'{t}_{k}.npz'
    if not fp.exists():c.write_npz(fp,**pilot.pilot(t,k,stage))
    pilot_data=load(fp)
    start,cpu=perf_counter(),process_time()
    out={a:v.copy() for a,v in stage.items()}
    diag={}
    changes=[]
    for j,p in enumerate(pilot_data['pred'],2):
        S=stage['scattering'][j]
        W=stage['whiten'][j]
        d,a,b,f=pilot.compare(S,W,p)
        idx=int(np.argmax(a))
        z=d[idx]
        B,ev=certificate(S,p,z)
        new=apply(S,z)
        u,v=c.UPPER
        m=z[u]*z[v]
        out['whiten'][j]=W*np.tile(m,2)[None,:]
        out['target'][j]=c.packed(new)
        out['scattering'][j]=new
        wave_err=np.linalg.norm(c.coded(new,g[j])-c.coded(S,g[j]))
        assert wave_err < 1e-11
        assert np.allclose(c.packed(S)*np.tile(m,2),c.packed(new))
        diag.update({f'{key}_{j}':val for key,val in dict(affinity=a,star=b,fisher=f,
             graph=B,dual=ev,change=z,wave_err=wave_err).items()})
        changes.append(mask(z))
    diag.update(decision_seconds=perf_counter()-start,decision_cpu=process_time()-cpu)
    c.write_npz(O/'choice'/f'{which}_{t}_{k}.npz',**diag)
    out['stats'][0,:2]+=np.array([diag['decision_seconds']+pilot_data['seconds'],
                                  diag['decision_cpu']+pilot_data['cpu']])
    print(which,t,k,'changed ports',changes,flush=True)
    return out,any(z!='none' for z in changes)

def root(arm):
    base=O/arm
    base.mkdir(exist_ok=True,parents=True)
    if not (base/'legal').exists():
        (base/'legal').symlink_to(H/'legal',target_is_directory=True)
    return base

def solve(arm,t,k,stage):
    base=root(arm)
    path=base/'stage1'/f'{t}_{k}_passive.npz'
    if not path.exists():c.write_npz(path,**stage)
    r.fit(base,t,k,V,hybrid=True)
    for ix in (1,2):
        extend_one(base,t,k,V,'cpu',ix)

def job(which,t,k):
    if which=='cayley':
        stage=original(t,k)
    else:
        from siegel import network
        stage=network(t,k)
    result,changed=coupling(t,k,stage,which)
    if which!='cayley' or changed:solve(which+'_cross',t,k,result)
    if which=='siegel' and k==80 and changed:solve('siegel_blank',t,k,stage)

if __name__=='__main__':
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    ap=argparse.ArgumentParser()
    ap.add_argument('which',choices=['cayley','siegel'])
    ap.add_argument('--cases',type=int,nargs='+',default=list(range(len(CASES))))
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks=[pool.submit(job,args.which,*CASES[i]) for i in args.cases]
        for t in tasks:t.result()
