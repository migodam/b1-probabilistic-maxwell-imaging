"""Constructive, calibrated local-mode task at 3.15 GHz. This is not a blind sample."""
from common import *
from oracle import draw_pool,TMP,routes
LAMS=np.array([1.,.3,.1,.03])
F=3.15
M=16
LEVELS=.25+.025*np.arange(M)
def library():
    rng=np.random.default_rng(261213072)
    return np.array([p*N+rng.choice(N,8,replace=False) for p in range(M)]).ravel()
def gen(name='S2'):
    start=d.clock()
    m=model(name,F)
    probes=library()
    rows=[]
    directions=[]
    for j,mu in enumerate(LEVELS):
        z,E=d.material(m,np.full(P,mu))
        k=2*d.jac(E,np.eye(12)[None],m[-1])
        _,i=scan(z,ALL[probes%N],F,probes//N,'S3')
        J=(op(i)@k)/SIG
        J=np.concatenate((J.real,J.imag),axis=1)
        _,sing,V=la.svd(real(k),full_matrices=False,check_finite=False)
        # Work in the span of real and imaginary parts of Z. Do not invert its tiny singular values.
        L=J@V.T
        W=L.reshape(-1,len(V))
        vals,U=la.eigh(W.T@W/len(L))
        dirs=[]
        n=np.where(probes//N==j)[0]
        for lam in LAMS:
            H=(U/np.sqrt(np.maximum(vals,0)+lam**2))@U.T
            y=L[n]@H
            ev,vec=np.linalg.eigh(y@y.transpose(0,2,1))
            ii=ev[:,-1].argmax()
            g=n[ii]
            u=vec[ii,:,-1]@y[ii]
            v=u@H@V
            v=v*np.sign(v[np.argmax(abs(v))])/la.norm(v)
            ratio=la.norm(J[g]@v)**2/((la.norm(J@v)**2/len(J))+lam**2*la.norm(v)**2)
            assert abs(ratio/ev[ii,-1]-1)<1e-6
            dirs.append(v)
            rows.append(dict(index=j,background=mu,lambda0=lam,route=j,seed_code=code(probes[g]),
                             focus=ratio,peak_single=la.norm(J[g]@v),largest_cell=max(abs(v))))
        directions.append(dirs)
    V=np.asarray(directions)
    np.savez_compressed(OUT/'catalog.npz',mu=LEVELS,V=V,library=probes,lambdas=LAMS)
    outcsv('catalog_directions',rows)
    write_cost(start,'catalog_gen')
def scan_rows(z,dz,name):
    n=routes(name,F)
    values=[]
    for p in range(n):
        _,ii=scan(z,ALL,F,p,name)
        # shapes (C,M,4,4)
        J=.5*(ii[:,None].transpose(0,1,3,2)@(dz[None]@ii[:,None]))
        values.append(np.sum(abs(pack(J)/SIG)**2,axis=-1))
    return np.vstack(values)
def bank(name,shape=None):
    start=d.clock()
    v=np.load(OUT/'catalog.npz')['V']
    m=model(('S2' if name=='S3' else name) if shape is None else shape,F)
    pool=draw_pool(name,F)
    waves=[]
    values=[]
    records=[]
    for j,mu in enumerate(LEVELS):
        x=np.full(P,mu)
        z,E=d.material(m,x)
        dz=-m[-1]*E.T[None]@(np.repeat(v[j],3,axis=1)[:,:,None]*E[None])
        s,_=scan(z,ALL[pool%N],F,pool//N,name)
        b=scan_rows(z,dz,name)
        values.append(b)
        waves.append(s)
        records.append(z)
    b=np.asarray(values).transpose(2,0,1)
    waves=np.asarray(waves)
    a0,b0=np.triu_indices(len(waves),1)
    dist=la.norm(waves[a0]-waves[b0],axis=-1)/SIG
    p=int(dist.min(axis=0).argmax())
    W=waves[:,p]
    pilot=pool[p]
    np.savez_compressed(OUT/f'catalog_{name}.npz',pilot=pilot,waves=W,Z=np.stack(records),
                        all_pool_dist=dist.max(axis=0),min_pool_dist=dist.min(axis=0),
                        average=b.mean(axis=1),per_class=b.max(axis=2),argmax=b.argmax(axis=2))
    np.savez(TMP/f'catalog_{name}.npz',b=b)
    print(name,'pilot',pilot,'dmin',dist[:,p].min(),'oracle_g',b.max(axis=2).mean(axis=1)/b.mean(axis=1).max(axis=1))
    write_cost(start,f'catalog_{name}')
def stats(name,weights,typ):
    B=np.load(TMP/f'catalog_{name}.npz')['b']*weights[:,:,None]**2
    pilot,waves=[np.load(OUT/f'catalog_{name}.npz')[k] for k in ['pilot','waves']]
    best_s2=np.max(np.mean(np.load(TMP/'catalog_S2.npz')['b']*weights[:,:,None]**2,axis=1),axis=1)*K
    rng=np.random.default_rng(261213073)
    reps=512
    eta=(rng.standard_normal((M,reps,10))+1j*rng.standard_normal((M,reps,10)))*SIG
    target=np.arange(M)[:,None]
    rows=[]
    raw={}
    for mult in [1.,4.,16.,64.]:
        y=waves[:,None,:]+eta*mult
        dist=np.sum(abs(y[:,:,None]-waves[None,None])**2,axis=-1)
        pred=dist.argmin(axis=2)
        residual=la.norm(waves[:,None]-waves[None,:],axis=-1)/(SIG*mult)
        np.fill_diagonal(residual,np.inf)
        fail=np.minimum(1,np.sum(ndtr(-residual/2),axis=1))
        conf=np.stack([np.bincount(r,minlength=M) for r in pred])
        raw[f'conf_{mult:g}']=conf
        for k,lam in enumerate(LAMS):
            b=B[k]
            peak=b.max(axis=1)
            ref=b.mean(axis=0)
            c=ref.argmax()
            static=K*ref[c]
            ix=b.argmax(axis=1)
            head=b[:,pilot]
            gain=head[:,None]+(K-1)*b[target,ix[pred]]
            perfect=head+(K-1)*peak
            lower=head+(K-1)*peak*(1-fail)
            bk=K*peak.mean()
            raw[f'cross_{k}']=b[:,ix]
            raw[f'pilot_{k}']=head
            raw[f'beststatic_{k}']=c
            raw[f'staticvector_{k}']=b[:,c]
            rows.append(dict(design=name,prior=typ,lam=lam,noise=mult,
               min_distance=residual.min(),class_correct=np.mean(pred==target),avg_miss_bound=fail.mean(),
               G_omniscient=bk/static,G_perfect=perfect.mean()/static,G_lower=lower.mean()/static,
               G_mc=gain.mean()/static,snr_mc=np.sqrt(gain.mean()/static),G_bound_vs_S2=lower.mean()/best_s2[k],
               G_mc_vs_S2=gain.mean()/best_s2[k],G_static_vs_S2=static/best_s2[k],
               avg_best_static=static/mult**2,mean_active=gain.mean()/mult**2,
               min_active=np.min(gain.mean(axis=1))/mult**2,reciprocal_ratio=(1/gain).mean()/(1/(K*b[:,c])).mean(),
               static_route=int(c)//N,static_code=code(c),n_routes=len(np.unique(ix//N)),
               min_weight=min(weights[k]),max_weight=max(weights[k])))
    np.savez_compressed(OUT/f'catalog_scores_{name}_{typ}.npz',weights=weights,**raw)
    return rows
def analyze():
    start=d.clock()
    B=np.load(TMP/'catalog_S3.npz')['b']
    peak=B.max(axis=2)**.5
    sets={'unit':np.ones_like(peak),'balanced':peak.min(axis=1)[:,None]/peak}
    rows=[]
    for typ,v in sets.items():
        for name in ['S1','S2','S3']:
            p=stats(name,v,typ)
            rows.extend(p)
            print(typ,name,np.round([r['G_mc'] for r in p if r['noise']==1],3),
                  np.round([r['G_lower'] for r in p if r['noise']==1],3),flush=True)
    outcsv('catalog_gain',rows)
    write_cost(start,'catalog_scores')
if __name__=='__main__':
    if len(sys.argv)==1 or 'gen' in sys.argv:gen()
    for name in ['S1','S2','S3']:
        if len(sys.argv)==1 or name in sys.argv:bank(name)
    if len(sys.argv)==1 or 'scores' in sys.argv:analyze()
