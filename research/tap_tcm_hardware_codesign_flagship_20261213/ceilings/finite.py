"""Finite, nonlinear two-point risks in a planted, pilot-readable dictionary."""
from common import *
from constrained import calibration,optimize
from catalog import LAMS,F,LEVELS
from oracle import PILOT,routes
M=len(LEVELS)
STRESS=[('unit',.03,[.05,.1,.2]),('balanced',.3,[.02,.05,.1])]
TRIALS=1024
def expand(s,n):
    w=np.array(s['weights'])*n
    count=np.ones(len(w),int)
    for j in range(n-len(w)):count[np.argmax(w/count)]+=1
    rows=np.repeat(s['indices'],count)
    ts=np.repeat(w/count,count)
    assert len(rows)==n and min(ts)>.01 and max(ts)<10 and abs(ts.sum()-n)<1e-8
    return rows,ts
def readw(z,idx,wt,name):
    y=scan(z,ALL[idx%N],F,idx//N,name)[0]
    return (y*np.sqrt(wt)[:,None]/SIG).ravel()
def cases():
    V=np.load(OUT/'catalog.npz')['V']
    for typ,lam,steps in STRESS:
        j=np.where(LAMS==lam)[0][0]
        w=np.load(OUT/f'catalog_scores_S3_{typ}.npz')['weights'][j]
        for step in steps:
            dx=step*w[:,None]*V[:,j]
            x=np.stack((LEVELS[:,None]+dx,LEVELS[:,None]-dx))
            assert x.min()>0 and x.max()<4
            yield typ,lam,step,x
def powers(Z,name):
    vals=[]
    for p in range(routes(name,F)):
        y0=scan(Z[0],ALL,F,p,name)[0]
        y1=scan(Z[1],ALL,F,p,name)[0]
        vals.append(np.sum(abs((y0-y1)/SIG)**2,axis=1))
    return np.concatenate(vals)
def verify(name,cal,shape,typ,lam,step,X):
    P,legal,w=cal
    detail=json.loads((OUT/f'matched_modes_{name}.json').read_text())[f'{typ}_{lam}']
    support=detail['solutions']
    base=detail['static']
    if min(base["weights"])*PILOT<.01:
        base=json.loads((OUT/f"matched_modes_{name}.json").read_text())["balanced_0.3"]["static"]
    pilot,pt=expand(base,PILOT)
    ca=np.load(OUT/f'catalog_{name}.npz')
    nominal=np.stack([readw(z,pilot,pt,name) for z in ca['Z']])
    Z=np.stack([[d.material(shape,x)[0] for x in sign] for sign in X])
    b=np.stack([powers(Z[:,j],name) for j in range(M)])
    ref=optimize(P,b.mean(axis=0),legal)
    # Every static design satisfying both return equalities has expected D^2 <= max.
    maxD2_static=K*ref['upper']
    static_error_lb=ndtr(-.5*np.sqrt(maxD2_static))
    rows=[];dwells=[];distances=[];post=[];pilot_d2=[]
    for j,s in enumerate(support):
        r,t=expand(s,K-PILOT)
        rows.append(np.r_[pilot,r])
        dwells.append(np.r_[pt,t])
        assert max(abs(dwells[-1]@P[rows[-1]]))<1e-7
        distances.append(b[:,r]@t)
        post.append(np.stack([[readw(z,r,t,name) for z in col] for col in Z]))
        pilot_d2.append(b[j,pilot]@pt)
    rows=np.array(rows);dwells=np.array(dwells)
    tail=np.stack(distances,axis=1)
    post=np.stack(post,axis=2)
    pilot_d2=np.array(pilot_d2)
    assert d.rel(tail,np.sum(abs(post[0]-post[1])**2,axis=-1))<1e-9
    newwave=np.stack([[readw(z,pilot,pt,name) for z in col] for col in Z])
    # Pilot: classify by nearest unperturbed background, no help from true sign or address.
    u=nominal[None]-nominal[:,None]  # u[j,k]=nominal[k]-nominal[j]
    norm=la.norm(u,axis=2)
    unit=u/np.maximum(norm,1.e-12)[:,:,None]
    move=np.einsum('sjp,jkp->sjk',newwave-nominal[None],unit.conj()).real
    margin=norm[None]*.5-move
    margin[:,np.arange(M),np.arange(M)]=np.inf
    fail=np.minimum(1,ndtr(-margin).sum(axis=2))
    # Exact conditional pairwise error given pilot correctly classifies, tail noise independent.
    correct=ndtr(-np.sqrt(tail.diagonal())/2)
    error_upper=(fail+(1-fail)*correct).mean()
    # For each sign, summed conditional KL is at least half the following.
    kl_lower=(pilot_d2+(1-fail)*tail.diagonal()).mean(axis=1)
    G=float(kl_lower.min()/maxD2_static)
    # Repeated noisy validation. Class and sign construct observations; choices see received waves only.
    rng=np.random.default_rng(261213074)
    observed=np.zeros((2,M,TRIALS),int)
    decided=np.zeros_like(observed)
    empirical=np.zeros_like(observed,dtype=float)
    est=np.arange(M)
    template=post[:,est,est]
    vec=template[0]-template[1]
    center=template.mean(axis=0)
    for si in range(2):
        for j in range(M):
            y=newwave[si,j]+rng.standard_normal((TRIALS,newwave.shape[-1]))+1j*rng.standard_normal((TRIALS,newwave.shape[-1]))
            score=2*(y@nominal.T.conj()).real-np.sum(abs(nominal)**2,axis=1)[None]
            k=np.argmax(score,axis=1)
            y2=post[si,j,k]+rng.standard_normal((TRIALS,post.shape[-1]))+1j*rng.standard_normal((TRIALS,post.shape[-1]))
            sign=(((y2-center[k])*vec[k].conj()).real.sum(axis=1)<0).astype(int)
            observed[si,j]=k
            decided[si,j]=sign
            empirical[si,j]=pilot_d2[j]+tail[j,k]
    miss=(observed!=np.arange(M)[None,:,None]).sum()
    err=(decided!=np.arange(2)[:,None,None]).sum()
    out=dict(arm=name,weights=typ,lam=lam,amp=step,mu_min=X.min(),mu_max=X.max(),max_static_d2=maxD2_static,
             min_margin=margin.min(),class_miss_bound=fail.mean(),static_error_lb=static_error_lb,
             adaptive_error_ub=error_upper,error_mc=err/observed.size,n=observed.size,miss=int(miss),error_n=int(err),
             KLratio_lower=G,KLratio_mc=empirical.mean()/maxD2_static,
             min_w=dwells.min(),max_w=dwells.max(),min_mean=kl_lower.min(),lp_gap=ref['gap'])
    dest=OUT/f'finite_{name}_{typ}_{step:g}.npz'
    np.savez_compressed(dest,X=X,Z=Z,rows=rows,dwells=dwells,nominal=nominal,measured=newwave,
                tail=tail,pilot=pilot_d2,margin=margin,guess=observed.astype(np.int8),
                decision=decided.astype(np.int8),dual=ref['dual'],idx=ref['indices'],wt=ref['weights'])
    return out
def main():
    start=d.clock();rows=[]
    for name in ['S1','S2','S3']:
        m=model('S2' if name=='S3' else name,F)
        cal=calibration(name,F)
        for t,lam,step,x in cases():
            out=verify(name,cal,m,t,lam,step,x)
            rows.append(out)
            print(name,t,step,'G, L, U, MC',*[round(out[k],6) for k in ('KLratio_lower','static_error_lb','adaptive_error_ub','error_mc')],flush=True)
            outcsv('finite',rows)
        del m
    write_cost(start,'finite')
if __name__=='__main__':main()
