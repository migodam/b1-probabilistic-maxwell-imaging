"""Offline particle dictionary and label-free adaptive policy on the original 544-code pool."""
from common import *
from scipy.linalg import eigh
M=512
RANK=16
def generate_particles(seed=712123512):
    rng=np.random.default_rng(seed)
    grid=center_grid(24).reshape(-1,3)
    samples=[]
    for j in range(M):
        n=1+j%2
        total=rng.uniform(.03,.08)
        frac=rng.uniform(.3,.7) if n==2 else 1.
        radii=(total*np.array([frac,1-frac][:n])*3/(4*np.pi))**(1/3)
        levels=rng.uniform(1.8,4.,size=n)
        while True:
            centers=rng.uniform(-.5+radii[:,None],.5-radii[:,None],size=(n,3))
            if n==1 or np.linalg.norm(centers[0]-centers[1])>radii.sum():break
        x=np.zeros(len(grid))
        for rad,lev,c in zip(radii,levels,centers):
            x[((grid-c)**2).sum(1)<=rad**2]=lev
        samples.append(x.reshape(6,4,6,4,6,4).mean(axis=(1,3,5)).ravel())
    return np.asarray(samples)
def library(work):
    dst=work/'ensemble'
    dst.mkdir(exist_ok=True)
    if (dst/'library.npz').exists():return
    start=perf_counter()
    public=read(work/'public.npz')
    m=Verified(build_model(CONFIG,public))
    x=generate_particles()
    W=np.empty((M,N,20))
    for j,q in enumerate(x):
        s=z_to_s(m.forward(q)[0])[0]
        W[j]=realwave(load(s,ACTIVE4,public['gamma'])[0])-public['wave0']
        if (j+1)%128==0:progress(f'{j+1}/{M} auxiliary particles')
    t=perf_counter()
    delta=(W-W.mean(0)).reshape(M,-1)
    val,U=eigh(delta@delta.T,check_finite=False)
    Z=U[:,::-1][:,:RANK]*np.sqrt(M)
    B=(delta.T@Z/M).reshape(N,20,RANK)
    H=B.transpose(0,2,1)@B
    residual=float(np.linalg.norm(delta-Z@B.reshape(-1,RANK).T)/np.linalg.norm(delta))
    v=float(val[-RANK:].sum()/val.sum())
    assert abs(residual**2+v-1)<1e-8
    np.testing.assert_allclose(Z.T@Z/M,np.eye(RANK),atol=1e-10)
    stats=dict(n=M,rank=RANK,seed=712123512,energy_fraction=v,relative_residual=residual,
               max_residual=m.max_residual,max_reciprocity=m.max_reciprocity,calls=m.calls,utc=now(),
               setup_forward_s=t-start,pod_s=perf_counter()-t,freeze=hashfile(HERE/'ensemble/FREEZE_ZH.md'))
    write_npz(dst/'library.npz',x=x,W=np.ascontiguousarray(W.transpose(1,0,2)),Z=Z,B=B,H=H)
    stats.update(sha256=hashfile(dst/'library.npz'))
    write_json(dst/'library.json',stats)
    progress(stats)

def temper(sse):
    cost=.5*(sse-sse.min())
    def distribution(a):
        weights=np.exp(-a*cost)
        weights/=weights.sum()
        return weights,1/np.sum(weights*weights)
    w,e=distribution(1.)
    if e>=32:return .98*w+.02/M,1.
    lo=0.;hi=1.
    # Scale to the first 32 residuals to retain precision near zero.
    b=np.partition(cost,32)[32]
    if b>0:
        hi=min(1.,64./b)
        while distribution(hi)[1]>=32 and hi<1:hi=min(1.,hi*2)
    for _ in range(36):
        alpha=.5*(lo+hi)
        p,e=distribution(alpha)
        if e>=32:lo=alpha
        else:hi=alpha
    return .98*distribution(lo)[0]+.02/M,lo

def evaluate_codes(pub,lib,observed,pending,raw,dwell,snr,static=False):
    start=perf_counter()
    n=len(observed)
    ids=np.r_[observed,pending]
    sg=predict_sigma(snr,dwell)
    if static:w=np.full(M,1/M);alpha=0.
    else:
        residual=realwave(raw)-pub['wave0'][observed]
        rawdiff=lib['W'][observed]-residual[:,None,:]
        sse=np.einsum('imj,imj,i->m',rawdiff,rawdiff,1/sg[:n]**2)
        w,alpha=temper(sse)
    Z=lib['Z'];mu=w@Z
    centered=Z-mu
    C=(centered.T*w)@centered
    factors=1/sg**2
    factors[:n]*=1-alpha
    Q=np.linalg.inv(C)+np.einsum('i,ijk->jk',factors,lib['H'][ids])
    mean=w@lib['x'];var=w@(lib['x']**2)-mean**2
    fit=perf_counter()
    remaining=np.ones(N,bool);remaining[ids]=False
    first=next(int(i) for i in pub[f'empty_{snr}_24'] if remaining[i])
    scale=1/predict_sigma(snr,t0(24))**2
    H=lib['H']*scale
    chosen=[];gains=[]
    def ld(A):
        return 2*np.log(np.linalg.cholesky(A).diagonal(axis1=-2,axis2=-1)).sum(axis=-1)
    base=ld(Q)
    for j in range(4):
        if j==0:
            i=first
            nxt=ld(Q+H[i])
        else:
            scores=ld(Q[None]+H)
            scores[~remaining]=-np.inf
            i=int(scores.argmax());nxt=scores[i]
        gains.append(float(nxt-base))
        base=nxt
        chosen.append(i);remaining[i]=False;Q+=H[i]
    out=np.array(chosen,dtype=int)
    packet=pub['codes'][out].astype(np.uint8,order='C').tobytes()
    log=dict(posterior_s=fit-start,rank_s=perf_counter()-fit,alpha=alpha,ess=float(1/(w@w)),
             gain=sum(gains),n_candidates=N,n_reserved=1,eligible=N-len(ids),new_fullwave_solves=0)
    return out,packet,mean,var,w,log

def static_paths(pub,lib,snr):
    planned={}
    for name in ('uniform','p_static'):
        start=perf_counter()
        ids=pub[f'empty_{snr}_24'][:4].copy()
        for n in range(4,24,4):
            sg=predict_sigma(snr,t0(24))
            if name=='uniform':
                J=pub['J'][ids].reshape(-1,216)/sg
                C=np.linalg.inv(pub['prior']+J.T@J)
                scaled=sg**2/C.diagonal()
                remaining=np.ones(N,bool);remaining[ids]=False
                for j in range(4):
                    if j==0:i=next(int(z) for z in pub[f'empty_{snr}_24'] if remaining[z])
                    else:
                        score=np.log1p(pub['FI']/scaled).mean(1)
                        score[~remaining]=-np.inf
                        i=int(np.argmax(score))
                    remaining[i]=False;ids=np.r_[ids,i]
                    scaled+=pub['FI'][i]
            else:
                use=evaluate_codes(pub,lib,ids,np.empty(0,dtype=int),None,np.full(n,t0(24)),snr,True)[0]
                ids=np.r_[ids,use]
        planned[name]=dict(ids=ids.tolist(),setup_s=perf_counter()-start)
    return planned
if __name__=='__main__':library(WORK if len(sys.argv)==1 else Path(sys.argv[1]))
