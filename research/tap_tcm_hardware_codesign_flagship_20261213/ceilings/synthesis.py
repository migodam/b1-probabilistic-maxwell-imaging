"""Supplementary synthetic dictionary of local changes. No image labels."""
from common import *
from scipy.optimize import linprog

def spots(m,fr,design,count=192,lam=.1,coarse=False,seed=261213072):
    x0=np.full(P,.45)
    z,E=d.material(m,x0)
    k=2*d.jac(E,np.eye(12)[None],m[-1])
    l,s,r=ss(real(k))
    c=k@r
    nt=16 if design=='S3' and fr!=3. else 1
    rng=np.random.default_rng(seed)
    groups=np.array([p*N+rng.choice(N,count//nt,replace=False) for p in range(nt)]).ravel()
    _,ii=scan(z,ALL[groups%N],fr,groups//N,design)
    ops=op(ii)
    M=ops@c/SIG
    MW=np.concatenate((M.real,M.imag),axis=1)
    u,t,v=la.svd(MW.reshape(-1,r.shape[1]),full_matrices=False)
    scale=1/np.sqrt(t**2/count+lam**2)
    h=(v.T*scale)@v
    L=MW@h
    vec,sing=np.linalg.eigh(L@L.transpose(0,2,1))
    v=np.einsum('it,itj->ij',sing[:,:,-1],L)@h
    v/=la.norm(v,axis=1)[:,None]
    vectors=v@r.T
    dd=c@v.T/SIG
    b=[]
    for p in range(nt):
        cells=(np.arange(N)[::16] if coarse else np.arange(N))
        fwd,ii=scan(z,ALL[cells],fr,p,design)
        score=[]
        for parts in np.array_split(ii,4):
            response=op(parts)@dd
            score.append(np.sum(abs(response)**2,axis=1))
        b.append(np.vstack(score))
    return x0,vectors,np.vstack(b),z
def optimalmix(b,keep=0):
    # Find an average over candidate sector strengths whose static ceiling is minimal.
    j=b.max(axis=0)>keep**2
    bp=b[:,j]
    scale=bp.max(axis=0)
    a=bp/scale
    n=a.shape[1]
    cost=np.r_[np.zeros(n),1.]
    idx=[int(a.mean(axis=1).argmax())]
    for k in range(800):
        ids=np.asarray(idx)
        C=np.column_stack((a[ids],-np.ones(len(ids))))
        opt=linprog(cost,A_ub=C,b_ub=np.zeros(len(ids)),A_eq=np.r_[np.ones(n),0][None],b_eq=[1.],method='highs')
        assert opt.success
        score=a@opt.x[:-1]
        ix=int(score.argmax())
        if score[ix]<=opt.x[-1]+5e-7:break
        idx.append(ix)
    selected=opt.x[:-1]>1e-6
    mix=np.flatnonzero(j)[selected]
    weights=opt.x[:-1][selected]
    return mix,weights,1/score.max(),k
def rough():
    for fr in [2.7,3.15,3.5]:
        m=model('S1',fr)
        for lam in [1,.1,.01]:
            x0,V,B,z=spots(m,fr,'S3',count=128,lam=lam,coarse=True)
            pa=np.sqrt(B.max(axis=0))
            print(fr,lam,'peaks',np.percentile(pa,[0,10,50,90,100]),flush=True)
            for thresh in [0,3,10]:
                if pa.max()<=thresh:continue
                mix,w,g,it=optimalmix(B,thresh)
                print('>',thresh,'streams',len(mix),'minimax',g,'iters',it,flush=True)
if __name__=='__main__':rough()
