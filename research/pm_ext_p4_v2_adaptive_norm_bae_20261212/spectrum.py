"""Held-out derivative uses known geometry, no measured H wave. Only applied after locking pilot."""
from em import *
from a_metric import Metric
from scipy import linalg as la, sparse
from scipy.stats import chi2
def penalty(n):
    g=np.arange(n**3).reshape((n,)*3)
    a=np.concatenate([np.moveaxis(g,j,0)[:-1].ravel() for j in range(3)])
    b=np.concatenate([np.moveaxis(g,j,0)[1:].ravel() for j in range(3)])
    D=sparse.csr_matrix((np.tile([-1.,1.],len(a)),(np.arange(len(a)).repeat(2),np.column_stack((a,b)).ravel())),shape=(len(a),n**3))
    return .15*sparse.eye(n**3,format='csr')+3*(D.T@D)
def extent(j):
    i,k=UPPER
    z=np.zeros((16,16,j.shape[-1]),complex)
    z[i,k]=z[k,i]=j
    return z
def probe(s,d,ds,g):
    ids=np.setdiff1d(np.arange(16),ACTIVE)
    F=load_transfer(s[:16],ACTIVE,g)
    r=s[np.ix_([16,17],ids)]
    K=np.linalg.solve(np.eye(12)-g[:,:,None]*s[np.ix_(ids,ids)],g[:,:,None]*np.eye(12))
    return (np.einsum('rjb,cja->brca',d,F,optimize=True)+
            np.einsum('crk,kjb,cja->brca',r@K,ds[ids],F,optimize=True)).transpose(0,2,1,3)
def run(n,j):
    v=('ideal','coded')[j%2];key=f'n{n}_{j//2}_{v}';path=OUT/'spectra'/(key+'.npz')
    if path.exists():print('SAVED',path.relative_to(OUT),flush=True);return
    fs=models(n,False);clear(fs)
    start=time.perf_counter();cpu=time.process_time()
    with np.load(OUT/'legal'/(key+'.npz')) as z:
        x=z['x'].ravel();y=z['y'];sig=float(z['sigma']);delta=z['BAE'].ravel()-x
    with np.load(OUT/'legal'/f'design{n}.npz') as z:g=z['gamma']
    free=(x>1.e-3)&(x<5.499)
    aud=[f.solve(x.reshape((n,)*3),True,all_tangent=True) for f in fs]
    S=np.stack([a[0] for a in aud])
    J=np.vstack([ary(basis(s,ds[:,ten(free)],g[k],sig,v)).astype(float)
                for k,(s,ds,e,dh) in enumerate(aud[:4])])
    raw=training(S,g,v)
    r=np.concatenate([real_rows(take_upper(w)) for w in y-raw])/sig
    W=Metric(n,v,S[:4,:16],sig)
    P=penalty(n);grad=(P@x)[free];P=P[free][:,free].toarray()
    u,s,V=la.svd(J,full_matrices=False,check_finite=False)
    keep=s>1;U=u[:,keep];rank=keep.sum();d=len(r)-rank
    upper=chi2.isf(.001,d)
    gate=np.sum((r-U@(U.T@r))**2)
    A=U*s[keep];K0=U.T/s[keep,None]
    Q,R=la.qr(W.whiten(A),mode='economic')
    K=la.solve_triangular(R,W.whiten(Q,True).T)
    np.testing.assert_allclose(K@A,np.eye(rank),atol=1e-7)
    rng=np.random.default_rng(421477+n*100+j)
    noise=rng.normal(size=(len(r),512))
    detect=np.sum((noise-U@(U.T@noise))**2,axis=0)>upper
    matched=K0@noise
    # Positive definite damping on BAE directions, cap the precision loss at 3/4.
    # Under the matched linear null this is a conditional fall-back to a bounded metric.
    a=.25;G=W.whiten(A)
    Kcap=la.solve(a*A.T@A+(1-a)*G.T@G,a*A.T+(1-a)*W.whiten(G,True).T,assume_a='pos')
    np.testing.assert_allclose(Kcap@A,np.eye(rank),atol=1.e-7)
    den=np.sum(matched**2)
    base_vr=np.sum(K**2)/np.sum(K0**2)
    vr=np.sum(Kcap**2)/np.sum(K0**2)
    conditional=1+chi2.sf(upper,d+2)*(vr-1)
    blind=(Kcap@noise)
    ratio=np.sum(np.where(detect[None,:],blind,matched)**2)/den
    t={'size':len(x),'free':np.flatnonzero(free),'s':s,'n':n,'j':j,'view':v,'rank':rank,'alpha':.001,'dof':d,
       'threshold':upper,'detector':gate,'null_accept':int(np.sum(~detect)),
       'v1_vr':base_vr,'capped_vr':vr,'conditional_vr':conditional,'empirical_vr':ratio,
       'axis':V@delta[free],'sdev':W.sdev,'forward_defect':max(p[2] for p in aud)}
    fit=W.whiten(J);Ht=J.T@J;Hw=fit.T@fit
    t['curvature']=(np.linalg.norm(fit@V.T,axis=0)/np.maximum(s,1.e-12))**2
    # Use the same tangent for both interventions and retain signed cross terms.
    steps=[]
    for name,L,h in [('heat',J,r),('mean',J,r-W.mu),('scalar',J/W.sdev,r/W.sdev),
                     ('cov',fit,W.whiten(r)),('both',fit,W.whiten(r-W.mu))]:
        dx=la.solve(L.T@L+P,L.T@h-grad,assume_a='pos')
        step=np.zeros_like(x);step[free]=dx
        t[name+'_dx']=step;t[name+'_axis']=V@dx
        steps.append(step)
    # Exact partitions include fixed coordinates and a possible free right nullspace.
    masks=[s<=1,(s>1)&(s<=10),(s>10)&(s<=100),s>100]
    cut=[]
    for m in masks:
        one=np.zeros_like(x);one[free]=V[m].T@t['axis'][m];cut.append(one)
    cut.append(delta-sum(cut))
    steps.extend(cut);steps.append(delta)
    allsteps=np.stack(steps,axis=1)
    h1,h2=waves(S,g);t.update(h1=h1,h2=h2,parts=allsteps[:,5:-1])
    pred=[]
    for i,(z,ds,e,dh) in enumerate(aud):
        dp=extent(ary(ds).astype(complex)@allsteps)
        if i<4:
            change=probe(z,dh.astype(complex)@allsteps,dp,g[i])
            pred.append(change)
            if i==0:
                eps=1.e-5;stack=np.vstack([dp[:,:,-1],dh.astype(complex)@delta])
                fd=(held_probe_response(z+eps*stack,g[i])-held_probe_response(z-eps*stack,g[i]))/(2*eps)
                t['probe_fd']=rms(fd-change[-1])/rms(change[-1])
                assert t['probe_fd']<1.e-6
        else:
            E=load_transfer(z[:16],ACTIVE,g[4])
            t['dh2']=np.einsum('cja,jkb,ckd->bcad',E,dp,E,optimize=True)
    t['dh1']=np.stack(pred,axis=1)
    for k in ('dh1','dh2'):np.testing.assert_allclose(t[k][5:-1].sum(0),t[k][-1],atol=1e-10)
    t.update(wall=time.perf_counter()-start,cpu=time.process_time()-cpu,gpu_mem=gpu_mem(),device=th.cuda.get_device_name() if DEVICE=="cuda" else DEVICE)
    print('local',key,rank,len(x),round(gate/d,3),round(ratio,5),round(t['wall'],2),flush=True)
    save(path,**t)
if __name__=='__main__':
    hardware()
    for n in map(int,sys.argv[1:]):
        for j in range(12):run(n,j)
    print('spectrum complete',flush=True)

