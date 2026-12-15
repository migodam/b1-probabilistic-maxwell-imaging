"""Finite-port sufficient tests. Read sealed estimates only for Probe metadata and offline direction checks."""
from readout import *
def bound(coef,mass):
    """Minimum of c'x on 0<=x<=12, sum x >= mass, box vertices and one fraction."""
    s=np.sort(coef)
    v=max(mass/12.,float((s<0).sum()))
    k=int(v)
    return 12*(s[:k].sum()+((v-k)*s[k] if k<len(s) else 0.))
def budget(g,r,mass):
    return bound(g-r,mass)-.025*(g+r).sum()
def critical(g,r):
    n=len(g)
    if budget(g,r,n*12)<=0:return np.nan
    lo=0.;hi=12.
    for _ in range(42):
        mid=(lo+hi)*.5
        if budget(g,r,mid*n)>0:hi=mid
        else:lo=mid
    return hi
def diagnosis(st,S,dx,eps,U,h,freeze):
    T,W,alpha=st.T[0],st.W[0],st.sys.alpha[0]
    V=ct(U);D0=st.sys.D[0,:,:M,:M]
    E,R=D(V,h)
    E0,L=D(T,h)
    denom=(E-D(D0,h)[0]).flatten(1).norm(dim=-1)
    Y=E-E0
    P,Q=W@L,W@(R if freeze else L)
    p,q=(z.unflatten(1,(-1,3)) for z in (P,Q))
    J=t.einsum('fnki,fnkj->fnij',p,q)*alpha[:,None]
    if freeze:
        # The frozen derivative on the right contains the measured L_U.
        # Holding both weights fixed makes the residual perturbation linear.
        radii=eps*t.linalg.matrix_norm(L,2)*t.linalg.matrix_norm(R,2)
    else:radii=eps*t.linalg.matrix_norm(R,2)
    grad=(J.conj()*Y[:,None]).real.sum((-1,-2))
    radius=t.linalg.vector_norm(J,dim=(-2,-1))*radii[:,None]
    # Rank-one observable channel determined by a uniform probe. No material labels in its selection.
    a,s,b=t.linalg.svd(J.sum(1))
    atom=a[:,:,0,None]@b[:,None,0]
    j=t.einsum('fnij,n->fij',J,ct(dx))
    def decomposition(Z):
        z=(atom.conj()*Z).sum((-1,-2))
        tail=Z-z[:,None,None]*atom
        return z,tail.flatten(1).norm(dim=-1)
    z,w=decomposition(j);y,e=decomposition(Y)
    lead=(z.conj()*y).real;mix=w*e
    mag=j.flatten(1).norm(dim=-1)
    leak=mag*radii
    exact=(j.conj()*Y).real.sum((-1,-2))
    assert bool(((exact-lead).abs()<=mix+1e-12).all())
    out=[]
    for ii in range(-1,len(T)):
        weights=denom.reciprocal() if ii==-1 else eye(len(T))[ii]
        ws=weights**2
        g=(ws@grad).cpu().numpy();r=(ws@radius).cpu().numpy()
        sc=norm(dx)*norm(g);meas=float(ws@exact)
        np.testing.assert_allclose(dx@g,meas,rtol=1e-7,atol=1e-10)
        def si(x):return float(ws@x)/sc
        out.append(dict(delta=h,method='Frozen' if freeze else 'VPD',tone=ii,ratio=float(st.sys.f[ii]/fc) if ii>=0 else -1.,
          cosine=meas/sc,leading=si(lead),overlap=si(mix),noise=si(leak),
          lower=si(lead-mix-leak),upper=si(lead+mix+leak),
          positive=int((g-r>0).sum()),negative=int((g+r<0).sum()),n=len(g),
          plus_mean=critical(g,r),minus_mean=critical(-g,r),
          plus05=budget(g,r,.5*len(g))/sc,minus05=budget(-g,r,.5*len(g))/sc,
          plus10=budget(g,r,len(g))/sc,minus10=budget(-g,r,len(g))/sc,
          noise_bound=eps,mean_true=dx.mean()+.025))
    return out
def study(label):
    for b in range(BATCHES[label]):
        assert all(entry(label,b,m).is_file() for m in ARMS[label])
    out=A/('grade_'+label);out.mkdir(exist_ok=True,parents=True)
    rows=[];old=None;n=dims(label)[0]
    for b in range(BATCHES[label]):
        items,vault,ids,families=records(label,b)
        with np.load(packet(label,b)) as r:f=r['f'];S=r['S'];q=int(r['q'])
        if old!=(q,tuple(f)):
            sy=calibrated(q,f,n)
            st=State(sy,rt(np.full((1,n**3),.025)),2)
            assert float(st.error.max())<1.e-7
            old=q,tuple(f)
        probe_data=json.loads(entry(label,b,'Probe').with_suffix('.json').read_text())
        blank=sy.D[0].cpu().numpy()
        for j,rec in enumerate(items):
            U=(S[j]-ZERO*np.eye(M))/GAIN
            x=project(vault[j]['x'],n).ravel()
            nu=10**(-rec[-1]/20)
            eps=norm(U-blank)*nu/(1-nu)
            u=(U+U.swapaxes(-2,-1))/2
            for h in sorted(set([0.,1.5,12.,probe_data['peak'][j]])):
                for freeze in ([False,True] if h in (1.5,12.) else [False]):
                    for z in diagnosis(st,S[j],x-.025,eps,u,h,freeze):
                        rows.append(dict(oid=ids[j],obj=rec[0],band=1+b//2 if label=='bands' else 3,chosen_peak=probe_data['peak'][j],**z))
        print('finite-port',b,flush=True)
    save_csv(out/'direction.csv',rows)
if __name__=='__main__':
    for key in sys.argv[1:]:study(key)
