"""Whitened 8³ active spectra, matched hidden port coverage, routing controls."""
from modes import *
import hardware as h
ARMS=('S1','S2','S3')
def task(name,f):
    l,ix,w,g=h.config(name,f)
    assert len(w)==h.K and abs(w.sum()-h.K)<1.e-7 and min(w)>=0
    if f==3.:assert (ix==h.ACTIVE).all()
    return l,ix,w,h.SIG,g,h.drive,50+h.tune(f)
def from_data(name):
    return [np.load(paths(name,f)[2]) for f in h.FS]
def ablation(name):
    # Switches off. Colors are preserved on the physical channels
    # that would otherwise be exchanged with the central feeds.
    out=[]
    for f in h.FS:
        c,r,w=h.plan(name,f)
        r=np.broadcast_to(r,len(c))
        restored=[]
        for code,route in zip(c,r):
            u=np.zeros(12,dtype=int);u[h.OTHERS[route]]=code
            for a,b in zip(h.ACTIVE,h.ROUTES[route]):u[a],u[b]=u[b],u[a]
            restored.append(u[h.OTHERS[0]])
        l,ix=h.states(f,np.array(restored),0)
        with np.load(paths(name,f)[0]) as x:
            i=h.drive(x['z'],l,ix)[1]
            J=d.jac(x['e'],i,x['q'])
            out.append(scaled(J,w,h.SIG))
    return np.vstack(out)
def asrank(s):
    return int((s>=1.).sum())
def summary(s):
    p=s*s/(s@s)
    return dict(rank=asrank(s),r2=asrank(s/2.),r05=asrank(s*2.),first=p[0],pr=1/(p@p),
                s1=s[0],above=s[asrank(s)-1] if asrank(s)>0 else 0.,below=s[asrank(s)] if asrank(s)<len(s) else 0.)
def metric(A,H,H0):
    _,s,V=la.svd(A,full_matrices=False,check_finite=False)
    O,E=proj(A)
    so,se=la.svdvals(O),la.svdvals(E)
    sh=la.svdvals(H)
    rank=asrank(s);P=V[:rank].T
    def cover(K):
        Q=K@P
        leak=la.norm(K-Q@P.T)/la.norm(K)
        T=Q/s[:rank]
        return leak,la.norm(T),la.svdvals(T)[0]
    leak,tau,tmax=cover(H);leak0,tau0,tmax0=cover(H0)
    return dict(**summary(s),rOdd=asrank(so),rEven=asrank(se),
            odd_fraction=la.norm(O)**2/la.norm(A)**2,odd_max=so[0],rH3=asrank(sh),
            weak=leak,tau=tau,tmax=tmax,weak_S1=leak0,tau_S1=tau0,tmax_S1=tmax0), (s,so,se,sh)
def combine(name):
    start=d.clock()
    rows=[];scores=[];data={}
    raw=from_data(name)
    H=raw[h.FS.index(3.)]['hidden']
    with np.load(paths('S1',3.)[2]) as x:H0=x['hidden']
    def stack(k):return np.vstack([z[str(k)] for z in raw])
    full=stack('all')
    direct=stack('direct')
    residual=rel(full,direct)
    assert residual<1e-8
    m,sig=metric(full,H,H0)
    data.update(dict(zip(('s','s_odd','s_even','s_h3'),sig)))
    designs={'main':full}
    if name=='S3':
        X=ablation('S3')
        designs.update(no_route=X*h.GAIN**2,no_route_lossless=X,lossless=full/h.GAIN**2)
    for label,W in designs.items():
        summaryW,sigW=metric(W,H,H0) if label!='main' else (m,sig)
        scores.append(dict(name=name,case=label,**summaryW))
    for cut in TAGS:
        A=stack(cut)
        s=la.svdvals(A,check_finite=False)
        data['cut_'+cut]=s
        worst=la.svdvals(A-direct,check_finite=False)[0]
        rows.append(dict(name=name,cut=cut,**summary(s),rel=rel(A,direct),
                         spectral=worst,lower=int(np.sum(s-worst>=1.)),
                         upper=int(np.sum(s+worst>=1.))))
    assert rows[-1]['rank']==m['rank']
    # Leave out one tone without extending the dwell at other tones.
    tones=[]
    for j,f in enumerate(h.FS):
        J=raw[j]['all']
        W=np.vstack([w['all'] for k,w in enumerate(raw) if k!=j])
        sol=la.svdvals(J);swo=la.svdvals(W)
        O,_=proj(J);ow,_=proj(W)
        tones.append(dict(name=name,GHz=f,single=asrank(sol),single_odd=asrank(la.svdvals(O)),
                          retained=asrank(swo),lost=m['rank']-asrank(swo),remaining_odd=asrank(la.svdvals(ow))))
        data['tone_'+freqstr(f)]=sol
    for f in raw:f.close()
    np.savez_compressed(DATA/f'{name}_spectrum.npz',**data)
    d.dump(DATA/f'{name}_statistics.json',dict(main=scores[0],cost=d.runtime(start)))
    return scores,rows,tones
def merge():
    scores=[];trunc=[];tones=[];assembly=[];steps=[]
    for name in ARMS:
        s,t,f=combine(name)
        scores.extend(s);trunc.extend(t);tones.extend(f)
        for freq in h.FS:
            stem=paths(name,freq)[1]
            steps.append(json.loads(stem.read_text()))
            if name!='S3':
                assembly.append(json.loads(stem.with_name(stem.stem+'_assembly.json').read_text()))
    d.table(DATA/'assembly.csv',assembly)
    d.table(DATA/'active.csv',scores)
    d.table(DATA/'truncation.csv',trunc)
    d.table(DATA/'tones.csv',tones)
    d.table(DATA/'validation.csv',steps)
    print('Main and controls',scores,flush=True)
if __name__=='__main__':
    kernel()
    for name in sys.argv[1:] or ARMS:
        if name=='merge':continue
        for f in h.FS:calculate(name,f,task(name,f))
    if 'merge' in sys.argv or len(sys.argv)==1:merge()

