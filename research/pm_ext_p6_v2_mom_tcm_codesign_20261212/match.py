"""Match two raw RMS returns, per tone, by physical series reactance settings."""
from study import *
lo=np.r_[np.full(5,-200.),20.,np.full(8,-125.)]
hi=np.r_[np.full(5,200.),240.,np.full(8,125.)]
initial=np.r_[np.zeros(5),60.,np.zeros(8)]
def jac_load():
    p=np.zeros((20,12,14))
    p[:,active,:4]=np.eye(4)
    p[:,hidden,4]=1
    p[:,hidden,5]=CODES-1
    p[:,hidden,6:]=np.eye(8)
    return p
TL=jac_load()
def adj(z,zb,f,x):
    l=impedance(x,f)
    s,i=drive(z,l);u,j=drive(zb,l)
    v=upper(u-s)
    # nonconjugate dS/dZ; sum real energy cotangent over upper triangle
    grad=np.zeros_like(s); grad[:,U[0],U[1]]=v.reshape(len(l),-1).conj()
    dot=lambda I:np.sum(I*(I@grad),axis=2)
    q=np.sum(abs(v)**2)
    gv=-.5*np.einsum('kp,kpt->t',(dot(j)-dot(i)).imag,TL)/q
    d=l[0].copy();d[list(hidden)]=rest(f)
    Y=la.inv(z+np.diag(d));b=-100*Y[np.ix_(active,hidden)]
    t=l[:,hidden]-1j*rest(f).imag
    g=(t-50)/(t+50)
    y=(b[None]*g[:,None])@b.T
    p=np.sum(abs(y)**2)
    u0=np.einsum('kab,bj->kaj',y.conj(),b)
    gb=2*np.einsum('kaj,kj->aj',u0,g)
    gg=np.einsum('kaj,aj->kj',u0,b)
    g0=-np.einsum('kj,kjt->t',(gg*100/(t+50)**2).imag,TL[:,hidden])/p
    g0[:4]+=np.einsum('pa,aj,pj->p',Y[np.ix_(active,active)],gb,b).imag/p
    return np.array([10*np.log10(p/y.size),10*np.log10(q/v.size)]),np.stack([g0,gv])*(20/np.log(10))
def project(z,zb,f,x,goal,imax=18,tol=1e-7):
    y=np.clip(x,lo,hi)
    fail=0
    for it in range(imax):
        y0,J=adj(z,zb,f,y)
        diff=goal-y0
        if np.max(abs(diff))<tol:return y,it
        step=J.T@np.linalg.solve(J@J.T+np.eye(2)*1e-9,diff)
        ratio=max(1,np.max(abs(step))/55)
        ok=False
        for fac in (1.,.4,.1):
            t=np.clip(y+fac*step/ratio,lo,hi)
            if la.norm(goal-echo(z,zb,impedance(t,f),f))<la.norm(diff):
                y=t;ok=True;break
        if not ok:break
    return None,it
def calibrate(name,f,g=None,level='main'):
    a=get(name,f,level,6,g)
    t=material(a,ball(6))[0]
    return a[0],t
def reference(level='main'):
    return {f:echo(*calibrate('original',f,level=level),loads(baseline(),f),f) for f in freqs}
def target(x,f):
    l=impedance(x,f)
    return np.min(l.imag),np.max(l.imag)
def risk(At,Ht):
    mat=At+REG
    C=la.cho_solve(la.cho_factor(mat),np.eye(len(mat)))
    return np.sqrt(np.trace(C)/len(mat)),np.sqrt([(C*hh).sum() for hh in Ht])
L=prior(5)
REG=L.T@L
def features(m,zball,f):
    z,e,G,q=m
    # actual ball field, calibrated on a 6^3 grid; predict tangent at 5^3
    z1,e1=material(m,ball(5))
    sh,ih=matched(z1,f)
    H=real(jac(e1,ih[None,:,hidden],q))
    norm=la.norm(unobs(matched(zball,f)[0]-matched(z,f)[0]))
    return z1,e1,q,H.T@H/norm**2,norm
def gram(z,e,q,x,f):
    l=impedance(x,f)
    _,i=drive(z,l)
    A=real(jac(e,i,q))/SIG
    return A.T@A/len(freqs)
def project_set(name,f,goal,n,seed,g=None):
    rng=np.random.default_rng(seed)
    z,zb=calibrate(name,f,g)
    m=get(name,f,'main',5,g)
    a,e,q,H,norm=features(m,zb,f)
    roots=[]; allgram=[]; scores=[]; niter=[]; base=[]
    for j in range(n):
        s=initial if j==0 else initial+rng.normal(size=14)*rng.choice([.5,1.,2.])*np.r_[[42.]*4,55.,75.,[43.]*8]
        x,it=project(z,zb,f,s,goal)
        niter.append(it)
        if x is None:continue
        A=gram(a,e,q,x,f)
        u,h=risk(A*len(freqs),[H])
        roots.append(x);allgram.append(A);scores.append([u,h[0],2*np.log(np.diag(la.cholesky(A+REG))).sum()])
        base.append(j)
    return dict(x=np.array(roots),A=np.array(allgram),H=H,scores=np.array(scores),launch=np.array(base),
                iters=niter,norm=norm)
def main(n=56):
    goals=reference()
    print(goals,flush=True)
    rows=[]
    for i,(name,g) in enumerate(designs().items()):
        if clearance(g)<.0001:continue
        for t,f in enumerate(freqs):
            root=SCR/'search'/name
            root.mkdir(exist_ok=True,parents=True)
            dest=root/f'{f}.npz'
            t0=clock()
            if not dest.exists():
                s=project_set(name,f,goals[f],n,120612+t)
                np.savez(dest,**s)
            else:s=dict(np.load(dest))
            row=dict(name=name,f=f,tries=n,success=len(s['x']),power=db(s['norm']/6),
                 material=min(s['scores'][:,0]) if len(s['x']) else None,
                 held=min(s['scores'][:,1]) if len(s['x']) else None,**runtime(t0))
            rows.append(row)
            print(name,f,row['success'],row['material'],row['held'],row['power'],flush=True)
            table(DATA/'projection.csv',rows)
if __name__=='__main__':main()
