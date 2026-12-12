"""Offline, exact eigendecomposition at the coarse-fit cutoff and fine material.
Frequencies are either six original training frequencies, or exactly tuned to
the first port-visible and first non-driven *empty-cavity* resonances.
"""
from model import *
def radius(a):
    return float(np.max(abs(np.linalg.eigvals(a))))
def second_floor(v,dark,q,alpha,b):
    # Joint constraint from the first trace and real part of the second trace.
    n=len(v);r=np.linalg.eigvalsh(v).max()
    s=np.linalg.eigvalsh(v[np.ix_(dark,dark)])
    z=b/alpha
    a=q*s.sum()
    delta=-z.imag*v.trace()
    ell=max(q*s.max()+z.imag*r,0.)
    floor=max(0.,(a-delta)/n)
    def necessary(t):
        energy=q*r*max(0.,n*t+delta-a)
        return n*t*t+(np.sqrt(energy)+z.real*norm(v))**2-ell**2
    if necessary(floor)>=0:return abs(alpha)*floor
    high=max(1.,ell)
    for _ in range(56):
        mid=(floor+high)/2
        if necessary(mid)<0:floor=mid
        else:high=mid
    return abs(alpha)*floor
def window(v,dark,q,f,b):
    n=len(v);r=np.linalg.eigvalsh(v).max()
    s=np.linalg.eigvalsh(v[np.ix_(dark,dark)])
    def margin(u):
        h=q/(1+u*u)
        eta=b*.006*np.sqrt(1+u/q)/f
        remaining=n+eta*v.trace()-h*s.sum()
        if remaining<0:return True
        ell=max(h*s.max()-eta*r,0.)
        bound=np.sqrt(q*r*remaining)+b*norm(v)+u*h*norm(s)
        return ell**2>n+bound**2
    if not margin(0.):return 0.,0.,0.
    lo,hi=0.,1.
    for _ in range(40):
        mid=(lo+hi)/2
        if margin(mid):lo=mid
        else:hi=mid
    # Round inward so strict inequalities have a positive margin at the endpoints.
    lo=np.floor(lo*1000.)/1000.
    return lo,f/np.sqrt(1+lo/q),f/np.sqrt(1-lo/q)
def run():
    out=[];intervals=[]
    _,lam=basis(2)
    freq=np.r_[FREQ[:-1],np.sqrt(lam[[0,M]])]
    labels=['train']*6+['bright','hidden']
    eye=np.eye(len(lam))
    P=np.diag(np.r_[np.ones(M),np.zeros(len(lam)-M)])
    for p in sorted((BASE/'24/vault').glob('*.npz')):
        with np.load(p) as z:v=z['mat']
        for q in [5,20,100,500,2000]:
            for f,role in zip(freq,labels):
                X=(1+.002j*3/f)*v
                for h,name in [(0.,'open'),(H0,'physical'),(2.55,'damped')]:
                    g=np.diag(1./(lam/f**2-1-1j/q-1j*h*P.diagonal()))
                    r=dict(case=p.stem,Q=q,fGHz=f,role=role,load=name,h=h,
                        gnorm=norm(g,2),born=radius(X@g))
                    for b in (0.,.6,1.,6.):
                        Vb=solve(eye+b*v,v)
                        alpha=1+.002j*3/f
                        a=Vb@(alpha*g+b*eye)
                        label='cie'+str(round(b*10)) if b else 'born'
                        r[label]=radius(a)
                        dark=(np.isclose(lam,f**2,rtol=1e-11,atol=1e-12)&(np.arange(len(lam))>=M))
                        weight=Vb.diagonal()[dark].sum()
                        penalty=b*alpha.imag*Vb.trace()/abs(alpha)**2
                        bd=abs(alpha)*max(0.,q*weight-penalty)/len(lam)
                        r[label+'_floor']=bd
                        if role=='hidden':
                            r[label+'_Qcrit']=(len(lam)/abs(alpha)+penalty)/weight
                            r[label+'_slope']=abs(alpha)*weight
                            r[label+'_bound']=second_floor(Vb,dark,q,alpha,b)
                            assert bd-1e-10<=r[label+'_bound']<=r[label]+1e-10
                            if name=='open':
                                u,lo,hi=window(Vb,dark,q,f,b)
                                intervals.append(dict(case=p.stem,Q=q,beta=b,fGHz=f,
                                    first=bd,lower=r[label+'_bound'],u=u,lo=lo,hi=hi,widthMHz=1000*(hi-lo)))
                        assert bd<=r[label]+1e-10
                    S=solve(eye-1j*X,eye+1j*X)
                    pr=S@solve(g+1j*eye,g-1j*eye)
                    T=(eye+pr)/2
                    D=eye-T
                    assert norm(D-1j*solve(eye-1j*X,(eye-X@g))@np.linalg.inv(g+1j*eye))<1e-10
                    r.update(pr=radius(pr),dr=radius(T),normdr=norm(T,2),
                        nu=np.linalg.eigvalsh((D+D.conj().T)*.5).min(),sigma=np.linalg.svd(D,compute_uv=False).min())
                    assert r['normdr']**2+r['sigma']**2<=1+1e-10 and r['dr']<1+1e-10
                    out.append(r)
    assert len(out)==1080
    save_csv(HERE/'evidence/spectra.csv',out)
    save_csv(HERE/'evidence/intervals.csv',intervals)
    table=[]
    for q in (5,20,100,500,2000):
        for lab in ('train','bright','hidden'):
            for load in ('open','physical','damped'):
                t=[r for r in out if r['Q']==q and r['role']==lab and r['load']==load]
                m=dict(Q=q,role=lab,load=load,n=len(t))
                for k in ('gnorm','born','cie6','cie10','cie60','dr','normdr','nu'):
                    a=np.array([r[k] for r in t])
                    m[k]=np.median(a);m[k+'_max']=a.max()
                    if k not in ('gnorm','nu'):m[k+'_lt1']=int((a<1).sum())
                table.append(m)
                if q==500:print(lab,load,*[round(m[k],5) for k in ('gnorm','born','cie60','dr','dr_max')],
                    *[m[k+'_lt1'] for k in ('born','cie6','cie10','cie60','dr')])
    save_csv(HERE/'evidence/spectral_summary.csv',table)
if __name__=='__main__':run()
