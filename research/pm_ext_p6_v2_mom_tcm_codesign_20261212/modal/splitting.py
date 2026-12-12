"""Rank-one reactive splitting of a symmetric, loaded, finite-strip cavity."""
from common import *
import design as design

def exercise(n):
    t=now()
    m,b,w,d=spherebox(0,n,True)
    freq=.5*np.hypot(1/d[0],1/d[2])
    k=2*np.pi*freq
    M=rwg.mass(m)
    z=rwg.impedance(m,k)+engine.RS*M
    L=np.full(12,3+1j*design.T0*freq)
    L[list(design.active)]+=47.
    Z=z+(b*L)@b.T
    R=Z.real.copy(); X=Z.imag.copy()
    l,u=la.eigh(X,R,driver='gvd')
    g=u.T@b[:,0]
    K=np.where((np.diff(l)<1e-6)&(abs(l[:-1])<8))[0]
    if not len(K):raise ValueError('no cluster')
    k0=K[np.argmax((g[K]**2+g[K+1]**2)/(1+l[K]**2))]
    cluster=np.array([k0,k0+1]); base=l[cluster].mean()
    val=g[cluster]
    slope=val@val
    rot=np.column_stack(([-val[1],val[0]],val))/np.sqrt(slope)
    ref=u[:,cluster]@rot
    l0=np.diag(ref.T@X@ref)
    hr=ref.T@R@ref
    actual=ref
    steps=[0.,.001,.01,.1,1.,2.,4.,6.,8.,10.,15.,20.,25.,30.,40.,60.,80.,100.]
    branches=[];states=[]; evidence=[]
    for dx in steps:
        xn=X+dx*np.outer(b[:,0],b[:,0])
        if dx==0:
            lv=l0.copy()
            overlap=np.ones(2);original=np.ones(2)
            cross=np.eye(2)
        else:
            vals,v=la.eigh(xn,R,subset_by_value=(-12.,12.),driver='gvx')
            cross=actual.T@R@v
            idx=linear_sum_assignment(-abs(cross)**2)[1]
            lv=vals[idx]
            corr=cross[np.arange(2),idx]
            actual=v[:,idx]*np.sign(corr)
            overlap=abs(corr)
            original=abs(np.diag(ref.T@R@actual))
        current=b[:,0]@actual
        residual=la.norm(xn@actual-(R@actual)*lv,axis=0)/la.norm(R@actual,axis=0)
        branches.append(dict(n=n,deltaX=dx,pinned=lv[0],mobile=lv[1],
            predicted_mobile=l0[1]+dx*slope,dark_shift=lv[0]-l0[0],
            mobile_shift=lv[1]-l0[1],dark_current=current[0],mobile_current=current[1],
            dark_overlap=overlap[0],mobile_overlap=overlap[1],dark_vs_start=original[0],
            mobile_vs_start=original[1],dark_res=residual[0],mobile_res=residual[1]))
        states.append(actual)
        evidence.append([overlap,original])
    # Equivalent port elimination used only to compare measurements, not to find eigenvalues.
    p,h=engine.grid(5)
    F=rwg.field(m,k,p).reshape(3*len(p),-1)*h**1.5
    W=la.solve(z,b);zp=la.inv(b.T@W);E=F@W@zp
    news=[]
    for count in (0,1,8):
        arr=np.tile(L,(len(engine.CODES),1))
        arr[:,design.hidden[:count]]+=60j*(engine.CODES[:,:count]-1)
        s,i=design.drive(zp,arr)
        J=design.jac(E,i,1j*k/rwg.ETA)
        sigma=engine.spectrum(J)
        news.append(dict(n=n,ports=count,rank=int(sum(sigma>=1)),
               first=design.db(design.rms(design.first(zp,arr,freq*3))),
               pr=(sigma@sigma)**2/(sigma**2@sigma**2),s1=sigma[0],
               energy=float(la.norm(sigma)),gain4=float(np.log1p(sigma**2).sum())))
    np.savez_compressed(DATA/f'split_n{n}.npz',eigenvalues=l,clusters=K,chosen=cluster,
        projection=g,combinations=rot,branch_currents=states,overlap=evidence,
        steps=steps,vertices=m.vertices,faces=m.faces,feed=b,wall=w,frequency=freq*3)
    summary=dict(n=n,M=len(z),GHz=freq*3,clusters=len(K),base=base,raw_gap=l[k0+1]-l[k0],
        predicted_slope=slope,fd_ohm=steps[1],fd=branches[1]['mobile_shift']/steps[1],
        relative_slope_error=abs(branches[1]['mobile_shift']/steps[1]/slope-1),
        pinned_max=max(abs(b['dark_shift']) for b in branches),mobile_end=branches[-1]['mobile'],
        pinned_current=max(abs(b['dark_current']) for b in branches),
        min_overlap=min(min(b['dark_overlap'],b['mobile_overlap']) for b in branches),
        initial_metric=rel(hr,np.eye(2)),**cost(t))
    print(summary,news,flush=True)
    return branches,summary,news

if __name__=='__main__':
    kernel_ready(); rows=[];checks=[]; ranks=[]
    for n in [4,6]:
        r,s,new=exercise(n)
        rows.extend(r);checks.append(s);ranks.extend(new)
        table('split.csv',rows);table('split_rank.csv',ranks);save('split_summary.json',checks)
