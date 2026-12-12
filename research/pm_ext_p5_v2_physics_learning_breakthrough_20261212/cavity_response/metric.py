"""Box-constrained block response. All nonlinear solves and curvature weights are legal-data only."""
from runtime import *

def interval(m):
    radius=.5*np.minimum(np.minimum(m,4.-m),abs(m-THRESHOLD))
    return m-radius,m+radius

def metric_project(z,m,eta):
    """argmin .5||u-z||^2 + eta/2 ||U(Mu-m)||^2 over the box and mean intervals."""
    z=z.reshape(-1,8)
    lower,upper=interval(m)
    if eta==0.:
        raw=np.clip(z,0.,4.)
        actual=raw.mean(1)
        bad=(actual<lower)|(actual>upper)
        if bad.any():raw[bad]=project(z[bad],np.clip(actual,lower,upper)[bad])
        return raw
    lo=z.min(1)-4.
    hi=z.max(1)
    for _ in range(50):
        cut=(lo+hi)/2.
        gap=np.clip(z-cut[:,None],0.,4.).sum(1)-8.*np.clip(m+cut/eta,lower,upper)
        lo=np.where(gap>0.,cut,lo)
        hi=np.where(gap>0.,hi,cut)
    c=.5*(lo+hi)
    val=z-c[:,None]
    free=(val>0.)&(val<4.)
    mean=m+c/eta
    delta=np.clip(val,0.,4.).sum(1)-8.*np.clip(mean,lower,upper)
    deriv=free.sum(1)+(8./eta)*((mean>lower)&(mean<upper))
    c+=np.divide(delta,deriv,out=np.zeros_like(delta),where=deriv>0.)
    return np.clip(z-c[:,None],0.,4.)

def tangent_factor(q,m,eta):
    """Row coefficients of the symmetric square root of the local derivative."""
    v=q.reshape(-1,8)
    lower,upper=interval(m)
    x=v.mean(1)
    free=(v>1e-11)&(v<4.-1e-11)
    count=free.sum(1)
    bound=(x<=lower+1e-11)|(x>=upper-1e-11)
    gamma=np.where(bound,1.,1.-np.sqrt(8./(8.+eta*count)))
    return free,gamma/np.maximum(count,1)

def violation(u,m):
    l,h=interval(m)
    x=avg(u)
    return max(0.,float((l-x).max()),float((x-h).max()),float(-np.min(u)),float(np.max(u)-4.))

def response_qp(m,u,J,r,guide,tau,damp):
    if tau is None:
        y,d=quadratic(m,u,J,r,guide,PENALTY,damp)
        d['tau']='fixed'
        return y,d
    tick=clock()
    c=PENALTY+damp
    rho=tau-PENALTY
    assert rho>=0.
    eta=rho/c
    inside=(m>0.)&(m<4.)
    ids=GROUP[inside].ravel()
    base=u[ids]
    means=m[inside]
    A=np.ascontiguousarray(J[:,ids])
    b=r-A@base
    v=(PENALTY*guide[ids]+damp*base)/c
    def evaluate(p):
        z=v-A.T@p/c
        y=metric_project(z,means,eta)
        shift=y.mean(1)-means
        q=y.ravel()
        grad=p-b-A@q
        val=.5*p@p-p@b+c*((z-.5*q)@q-4.*eta*(shift@shift))
        return q,grad,float(val)
    def lin(mask,scale,g):
        L=A.reshape(len(r),-1,8)*mask
        L-=mask*(L.sum(2)*scale)[:,:,None]
        L=L.reshape(len(r),-1)
        H=(L@L.T)/c
        H.flat[::len(H)+1]+=1.
        return cho_solve(cho_factor(H,lower=True,check_finite=False),-g,check_finite=False)
    # Start at the mean-penalized unconstrained dual, with no active bounds.
    initial=v.reshape(-1,8)
    y0=initial-(eta/(1.+eta))*(initial.mean(1)-means)[:,None]
    p=-lin(np.ones_like(initial,dtype=bool),np.full(len(means),(1.-1./np.sqrt(1.+eta))/8.),b+A@y0.ravel())
    q,g,value=evaluate(p)
    tries=0
    for it in range(60):
        if np.max(np.abs(g))<2e-9:break
        step=lin(*tangent_factor(q,means,eta),g)
        slope=float(g@step)
        s=1.
        for _ in range(26):
            test=p+s*step
            qt,gt,vt=evaluate(test)
            tries+=1
            if vt<=value+1e-4*s*slope+1e-12 or np.linalg.norm(gt)<1e-9:
                p,q,g,value=test,qt,gt,vt
                break
            s*=.5
        else:break
    y=u.copy()
    y[ids]=q
    actual=r+A@(q-base)
    residual=float(np.max(abs(p-actual)))
    mean=q.reshape(-1,8).mean(1)
    grad=A.T@actual+c*(q-v)+rho*np.repeat(mean-means,8)
    kkt=float(np.max(abs(metric_project(q-grad/c,means,0.).ravel()-q)))
    gap=violation(y,m)
    assert np.isfinite(y).all() and gap<1e-9
    return y,dict(newton=it+1,line_search=tries,dual=residual,kkt=kkt,mass_error=gap,
                detail_qp_s=clock()-tick,detail_size=len(q),penalty=PENALTY,damp=damp,tau=tau)

def filter_guide(m,J,raw,theta):
    """Damp invisible directions once. Inactive blocks cannot receive material."""
    t=clock()
    u0=full(m)
    ids=GROUP[(m>0.)&(m<4.)].ravel()
    K=J[:,ids].reshape(len(J),-1,8).copy()
    K-=K.mean(2)[:,:,None]
    K=K.reshape(len(J),-1)
    h=raw[ids]-u0[ids]
    visible=K@h
    gram=K@K.T
    gram.flat[::len(gram)+1]+=PENALTY
    z=cho_solve(cho_factor(gram,lower=True,check_finite=False),visible,check_finite=False)
    ph=K.T@z
    val=theta*h+(1.-theta)*ph
    guide=u0.copy();guide[ids]+=val
    assert np.max(abs(avg(guide)-m))<1e-9
    stats=dict(raw_guidance_norm=float(np.linalg.norm(h)),raw_linear_norm=float(np.linalg.norm(visible)),
         filtered_guidance_norm=float(np.linalg.norm(val)),filtered_linear_norm=float(np.linalg.norm(K@val)),
         retained_norm=float(np.linalg.norm(ph)),driver_discard_norm=float(np.linalg.norm(h-val)),
         dual_filter_gap=float(np.linalg.norm(gram@z-visible)/max(np.linalg.norm(visible),1e-20)),
         filter_s=clock()-t)
    return guide,stats
