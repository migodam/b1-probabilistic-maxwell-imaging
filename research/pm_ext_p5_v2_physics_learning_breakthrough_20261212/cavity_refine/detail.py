"""Conservative within-cell profile and its exact metric projection in the observation dual."""
from common import *
from scipy.ndimage import map_coordinates
from scipy.linalg import cho_factor,cho_solve
from implicit import ImplicitPrior,torch
torch.set_num_threads(1)
GROUP=np.arange(12**3).reshape(6,2,6,2,6,2).transpose(0,2,4,1,3,5).reshape(216,8)
IND=GROUP.ravel()
REV=np.argsort(IND)
XYZ=np.stack(np.meshgrid(*([(np.arange(12)+.5)/12-.5]*3),indexing='ij'),axis=-1)
COORD=np.moveaxis((XYZ+.5)*6-.5,-1,0)
def full(a):
    return np.repeat(np.asarray(a).reshape(-1),8)[REV]
def avg(u):
    return np.asarray(u).reshape(-1)[GROUP].mean(1)
def project(z,m):
    """Projection onto [0,4]^8 per block, preserving each given mean."""
    a=z.reshape(-1,8)
    # Piecewise-affine scalar root. Bisection followed by an exact free-set correction.
    lo=a.min(1)-4
    hi=a.max(1)
    target=m*8
    for _ in range(44):
        cut=(lo+hi)/2
        too_large=np.minimum(4.,np.maximum(0.,a-cut[:,None])).sum(1)>target
        lo=np.where(too_large,cut,lo)
        hi=np.where(too_large,hi,cut)
    u=np.clip(a-(lo+hi)[:,None]/2,0.,4.)
    free=(u>0.)&(u<4.)
    u+=free*((target-u.sum(1))/np.maximum(free.sum(1),1))[:,None]
    u=np.clip(u,0.,4.)
    u[m==0]=0.
    u[m==4]=4.
    return u

def guidance(arm,m,curvature):
    """Replace only the interpolator. The same projection removes any neural mean bias."""
    t=clock();info={}
    if arm=='D':
        v=map_coordinates(m.reshape(6,6,6),COORD,order=1,mode='nearest',prefilter=False)
    elif arm=='B':
        net=ImplicitPrior(6,4.,'cpu')
        net.prox(m,curvature)
        v=net.sample(XYZ).cpu().numpy().astype(float)
        info=dict(net.last)
    else:raise ValueError(arm)
    details=v.reshape(-1)[GROUP]
    center=project(details,m)
    info.update(guide_s=clock()-t,guide_rms=rms(center-m[:,None]))
    return center.ravel()[REV],info

def quadratic(m,u,J,r,guide,penalty,damp):
    """Exact local L2 data proximal step with 216 independent conservation constraints.

    The dual dimension is the number of real measured waves. Solve only on
    the nontrivial blocks. Inactive children remain zero/full, exactly.
    """
    tic=clock()
    inside=(m>0.)&(m<4.)
    cells=GROUP[inside].ravel()
    means=m[inside]
    a=np.ascontiguousarray(J[:,cells])
    tau=penalty+damp
    base=u[cells]
    h=(penalty*guide[cells]+damp*base)/tau
    c=r-a@base
    def evaluate(p):
        z=h-a.T@p/tau
        q=project(z,means).ravel()
        g=p-c-a@q
        val=.5*p@p-c@p+tau*(z-.5*q)@q
        return q,g,float(val)
    def newton(q,g):
        mask=((q>1e-11)&(q<4.-1e-11)).reshape(-1,8)
        tang=a.reshape(len(r),-1,8)*mask
        tang-=mask*(tang.sum(2)/np.maximum(mask.sum(1),1))[:,:,None]
        tang=tang.reshape(len(r),-1)
        H=tang@tang.T/tau
        H.flat[::len(r)+1]+=1.
        return cho_solve(cho_factor(H,lower=True,check_finite=False),-g,check_finite=False)
    # Unconstrained multiplier with only the equality constraints active.
    p=r+a@(h-base)
    p=-newton(np.full_like(base,2.),p)
    q,g,val=evaluate(p)
    tries=0
    for it in range(60):
        inf=float(np.max(np.abs(g)))
        if inf<2e-9:break
        v=newton(q,g)
        descent=float(g@v)
        z=1.
        for ls in range(26):
            test=p+z*v
            qt,gt,vt=evaluate(test)
            tries+=1
            if vt<=val+1e-4*z*descent+1e-12 or np.linalg.norm(gt)<1e-9:
                p,q,g,val=test,qt,gt,vt
                break
            z*=.5
        else:break
    y=u.copy();y[cells]=q
    dual=float(np.max(np.abs(p-r-a@(q-base))))
    grad=a.T@(r+a@(q-base))+tau*(q-h)
    kkt=float(np.max(np.abs(project(q-grad/tau,means).ravel()-q)))
    mass=float(np.max(np.abs(avg(y)-m)))
    assert mass<1e-9 and np.min(y)>=0 and np.max(y)<=4.
    return y,dict(newton=it+1,line_search=tries,dual=dual,kkt=kkt,mass_error=mass,
                  detail_qp_s=clock()-tic,detail_size=len(q),penalty=penalty,damp=damp)

def verify_dual():
    # Manufacture a target KKT point with active bounds and a nonzero equality multiplier.
    gen=np.random.default_rng(51446)
    m=gen.uniform(.04,3.94,216)
    m[::7]=0.;m[1::8]=4.
    y=project(gen.normal(2,1.6,(216,8)),m)
    desired=y.ravel()[REV]
    u=full(m)
    J=gen.standard_normal((400,len(u)))/15.
    r=gen.standard_normal(400)
    dual=gen.uniform(0.,.6,y.shape)*((y==0).astype(float)-(y==4))
    dual+=gen.normal(size=(216,1))
    linear=J.T@(r+J@(desired-u))
    guide=desired+(linear-dual.ravel()[REV])/10.
    solution,stats=quadratic(m,u,J,r,guide,10.,0.)
    stats['error']=float(np.max(abs(solution-desired)))
    print(stats,flush=True)
    assert stats['error']<1e-7
    return stats

if __name__=='__main__':
    with threadpool_limits(limits=1):write_json(HERE/'dual.json',as_json(verify_dual()))
