"""Independent analytic signal and constrained-optimum checks. No cavity data."""
from engine import HERE,np,bounded_qp,write_json,as_json,threadpool_limits,os,clock,cpu
from implicit import ImplicitPrior,torch

def field(n):
    rng=np.random.default_rng(100+n)
    r=(np.arange(n)+.5)/n-.5
    xyz=np.stack(np.meshgrid(r,r,r,indexing='ij'),axis=-1)
    signal=np.maximum(0,np.sin(2*np.pi*(xyz[...,0]+xyz[...,1])))*np.exp(-np.sum(xyz**2,axis=-1)*4)
    x=np.maximum(signal+.12*rng.normal(size=signal.shape),0)
    t,c=clock(),cpu()
    prior=ImplicitPrior(n,4. if n==6 else 7.)
    h=prior.prox(x)
    wall,cput=clock()-t,cpu()-c
    # Unclipped derivative at non-grid coordinates, inside the physical domain.
    q=torch.tensor(rng.uniform(-.4,.4,(100,3)),dtype=torch.float32,requires_grad=True)
    d=torch.tensor(rng.normal(size=q.shape),dtype=q.dtype)
    d/=torch.linalg.vector_norm(d,dim=1)[:,None]
    def value(v):return prior.forward(prior.encode(v),prior.fitted)*prior.scale
    jac=torch.autograd.grad(value(q).sum(),q)[0]
    a=(jac*d).sum(dim=1)
    eps=5e-4
    b=(value(q.detach()+eps*d)-value(q.detach()-eps*d))/(2*eps)
    error=float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a))
    sampled=prior.sample(q.detach())
    torch.testing.assert_close(sampled,value(q.detach()).clamp(0.,prior.upper))
    assert error<.002 and np.isfinite(h).all()
    norm=lambda z:float(np.linalg.norm(z-signal)/np.linalg.norm(signal))
    return dict(n=n,relative_error_before=norm(x),relative_error_after=norm(h),
                field_derivative_error=error,wall_s=wall,cpu_s=cput,**prior.last)

def optimum():
    n=216
    rng=np.random.default_rng(12122026)
    A=rng.normal(size=(125,n))
    H=A.T@A+1e-2*np.eye(n)
    lo,hi=-rng.uniform(0,.8,n),rng.uniform(0,.8,n)
    target=rng.uniform(lo,hi)
    target[:70]=lo[:70]
    target[-70:]=hi[-70:]
    dual=rng.uniform(0,3,n)*(np.equal(target,lo).astype(float)-np.equal(target,hi))
    g=dual-H@target
    d,info=bounded_qp(H,g,lo,hi)
    dev=np.max(np.abs(d-target))
    assert dev<1e-7 and info['kkt_rel']<1e-8
    return dict(solution_max_abs_error=dev,**info)

if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        record=as_json(dict(load_start=os.getloadavg()[0],active_set=optimum(),
                       field=[field(n) for n in (6,24)],load_end=os.getloadavg()[0]))
    print(record)
    write_json(HERE/'profile.json',record)
