"""A local polarization chart for the final full-wave inverse step."""
from fast import *

def dual_box(G,r,x,h,tau,lo,hi,maxit=11):
    """Solve the strictly convex local box problem in its 1088-dimensional dual."""
    t=clock();c=r-G@x
    def evaluate(p):
        v=tau*h-G.T@p
        q=torch.clamp(v/tau,min=lo,max=hi)
        g=p-c-G@q
        score=(.5*p-c)@p+(v-.5*tau*q)@q
        return q,g,score
    def newton(g,active):
        a=G[:,active]*torch.rsqrt(tau[active])
        H=a@a.T
        H.diagonal().add_(1)
        v=torch.cholesky_solve(-g[:,None],torch.linalg.cholesky(H)).ravel()
        return v
    p=r+G@(h-x)
    p=newton(-p,torch.ones_like(x,dtype=torch.bool))
    q,g,score=evaluate(p)
    best=x.clone()
    def objective(q):
        b=r+G@(q-x)
        t=q-h
        return .5*(b@b+(tau*t)@t)
    initial=objective(x)
    bestval=initial
    count=0
    for i in range(maxit+1):
        val=objective(q)
        if val<bestval:best,bestval=q,val
        if g.abs().amax()<5.e-8 or i==maxit:break
        d=newton(g,(q>lo)&(q<hi))
        slope=g@d
        alpha=1.
        for _ in range(21):
            step=p+alpha*d
            qt,gt,val=evaluate(step)
            count+=1
            if val<=score+1.e-4*alpha*slope+2.e-10 or gt.abs().amax()<5e-8:
                p,q,g,score=step,qt,gt,val
                break
            alpha*=.5
        else:break
    u=best
    residual=r+G@(u-x)
    grad=G.T@residual+tau*(u-h)
    kkt=float((u-torch.clamp(u-grad/tau,min=lo,max=hi)).abs().amax())
    gap=float((bestval+score-.5*(h*tau)@h)/initial.clamp_min(1.e-12))
    v=(u-x).cpu().numpy()
    assert np.isfinite(v).all() and gap>-1.e-7
    return v,dict(newton=i,search=count,dual=float(g.abs().amax()),proj_kkt=kkt,
        relative_gap=gap,before_q=float(initial),after_q=float(bestval),dual_s=clock()-t,
        free=int(((u>lo)&(u<hi)).sum()))
