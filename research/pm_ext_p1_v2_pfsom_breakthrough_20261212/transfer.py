"""Physical edge/profile metric for the high-resolution sparse least-squares solver."""
import numpy as np
from scipy import sparse, linalg

def quadratic_variance(Q,A):
    F=linalg.cho_factor(Q,lower=True,check_finite=False)
    V=linalg.cho_solve(F,np.eye(len(Q)),check_finite=False)
    # A is incidence with either one or two nonzeros in a row.
    left,right=A.indices[A.indptr[:-1]],A.indices[A.indptr[1:]-1]
    diag=V.diagonal()
    v=np.where(left==right,diag[left],diag[left]+diag[right]-V[left,right]-V[right,left])
    if v.min()<=0: raise ArithmeticError('nonpositive variance')
    return v

class Penalty:
    def __init__(self,A,c,g,root=False):
        self.A=A
        self.c=c
        self.g=g
        self.root=root
    def factors(self,x):
        d=self.A@x
        t=self.g*d*d
        if self.root: psi=2/(1+np.sqrt(1+t))
        else: psi=np.divide(np.log1p(t),t,out=np.ones_like(t),where=t>0)
        return d,np.sqrt(psi),t
    def residual(self,x):
        d,ratio,t=self.factors(x)
        return (self.c*d)*ratio
    def jac(self,x):
        d,ratio,t=self.factors(x)
        slope=self.c/(ratio*(np.sqrt(1+t) if self.root else 1+t))
        return sparse.diags(slope)@self.A

def make_penalty(method,x,factors,D,sigma):
    # W includes the per-real-axis noise scale. Nothing is read from held bands.
    D=D.tocsr()
    c=abs(D.data[D.indptr[:-1]])
    A=(sparse.diags(1/c)@D).tocsr()
    Q=(D.T@D).toarray()
    K=np.concatenate([W@B for B,W in factors])
    v0=quadratic_variance(Q,A)
    v=quadratic_variance(Q+K.T@K,A)
    g=np.maximum(1/v-1/v0,0.)
    if method=='avg':
        for i in [1,2]:
            mask=np.diff(A.indptr)==i
            g[mask]=np.mean(g[mask])
    if method not in ('pf','edge','root','avg'): raise ValueError(method)
    root=(method=='root')
    P=Penalty(A,c,g,root)
    return P,dict(root=root,scale='sigma axis',precision_quantiles=np.quantile(g,[0,.05,.5,.95,1]).tolist(),
                  correction_min=float((1/v-1/v0).min()),reference_prior=float(np.sum(P.residual(x)**2)))

def active_solve(obj,x,upper,accept):
    """Bounded, constitutively feasible GN with the B root half-quadratic metric.

    One dense port tangent, updated at each accepted state. All state and
    cost evaluations (including rejects) still pass through the same parent.
    """
    from time import perf_counter
    P=obj.penalty
    L=(sparse.diags(P.c)@P.A).tocsr()
    cuda=obj.device=='cuda'
    if cuda:
        import torch
        def av(a):return torch.as_tensor(np.ascontiguousarray(a),device='cuda',dtype=torch.float64)
        def cpu(t):return t.detach().cpu().numpy()
        def solve(h,b):
            return torch.cholesky_solve(b[:,None],torch.linalg.cholesky(h)).ravel()
        def box(t):return torch.clamp(t,0.,upper)
        def subset(h,f):return h.index_select(0,f).index_select(1,f)
    else:
        av=lambda a:a
        cpu=lambda a:a
        def solve(h,b):return linalg.solve(h,b,assume_a='pos',check_finite=False)
        def box(t):return t.clip(0.,upper)
        def subset(h,f):return h[np.ix_(f,f)]
    def bounded(h,b):
        y=solve(h,b)
        # Each candidate for the active set is itself checked via a
        # metric-scaled projected gradient. Retain the best feasible
        # quadratic if the faces alternate. The original nonlinear cost
        # and descent direction are verified independently below.
        best=0.; candidate=z
        for i in range(24):
            q=y-(h@y-b)/h.diagonal()
            if float(abs(box(q)-y).max())<=1.e-8: return box(q),i+1,True
            v=box(y)
            d=v-z
            price=float(d@(h@d+2*(h@z-b)))
            if price<best: best=price;candidate=v
            mask=(q>0)&(q<upper)
            f=torch.where(mask)[0] if cuda else np.flatnonzero(mask)
            y=(q>=upper)*float(upper)
            if cuda: y=y.to(dtype=torch.float64)
            if len(f):
                y[f]=solve(subset(h,f),(b-h@y)[f])
        return candidate,24,False
    start_count=obj.count
    r=obj.fun(x)
    f=float(r@r)
    status=0; stop='evaluation_limit'
    fresh=True; mu=1.e-3
    rejected=failed=0
    steps=[]
    cap=40+65*3
    for trial in range(1,cap):
        tic=perf_counter()
        if fresh:
            factors=obj.tangent(x)
            if cuda:
                B=av(np.stack([pair[0] for pair in factors]))
                W=av(np.stack([pair[1] for pair in factors]))
                K=torch.bmm(W,B).reshape(-1,len(x))
            else: K=np.concatenate([w@a for a,w in factors])
            n=K.shape[0]
            w=1/np.sqrt(1+P.g*(P.A@x)**2)
            Q=(L.T@sparse.diags(w)@L).toarray()
            z=av(x)
            H=K.T@K+av(Q)
            b=K.T@(K@z-av(obj.r))
            gradient=H@z-b
            diag=H.diagonal()
            opt=float(abs(box(z-gradient/n)-z).max())
            if opt<=1e-6:
                status=1; stop='projected_gradient';break
        h=H.clone() if cuda else H.copy()
        if cuda:h.diagonal().add_(mu*diag)
        else:h.flat[::len(x)+1]+=mu*diag
        y,niter,kkt=bounded(h,b+mu*diag*z)
        d=y-z
        slope=float(gradient@d)/n
        pred=float(-d@(H@d+2*gradient))/n
        delta=float(np.linalg.norm(cpu(d))/max(np.linalg.norm(x),1.e-16))
        yn=cpu(y).copy()
        dt=perf_counter()-tic
        entry=dict(qp_iters=niter,kkt=kkt,proposal_s=dt,mu=mu,predicted=pred,
                   delta=delta,positive=int(np.count_nonzero(yn)),opt=opt)
        steps.append(entry)
        cost=np.inf
        if slope<0 and pred>0:
            try:
                residual=obj.fun(yn)
                cost=float(residual@residual)
            except (ArithmeticError,np.linalg.LinAlgError):
                failed+=1
        fresh=bool(cost<f)
        entry['accepted']=fresh
        if fresh:
            decrease=f-cost
            rho=decrease/pred
            entry.update(actual=decrease,rho=rho)
            x=yn
            accept(x,'active')
            mu=max(1.e-10,mu*(.25 if rho>.75 else (3. if rho<.25 else 1.)))
            if delta<=1e-4:
                status=3; stop='relative_step';break
            if decrease<=1.e-5*f and rho>=.25:
                status=2; stop='relative_objective';break
            f=cost
        else:
            rejected+=1
            mu*=6.
            if mu>1.e7: stop='damping_limit';break
    return x,dict(status=status,stop=stop,label='active',nfev=1+obj.count-start_count,
                  rejects=rejected,failed=failed,profile_steps=steps)

