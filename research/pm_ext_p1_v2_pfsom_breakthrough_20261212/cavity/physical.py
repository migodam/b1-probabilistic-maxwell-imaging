"""Constitutive pullback. All proposals share the original coded wave oracle."""
from common import *
from modes import Interface
from inverse import _material_problem, _Waves, _scattering

def boxsolve(h,b,hi):
    """PDAS with a feasible projected fallback in the event of cycling."""
    z=linalg.solve(h,b,assume_a='pos',check_finite=False)
    for _ in range(24):
        q=z-(h@z-b)/h.diagonal()
        y=q.clip(0,hi)
        if np.max(abs(z-y))<1e-8: return y
        f=(q>0)&(q<hi)
        z=np.where(q>=hi,hi,0.)
        if f.any():
            z[f]=linalg.solve(h[np.ix_(f,f)],(b-h@z)[f],assume_a='pos',check_finite=False)
    return z.clip(0,hi)

def var_diag(H):
    L=linalg.cholesky(H,lower=True,check_finite=False)
    u=linalg.solve_triangular(L,np.eye(len(H)),lower=True,check_finite=False)
    return (u*u).sum(axis=0)

class Chart:
    def __init__(self,mode,L,init):
        self.mode=mode
        self.H=L.T@L
        self.upper=4.
        self.a=1/3 if mode=='polar' else 0.
        self.v=None
        self.frame=Interface(L,init,mode) if mode in ('edge','avg','air') or mode.startswith('root') else None
        self.split=mode in ('split','flip','isotropic','matched')
        if self.split:
            H=self.H+init.T@init
            W=linalg.solve(H,self.H,assume_a='pos',check_finite=False)
            self.rho=1.-np.trace(W)/len(W)
            q0=self.H@W
            if mode=='isotropic':q0=(1.-self.rho)*self.H
            if mode=='flip':q0=self.H-q0
            self.weak=sym(q0)
            self.strong=self.H-self.weak
        if mode=='profile': self.v=var_diag(init.T@init+self.H)
    def encode(self,x):
        return x/(1+self.a*x)
    def decode(self,p):
        return p/(1-self.a*p)
    def lift(self,p,K):
        return K/(1-self.a*p[None,:])**2
    def loss(self,p):
        if self.frame is not None:return self.frame.loss(p)
        if self.split:
            q=p/(1+p/3.)
            return p@self.weak@p+q@self.strong@q
        f=p@self.H@p
        if self.v is not None: f+=np.log1p(p*p/self.v).sum()
        return f
    def local(self,p):
        if self.frame is not None:return self.frame.local(p)
        if self.split:
            a=1./(1+p/3.)
            g=a*a
            h=self.weak+g[:,None]*self.strong*g[None,:]
            return h,g*(self.strong@(g*p-a*p))
        M=self.H.copy()
        if self.v is not None: M.flat[::len(p)+1]+=1/(self.v+p*p)
        return M,0.

def fit(m,A,gamma,y,sigma,mode,start,cap=MAX_N):
    obs=_Waves(y,sigma,len(A))
    x0,_,_,_,L=_material_problem(m,.12,(0.,4.),.75,.55)
    x=x0.copy()
    trace=[]; hist=[]; extra={}; success=False
    mu=1.e-3; f=np.inf; stop='evaluation limit'
    for t in range(cap):
        if t and perf_counter()-start>=LIMIT: stop='wall clock'; break
        s,ds=_scattering(m,x,True)
        wave,dwave=load(s,A,gamma,ds)
        r=obs.residual(wave)
        K=obs.jacobian(dwave)
        if not t:
            init=K if mode not in ('matched','air','root-air') else obs.jacobian(load(s,A,np.zeros_like(gamma),ds)[1])
            chart=Chart(mode,L,init)
            if chart.frame is not None:extra.update(gains=chart.frame.g)
            if chart.split: extra.update(resolved_fraction=chart.rho)
            if chart.v is not None: extra.update(profile_variance=chart.v)
        p=chart.encode(x)
        data=float(r@r)
        obj=float(data+chart.loss(p))
        elapsed=perf_counter()-start
        take=(obj<f and elapsed<=LIMIT)
        hist.append(x.copy())
        rec=dict(elapsed=elapsed,objective_sse=obj,data_sse=data,accepted=take)
        trace.append(rec)
        if elapsed>LIMIT:
            stop='wall clock'; break
        if take:
            rec.update(x=x.tolist())
            best=dict(x=x.copy(),S=s,prediction=wave,data_sse=data)
            if t:
                rho=(f-obj)/max(expected,1e-20)
                mu=max(1e-10,mu*(.25 if rho>.75 else (3. if rho<.25 else 1.)))
                if f-obj<1.e-7*max(1.,f):
                    stop='relative objective'; success=True; break
            f=obj
            z=p.copy()
            J=chart.lift(z,K)
            gram=J.T@J
            reg,shift=chart.local(z)
            H=gram+reg
            b=J.T@(J@z-r)+shift
            diag=H.diagonal().copy()
        else:
            mu*=6.
            if mu>1e7: stop='damping limit'; break
        if t+1==cap: break
        h=H.copy()
        h.flat[::len(z)+1]+=mu*diag
        u=boxsolve(h,b+mu*diag*z,chart.encode(chart.upper))
        d=u-z
        expected=d@(2*(b-H@z)-H@d)
        if np.linalg.norm(d)<1e-7*(1+np.linalg.norm(z)):
            stop='relative step'; success=True; break
        x=chart.decode(u).clip(0.,4.)
    best.update(success=success,stop=stop,nfev=len(trace),trace=trace,
                seconds=perf_counter()-start,in_budget=True)
    return best,extra|dict(x_trace=np.asarray(hist))

def native_root(m,A,gamma,y,sigma,start,cap=MAX_N):
    """Pure penalty intervention under the original native TRF implementation."""
    from inverse import _LoadedData,_least_squares,_Evaluation,_result
    obs=_LoadedData(A,gamma,y,sigma,1,None,(.06,.15))
    x,lo,hi,_,L=_material_problem(m,.12,(0.,4.),.75,.55)
    frame=None
    def evaluate(u):
        nonlocal frame
        S,dS=_scattering(m,u,True)
        r,K,_,wave,f=obs.evaluate(S,dS,obs.initial_cable())
        if frame is None: frame=Interface(L,K,'root')
        d=frame.A@u
        t=np.sqrt(1+frame.g*d*d)
        ratio=np.sqrt(2/(1+t))
        return _Evaluation(np.r_[r,(L@u)*ratio],
                           np.vstack((K,L/(t*ratio)[:,None])),wave,S,f)
    outcome=_least_squares(evaluate,x,start,start+LIMIT,cap,(lo,hi),trace_material=len(x))
    return _result('trf-root',outcome,len(x),start,None),dict(gains=frame.g)
