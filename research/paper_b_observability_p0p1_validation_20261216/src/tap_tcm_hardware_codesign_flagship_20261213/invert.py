"""Online bounded full-wave inversion. No import of specimen generators or scoring labels."""
from instrument import metal,use,runpath
import design as d,hardware as h,model,numpy as np,scipy.linalg as la,json,sys,os,time
from pathlib import Path
N=8
n=N**3
eye=np.eye(n)
def lines():
    a=np.arange(n).reshape(N,N,N)
    pairs=np.vstack([np.stack([v[:-1].ravel(),v[1:].ravel()],1) for v in (np.moveaxis(a,k,0) for k in range(3))])
    return pairs.T
left,right=lines()
def matrix(w):
    diag=np.bincount(left,w,minlength=n)+np.bincount(right,w,minlength=n)
    A=np.diag(diag)
    A[left,right]=-w;A[right,left]=-w
    return A
def penalty(x,method):
    delta=x[left]-x[right]
    if method=='square':
        q=1/.75**2;r=0.;w=np.full(len(left),1/.55**2)
        return .5*q*x@x+.5*w@(delta**2),matrix(w)+q*eye,r
    factor={'half':.5,'double':2.}.get(method,1.)
    # Smoothed nearest-neighbour absolute differences, l1 in the nonnegative material box.
    scale=.22
    t=np.sqrt(delta**2+scale**2)
    q=.22*factor;r=1.3*factor;c=1.45*factor
    return .5*q*x@x+r*x.sum()+c*(t-scale).sum(),matrix(c/t)+q*eye,r
def wave(a,x):
    z,e,G,q=a
    keep=np.flatnonzero(x>0.)
    if not len(keep):return z,e,0.
    ix=(3*keep[:,None]+np.arange(3)).ravel()
    xx=np.repeat(x[keep],3)
    u=G[np.ix_(ix,ix)]
    M=(-xx[:,None]*u.T).T;M.flat[::len(M)+1]+=1
    lu,piv,E,info=la.lapack.zgesv(M,e[ix],overwrite_a=True,overwrite_b=True)
    if info:raise ArithmeticError(info)
    J=xx[:,None]*E
    ec=e.copy();ec[ix]=E
    out=np.flatnonzero(np.repeat(x==0,3))
    if len(out):ec[out]+=G[np.ix_(out,ix)]@J
    zp=z-q*(e[ix].T@J)
    return zp,ec,la.norm(E-e[ix]-u@J)/la.norm(e[ix])
def qp(M,b,x):
    # primal-dual active set. Terminate with projected gradient check, fall back on bounded L-BFGS.
    u=np.clip(x,0,4)
    diag=M.diagonal()
    for k in range(18):
        g=M@u-b
        low=(u-g/diag<=0);hi=(u-g/diag>=4)
        free=~(low|hi)
        u=np.zeros(n);u[hi]=4.
        r=b-M@u
        if np.any(free):
            m=M[np.ix_(free,free)]
            u[free]=la.cho_solve(la.cho_factor(m,check_finite=False),r[free],check_finite=False)
        if min(u)>=-1.e-8 and max(u)<=4+1.e-8:
            t=M@u-b
            if np.all(t[low]>=-1e-7) and np.all(t[hi]<=1e-7):return np.clip(u,0,4)
        u=np.clip(u,0,4)
    from scipy.optimize import minimize
    def fac(y):
        s=M@y
        return y@(.5*s-b),s-b
    return minimize(fac,x,method='L-BFGS-B',jac=True,bounds=[(0,4)]*n,options={'maxiter':100,'ftol':1.e-11}).x
def build(arm,env='main',cal='empty'):
    models=[];cfg=[]
    level=env if cal=='known' and env in ('coarse','fine') else 'main'
    for f in h.FS:
        if cal in ('bench','survey'):
            import metrology as mt
            models.append(mt.asbuilt(arm,env,f) if cal=='survey' else model.model(metal(arm),f))
            cfg.append(mt.measured(arm,env,f,cal)[0])
            continue
        models.append(model.model(metal(arm),f,8,level))
        l,ix,w,t=h.config(use(arm),f)
        if cal=='known' and env.startswith('Q'):l,ix=h.states(f,*h.plan(use(arm),f)[:2],Q=int(env[1:]))
        if cal=='known' and env=='split':
            import split
            cfg.append(split.config(use(arm),f))
        elif cal=='known' and env=='pin':
            import pin
            cfg.append(pin.extended(use(arm),f))
        else:cfg.append((l,ix,w,t))
    return models,cfg
class Raw:
    def __init__(self,models,cfg,packet,j,cal,arm):
        self.models=models;self.cfg=cfg
        self.y=packet['y'][j].copy()
        self.s0=np.array([h.block(a[0],l)[0] for a,l in zip(models,cfg)])
        if cal=='raw':self.y+=packet['empty']-self.s0
        if cal in ('bench','survey'):
            import metrology as mt
            for k,f in enumerate(h.FS):
                phase=mt.measured(arm,'tol100',f,cal)[1]
                self.y[k]/=phase[:,h.U[0]]*phase[:,h.U[1]]
        if cal in ('anchor','bench','survey'):
            self.models=[(z,*a[1:]) for z,a in zip(packet['zopen'],models)]
            self.s0=np.array([h.block(a[0],l)[0] for a,l in zip(self.models,cfg)])
        self.vv=None
        if arm=='VV':
            import vvna
            self.vv=[vvna.network(a[0],c,self.y[k]) for k,(a,c) in enumerate(zip(self.models,cfg))]
    def evaluate(self,x):
        f=[];D=[];net=[];raw=[];err=[]
        for k,(a,c) in enumerate(zip(self.models,self.cfg)):
            z,ec,res=wave(a,x)
            s,i=h.block(z,c)
            err.append(res);net.append(z)
            wt=np.sqrt(c[2])[:,None]/h.SIG
            r=(s-self.s0[k]-self.y[k])*wt;raw.append(r)
            if self.vv is None:
                f.append(r.ravel())
                D.append(d.jac(ec,i,a[3])*np.repeat(wt,10,axis=0))
            else:
                import vvna
                ff,der=vvna.likelihood(z,ec,a[3],self.vv[k])
                f.append(ff);D.append(der)
        B=d.real(np.vstack(D));v=d.real(np.concatenate(f))
        assert max(err)<1.e-8
        return B,v,np.array(net),np.array(raw),max(err)
def solve(problem,method='primary',limit=24,start=None):
    x=np.zeros(n) if start is None else start.copy()
    hist=[];best=np.inf;mu=.8;reason='limit';fails=0
    for count in range(limit):
        J,r,z,v,w=problem.evaluate(x)
        pen,L,lin=penalty(x,method)
        cost=.5*r@r+pen
        good=cost<best
        hist.append([cost,r@r,pen,mu,int(good),np.count_nonzero(x),w,np.linalg.norm(v)])
        if good:
            last=best;best=cost;xb=x.copy();zb=z.copy();vb=v.copy();bb=J.T@J;gn=J.T@r
            G=bb+L;b=bb@x-gn-lin
            mu=max(.0008,mu*.55);fails=0
            if (last-best)<1e-5*max(1,best):
                reason='relative objective';break
        else:
            mu*=6.;fails+=1
            if fails>=5:reason='rejected';break
        x=qp(G+mu*eye,b+mu*xb,xb)
        if np.linalg.norm(x-xb)<2e-5*(1+np.linalg.norm(xb)):
            reason='step';break
    kkt=np.linalg.norm(xb-np.clip(xb-(G@xb-b),0,4),np.inf)
    return dict(x=xb,z=zb,raw=vb,hist=np.array(hist),kkt=kkt,stop=reason,cost=best)
def fitpath(arm,env,cohort,method,cal,j):
    return d.DATA/'fits'/f'{arm}_{env}_{cohort}_{method}_{cal}'/f'{j+1:02d}.npz'
def run(arm,env,cohort,method='primary',cal='empty',limit='24',subset='all'):
    packet=dict(np.load(runpath(arm,env,cohort)));start=d.clock()
    m,c=build(arm,env,cal)
    pre=d.runtime(start)
    for j in range(len(packet['y'])):
        if subset!='all' and str(j+1) not in subset.split(','):continue
        dest=fitpath(arm,env,cohort,method,cal,j)
        if dest.exists():continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        st=d.clock()
        problem=Raw(m,c,packet,j,cal,arm)
        out=solve(problem,method,int(limit))
        perf=d.runtime(st)
        if problem.vv is not None:
            out.update(zvv=np.array([v[0] for v in problem.vv]),vlog=np.array([v[-1] for v in problem.vv]))
        np.savez_compressed(dest,**out,**perf,setup_sec=pre['sec'],setup_cpu=pre['cpu'],limit=int(limit))
        print(arm,env,cohort,method,cal,j+1,len(out['hist']),out['stop'],'time',round(perf['sec'],2),'cpu',round(perf['cpu'],2),'MiB',round(perf['MiB']),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

