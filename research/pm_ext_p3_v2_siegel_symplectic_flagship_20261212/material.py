"""Common 6^3 bounded real material solver. No acquisition or held-out code imports."""
from cavity import *
from cache import get
from scipy.optimize import minimize
from functools import lru_cache
@lru_cache(None)
def op(k):return get(k)
@lru_cache(None)
def regularizer():
    I=np.eye(216)
    basis=I.reshape((6,6,6,216))
    D=np.vstack([np.diff(basis,axis=k).reshape(-1,216) for k in range(3)])
    return .06*I+.22*(D.T@D)
@lru_cache(None)
def indexx():
    ij=groups()
    return ij[:,np.triu_indices(4)[0]].ravel(),ij[:,np.triu_indices(4)[1]].ravel()
def prepare(d,mode,net=None):
    if mode=='direct' or mode=='exchange':return None
    return [(s,packed(waves(s,A0,g)-y).ravel(),waves(s,A0,g,True)[1],
             load_transfer(s,A0,g)) for s,g,y in zip(net,d['g'],d['y'])]
def evaluate(x,d,mode,pre=None,need=True):
    res=[];jac=[];nodes=[]
    for l in range(4):
        m=op(l)
        s,ds=field(m,x,need)
        s=s[:N,:N];nodes.append(s)
        g=d['g'][l];y=d['y'][l]
        if mode in ('direct','exchange'):
            if mode=='exchange':g=g[:9];y=y[:9]
            if need:u,J=waves(s,A0,g,True)
            else:u=waves(s,A0,g)
            r=packed(u-y).ravel()
        elif mode in ('local','combo'):
            sh,r0,J,T=pre[l];r=r0+J@packed(s-sh)
        elif mode=='secant':
            sh,r0,_,T=pre[l]
            r=r0+packed(T.swapaxes(1,2)@(s-sh)@load_transfer(s,A0,g)).ravel()
            if need:J=waves(s,A0,g,True)[1]
        else:raise ValueError(mode)
        res.append(r)
        if need:jac.append(J@ds[upper])
        if mode in ('exchange','combo'):
            u,v=indexx()
            res.append(s[u,v]-packed(d['xobs'][l]).ravel())
            if need:jac.append(ds[u,v])
    scale=np.hypot(.005,float(d['sig']))
    return np.concatenate(res)/scale,np.vstack(jac)/scale if need else None,np.array(nodes)
def quadratic(H,g,x,mu):
    damp=mu*np.maximum(H.diagonal(),.002)
    hess=H+np.diag(damp)
    # Solve a convex box-constrained GN subproblem. This is not a data evaluation.
    dx=linalg.solve(hess,-g,assume_a='pos',check_finite=False)
    if ((0<=x+dx)&(x+dx<=14.)).all():return dx
    # Block primal-dual active set with a projected-coordinate fallback for degenerate steps.
    z=np.clip(x+dx,0.,14.)
    inv=1./hess.diagonal()
    for sweep in range(40):
        w=g+hess@(z-x)
        lo=z-inv*w<=0.;hi=z-inv*w>=14.
        free=~(lo|hi)
        z[lo]=0.;z[hi]=14.
        if free.any():
            z[free]=x[free]
            rhs=-g[free]-hess[free]@(z-x)
            z[free]+=linalg.solve(hess[np.ix_(free,free)],rhs,assume_a='pos',check_finite=False)
        w=g+hess@(z-x)
        if np.max(abs(z-np.clip(z-w*inv,0.,14.)))<=1.e-8:
            return np.clip(z,0.,14.)-x
    def fun(p):
        w=hess@p
        return p@(.5*w+g), w+g
    r=minimize(fun,np.clip(x+dx,0,14)-x,method='L-BFGS-B',jac=True,bounds=list(zip(-x,14.-x)),
               options=dict(maxiter=100,maxcor=10,ftol=1e-12,gtol=1e-8))
    return r.x
def optimize(d,mode='direct',net=None,cap=20,xstart=None,callback=None):
    start=times();pre=prepare(d,mode,net)
    x=np.full(216,.55) if xstart is None else xstart.copy().ravel()
    R0=regularizer()
    mu=.12;accepted=0;stop='cap';fresh=True;trace=[];nev=njev=0
    for step in range(cap+1):
        if fresh:
            r,J,s=evaluate(x,d,mode,pre,True)
            njev+=1;nev+=1
            value=np.vdot(r,r).real+x@R0@x
            g=(J.conj().T@r).real+R0@x
            H=(J.conj().T@J).real+R0
            fresh=False
        if callback:callback(step,x,s,value,elapsed(start),nev,njev)
        if step==cap:break
        dx=quadratic(H,g,x,mu)
        est=-dx@(2*g+H@dx)
        if est<=1e-8*max(1.,value) or norm(dx)<1.e-6:
            stop='predicted';break
        trial=np.clip(x+dx,0,14)
        rr,_,ss=evaluate(trial,d,mode,pre,False);nev+=1
        v=np.vdot(rr,rr).real+trial@R0@trial
        rho=(value-v)/est
        trace.append([step,value,v,mu,est,rho])
        if rho>1.e-4:
            accepted+=1;x=trial;s=ss;old=value;value=v
            mu=max(1.e-7,mu*max(1/3,1-(2*min(1.,rho)-1)**3))
            if old-value<1.e-6*max(1.,old):
                stop='relative';break
            if step<cap-1:fresh=True
        else:mu*=4.
    wall,cpu=elapsed(start)
    return dict(x=x.reshape(6,6,6),pred=s,trace=np.array(trace),loss=value,steps=len(trace),accepted=accepted,
                wall=wall,cpu=cpu,nev=nev,njev=njev,stop=stop)
def check():
    from intrinsic import fit
    dev=[load(B/'dev'/f'sphere_{k}.npz') for k in range(4)]
    rng=np.random.default_rng(389)
    d={key:np.array([e[key] for e in dev]) for key in ['blank','g','raw']}
    d['sig']=design.time_budget(4,24,80)['thermal_sigma']
    d['y']=d['raw']+d['sig']*mirror(noise(rng,4,96)).reshape(4,24,4,4)
    d['xobs']=cross(np.array([e['sf'] for e in dev]))
    ref=reduce6(dev[0]['x'])
    net=d['blank']
    x=np.full(216,.55);v=rng.normal(size=216);eps=1.e-5
    rows=[]
    for mode in ('direct','exchange','local','secant'):
        pre=prepare(d,mode,net)
        r,J,_=evaluate(x,d,mode,pre)
        fd=(evaluate(x+eps*v,d,mode,pre,False)[0]-evaluate(x-eps*v,d,mode,pre,False)[0])/(2*eps)
        er=rel(J@v,fd)
        if mode=='direct':r0=r
        t=optimize(d,mode,net,20)
        rows.append(dict(mode=mode,derivative=er,loss=t['loss'],error=rel(t['x'],ref),
                    cpu=t['cpu'],n=t['nev'],agreement=rel(r,r0) if r.size==r0.size else 0))
        print(rows[-1],flush=True)
    write(E/'material_dev.csv',rows)
    for l in range(4):
        for m in ['cayley','lm','chord','both']:
            s,h=fit(d['blank'][l],A0,d['g'][l],d['y'][l],d['sig'],m)
            print(l,m,*(round(x,5) for x in [rel(s,dev[l]['sf']),rms(waves(s,A0,d['g'][l])-d['y'][l]),h['cpu']]),h['stop'],flush=True)
if __name__=='__main__':check()
