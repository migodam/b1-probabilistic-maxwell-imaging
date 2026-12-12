"""Full-wave, box-constrained Gauss--Newton. Anisotropic pseudo-Huber prior.
Only the model quadratic is iterated on cached fields. Objective acceptance requires a new Maxwell state.
"""
from em import *
from scipy.stats import chi2
from scipy.linalg import eigh

@functools.lru_cache(maxsize=6)
def edge_index(n):
    a=np.arange(n**3).reshape((n,)*3)
    return [(ten(np.moveaxis(a,j,0)[:-1].flatten()),ten(np.moveaxis(a,j,0)[1:].flatten())) for j in range(3)]
def difference(t,n):
    q=t.view(n,n,n)
    return th.stack([q.diff(dim=i).reshape(-1) for i in range(3)])
def adjoint(z,n,pos=False):
    ret=None
    for i in range(3):
        a=z[i].view(*([n]*i+[n-1]+[n]*(2-i)))
        left=[0,0]*3;left[4-2*i]=1
        right=[0,0]*3;right[5-2*i]=1
        t=th.nn.functional.pad(a,left)
        b=th.nn.functional.pad(a,right)
        piece=t+b if pos else t-b
        ret=piece if ret is None else ret+piece
    return ret.reshape(-1)

def regular(x,n,prior):
    mass,ridge,tv,eps=prior
    gap=difference(x,n)
    den=(gap.square()+eps**2).sqrt()
    cost=(.5*ridge*x.square()+mass*x).sum()+tv*(den-eps).sum()
    return cost,tv/den
def local_step(x,J,r,prior,n,its,damp):
    mass,ridge,tv,eps=prior
    _,w=regular(x,n,prior)
    diag=((J.square().sum(0)+ridge+damp)+adjoint(w,n,True)).clamp_min(1.e-9)
    scale=diag.rsqrt()
    def hv(t):return J.T@(J@t)+(ridge+damp)*t+adjoint(w*difference(t,n),n)
    # Power iteration on D^(-1/2) H D^(-1/2). All accepted steps are verified outside this model.
    u=th.cos(th.arange(len(x),dtype=x.dtype,device=x.device)*.373)+.2
    for _ in range(18):
        z=scale*hv(scale*u)
        L=th.linalg.vector_norm(z);u=z/L.clamp_min(1.e-8)
    grad=J.T@r+ridge*x+mass+adjoint(w*difference(x,n),n)
    d=1./(L*diag*1.08)
    def one(cur,y,t):
        y2=(x+y-d*(hv(y)+grad)).clamp_(0.,5.5)-x
        nt=(1+(1+4*t*t).sqrt())*.5
        return y2,y2+((t-1)/nt)*(y2-cur),nt
    prev=th.zeros_like(x);v=th.zeros_like(x);t=x.new_tensor(1.)
    for _ in range(its):prev,v,t=one(prev,v,t)
    descent=th.dot(prev,grad)
    change=descent+.5*th.dot(prev,hv(prev))
    if not bool(th.isfinite(change) & (change<0) & (descent<0)):
        prev=(x-d*grad).clamp_(0,5.5)-x
        descent=th.dot(prev,grad)
    return ary(prev).astype(float),float(descent),float(L),float((x-(x-grad).clamp(0.,5.5)).abs().max())

class Weight:
    def __init__(self,view,g,sigma,weights=None,metric=None):
        self.view=view;self.g=g;self.sigma=sigma
        self.W=None
        if weights is not None:
            self.W=ten(np.tile(np.repeat(weights,10,axis=1),(1,2)).reshape(-1)**.5,th.float32)
        self.Z,self.beta=metric if metric is not None else (None,None)
    def apply(self,a,bands):
        if self.W is not None:
            d=self.W[:len(a)]
            a=a*(d if a.ndim==1 else d[:,None])
        if self.Z is not None and bands==4:
            a=a-self.Z@((self.Z.T@a)*(self.beta if a.ndim==1 else self.beta[:,None]))
        return a
    def residual(self,S,y,bands):
        vals=[]
        for i,z in enumerate(S[:bands]):
            p=z[:16] if self.view=='ideal' else coded(z[:16],self.g[i])
            vals.append(real_rows(take_upper(p-y[i]))/self.sigma)
        return ten(np.concatenate(vals),th.float32)
    def jac(self,S,ds):
        q=th.cat([basis(z,d,self.g[k],self.sigma,self.view) for k,(z,d) in enumerate(zip(S,ds))])
        return self.apply(q,len(S))
def fieldset(model,x,bands,lift):
    xx=prolong(x) if lift else x
    run=[f.solve(xx,True,lift) for f in model[:bands]]
    return np.stack([q[0] for q in run]),[q[1] for q in run],max(q[2] for q in run)
def pathfit(model,x,y,weight,plan,prior,lift=False,inner=192,verbose=False,collect=False):
    """One plan is a list (number of bands, cap on full evaluations)."""
    n=len(x)
    x=np.array(x,dtype=float).clip(0,5.5)
    assert len(x)*(2 if lift else 1)==model[0].n
    t0=time.perf_counter();cpu=time.process_time();start=ledger(model)
    trace=[];snapshots=[];stops=[];maxdef=0.;tin=0.
    def evaluate(x,bands):
        nonlocal maxdef
        S,ds,defect=fieldset(model,x,bands,lift)
        maxdef=max(maxdef,defect)
        r0=weight.residual(S,y,bands)
        r=weight.apply(r0,bands)
        pen=float(regular(ten(x.ravel(),th.float32),n,prior)[0])
        obj=float(.5*r.double().square().sum())+pen
        return obj,S,ds,r,float(r0.square().mean().sqrt()),pen,defect
    for bands,cap in plan:
        pack=evaluate(x,bands);count=1
        accepted=0;stop='limit';mult=1.
        trace.append([bands,1,0,pack[0],*pack[4:],1.,0.,0.,time.perf_counter()-t0])
        if verbose:print('start',bands,round(pack[0],2),round(pack[4],4))
        if collect:snapshots.append(x.copy())
        while count<cap:
            obj,S,ds,r,_,_,_=pack
            sync();tic=time.perf_counter()
            J=weight.jac(S,ds)
            damp=mult*max(.01,.001*float((J**2).sum(0).mean()))
            p,sl,L,pg=local_step(ten(x.ravel(),th.float32),J,r,prior,n,inner,damp)
            del J
            tin+=time.perf_counter()-tic
            if sl>=0:stop='stationary';break
            ok=False
            for i in range(min(8,cap-count)):
                al=2.**(-i)
                xt=(x+al*p.reshape(x.shape)).clip(0,5.5)
                count+=1
                trial=evaluate(xt,bands)
                cost=trial[0]
                ok=cost<=obj+1.e-4*al*sl
                trace.append([bands,count,i+1,cost,*trial[4:],float(ok),al,pg,time.perf_counter()-t0])
                if verbose:print('try',bands,count,round(cost,2),round(trial[4],4),ok,al,round(L,2),round(trace[-1][-1],3),flush=True)
                if ok:
                    x=xt;pack=trial;accepted+=1
                    mult=max(.2,mult*.6) if i==0 else min(40.,mult*3.)
                    if collect:snapshots.append(x.copy())
                    break
                del trial
            if not ok:
                if count<cap:stop='line_search'
                break
            if (obj-pack[0])<=2.e-5*obj:
                stop='relative';break
        stops.append(stop)
    assert bands==4
    cost=ledger(model)-start;cost[3]=maxdef
    return dict(x=x,S=pack[1],trace=np.array(trace),snapshots=np.array(snapshots,dtype=np.float32),
                stops=np.array(stops),prior=prior,inner=inner,cost=cost,inner_s=tin,train_rms=pack[4],
                wall=time.perf_counter()-t0,cpu=time.process_time()-cpu,peak=gpu_mem())
def predict(model,p,g,lift):
    t=time.perf_counter();z=ledger(model)
    x=prolong(p['x']) if lift else p['x']
    last,_,err=model[4].solve(x)
    h1,h2=waves(np.concatenate((p['S'],last[None])),g)
    c=ledger(model)-z;c[3]=err
    return dict(h1=h1,h2=h2,S5=last,prediction_cost=c,prediction_wall=time.perf_counter()-t)

