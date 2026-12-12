"""Full port equations and full double precision reciprocal linearizations on CUDA.
No training or observed wave is available to the field operator itself."""
from pathlib import Path
import sys,os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'denoise'))
from anchor import *
import lm
import fixture_bank
root6=J/src.name
def tensor(x):
    return torch.as_tensor(x,device='cuda')

def open_rows(m,a):
    v=tensor(np.linalg.solve(np.eye(16)+a['impedance'],np.eye(16)))
    w=tensor(a['fields'].reshape(16,-1)).to(torch.complex128)
    l=(v@w).reshape(16,3,-1)
    r=(v.T@w).reshape(16,3,-1)
    B=torch.cat([(l[i]*r[i:]).sum(1) for i in range(16)])
    return B.mul_(2*m.port_factor*m.alpha)

def assemble_rows(s):
    # Stable ordering per column of d(lift)/dx. No scatter-add to a shared output.
    n=np.diff(s.indptr)
    order=np.argsort(n,kind='stable')
    parts=[]
    for j in range(0,len(order),96):
        ids=order[j:j+96]
        width=int(n[ids].max())
        if width==0:continue
        k=np.arange(width)[None,:]
        valid=k<n[ids,None]
        p=np.where(valid,s.indptr[ids,None]+k,0)
        ix=tensor(s.indices[p].ravel().astype(np.int64))
        a=tensor(np.where(valid,s.data[p],0.))
        parts.append((tensor(ids),ix,a))
    return parts

def gather(parts,t):
    y=t.new_zeros((NV,t.shape[1]))
    for ids,ix,a in parts:
        terms=t.index_select(0,ix).reshape(*a.shape,-1)
        y.index_copy_(0,ids,(terms*a[:,:,None]).sum(1))
    return y

def linearize(st,model,verify):
    blocks=[]
    err=0.
    lift=getattr(st,'lift',None)
    if lift is not None:
        s=lift.jac.T.tocsr()
        s.sort_indices()
        P=assemble_rows(s)
    for i,(m,a) in enumerate(zip(model,st.records)):
        _,B=coded(st.scattering[i],design()[0][i],derivative=True)
        L=open_rows(m,a)
        if lift is not None:
            # Real sparse transpose applied to real/imaginary columns together
            t=torch.view_as_real(L.T.contiguous()).reshape(24**3,-1)
            L=torch.view_as_complex(gather(P,t).reshape(NV,136,2)).T
        Z=tensor(B)@L
        if verify:
            # Independent non-square directional contraction without a lift pullback.
            v=np.cos(np.arange(NV)*.371+.06)
            u=(lift.jac@v if lift is not None else v)
            e=a['fields'].reshape(16,-1).astype(np.complex128)
            dz=m.port_factor*m.alpha*(e@(e*np.tile(u,3)).T)
            q=np.linalg.inv(np.eye(16)+a['impedance'])
            w=B@(2*q@dz@q)[UPPER]
            err=max(err,rel((Z@tensor(v.astype(complex))).cpu().numpy(),w))
        blocks.extend((Z.real,Z.imag))
    assert err<2e-10
    st.jac=torch.cat(blocks,dim=0)/S70
    torch.cuda.synchronize()
    return err

def pivot(H,b,x,hi):
    """Same box principal pivots as the 12-grid reference, no host normal matrix."""
    start=clock()
    g=H@x-b
    scale=1./H.diagonal().clamp_min(1e-10)
    free=(x>0)|(x-scale*g>0) if bool(x.any()) else torch.ones_like(x,dtype=torch.bool)
    upp=torch.zeros_like(free)
    best=x
    obj0=.5*x@(g-b);obj=obj0
    hist=[]
    def kkt(z,g):return (z-torch.minimum((z-g).clamp_min(0.),hi)).abs().amax()
    for k in range(16):
        ix=torch.nonzero(free).flatten()
        z=hi*upp
        if ix.numel():
            rhs=(b-H@z).index_select(0,ix)
            A=H[ix[:,None],ix[None,:]]
            L,info=torch.linalg.cholesky_ex(A)
            if info.item():raise ArithmeticError('non-positive active Hessian')
            z[ix]=torch.cholesky_solve(rhs[:,None],L)[:,0]
        grad=H@z-b
        v=torch.minimum(z.clamp_min(0.),hi)
        gv=H@v-b
        fv=.5*v@(gv-b)
        if fv<obj:best=v;obj=fv
        active=z-scale*grad
        err=float(kkt(v,gv));hist.append((ix.numel(),err))
        if err<1e-7:break
        free=(active>0)&(active<hi)
        upp=active>=hi
        if k>=4 and hist[-1][0]==hist[-3][0] and abs(err-hist[-3][1])<1e-12:break
    g=H@best-b
    if obj>=obj0-1e-11:
        p=torch.minimum((x-scale*g).clamp_min(0.),hi)-x
        a=(-(g@p)/(p@(H@p)).clamp_min(1e-25)).clamp(0,1)
        best=x+a*p;g=H@best-b
    kerr=float(kkt(best,g))
    return best,dict(pivots=k+1,kkt=kerr,free=int(((best>0)&(best<hi)).sum()),
                     pivot_s=clock()-start,inner_stop='kkt' if kerr<1.e-7 else 'cap_or_cycle')

def step(st,bands,damp,smooth,mass,sigma,prior=None,weight=0.,tv=0.,eq=0.,radius=0.):
    start=clock()
    x=tensor(st.x);r=tensor(st.r);a=st.jac[:bands*480];b=r[:bands*480]
    if eq:
        a=a.view(-1,24,10,NV)
        a=(a-eq*a.mean(1,keepdim=True)).view(-1,NV)
        b=b.view(-1,24,10)
        b=(b-eq*b.mean(1,keepdim=True)).flatten()
    H=a.T@a
    rhs=a.T@(a@x-b)+damp*x
    w=smooth*(1+(tv*(st.x[lm.L]-st.x[lm.R]))**2)**(-.5)
    l=tensor(lm.L);rr=tensor(lm.R)
    H[l,rr]-=tensor(w);H[rr,l]-=tensor(w)
    deg=np.bincount(lm.L,w,minlength=NV)+np.bincount(lm.R,w,minlength=NV)
    H.diagonal().add_(tensor(deg+damp+mass+weight))
    if prior is not None:rhs+=tensor(weight*prior.ravel())
    if radius>0:
        lo=(x-radius).clamp_min(0);hi=(x+radius).clamp_max(5.5)
    else:lo=torch.zeros_like(x);hi=lo+5.5
    u,diag=pivot(H,rhs-H@lo,x-lo,hi-lo)
    d=u+lo-x
    y=st.jac@d
    alpha=float((-(r@y)/(y@y).clamp_min(1e-26)).clamp(0,1))
    v=d.cpu().numpy()
    diag.update(max_step=float(abs(v).max()),radius=radius,qp_s=clock()-start,damp=damp,bands=bands,
       direction_norm=float(np.linalg.norm(v)),alpha=alpha,smooth=smooth,mass=mass,weight=float(np.mean(weight)))
    return v,diag

class Open(Fine):
    """Full-wave checkpoints. Skip only the tangents of rejected or final states."""
    def __init__(self,feed,sigma,n,op):
        self.y=feed;self.sigma=sigma;self.n=n
        self.model=fixture_bank.fixed(n) if (J/'temp/bank').exists() else models(n,False,'cuda')
        self.op=op;self.cache=[None]*4;self.audit=[]
        self.physics=self.linear=self.lifting=0.;self.rhs=0;self.probes=[]
    def linearize(self,st):
        if st.jac is not None:return
        t=clock()
        if self.n==12:del st.lift
        e=linearize(st,self.model,not self.probes)
        self.linear+=clock()-t
        self.probes.append(e)
    def account(self):
        return dict(audits=self.audit,physics_s=self.physics,linear_s=self.linear,lift_s=self.lifting,
                    rhs=self.rhs,checks=self.probes)

@torch.inference_mode()
def coarse(y,sigma,arm):
    t=clock()
    learn=arm!='C'
    net=load_solver('cuda') if learn else None
    load_s=clock()-t;feed,front=frontend(y,arm)
    tl=clock();z=bps(feed,already_rounded=True);bp=clock()-tl
    prev=clock()
    if learn:
        seed,l,amp=propose(net,z)
        seed=np.clip(seed-.024,0.,5.5)
        conf=expit(l)
    else:seed=initial(z)
    ns=clock()-prev;px=0.
    eng=Open(feed,sigma,12,lambda x:SimpleNamespace(material=x.reshape(12,12,12),mean_err=0.))
    st=eng.state(np.zeros(NV))
    hist=[st.x];steps=[]
    def test(k,j,x,rec):
        nonlocal st
        trial=eng.state(np.clip(x,0.,5.5))
        v0=float(st.r@st.r);v=float(trial.r@trial.r)
        ok=v<(1.-1.e-11)*v0
        steps.append(dict(k=k,j=j,accept=bool(ok),before=v0,candidate=v,fit=fit(trial,sigma),**rec))
        if ok:st=trial
        return ok
    for j,s in enumerate((1.,.55,.23)):
        if test(1,j,seed.ravel()*s,dict(scale=s)):break
    hist.append(st.x)
    for k in range(2,7):
        i=k-2
        eng.linearize(st)
        n=(1,2,2,3,3)[i];q=(.94,.91,.82,.72,.52)[i]
        d=(25.,18.,11.,7.,4.)[i];s=(27.,20.,15.,11.,8.)[i]
        prior=None;w=0.
        if learn:
            tick=clock();pp,_,_=propose(net,z,st.x)
            prior=np.clip(.57*pp+.43*seed,0,5.5)
            w=(26.,18.,11.,5.,2.)[i]*(1.35-.7*conf.ravel())
            px+=clock()-tick
        for j in range(2):
            if j:n=4;q=0.;d*=5.;w=0.
            v,info=step(st,n,d,s,1.15,sigma,prior,w,1.15 if k>=5 else 0.,q)
            scale=min(1.,1.65/max(abs(v).max(),1.e-15))
            if info['alpha']<=.001 and j==0:
                steps.append(dict(k=k,j=j,skipped=True,**info));continue
            if j:scale=min(scale,.7*info['alpha'])
            if test(k,j,st.x+scale*v,dict(scale=float(scale),**info)):break
        hist.append(st.x)
    return feed,st.x,np.array(hist),dict(steps=steps,front=front,load_s=load_s,bps_s=bp,seed_s=ns,prox_s=px,
        total_s=clock()-t,**eng.account())

def blocks(eng,x,count):
    t=clock()
    st=eng.state(x)
    h=[st.x.copy()];steps=[];s=0;j=0
    for i in range(1,count+1):
        eng.linearize(st)
        eta=(eng.sigma/S70)**2
        factor=(1.,.5+.5*eta,eta)[min(s,2)]
        mult=4.**min(j,5)
        damp=(1.8,.85,.85,.45,.3)[min(s,4)]*mult
        v,info=step(st,4,damp,2.4*factor,.13*factor,eng.sigma,tv=2.,radius=1.6/np.sqrt(mult))
        scale=min(1.,info['alpha']*.70) if j else 1.
        trial=eng.state(np.clip(st.x+scale*v,0.,5.5))
        before=float(st.r@st.r);val=float(trial.r@trial.r)
        ok=val<(1.-1.e-11)*before
        if ok:st=trial;s+=1;j=0
        else:j+=1
        h.append(st.x.copy())
        steps.append(dict(k=i,accept=ok,before=before,candidate=val,scale=float(scale),fit=fit(trial,eng.sigma),**info))
        yield i,st,np.array(h),dict(steps=list(steps),total_s=clock()-t,**eng.account())
