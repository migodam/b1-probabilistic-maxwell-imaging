"""Joint-clock batched, box-constrained voxel LM. Scores use original measured ports."""
from fast import *
import tg_current
DEFAULT=[.997,1.022,1.067,1.10,1.185,1.246,1.318]
def schedule(method,nf,steps=10,peak=12.,soft=20.):
    # All objectives return to the same physical problem.
    h=np.array([1.,.45,.18,.063,.015,0.])*peak
    u=np.array([1.,.4,.13,.035,.005,0.])*soft
    if method=='Split':
        h=np.array([1.,.36,.12,0.,0.,0.])*peak
        u=np.array([0.,0.,0.,.05,.006,0.])*soft
    if method in ('DBIM','Hop','Soft'):h*=0
    if method in ('DBIM','Hop','Port'):u*=0
    if method=='DBIM':return [(0.,0.,nf,steps*6)]
    fcnt=[min(nf,k) for k in [1,2,3,4,5,nf]] if method=='Hop' else [nf]*6
    return [(float(a),float(b),c,steps) for a,b,c in zip(h,u,fcnt)]
def proj(H,g,x,lamb,active=1):
    d=H.diagonal(dim1=-1,dim2=-2)
    reg=d.mean(-1).clamp_min(1.e-12)*lamb
    a=H+t.diag_embed(reg[:,None].expand_as(g))
    def update(aa,rhs):
        return (inv(aa.float()).double()@rhs[...,None]).squeeze(-1)
    p=-update(a,g)
    for _ in range(active):
        at=((x+p<0)&(g>0))|((x+p>12)&(g<0))
        u=t.where(at,(x+p).clamp(0,12)-x,0.)
        aa=t.where(at[:,:,None]|at[:,None,:],0.,a)+t.diag_embed(at.double())
        z=(a@u[...,None]).squeeze(-1)
        p=u-update(aa,t.where(at,0.,g+z))
    p=(x+p).clamp(0.,12.)-x
    w=-g/(d+reg[:,None])
    w=(x+w).clamp(0.,12.)-x
    def opt(v):
        num=-(v*g).sum(-1);den=(v*(a@v[...,None]).squeeze(-1)).sum(-1)
        t0=(num/den.clamp_min(1e-28)).clamp(0,1)
        return v*t0[:,None],t0*(num-.5*t0*den)
    pp,q=opt(p);ww,z=opt(w)
    return t.where((q>=z)[:,None],pp,ww)
class Trial:
    def __init__(self,task,cap=120.,accuracy=1):
        self.task=task;self.cap=cap;self.log=[]
        count=len(task.obs);self.n=task.sys.n;self.acc=accuracy
        self.x0=rt(np.full((count,self.n),.025))
        self.count=count;self.stop=['steps']*count
        self.best=rt(np.full(count,np.inf))
        self.x=self.x0.clone()
        self.ix=t.zeros_like(self.best,dtype=t.long)
        self.setup=0.
    def start(self):
        sync();self.t0=getattr(self,'entered',None) or time()
    def test(self,x):
        st=State(self.task.sys,x,self.acc)
        if bool((st.error>3e-8).any()):
            st=State(self.task.sys,x,2)
        return st
    def submit(self,st,j,k,aux,err=None):
        raw,tones=self.task.raw(st)
        e=st.error if err is None else err
        if not bool(((e<=1.e-7)&t.isfinite(raw)).all()):raise ArithmeticError((raw,e))
        sync();elapsed=time()-self.t0
        good=(raw<self.best)&(elapsed<=self.cap)
        self.x=t.where(good[:,None],st.x,self.x)
        self.ix=t.where(good,len(self.log),self.ix)
        self.best=t.where(good,raw,self.best)
        self.log.append((j,k,elapsed,st.x,raw,aux,e,self.best,tones))
        if elapsed>self.cap:raise TimeoutError
    def gn(self,method,plan,tv,active=1):
        x=self.x0
        for j,(h,tau,nf,steps) in enumerate(plan,1):
            self.task.start(h,tau,nf)
            damp=t.full_like(self.best,.3)
            state=self.test(x)
            def local(s):
                J,y,err=self.task.reduced(s)
                value,g,Q=tv.evaluate(s.x,True)
                val=value+sq(y).sum(-1)
                grad=J.mT@y[...,None]
                H=(J.float().mT@J.float()).double()
                return val,H+.5*Q,grad.squeeze(-1)+.5*g,err
            f,H,g,e=local(state)
            self.submit(state,j,0,f,e)
            del state
            for k in range(1,steps+1):
                dx=proj(H,g,x,damp,active)
                u=(x+dx).clamp(0.,12.)
                cand=self.test(u)
                z,B,r,e=local(cand)
                self.submit(cand,j,k,z,e)
                ok=z<f
                damp=(damp*t.where(ok,.43,5.5)).clamp(1.e-6,1.e9)
                f=t.where(ok,z,f)
                g=t.where(ok[:,None],r,g)
                x=t.where(ok[:,None],u,x)
                H=t.where(ok[:,None,None],B,H)
                del cand
    def aux(self,method,tv,nsteps,snr,csi_bp):
        sy=self.task.sys
        assert self.task.groups is None
        def emit(x,j,k,aux):
            self.submit(self.test(x),j,k,aux)
        self.submit(self.test(self.x0),0,0,t.zeros_like(self.best))
        self.stop=tg_current.solve(method,sy.G,sy.B[...,:M],(self.task.target-self.task.blank).squeeze(2),
           sy.alpha.ravel(),self.x0,tv.evaluate,emit,nsteps,noise_relative=rt(10**(-np.array(snr)/20)).expand(self.count),
           csi_bp=csi_bp,mixed=getattr(self,'mixed',False))
    def run(self,method,steps=10,tv=.002,active=1,peak=12.,soft=20.,snr=SNR,csi_bp=True,auxsteps=240,plan=None):
        self.start()
        reg=TV(round(self.n**(1/3)),tv)
        try:
            if method in ['CIE','CSI']:self.aux(method,reg,auxsteps,snr,csi_bp)
            else:self.gn(method,plan or schedule(method,self.task.sys.nf,steps,peak,soft),reg,active)
        except TimeoutError:self.stop=['timeout']*self.count
        sync();self.wall=time()-self.t0
        assert t.isfinite(self.best).all()
        return self
    def save(self,path):
        path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(path,x=self.x.cpu().numpy(),idx=self.ix.cpu().numpy(),train=self.best.cpu().numpy(),
          cap=self.cap,wall=self.wall,stop=self.stop,clock=[r[:3] for r in self.log],
          **{s:t.stack([r[k] for r in self.log]).cpu().numpy() for k,s in enumerate(('states','raw','aux','error','best','tones'),3)})
def obs(measured):
    return (ct(measured)-ZERO*eye(M))/GAIN
def standard(sy,measured,**kwargs):
    return Task(sy,obs(measured).unsqueeze(2),**kwargs)
