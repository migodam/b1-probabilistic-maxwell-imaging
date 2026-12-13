"""Full volume solves with recursive block elimination and residual correction."""
from field import *
import torch as t
t.set_num_threads(1)
DEVICE='cuda' if t.cuda.is_available() else 'cpu'
if DEVICE=='cuda':
    t.backends.cuda.preferred_linalg_library('cusolver')
    t.backends.cuda.matmul.allow_tf32=False
def sync():
    if DEVICE=='cuda':t.cuda.synchronize()
def ct(x):return t.as_tensor(x,dtype=t.complex128,device=DEVICE)
def rt(x):return t.as_tensor(x,dtype=t.float64,device=DEVICE)
def sq(z):return z.abs().square()
def inv(x):
    if DEVICE=='cpu':return t.linalg.inv(x)
    return t.linalg.inv_ex(x.contiguous(),check_errors=False).inverse
def eye(n):return t.eye(n,device=DEVICE,dtype=t.float64)
def apply(f,b):
    if isinstance(f,t.Tensor):return f@b
    fl,g,u,fr,k=f
    a=apply(fl,b[...,:k,:])
    c=apply(fr,b[...,k:,:]-g@a)
    return t.cat((a-u@c,c),-2)
def fact(a):
    n=a.shape[-1]
    if n<=90:return inv(a)
    k=n//2
    l=fact(a[...,:k,:k])
    u=apply(l,a[...,:k,k:])
    g=a[...,k:,:k]
    r=fact(a[...,k:,k:]-g@u)
    return l,g,u,r,k
class System:
    def __init__(self,cores,f):
        # cores is a list of lists (different Q values or one common empty operator).
        self.G,self.B,self.D=[ct(np.array([[c[j] for c in row] for row in cores])) for j in range(3)]
        self.alpha=ct(loss(f))[None,:,None,None]
        self.f=np.array(f);self.nf=len(f);self.n=self.G.shape[-1]//3
    def sampled(self,idx):
        if self.G.shape[0]==1:return self
        new=System.__new__(System)
        new.__dict__.update(self.__dict__)
        new.G=self.G[idx];new.B=self.B[idx];new.D=self.D[idx]
        return new
class State:
    def __init__(self,sys,x,acc=1):
        self.x=x
        self.sys=sys
        self.X=x.repeat_interleave(3,-1)[:,None,:,None]*sys.alpha
        self.acc=acc
        self.A=eye(sys.n*3)-sys.G*self.X.mT
        # flatten the independent systems, never aggregate their physical information
        size=self.A.shape[-1]
        self.fac=fact(self.A.reshape(-1,size,size).to(t.complex64 if acc>0 else t.complex128))
        k=sys.B[...,:M]
        self.W,self.error=self.solve(k.expand(x.shape[0],-1,-1,-1))
        self.T=sys.D[...,:M,:M]+sys.B[...,:M].mT@(self.X*self.W)
    def solve(self,b):
        k=self.acc
        def f(z):
            m=z.reshape(-1,*z.shape[-2:])
            return apply(self.fac,m.to(t.complex64 if k>0 else t.complex128)).reshape(z.shape).to(t.complex128)
        v=f(b)
        for j in range(k):
            v=v+f(b-self.A@v)
        res=sq(b-self.A@v).sum(-2)/(sq(b).sum(-2)+1e-60)
        return v,res.amax(dim=(-2,-1)).sqrt()
def D(U,h):
    J=inv(eye(U.shape[-1])-1j*h*U)
    return J@U,J
def submat(T,groups):
    if groups is None:return T.unsqueeze(2)
    return T[...,groups[:,:,None],groups[:,None,:]]
def cost(x):return sq(x).flatten(1).sum(-1)
def pair(x):return x.reshape(len(x),-1)
class Task:
    def __init__(self,sys,measured,groups=None,weight='band',counts=None,gamma=.3):
        self.sys=sys;self.groups=groups;self.gamma=gamma
        self.weight=weight
        self.blank=submat(sys.D[...,:M,:M],groups)
        self.obs=measured
        self.target=(measured+measured.mT)/2
        self.denom=cost(self.obs-self.blank)
        self.counts=counts
    def apparent(self,state):
        return submat(state.T,self.groups)
    def raw(self,state):
        e=self.apparent(state)-self.obs
        return (cost(e)/self.denom).sqrt(),(sq(e).flatten(2).sum(-1)/sq(self.obs-self.blank).flatten(2).sum(-1)).sqrt()
    def start(self,h,tau,nf):
        self.h=h;self.tau=tau;self.nf=nf
        obs=self.target[:,:nf]
        self.goal=D(obs,h)[0] if h else obs
        X0=self.blank[:,:nf]
        E=self.goal-(D(X0,h)[0] if h else X0)
        if self.weight=='band':
            self.scale=(sq(E).flatten(2).sum(-1)*nf).clamp_min(1e-27).rsqrt()[:,:,None,None,None]
        else:self.scale=cost(E).clamp_min(1e-27).rsqrt()[:,None,None,None,None]
    def reduced(self,state):
        # Columns correspond to physical transmitters. No Hermitian transpose on reciprocal fields.
        nf,h,tau=self.nf,self.h,self.tau
        G=self.sys.G
        x=state.X
        P=state.W[:,:nf]
        T=self.apparent(state)[:,:nf]
        if self.groups is not None:
            P=P[...,self.groups].movedim(-2,2)
        else:P=P.unsqueeze(2)
        if h:
            T,L=D(T,h)
            P=P@L
        e=T-self.goal
        erro=state.error
        if tau:
            # Lx=I-i gamma X; auxiliary currents live on all voxel components.
            g=self.gamma
            lx=1-1j*g*x[:,:nf,None]
            C=P.mT*lx.mT
            cv=eye(P.size(-1))+tau*(C@C.mH)
            wt=inv(t.linalg.cholesky_ex(cv,check_errors=False).L)
            y=wt@e
            aux=tau*C.mH@(wt.mH@y)
            side=lx*aux
            side2=side.transpose(2,3).flatten(3)
            if nf<self.sys.nf:
                side2=t.nn.functional.pad(side2,(0,0,0,0,0,self.sys.nf-nf))
            corr,er=state.solve(G@side2)
            corr=corr.unflatten(3,(side.shape[2],side.shape[4])).transpose(2,3)
            erro=t.maximum(erro,er)
            V=P-corr[:,:nf]+1j*g*aux
            if h:
                bare=state.W[:,:nf]
                bare=bare.unsqueeze(2) if self.groups is None else bare[...,self.groups].movedim(-2,2)
                V=V-1j*h*P@(bare.mT@side)
            U=P@wt.mT
            e=y
        else:U=V=P
        a,b,c,_,p=U.shape
        left=U.reshape(a,b,c,-1,3,p)
        right=V.reshape(a,b,c,-1,3,p)
        # df = 2 Re <whitened e, J dx>. J is the fixed-optimal-current Jacobian.
        J=(left[...,0,:,None]*right[...,0,None,:]+left[...,1,:,None]*right[...,1,None,:]+left[...,2,:,None]*right[...,2,None,:])
        J=J*(self.scale*self.sys.alpha[:,:nf,None]).unsqueeze(-1)
        y=(e*self.scale)
        J=J.movedim(3,-1).reshape(a,-1,self.sys.n)
        J=t.cat((J.real,J.imag),dim=1)
        y=t.cat((pair(y.real),pair(y.imag)),dim=1)
        return J,y,erro
def tvmat(n):
    a=np.arange(n**3).reshape(n,n,n)
    pairs=np.vstack([np.stack([np.take(a,np.arange(n-1),axis=i).ravel(),np.take(a,np.arange(1,n),axis=i).ravel()],-1) for i in range(3)])
    return t.as_tensor(pairs.T.astype(np.int64),device=DEVICE)
class TV:
    def __init__(self,n,coef=.002,smooth=.06):
        self.n=n;self.u,self.v=tvmat(n)
        self.lam=coef/len(self.u);self.floor=smooth
    def evaluate(self,x,hess=False):
        d=x[:,self.u]-x[:,self.v];r=(d*d+self.floor**2).sqrt()
        value=self.lam*(r-self.floor).sum(-1)
        w=self.lam/r
        g=t.zeros_like(x)
        g.index_add_(1,self.u,w*d);g.index_add_(1,self.v,-w*d)
        if not hess:return value,g
        H=x.new_zeros((len(x),x.shape[-1],x.shape[-1]))
        H[:,self.u,self.v]=-w
        H[:,self.v,self.u]=-w
        H.diagonal(dim1=1,dim2=2).copy_(-H.sum(-1))
        return value,g,H
def check():
    rng=np.random.default_rng(56477);q=300;n=2
    f=F[:3];sy=System([build(n,q,f=f)],f)
    x=rt(rng.uniform(.3,4.,size=(2,n**3)))
    y=rt(rng.uniform(.2,11.,size=(2,n**3)))
    dx=rt(rng.normal(size=x.shape))
    truth=State(sy,y,0)
    for groups in [None,t.tensor([[1,2,4,11],[0,2,3,8]],device=DEVICE)]:
        prob=Task(sy,submat(truth.T,groups),groups)
        for h,tau,nf in ([(0.,0.,2),(12.,0.,3),(12.,.1,2),(0.,1.,3)]):
            prob.start(h,tau,nf)
            def go(z):
                v=State(sy,z,0)
                a,r,err=prob.reduced(v)
                return sq(r).sum(-1),2*((a@dx[...,None]).squeeze(-1)*r).sum(-1)
            s=1e-5
            ana=go(x)[1];num=(go(x+s*dx)[0]-go(x-s*dx)[0])/(2*s)
            print(h,tau,nf,ana.tolist(),num.tolist(),float((ana-num).abs().max()))
            assert t.allclose(ana,num,rtol=2.e-6,atol=1e-9)
if __name__=='__main__':check()
