"""Port-wave adjoints, original six-tone audit and voxel inversion. No training labels."""
from moments import *
from scipy.optimize import minimize
import time,hashlib
I=np.eye(M)
def tv(x,n):
    a=x.reshape(n,n,n)
    dif=np.zeros((3,)+a.shape)
    for k in range(3):
        np.moveaxis(dif[k],k,0)[:-1]=np.diff(np.moveaxis(a,k,0),axis=0)
    scale=np.sqrt(.05**2+np.sum(dif*dif,axis=0))
    p=dif/scale
    g=sum(np.roll(p[k],1,axis=k)-p[k] for k in range(3))
    return np.sum(scale-.05),g.ravel()
def recover(s):return sym((s-S0*I)/GAIN)
class Physics:
    def __init__(self,op,data):
        self.op=op
        self.data=data
        self.y=recover(data)
        self.k=len(op.lam)
        self.eye=np.eye(self.k)
        self.P=self.eye[:,:M]
        self.blank=evaluate(FREQ[:-1],op.lam,self.eye*0,H0)[0]
        self.baseline=norm(S0*I+GAIN*self.blank-data)
    def audit(self,v):
        # Independent solve in the physical reference. A single RHS failure rejects the candidate.
        a,_=matrices(FREQ[:-1],self.op.lam,v,H0)
        F=solve(a,np.broadcast_to(self.P,(6,self.k,M)))
        r=norm(a@F-self.P,axis=1).max()
        if not r<1e-8:raise ArithmeticError(r)
        return norm(S0*I+GAIN*F[:,:M]-self.data)/self.baseline,float(r)
    def start(self,h,tau,nf,gamma=.5,beta=None):
        self.h,self.tau,self.nf,self.shift=h,tau,nf,1j*gamma
        self.target=virtual(self.y[:nf],h)
        self.cie=beta
        self.denom=1.
        self.denom=max(self.calc(np.zeros_like(self.eye))[0],1.e-18)
    def calc(self,v):
        if self.cie is not None:return self.cie_loss(v)
        a,alpha=matrices(FREQ[:self.nf],self.op.lam,v,self.h)
        F=solve(a,np.broadcast_to(self.P,(self.nf,self.k,M)))
        e=F[:,:M]-self.target
        if self.tau>0:
            q=self.shift*alpha[:,None,None]
            L=self.eye-q*v
            C=F.swapaxes(1,2)@L
            CH=C.conj().swapaxes(1,2)
            residual=solve(I+self.tau*(C@CH),e)
            z=self.tau*(CH@residual)
            right=F-solve(a,L@z)+self.shift*z
            loss=norm(residual)**2+norm(z)**2/self.tau
        else:
            right=F;residual=e;loss=norm(e)**2
        G=(alpha[:,None,None]*(F@residual.conj()@right.swapaxes(1,2))).sum(axis=0)
        return loss/self.denom,(G.real+G.real.T)/self.denom
    def cie_loss(self,v):
        # Hard receiver constraint, eliminating all unmeasured currents by QR.
        beta=self.cie
        a,c=matrices(FREQ[:self.nf],self.op.lam,0.,H0)
        gd=1/np.diagonal(a,axis1=1,axis2=2)
        U=np.linalg.inv(self.eye+beta*v)
        J=np.zeros((len(a),self.k,M),complex)
        J[:,:M]=self.target/gd[:,:M,None]-I
        L=U@(self.eye-c[:,None,None]*v*gd[:,None,:])
        B=(U@v)@(gd[:,:,None]*c[:,None,None]*self.P)
        Q,R=np.linalg.qr(L[:,:,M:],mode='reduced')
        J[:,M:]=solve(R,Q.conj().swapaxes(1,2)@(B-L@J))
        e=L@J-B
        rhs=gd[:,:,None]*(J+self.P)*c[:,None,None]+beta*e
        G=-(U.T@e.conj()@rhs.swapaxes(1,2)).sum(axis=0)
        return norm(e)**2/self.denom,(G.real+G.real.T)/self.denom
class Timed:
    def __init__(self,op,packet,dest,budget,assembly):
        self.t0=perf_counter();self.cpu=time.process_time()
        self.op=op;self.dest=dest;self.budget=budget;self.assembly=assembly
        self.sha=hashlib.sha256(packet.read_bytes()).hexdigest()
        with np.load(packet) as f:
            assert f.files==['data']
            self.phy=Physics(op,f['data'])
        self.rows=[];self.best=np.inf;self.states=[];self.info=None
    def track(self):
        self.t0-=self.assembly
        self.history={}
        self.remain=iter([1.,2.,3.,4.,5.,6.,8.,10.,12.,15.,20.,30.,45.,60.,90.,np.inf])
        self.next=next(self.remain)
    def log(self,v,obj,gn,stage,vector,mesh,label):
        err,cert=self.phy.audit(v)
        sec=perf_counter()-self.t0
        self.rows.append(dict(sec=sec,cpu=time.process_time()-self.cpu,train=err,residual=cert,
                   obj=obj,grad=gn,stage=stage,mesh=mesh,label=label,h=self.phy.h,nf=self.phy.nf,tau=self.phy.tau,
                   beta=self.phy.cie,reason='',assembly=self.assembly))
        if hasattr(self,'history'):
            while sec>self.next:
                if self.info is not None:self.history[self.info[0]]=self.info[2]
                self.next=next(self.remain)
            if self.rows[-1]['stage']>6 and not hasattr(self,'warm'):
                self.warm=True
                if self.info is not None:self.history[self.info[0]]=self.info[2]
        if sec>self.budget:raise TimeoutError()
        if err<self.best:
            self.best=err
            self.info=(len(self.rows)-1,v.copy(),vector.copy(),mesh,label)
    def finish(self,convert=lambda v,n,l:v):
        assert self.info is not None
        i,v,z,m,l=self.info
        u=convert(z,m,l)
        self.rows[-1]['reason']=self.rows[-1]['reason'] or 'end'
        save_csv(self.dest.with_suffix('.csv'),self.rows)
        aux={f'pre_{i}':arr for i,arr in getattr(self,'history',{}).items()}
        np.savez_compressed(self.dest.with_suffix('.npz'),x=u,V=v,idx=i,sha=self.sha,budget=self.budget,**aux,
                            model=l,z=z,states=np.array(self.states,dtype=float))
        print(self.dest.stem,len(self.rows),i,'%.6g'%self.best,'%.3fs'%self.rows[-1]['sec'],flush=True)
def voxel(t,method,n=12,rule='exact',iters=45,weight=.002,store=True):
    phy=t.phy;op=t.op
    loads=[2.55,1.,.65,.27,.09,H0] if 'Port' in method else [H0]*6
    tau=[1.,.5,.15,.04,.01,0.] if 'Soft' in method else [0.]*6
    counts=[1,2,3,5,6,6]
    betas=[None]*6
    if method=='CIE':
        counts=[6,6];betas=[6.,1.];iters=3*iters
    x=np.full(n**3,.025)
    for stage,(h,q,nf,beta) in enumerate(zip(loads,tau,counts,betas),1):
        phy.start(h,q,nf,beta=beta)
        def fun(y):
            v=op.material(y,n,rule=rule)
            loss,G=phy.calc(v)
            p,d=tv(y,n);s=weight/(n*n*8.)
            val=loss+s*p
            g=op.transpose(G,n,rule=rule)+s*d
            t.log(v,val,norm(g),stage,y,n,'voxel')
            return val,g
        res=minimize(fun,x,method='L-BFGS-B',jac=True,bounds=[(0.,12.)]*len(x),
                options=dict(maxiter=iters,maxls=20,ftol=1e-12,gtol=1e-9,maxcor=12))
        x=res.x
        t.rows[-1]['reason']=str(res.message)
        if store:t.states.append(x.copy())
    return x
def verify(op):
    rng=np.random.default_rng(618114)
    n=6
    x=rng.uniform(1.,4.,n**3)
    dx=rng.normal(size=n**3)
    dx/=norm(dx)
    s=measure(FREQ[:-1],op.lam,op.material(x+dx,n))[0]
    f=Physics(op,s)
    rows=[]
    for h,tau,beta in [(H0,0.,None),(2.55,0.,None),(H0,.01,None),(.65,.2,None),(H0,0.,6.),(H0,0.,1.)]:
        f.start(h,tau,4,beta=beta)
        def fun(x):
            val,G=f.calc(op.material(x,n))
            return val,op.transpose(G,n)
        a,g=fun(x)
        d=g@dx
        ep=2e-5
        num=(fun(x+ep*dx)[0]-fun(x-ep*dx)[0])/(2*ep)
        err=abs(num-d)/max(abs(d),1.e-12)
        zero=fun(x+dx)[0]
        rows.append(dict(h=h,tau=tau,beta=beta,value=a,err=err,zero=zero))
        print('check',h,tau,beta,err,zero,flush=True)
        assert err<2e-5 and zero<1e-18
    save_csv(ROOT/'gradient_check.csv',rows)
if __name__=='__main__':verify(Cosine())
