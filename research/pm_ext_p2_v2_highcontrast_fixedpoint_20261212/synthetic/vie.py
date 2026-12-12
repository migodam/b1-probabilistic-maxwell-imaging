"""Batched primary-grid Maxwell VIE for multiport coded measurements and held predictions."""
from pathlib import Path
from time import perf_counter as clock, process_time as cpu
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, argparse, hashlib, json, math
from dataclasses import dataclass
import numpy as np
import torch as t

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
BASE=RESEARCH/'port_maxwell_highres_3d_benchmark_20261211'
ROOT=RESEARCH.parent/'.artifacts'/HERE.parent.name
SYN=ROOT/'synthetic'
LEGAL=ROOT/'acquisition'/'legal'
sys.path[:0]=[str(BASE),str(RESEARCH/'port_maxwell_gpu_fresnel_20261207'/'refine')]
from contract import ACTIVE, FIT_FREQS, FREQUENCIES, NC, UPPER, ACTIVE_UPPER, write_json, write_npz, coded, take_upper
from physics import Fixture
from stages import fit_stage
from network import load_transfer

DEV=('shell_e09','hollow_e09')
ALL=tuple(k+'_e%02d'%i for k in ('shell','hollow','gap') for i in (6,9,12))
if t.cuda.is_available():
    DEVICENAME='cuda'
    t.backends.cuda.matmul.allow_tf32=False
else:
    DEVICENAME='cpu'
t.set_num_threads(1)
def tensor(v,dtype=None):
    return t.as_tensor(v,dtype=dtype,device=DEVICENAME)
def arr(x):
    return x.detach().cpu().numpy()
def sync():
    if DEVICENAME=='cuda': t.cuda.synchronize()
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dot(x,y):
    return (x.conj()*y).sum(-1,keepdim=True)
def safe(x):
    return t.where(x.abs()>1e-32,x,1e-32)
def zeros(*s,dtype=t.float32):
    return t.zeros(s,device=DEVICENAME,dtype=dtype)
def eye(n,dtype=t.float32):
    return t.eye(n,device=DEVICENAME,dtype=dtype)
def realpair(v):
    return t.cat((v.real,v.imag),1)

@dataclass
class Field:
    e:t.Tensor
    S:np.ndarray
    Z:np.ndarray
    Q:np.ndarray
    residual:float
    mvp:int
    mode:str
    rcols:np.ndarray

class Grid:
    """Rows index source. Columns in each row are grouped by Cartesian component."""
    def __init__(self,n=12,freqs=FIT_FREQS,held=False,fine=False):
        self.n=n
        self.size=n**3
        self.fixtures=[Fixture(n,freq,held=held,fine=fine) for freq in freqs]
        self.p=self.fixtures[0].pad
        def stack(name):
            return np.stack([getattr(f,name) for f in self.fixtures])
        self.z0=stack('_Z0')
        self.fac=stack('port_factor')
        self.fa=tensor(self.fac,t.complex64)[:,None,None]
        self.alpha=tensor(stack('alpha'),t.complex64)[:,None,None]
        self.kernel=tensor(stack('_kernel'),t.complex64)
        self.selfterm=tensor(stack('self_term'),t.complex64)[:,None,None]
        self.b0=tensor(stack('_B128_t'),t.complex64)
        self.b=self.b0[:,:16].contiguous()
        self.normb=t.linalg.vector_norm(self.b,dim=-1,keepdim=True)
        self.mvp=0
        self.dense={}
        self.diag_delta=None
        self.wave={}
        self.nrhs=16
        self.freqs=tuple(freqs)
    def green(self,x,start=0,adjoint=False):
        nf,R=x.shape[:2]
        p,n=self.p,self.n
        self.mvp+=int(nf*R)
        axes=(-3,-2,-1)
        z=t.fft.fftn(x.reshape(nf,R,3,n,n,n),s=(p,p,p),dim=axes)
        ker=self.kernel[start:start+nf]
        if adjoint: ker=ker.conj()
        xx,xy,xz,yy,yz,zz=ker.unbind(1)
        a,b,c=z.unbind(2)
        u=xx[:,None]*a
        u.addcmul_(xy[:,None],b).addcmul_(xz[:,None],c)
        v=xy[:,None]*a
        v.addcmul_(yy[:,None],b).addcmul_(yz[:,None],c)
        w=xz[:,None]*a
        w.addcmul_(yz[:,None],b).addcmul_(zz[:,None],c)
        y=t.stack((u,v,w),2)
        y=t.fft.ifftn(y,dim=axes)[...,:n,:n,:n]
        return y.reshape(nf,R,-1)
    def finite_matrix(self,i):
        if i not in self.dense:
            if self.diag_delta is None:
                sites=t.cartesian_prod(*[t.arange(self.n,device=DEVICENAME)]*3)
                d=(sites[:,None,:]-sites[None,:,:])%self.p
                self.diag_delta=(d[...,0]*self.p+d[...,1])*self.p+d[...,2]
            idx=self.diag_delta
            tensor6=tensor(self.fixtures[i]._stencil,t.complex64).reshape(6,-1)
            a,b,c,d,e,f=tensor6[:,idx]
            self.dense[i]=t.cat([t.cat(q,dim=1) for q in ((a,b,c),(b,d,e),(c,e,f))])
        return self.dense[i]
    def exact(self,i,x):
        """Direct current/field solve on exact nonzero support, including air reconstruction."""
        mat=self.finite_matrix(i)
        chi=x.repeat(3)*self.alpha[i,0,0]
        ids=t.nonzero(chi.abs()>0).ravel()
        if len(ids)==0: return self.b[i]
        pre=mat[ids[:,None],ids[None,:]]
        A=-pre*chi[ids][None]
        A.diagonal().add_(1)
        b=self.b[i][:,ids].mT.contiguous()
        lu,piv,info=t.linalg.lu_factor_ex(A)
        y=t.linalg.lu_solve(lu,piv,b)
        for _ in range(1):
            y=y+t.linalg.lu_solve(lu,piv,b-A@y)
        j=zeros(16,3*self.size,dtype=t.complex64)
        j[:,ids]=y.mT*chi[ids][None]
        return self.b[i]+self.green(j[None],start=i)[0]
    def fields(self,x,nf,warm=None,tol=9.9e-6,limit=54,force=None):
        """Right Jacobi scaling; never rely on recurrence residuals for acceptance."""
        mvp0=self.mvp
        b=self.b[:nf]
        normb=self.normb[:nf]
        xa=x.flatten().repeat(3)[None,None]*self.alpha[:nf]
        fac=1/(1-self.selfterm[:nf]*xa)
        def apply(u):
            return u-self.green(u*xa)
        if warm is None:
            e=b.clone()
        else:
            cnt=min(nf,len(warm.e))
            e=t.cat((warm.e[:cnt],b[cnt:]),0)
        mode='bicg'
        if force is None and float(x.max())>2. and int((x>0).sum())<495: force='direct'
        if force=='direct': limit=0
        def check(y):
            r=b-apply(y)
            rel=t.linalg.vector_norm(r,dim=-1,keepdim=True)/normb
            return r,rel
        if force is None and float(x.max())>2:
            from split import split_solve
            probe=split_solve(self,x,b,e,xa,tol)
            if probe is not None:
                e=probe
                mode='split'
                limit=0
        if force=='block':
            from block import block_solve
            e=block_solve(self,x,b,e,xa,fac,apply,tol,limit=36)
            mode='block'
            limit=0
        r,rel=check(e)
        done=rel<tol*.62
        target=normb*(tol*.44)
        shadow=r.clone()
        p=r.clone()
        rho=dot(shadow,r)
        for it in range(limit):
            ph=fac*p
            v=apply(ph)
            alpha=rho/safe(dot(shadow,v))
            s=r-alpha*v
            sh=fac*s
            u=apply(sh)
            omega=dot(u,s)/safe(dot(u,u))
            e=t.where(done,e,e+alpha*ph+omega*sh)
            r=s-omega*u
            done=done|(t.linalg.vector_norm(r,dim=-1,keepdim=True)<target)
            if (it+1)%3==0 and bool(done.all()):
                break
            nr=dot(shadow,r)
            beta=nr*alpha/safe(rho*omega)
            p=t.where(done,0,r+beta*(p-omega*v))
            rho=nr
        r,rel=check(e)
        if not bool((rel<=tol).all()) or force=='direct':
            fail=arr(~(rel<=tol).all((1,2))) if force!='direct' else np.ones(nf,bool)
            mode+='-lu'+''.join(str(i) for i in np.flatnonzero(fail))
            for i in np.flatnonzero(fail):
                e[i]=self.exact(int(i),x)
            r,rel=check(e)
        if not bool((rel<=tol).all()):
            # Recheck the same finite stencil with complex128 accumulation.
            # Single precision FFT cancellation can be of order 1e-5 at high x.
            for i in np.flatnonzero(arr(~(rel<=tol).all((1,2)))):
                A=self.finite_matrix(int(i)).to(t.complex128)
                chi=xa[i,0].to(t.complex128)
                ids=t.nonzero(chi.abs()>0).ravel()
                As=-A[ids[:,None],ids[None,:]]*chi[ids][None]
                As.diagonal().add_(1)
                rhs=b[i].to(t.complex128)
                solution=t.linalg.solve(As,rhs[:,ids].mT)
                e[i]=(rhs+(A[:,ids]@(chi[ids,None]*solution)).mT).to(e.dtype)
                res=rhs-e[i].to(t.complex128)+(A@(chi*e[i]).mT).mT
                rel[i]=t.linalg.vector_norm(res,dim=-1,keepdim=True)/normb[i]
                mode+='+c128'+str(i)
        if not bool((rel<=tol).all()):
            raise ArithmeticError('original VIE gate failed '+str(arr(rel).max()))
        D=arr(self.fa[:nf]*(self.b0[:nf]@(xa*e).mT))
        D[:,:16]=.5*(D[:,:16]+D[:,:16].transpose(0,2,1))
        Z=self.z0[:nf,:,:16]+D
        Q=np.linalg.inv(np.eye(16)+Z[:,:16])
        S=np.eye(16)-2*Q
        rc=arr(rel).squeeze(-1)
        return Field(e,S,Z,Q,float(rc.max()),self.mvp-mvp0,mode,rc)
    def ds(self,state):
        """Exact reciprocal tangent w.r.t. real x, upper triangle only."""
        nf=len(state.e)
        e=(tensor(state.Q,t.complex64)@state.e).reshape(nf,16,3,self.size)
        r,c=UPPER
        return (2*self.fa[:nf]*self.alpha[:nf])*(e[:,r]*e[:,c]).sum(2)

def check(n=6):
    print('device',t.cuda.get_device_name() if DEVICENAME=='cuda' else DEVICENAME)
    grid=Grid(n)
    from time import perf_counter
    rng=np.random.default_rng(53)
    coords=grid.fixtures[0].points
    x0=tensor(.08+.85*np.exp(-np.sum(coords**2,1)*13),t.float32)
    for a in [1.,2.,4.,7.]:
        sync()
        start=perf_counter()
        st=grid.fields(x0*a,4)
        sync()
        print('VIE',a,st.residual,st.mvp/64,st.mode,perf_counter()-start,flush=True)
    st=grid.fields(x0,4)
    f0=grid.fixtures[1]
    s,ds,_,_=f0.evaluate(arr(x0),jac=True)
    def rel(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
    err_s=rel(st.S[1],s)
    err_ds=rel(arr(grid.ds(st)[1]),ds[UPPER])
    print('independent S,ds',err_s,err_ds,flush=True)
    assert err_s <3e-5 and err_ds<1e-4
    if n==12:
        for a in [1.,5.,8.,11.]:
            x=tensor((np.linalg.norm(coords,axis=1)<.43)*a,t.float32)
            for m in ['direct',None]:
                sync()
                start=perf_counter()
                st=grid.fields(x,4,force=m)
                sync()
                print('dense vs Krylov',a,st.residual,st.mvp/64,st.mode,perf_counter()-start,flush=True)
if __name__=='__main__':check(int(sys.argv[1]) if len(sys.argv)>1 else 6)
