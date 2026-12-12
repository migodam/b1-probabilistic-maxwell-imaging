"""Batched 16-drive reciprocal Maxwell operator. All model decisions use only training waves."""
import os,sys,time,functools,platform
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import torch as th
from scipy import fft
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'.artifacts'/HERE.name
V1=HERE.parent/'pm_ext_p4_noise_norm_bae_20261212'
HIGH=HERE.parent/'port_maxwell_highres_3d_benchmark_20261211'
sys.path[:0]=[str(HIGH),str(V1)]
from physics import Fixture
from contract import (FREQUENCIES,ACTIVE,UPPER,ACTIVE_UPPER,load_transfer,load_states,
                      held_probe_response,coded,take_upper,real_rows,write_npz,TARGETS,write_json)
DEVICE=os.environ.get('PM_DEVICE','cuda' if th.cuda.is_available() else 'cpu')
th.set_num_threads(1)
if DEVICE=='cuda':
    th.backends.cuda.matmul.allow_tf32=False
    th.cuda.set_per_process_memory_fraction(float(os.environ.get('PM_GPU_SHARE','.40')))
def hardware():
    print('platform',platform.platform(),platform.python_version(),'torch',th.__version__,'numpy',np.__version__,
          th.cuda.get_device_name() if DEVICE=='cuda' else DEVICE,flush=True)
def sync():
    if DEVICE=='cuda':th.cuda.synchronize()
def gpu_mem():
    return int(th.cuda.max_memory_allocated()) if DEVICE=='cuda' else 0
def ten(x,d=None):return th.as_tensor(x,device=DEVICE,dtype=d)
def ary(x):return x.detach().cpu().numpy()
def save(path,**data):
    write_npz(path,**data)
    if path.is_relative_to(OUT):print('SAVED',path.relative_to(OUT).as_posix(),flush=True)
def rms(x):return np.linalg.norm(x)/np.sqrt(x.size)
def prolong(x):return np.repeat(np.repeat(np.repeat(x,2,axis=0),2,axis=1),2,axis=2)
def parent(x):
    n=len(x)//2
    return x.reshape(n,2,n,2,n,2).mean((1,3,5))
def ledger(models):
    sync()
    return np.sum([f.cost for f in models],axis=0)
def realder(q):return th.cat((q.real,q.imag),dim=0).contiguous()
def bicg(op,b,D,x,tol=4e-7,cap=192):
    def dot(p,q):return (p.conj()*q).flatten(1).sum(1)
    def norm2(p):return th.linalg.vector_norm(p.flatten(1),dim=1)
    def div(p,q):return p/th.where(abs(q)>1.e-32,q,th.ones_like(q))
    def col(a):return a[:,None,None,None,None]
    if x is None:x=b*D
    r=b-op(x);r0=r.clone();p=th.zeros_like(b);v=th.zeros_like(b)
    rho=alpha=omega=th.ones(len(b),dtype=b.dtype,device=b.device)
    threshold=tol*norm2(b)
    active=norm2(r)>threshold
    for it in range(cap):
        if it%4==0 and not bool(active.any()):break
        tau=dot(r0,r)
        beta=div(tau,rho)*div(alpha,omega)
        p=r+col(beta)*(p-col(omega)*v)
        h=p*D;v=op(h)
        alpha=div(tau,dot(r0,v))
        x=x+col(active*alpha)*h
        s=r-col(alpha)*v
        active=active&(norm2(s)>threshold)
        h=s*D;t=op(h)
        omega=div(dot(t,s),dot(t,t))
        x=x+col(active*omega)*h
        r=col(active)*(s-col(omega)*t)
        active=active&(norm2(r)>threshold)
        rho=tau
    return x

class Maxwell:
    def __init__(self,n,i,galerkin):
        start=time.perf_counter()
        f=self.f=Fixture(n,FREQUENCIES[i],fine=galerkin,held=True)
        self.n=n;self.i=i;self.gal=galerkin
        self.b=ten(f._B[:16]);self.b128=ten(f._B128_t)
        self.k=th.fft.fftn(ten(f._stencil),dim=(-3,-2,-1))
        self.z=ten(f._Z0[:,:16]);self.I=ten(np.eye(16,dtype=complex))
        self.left,self.right=ten(UPPER[0]),ten(UPPER[1])
        self.cost=np.zeros(5)  # seconds, 16-drive solutions, RHS applications, max original defect, GPU seconds
        self.cache=None;sync();self.setup=time.perf_counter()-start
    def reset(self):self.cache=None
    def solve(self,x,tangent=False,prolonged=False,all_tangent=False):
        start=time.perf_counter()
        if DEVICE=='cuda':
            a=th.cuda.Event(enable_timing=True);z=th.cuda.Event(enable_timing=True);a.record()
        f=self.f;n=self.n;chi=ten(f.alpha*np.asarray(x).reshape((1,1,n,n,n)),th.complex64)
        b=self.b
        D=1/(1-chi*f.self_term)
        calls=0
        def op(u):
            nonlocal calls
            calls+=1
            r=th.fft.fftn(u*chi,s=(f.pad,)*3,dim=(-3,-2,-1))
            v=th.empty_like(r);k=self.k
            for j,(l,m,h) in enumerate(((0,1,2),(1,3,4),(2,4,5))):
                v[:,j]=r[:,0]*k[l]+r[:,1]*k[m]+r[:,2]*k[h]
            del r
            return u-th.fft.ifftn(v,dim=(-3,-2,-1))[...,:n,:n,:n]
        e=self.cache
        if np.count_nonzero(x)==0:e=b.clone()
        def err(u):
            norm=lambda q:th.linalg.vector_norm(q.flatten(1),dim=1)
            return (norm(op(u)-b)/norm(b)).max().item()
        if np.any(x):
            e=bicg(op,b,D,e)
        defect=err(e)
        if not np.isfinite(defect) or defect>2.8e-6:
            # Reliable updates on the original field equation.
            for j in range(2):
                if not np.isfinite(defect) or defect>1:e=b*D
                rhs=b-op(e)
                e=e+bicg(op,rhs,D,None,tol=1.e-4,cap=260)
                defect=err(e)
                if np.isfinite(defect) and defect<=2.8e-6:break
        if not np.isfinite(defect) or defect>1e-5:raise ArithmeticError('state residual %g'%defect)
        self.cache=e
        c128=ten(f.alpha*np.asarray(x,dtype=float).reshape(1,1,n,n,n))
        Z=self.z+f.port_factor*(self.b128@((e*c128).reshape(16,-1)).T)
        right=th.linalg.inv(self.I+Z[:16])
        S=th.cat((self.I-2*right,Z[16:]@right))
        ds=None
        if tangent:
            # Reciprocity uses transpose, no complex conjugation.
            Q=(right.T.to(th.complex64)@e.reshape(16,-1)).reshape(16,3,-1)
            left,rightids=self.left,self.right
            ds=(2*f.port_factor*f.alpha)*((Q[left,0]*Q[rightids,0])+
                       (Q[left,1]*Q[rightids,1])+(Q[left,2]*Q[rightids,2]))
            if prolonged:
                m=n//2
                ds=ds.reshape(-1,m,2,m,2,m,2).sum((2,4,6)).reshape(136,-1)
        if DEVICE=='cuda':
            z.record();z.synchronize();self.cost[4]+=a.elapsed_time(z)*1.e-3
        self.cost[:3]+=[time.perf_counter()-start,1,16*calls]
        self.cost[3]=max(self.cost[3],defect)
        if all_tangent:
            # Full 18-drive response is needed only to differentiate unobserved probes.
            two=self.b128[16:].reshape((2,3,n,n,n)).to(th.complex64)
            extra=bicg(op,two,D,None)
            ee=th.cat((e,extra)).reshape(18,3,-1)
            rel=th.linalg.vector_norm((op(extra)-two).flatten(1),dim=1)/th.linalg.vector_norm(two.flatten(1),dim=1)
            assert float(rel.max())<1.e-5
            eopen=ee[16:]-((S[16:].to(th.complex64))@ee[:16].reshape(16,-1)).reshape(2,3,-1)
            dh=f.port_factor*f.alpha*th.einsum('rcv,scv->rsv',eopen,Q)
            return ary(S),ds,defect,ary(dh)
        return ary(S),ds,defect
def waves(s,g):
    return np.stack([held_probe_response(a,b) for a,b in zip(s[:4],g[:4])]),coded(s[4][:16],g[4])
def training(s,g,view):
    return np.stack([s[i][:16] if view=='ideal' else coded(s[i][:16],g[i]) for i in range(4)])
def basis(s,ds,g,sig,view):
    if view=='ideal':return realder(ds)/sig
    H=coded(s[:16],g,derivative=True)[1]
    return realder(ten(H,ds.dtype)@ds)/sig
@functools.lru_cache(maxsize=3)
def models(n,gal):
    t=time.perf_counter()
    fs=tuple(Maxwell(n,i,gal) for i in range(5))
    print('setup',n,gal,round(time.perf_counter()-t,2),'bytes',gpu_mem(),flush=True)
    return fs
def clear(fs):
    for f in fs:f.reset()
def peak(fs):return max(f.cost[3] for f in fs)

