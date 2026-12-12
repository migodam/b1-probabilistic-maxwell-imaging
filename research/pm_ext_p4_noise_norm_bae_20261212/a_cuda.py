"""Independent FP64 field audit, no measurement input. Only the audit --run step uses torch."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,io,json,sys,tarfile,time
from pathlib import Path
import numpy as np
from scipy import fft
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUN=ROOT/'.artifacts'/HERE.name
DEST=RUN/'cuda'
BASE=ROOT/'research/port_maxwell_highres_3d_benchmark_20261211'
sys.path.insert(0,str(BASE))
from physics import Fixture,_cubature,dyadic
freq=(2.4,3.,3.6,4.2,4.6)
def prepare(n,out):
    from a_fit import TARGETS,METHOD,ARMS
    packet={}
    for t in TARGETS:
        for v in METHOD:
            for a in ARMS:
                key=f'n{n}_{t}_{v}_{a}'
                with np.load(RUN/'a'/(key+'.npz')) as data:packet[key]=data['x']
    buf=io.BytesIO()
    np.savez_compressed(buf,**packet)
    data=tarfile.TarInfo(f'materials{n}.npz');data.size=buf.tell();buf.seek(0)
    with tarfile.open(out,'w:gz') as tar:
        tar.addfile(data,buf)
        for path in (Path(__file__).resolve(),BASE/'physics.py',BASE.parent/'port_maxwell_gpu_fresnel_20261207/refine/kernel3.py'):
            tar.add(path,arcname=path.relative_to(ROOT).as_posix(),recursive=False)
    print('material-only bundle',len(packet),n,out.stat().st_size)
def full_stencil(fix):
    n,h,k=fix.n,fix.h,fix.k
    axes=np.arange(1-n,n)
    indices=np.stack(np.meshgrid(axes,axes,axes,indexing='ij'),axis=-1).reshape(-1,3)
    rows=np.abs(indices).max(axis=1)
    x=h*indices
    K=np.zeros((len(x),3,3),dtype=np.complex128)
    far=rows>2
    K[far]=dyadic(x[far],k)
    region=(rows>0)&(~far)
    points,weights=_cubature(4)
    K[region]=np.einsum('rsij,s->rij',dyadic(x[region,None,:]+h*points[None,:,:],k),weights)
    K*=h**3
    K[rows==0]=fix.self_term*np.eye(3) # analytic integral already includes cell volume
    t=np.zeros((6,fix.pad,fix.pad,fix.pad),dtype=np.complex128)
    a,b=np.triu_indices(3)
    i,j,l=(indices%fix.pad).T
    t[:,i,j,l]=K[:,a,b].T
    defect=np.linalg.norm(t-fix._stencil)/np.linalg.norm(t)
    assert defect<1.e-6,defect
    return t,defect
def bicg(torch,op,b,diag,initial,cap=160):
    def dot(p,q):return (p.conj()*q).flatten(1).sum(1)
    def norm(p):return torch.linalg.vector_norm(p.flatten(1),dim=1)
    def div(p,q):return p/torch.where(abs(q)>1.e-90,q,torch.ones_like(q))
    def col(a):return a[:,None,None,None,None]
    x=b*diag if initial is None else initial.clone()
    r=b-op(x);r0=r.clone()
    p=torch.zeros_like(b);v=torch.zeros_like(b)
    rho=alpha=omega=torch.ones(len(b),dtype=b.dtype,device=b.device)
    threshold=1.e-10*norm(b)
    active=norm(r)>threshold
    for it in range(1,cap+1):
        if (it-1)%4==0 and not bool(active.any()):break
        tau=dot(r0,r)
        beta=div(tau,rho)*div(alpha,omega)
        p=r+col(beta)*(p-col(omega)*v)
        h=p*diag
        v=op(h)
        alpha=div(tau,dot(r0,v))
        x+=col(active*alpha)*h
        s=r-col(alpha)*v
        active=active&(norm(s)>threshold)
        h=s*diag
        t=op(h)
        omega=div(dot(t,s),dot(t,t))
        x+=col(active*omega)*h
        r=col(active)*(s-col(omega)*t)
        active=active&(norm(r)>threshold)
        rho=tau
    return x
class Field:
    def __init__(self,n,f,torch):
        self.t=torch
        self.model=fix=Fixture(n,f,held=True)
        kernel,self.rounding=full_stencil(fix)
        self.spectrum=fft.fftn(kernel,axes=(-3,-2,-1))
        self.c=torch.fft.fftn(torch.as_tensor(kernel,device='cuda'),dim=(-3,-2,-1))
        self.rhs=fix._B128[:16]
        self.b=torch.as_tensor(self.rhs,device='cuda')
    def forward(self,x):
        f=self.model;t=self.t;c=self.c;n=f.n
        self.calls=0
        chi=t.as_tensor(f.alpha*x,device='cuda')
        def op(u):
            self.calls+=1
            z=t.fft.fftn(u*chi,s=(f.pad,)*3,dim=(-3,-2,-1))
            g=t.empty_like(z)
            for a,(i,j,k) in enumerate(((0,1,2),(1,3,4),(2,4,5))):
                g[:,a]=z[:,0]*c[i]+z[:,1]*c[j]+z[:,2]*c[k]
            return u-t.fft.ifftn(g,dim=(-3,-2,-1))[...,:n,:n,:n]
        D=1/(1-chi*(f.self_term))
        start=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True)
        start.record()
        sol=None
        for attempt in range(3):
            sol=bicg(t,op,self.b,D,sol)
            defect=t.linalg.vector_norm((op(sol)-self.b).flatten(1),dim=1)/t.linalg.vector_norm(self.b.flatten(1),dim=1)
            if defect.max().item()<1.e-9:break
        end.record();t.cuda.synchronize()
        field=sol.cpu().numpy()
        p=field*(x*f.alpha)
        # Independently apply the original equation with the SciPy CPU FFT.
        check=field-self.rhs-f._apply_green(p,kernel=self.spectrum)
        e=np.linalg.norm(check.reshape(16,-1),axis=1)/np.linalg.norm(self.rhs.reshape(16,-1),axis=1)
        if not np.isfinite(e).all() or np.max(e)>1.e-8:raise ArithmeticError(str(np.max(e)))
        Z=f._Z0[:,:16]+f.port_factor*(f._B128_t@p.reshape(16,-1).T)
        inv=np.linalg.inv(np.eye(16)+Z[:16])
        S=np.vstack((np.eye(16)-2*inv,Z[16:]@inv))
        return S,float(max(e)),self.calls*16,start.elapsed_time(end)/1.e3
def run(n):
    import torch
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    begin=time.perf_counter()
    device=torch.cuda.get_device_name()
    before=torch.cuda.mem_get_info()[0]
    if before<2.5e9:raise RuntimeError('Insufficient free GPU memory for the audit')
    torch.cuda.reset_peak_memory_stats()
    print(device,n,'CUDA',torch.version.cuda,'torch',torch.__version__,flush=True)
    models=[Field(n,f,torch) for f in freq]
    torch.cuda.synchronize()
    setup=time.perf_counter()-begin
    directory=ROOT/f'check{n}';directory.mkdir(exist_ok=True)
    files=[]
    with np.load(ROOT/f'materials{n}.npz') as inputs:
        assert len(inputs.files)==36
        for i,key in enumerate(inputs.files):
            path=directory/(key+'.npz')
            if not path.exists():
                x=inputs[key]
                tic=time.perf_counter();cpu=time.process_time()
                with torch.inference_mode():
                    values=[model.forward(x) for model in models]
                s,e,rhs,second=map(np.array,zip(*values))
                elapsed=time.perf_counter()-tic
                with path.with_suffix('.partial').open('wb') as handle:np.savez(handle,S=s,defect=e,rhs=rhs,device_s=second,wall=elapsed,cpu=time.process_time()-cpu)
                path.with_suffix('.partial').replace(path)
                print(i+1,key,'max=%.2e time=%.2f'%(max(e),elapsed),flush=True)
            files.append(path)
    values=[]
    for path in files:
        with np.load(path) as a:values.append(dict(a))
    weights=[m.rounding for m in models]
    torch.cuda.synchronize()
    np.savez_compressed(ROOT/f'audit{n}.npz',**{k:np.stack([d[k] for d in values]) for k in values[0]},
        keys=[p.stem for p in files],device=device,cuda=torch.version.cuda,torch=str(torch.__version__),
        numpy=np.__version__,n=n,stencil_relative_rounding=weights,mem_before=before,
        peak_bytes=torch.cuda.max_memory_allocated(),setup=setup,wall_session=time.perf_counter()-begin)
    print('ready',n,round(time.perf_counter()-begin,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--grid',type=int,choices=(12,16),required=True)
    a.add_argument('--pack',type=Path)
    args=a.parse_args()
    if args.pack:prepare(args.grid,args.pack)
    else:run(args.grid)
