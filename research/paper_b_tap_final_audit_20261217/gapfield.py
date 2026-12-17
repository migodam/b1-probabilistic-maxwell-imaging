"""E1 fixed physical gap and E4 complex calibration. Exp(+j omega t).
Supply AUDIT_OUT or use .artifacts/paper_b_tap_final_audit_20261217.
A private source mirror keeps compiler outputs outside all legacy folders.
"""
import argparse, functools, importlib, json, os, resource, shutil, sys, time
from pathlib import Path
from types import SimpleNamespace
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
import scipy.linalg as la
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('AUDIT_OUT',HERE.parents[1]/'.artifacts'/HERE.name)).resolve()
SRC=ROOT/'gb_source'
ABS='paper_b_absolute_spectrum_20261216'
OLD='paper_b_observability_p0p1_validation_20261216'
MHZ=(2700,3000,3150,3500)
TAGS=('F18','F22','F14','F14r','F18r','F22r','LOSS','REAL')
LAMBDA_MM=299792458./3e6
SPAN=.30/14
GPU=False
def mirror():
    for name,patterns in [(ABS,['integral.py','core.py']),(OLD,['study.py','spectra.py','locked/designs.json','src/**/*.py','src/**/*.cpp','src/**/*.npy','src/**/*.json'])]:
        base=HERE.parent/name
        for pattern in patterns:
            for path in base.glob(pattern):
                if '__pycache__' in path.parts:continue
                dest=SRC/name/path.relative_to(base)
                if dest.is_file() and dest.read_bytes()==path.read_bytes():continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                temp=dest.with_suffix('.tmp%d'%os.getpid())
                shutil.copy2(path,temp)
                temp.replace(dest)
    (ROOT/'fields').mkdir(parents=True,exist_ok=True)
def setup(gpu=False):
    global eq, tang, d, GPU, torch
    os.environ['PB_ABSOLUTE']=str(ROOT/'gb_work')
    os.environ['PB_BASE_DATA']=str(ROOT/'gb_parent')
    sys.path.insert(0,str(SRC/ABS))
    eq=importlib.import_module('integral')
    tang=importlib.import_module('rugged').tang
    d=eq.d
    GPU=gpu
    if gpu:
        import torch
        assert torch.cuda.is_available()
        torch.set_num_threads(1)
        torch.backends.cuda.preferred_linalg_library('cusolver')
        torch.backends.cuda.matmul.allow_tf32=False
def rel(a,b):
    return float(la.norm(a-b)/max(la.norm(b),1.e-30))
def sym(v):
    t=v.swapaxes(-1,-2)
    assert rel(v,t)<1.e-8
    return (v+t)*.5
def mesh(tag,n):
    if tag in ('REAL','LOSS'):
        m,b,w=eq.make(n,8,14,2,False)
        return (8,14,2),m,b,w,0.
    ns=int(tag[1:3]);width=(ns-6)//4
    m,_,w=eq.make(n,10,ns,width,True)
    if tag.endswith('r'):
        faces=m.faces.copy()
        for h in range(12):
            for i in range(ns):
                for j in range(width):
                    k=w+2*((h*ns+i)*width+j)
                    if n!='S1' or i>=ns//2:
                        (a,b,c),(aa,cc,z)=faces[k:k+2]
                        assert a==aa and c==cc
                        faces[k:k+2]=[(a,b,z),(b,c,z)]
                    else:
                        (a,b,z),(bb,c,zz)=faces[k:k+2]
                        assert b==bb and z==zz
                        faces[k:k+2]=[(a,b,c),(a,c,z)]
        m=eq.rwg.Mesh(m.vertices,faces)
    B=eq.gap(m,n,ns,width,w,SPAN)
    # Independent RT0 patch test. A constant 1/.024 axial sheet carries 1 A.
    C,U,_=d.stations(eq.geo(n))
    unit=np.zeros_like(B)
    for h,u in enumerate(U):
        start=w+2*h*ns*width
        jj=np.where((m.plus>=start)&(m.plus<start+2*ns*width))[0]
        p,q=m.vertices[m.edges[jj]].transpose(1,0,2)
        side=q-p
        length=la.norm(side,axis=1)
        side/=length[:,None]
        normal=(q+p)/2-m.vertices[m.free[jj,0]]
        normal-=side*np.sum(side*normal,axis=1)[:,None]
        unit[jj,h]=length*(normal@u)/(.024*la.norm(normal,axis=1))
    patch=rel(B.T@unit,np.eye(12))
    assert patch<1.e-10,patch
    return (10,ns,width),m,B,w,patch

@functools.lru_cache(2)
def volume(f,n,loss):
    xyz,h,ix,LU,G=eq.volume(f,n)
    if loss:
        chi=np.repeat((1.-.2j)*d.ball(n),3)[ix]
        inv=-G[ix].copy()
        inv.flat[::len(inv)+1]+=1./chi
        LU=la.lu_factor(inv,overwrite_a=True)
    return xyz,h,ix,LU,G
def to_np(a):
    return a.cpu().numpy() if GPU else a
def device(a):
    return torch.as_tensor(a,device='cuda') if GPU else a
def solve(A,B):
    if GPU:return torch.linalg.solve(A,B)
    return la.solve(A,B,assume_a='sym',check_finite=False)
def excite(A,B):
    raw=solve(A,B)
    z0=la.inv(to_np(B.T@raw))
    z=sym(z0)
    cur=raw@device(z)
    err=max(rel(to_np(A@cur),to_np(B@device(z))),rel(to_np(B.T@cur),np.eye(12)))
    rec=rel(z0,z0.T)
    assert max(err,rec)<5.e-8
    return z,cur,err,rec
def loaded(m,A,B,f,n,loss,empty):
    xyz,h,ix,LU,G=volume(f,n,loss)
    k=2*np.pi*f/3.;q=1j*k/d.ETA
    field=eq.rwg.field(m,k,xyz).reshape(3*len(xyz),-1)
    field*=h**1.5
    F=device(field)
    if GPU:
        del field
        I=device(ix);U=F[I]
        chi=np.repeat((1.-.2j*loss)*d.ball(n),3)[np.repeat(d.ball(n)>0,3)]
        V=-G[ix].copy()
        V.flat[::len(V)+1]+=1./chi
        pol=solve(device(V),U)
    else:
        U=F[ix]
        pol=la.lu_solve(LU,U,check_finite=False)
    Z=U.T@pol
    Z*=(-q)
    Z+=A
    z,j,err,rec=excite(Z,B)
    del Z
    pj=to_np(pol@j)
    E0=to_np(F@empty)
    E=to_np(F@j)+G@pj
    return z,j,E0,E,ix,pj,err,rec
def deriv(E,q):
    H=E.reshape(512,3,12)
    return sym((-q)*(H.swapaxes(1,2)@H))
def motion(m,n,w,k,i,j,pol):
    geom=SimpleNamespace(m=m,g=eq.geo(n),wall=w,k=k)
    cat=np.hstack((i,j))
    out=np.empty((2,48,12,12),complex)
    for h in range(12):
        for r,(start,L,F) in enumerate(tang.one_strip(geom,h)):
            idx=slice(start,start+len(L))
            u=L@cat
            out[0,4*h+r]=i[idx].T@u[:,:12]
            out[1,4*h+r]=j[idx].T@(u[:,12:]-F.T@pol)
    return out+out.swapaxes(-1,-2)
def run(job):
    tag,n,mhz=job
    path=ROOT/'fields'/('%s_%s_%s.npz'%job)
    if path.exists():return 'skip '+path.name
    t0=time.perf_counter();cpu=time.process_time()
    f=mhz/1000.;k=2*np.pi*f/3.;q=1j*k/d.ETA
    loss=int(tag=='LOSS')
    if GPU:torch.cuda.reset_peak_memory_stats()
    (wall,ns,width),m,feed,w,patch=mesh(tag,n)
    Z,a,b,_=eq.matrix(m,w,wall,ns,width,f)
    mass=eq.rwg.mass(m)
    mass*=d.RS;Z+=mass
    del mass
    # Symmetric weak reaction. Average each reciprocal pair before the solve.
    defect=0.
    for begin in range(0,len(Z),128):
        sl=slice(begin,min(begin+128,len(Z)))
        old=Z[sl,begin:].copy()
        op=Z.T[sl,begin:]
        defect=max(defect,float(np.max(np.abs(old-op))))
        old+=op
        old*=.5
        op[:]=old;Z[sl,begin:]=old
    zscale=float(np.max(np.abs(np.diag(Z))))
    assert defect<zscale*1e-7,(defect,zscale)
    A=device(Z);B=device(feed.astype(complex))
    del Z
    t1=time.perf_counter()
    z,i,e,rec=excite(A,B)
    z8,j,E0,E,ix,pj,e8,r8=loaded(m,A,B,f,8,loss,i)
    chi=np.repeat((1-.2j*loss)*d.ball(8),3)
    cross=rel(z8-z,-q*E0.T@(chi[:,None]*E))
    pcheck=rel(pj,chi[ix,None]*E[ix])
    assert max(cross,pcheck)<2.e-8,(cross,pcheck)
    info=dict(tag=tag,layout=n,MHz=mhz,nw=wall,ns=ns,width=width,wall=a,strip=b,metal_edges=len(A),
              span_mm=SPAN*LAMBDA_MM if tag.startswith('F') else 0.,patch=patch,
              Zdefect=defect/zscale,Z0raw=rec,Z8raw=r8,res0=e,res8=e8,cross=cross,polarization=pcheck,
              assembly_sec=t1-t0,gpu=GPU,min_real_z=float(la.eigvalsh(z.real)[0]),min_real_z8=float(la.eigvalsh(z8.real)[0]))
    out=dict(z=z,z8=z8,dz=deriv(E0,q),dz8=deriv(E,q),B=feed[a:a+b,0],check=max(e,e8,cross,pcheck))
    if tag in ('F18','F22'):
        v,_,base,loaded16,_,_,e16,r16=loaded(m,A,B,f,16,False,i)
        x16=d.ball(16);x16=np.repeat(x16[x16>0],3)
        cross16=rel(v-z,-q*base.T@(x16[:,None]*loaded16))
        assert cross16<2.e-8
        info.update(Z16raw=r16,res16=e16,cross16=cross16)
        out.update(z16=v,check16=max(e16,cross16))
    del A,B
    t2=time.perf_counter()
    if not tag.endswith('r'):
        pol=np.zeros((1536,12),complex);pol[ix]=q*pj
        out['dg'],out['dg8']=motion(m,n,w,k,to_np(i),to_np(j),pol)
    info.update(solve_sec=t2-t1,geom_sec=time.perf_counter()-t2,sec=time.perf_counter()-t0,
        cpu=time.process_time()-cpu,MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024),
        gpu_MiB=torch.cuda.max_memory_allocated()/1048576 if GPU else 0.,
        device=torch.cuda.get_device_name() if GPU else 'cpu')
    tmp=path.with_suffix('.%d.npz'%os.getpid())
    np.savez_compressed(tmp,**out,meta=json.dumps(info))
    tmp.replace(path)
    return json.dumps(info)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--tags',nargs='+',choices=TAGS,default=TAGS[:-1])
    a.add_argument('--layouts',nargs='+',choices=['S1','S2'],default=['S1','S2'])
    a.add_argument('--mhz',nargs='+',type=int,choices=MHZ,default=MHZ)
    a.add_argument('--gpu',action='store_true')
    a.add_argument('--workers',type=int,default=1)
    a.add_argument('--mesh-only',action='store_true')
    args=a.parse_args()
    mirror();setup(False)
    if args.mesh_only:
        for tag in args.tags:
            for name in args.layouts:
                size,m,B,w,err=mesh(tag,name)
                print(tag,name,len(m.edges),err,flush=True)
        return
    eq.crosslib();tang.lib()
    jobs=[(tag,n,mhz) for tag in args.tags for mhz in args.mhz for n in args.layouts]
    if args.workers==1:
        setup(args.gpu)
        for job in jobs:print(run(job),flush=True)
    else:
        from multiprocessing import get_context
        with get_context('spawn').Pool(args.workers,initializer=setup,initargs=(args.gpu,)) as pool:
            for line in pool.imap_unordered(run,jobs):print(line,flush=True)
if __name__=='__main__':main()
