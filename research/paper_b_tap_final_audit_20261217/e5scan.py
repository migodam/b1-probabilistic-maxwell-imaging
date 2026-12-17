"""3.4-3.6 GHz loaded scattering, no interpolation of solved fields.
CLI: AUDIT_OUT=/abs/path python -u e5scan.py both  (or G3 or S2).
Unsolved free-space matrix entries are expanded in frequency on 11 nodes.
All three coupled systems are solved anew at every point. A direct assembly
check and all archived nominal frequencies are retained separately.
"""
from pathlib import Path
import os,sys,time,json,shutil,resource
for env in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[env]='1'
sys.dont_write_bytecode=True
import numpy as np
import torch as t
from numpy.linalg import norm
ROOT=Path(__file__).resolve().parent
STUDY='paper_b_observability_p0p1_validation_20261216'
Q=ROOT.parent/STUDY
A=Path(os.environ.get('AUDIT_OUT',ROOT.parents[1]/'.artifacts'/ROOT.name)).resolve()/'e5'
OLD=Path(os.environ.get('PB_BASE_DATA',ROOT.parents[1]/'.artifacts'/STUDY)).resolve()
SRC=Q/'src'/'tap_tcm_hardware_codesign_flagship_20261213'
device='cuda' if t.cuda.is_available() and '--cpu' not in sys.argv else 'cpu'
t.set_num_threads(1)
if device=='cuda':
    t.backends.cuda.preferred_linalg_library('cusolver')
    t.backends.cuda.matmul.allow_tf32=False
def ct(x):return t.as_tensor(x,dtype=t.complex128,device=device)
def nt(x):return x.detach().cpu().numpy()
def rel(a,b):return norm(a-b)/norm(b)
def import_archived():
    # The old kernel builds its shared library alongside its C++ text. Isolate
    # that side effect in a study-owned work directory, leaving all archives read-only.
    dst=A/'kernel_source'
    if not dst.is_dir():
        tmp=A/('build%d'%os.getpid())
        shutil.copytree(SRC,tmp,ignore=shutil.ignore_patterns('__pycache__','*.so','*.dylib'))
        try:tmp.replace(dst)
        except OSError:
            if not dst.is_dir():raise
    sys.path.insert(0,str(dst))
    import design as d,hardware as h
    return d,h

class Interaction:
    def __init__(self,n,x):
        points,self.h=d.grid(n)
        ids=np.flatnonzero(x)
        self.xyz=points[ids]
        self.values=np.asarray(x).ravel()[ids]
        self.diag=t.diag(ct(1/np.repeat(self.values,3)))
        pos=np.indices((n,n,n)).reshape(3,-1).T[ids]
        dims=(2*n-1,)*3
        stride=np.array([(2*n-1)**2,2*n-1,1])
        loc=pos@stride
        offset=(n-1)*stride.sum()
        self.origin=offset
        self.diff=t.as_tensor(offset+loc[:,None]-loc[None,:],device=device)
        self.dr=(np.indices(dims).reshape(3,-1).T-n+1)*self.h
    def kernel(self,k):
        z=d.dyad(self.dr,k)*self.h**3
        r=k*self.h*(3/(4*np.pi))**(1/3)
        z[self.origin]=np.eye(3)*((2/3)*(np.cos(r)+r*np.sin(r))-1-1j*(k*self.h)**3/(6*np.pi))
        return ct(z)[self.diff].transpose(1,2).reshape(self.diag.shape)

def solve(Z,B):
    v=t.linalg.solve(Z,B)
    z=t.linalg.inv(B.T@v)
    err=t.linalg.norm(Z@v-B)/t.linalg.norm(B)
    return nt(z),v@z,err.item()

def solve_coupled(Z,B,F,media,k):
    # [Z, -q F^T; -q F, q(X^-1-G)] [j;p]=[B;0] using current p=X E.
    q=1j*k/d.ETA
    n=Z.shape[0];m=F.shape[0]
    assert m==media.diag.shape[0]
    R=t.empty((n+m,n+m),dtype=Z.dtype,device=device)
    R[:n,:n]=Z
    R[n:,:n]=-q*F
    R[:n,n:]=R[n:,:n].T
    R[n:,n:]=q*(media.diag-media.kernel(k))
    hB=t.zeros((n+m,B.shape[1]),device=device,dtype=Z.dtype);hB[:n]=B
    z,V,err=solve(R,hB)
    return z,err

def process(n):
    dest=A/(n+'.npz')
    if dest.exists():print('skip',dest,flush=True);return
    start=time.monotonic()
    with np.load(OLD/'truth/inputs.npz') as r:target=r['x'][0]
    project=target.reshape(8,2,8,2,8,2).mean((1,3,5)).ravel()
    assert np.count_nonzero(target)==611
    ball=d.ball(8).ravel()
    t16=Interaction(16,target);s8=Interaction(8,ball)
    mesh,B,wall=d.structure(plan[n]['geometry'],8,14,width=2)
    assert B.shape==(1968,12)
    mass=d.RS*d.rwg.mass(mesh);B=ct(B)
    p8,h8=d.grid(8)
    ix=np.flatnonzero((ball>0)|(project>0))
    samples=np.vstack([p8[ix],t16.xyz])
    n8=len(ix)*3
    take=t.as_tensor(np.repeat(ball[ix]>0,3),device=device)
    xmats=[ct(np.repeat(x[ix],3)[:,None]) for x in [project,ball]]
    def direct(f):
        k=f*2*np.pi/3000
        Z=ct(d.rwg.impedance(mesh,k)+mass)
        F=ct(d.rwg.field(mesh,k,samples).reshape(-1,1968))
        F[:n8]*=h8**1.5
        F[n8:]*=t16.h**1.5
        return Z,F
    def invert(f,raw):
        k=f*2*np.pi/3000
        Z,F=raw
        z0,J,e0=solve(Z,B)
        e=F[:n8]@J
        deriv=nt(t.stack([(-1j*k/d.ETA)*(e.T@(v*e)) for v in xmats]))
        zt,et=solve_coupled(Z,B,F[n8:],t16,k)
        zb,eb=solve_coupled(Z,B,F[:n8][take],s8,k)
        z=np.stack([z0,zt,zb])
        symmetry=max(rel(q,q.T) for q in z)
        assert max(e0,et,eb,symmetry)<1e-7,(n,f,e0,et,eb,symmetry)
        return z,deriv,max(e0,et,eb),symmetry
    # The Galerkin integrands times k have analytic frequency dependence.
    N=10
    theta=np.arange(N+1)*np.pi/N
    nodes=3500+100*np.cos(theta)
    coef=(-1.)**np.arange(N+1);coef[[0,-1]]*=.5
    cache=[]
    for m,f in enumerate(nodes):
        cache.append(direct(f))
        print(n,'node',m,round(f,3),round(time.monotonic()-start,2),flush=True)
    def interpolate(f):
        delta=f-nodes
        if min(abs(delta))<1.e-9:return cache[np.argmin(abs(delta))]
        scale=coef/delta
        scale=(scale/scale.sum())*nodes/f
        mats=[t.zeros_like(a) for a in cache[0]]
        for q,w in zip(cache,scale):
            for a,s in zip(mats,q):a.add_(s,alpha=float(w))
        return mats
    rows=[];check=[];old=[]
    freq=[2700,3000,3150]+list(range(3400,3601,2))
    for f in freq:
        raw=interpolate(f) if f>=3400 else direct(f)
        z,deriv,err,sym=invert(f,raw)
        if f in (3406,3486,3506,3594):
            new=direct(f)
            zex,de,err2,sym2=invert(f,new)
            check.append([f,*[float((t.linalg.norm(v-u)/t.linalg.norm(v)).item()) for u,v in zip(raw,new)],
                         *[rel(a,b) for a,b in zip(z,zex)],rel(deriv,de),err2,sym2])
            assert max(check[-1][1:])<1.e-7,check[-1]
            del new
        if f in (2700,3000,3150,3500):
            with np.load(OLD/'waves'/f'{n}_00_{f}.npz') as zold:
                old.append([f,rel(z[0],zold['blank']),rel(z[1],zold['z'][0])])
            assert max(old[-1][1:])<1.e-7,old[-1]
        if f<3400 or f%20==0:print(n,f,'res',f'{err:.2g}',round(time.monotonic()-start,2),flush=True)
        rows.append((z,deriv,err,sym))
    z,D,err,sym=map(np.asarray,zip(*rows))
    meta=dict(name=n,wall_sec=time.monotonic()-start,device=t.cuda.get_device_name(0) if device=='cuda' else 'CPU',
        peak_cuda_MiB=t.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0,
        rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024),
        torch=t.__version__,numpy=np.__version__,python=sys.version.split()[0])
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,mhz=freq,z=z,D=D,err=err,sym=sym,direct=check,old=old,meta=json.dumps(meta))
    tmp.replace(dest)
    print(meta,'old residual',np.max(np.asarray(old)[:,1:]),flush=True)

if __name__=='__main__':
    A.mkdir(exist_ok=True,parents=True)
    d,h=import_archived()
    plan=json.loads((Q/'locked/designs.json').read_text())
    for n in (['G3','S2'] if sys.argv[1]=='both' else [sys.argv[1]]):
        assert n in ('G3','S2')
        process(n)

