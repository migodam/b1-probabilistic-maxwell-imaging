"""Physical units lambda, ohms, ampere and volt; e^{+i omega t}."""
from pathlib import Path
import time, sys, resource, os, ctypes as ct, functools, subprocess, csv, json
import numpy as np
import scipy.linalg as la
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
KERNEL=Path(os.getenv('P6_KERNEL',HERE.parent/'kernel')).resolve()
BASE=Path(os.getenv('P6_SURFACE_OUT',HERE)).resolve()
TMP=Path(os.getenv('P6_SURFACE_CACHE',HERE.parents[2]/'.artifacts'/HERE.parent.name/'surface')).resolve()
DATA,LEGAL,OFFLINE,FIG=[BASE/i for i in ('data','legal','offline','figures')]
for folder in (DATA,LEGAL,OFFLINE,FIG,TMP): folder.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(KERNEL))
import rwg,engine

# Build outside the kernel folder. Read-only import of conductor and networks.
@functools.lru_cache(None)
def lib():
    src=HERE/'panel.cpp'
    dest=TMP/('panel'+('.dylib' if sys.platform=='darwin' else '.so'))
    if not dest.exists() or dest.stat().st_mtime<max(src.stat().st_mtime,(KERNEL/'rwg_kernel.cpp').stat().st_mtime):
        work=dest.with_name(dest.name+str(os.getpid()))
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-fPIC',
                        '-dynamiclib' if sys.platform=='darwin' else '-shared',
                        '-I',str(KERNEL),str(src),'-o',str(work)],check=True)
        os.replace(work,dest)
    f=ct.CDLL(str(dest))
    i,d,p=ct.c_int,ct.c_double,ct.c_void_p
    f.assemble.argtypes=[i,i,p,p,p,d,d,i,p,p,i,p]
    f.evaluate.argtypes=[i,i,p,p,p,d,d,i,p,i,p]
    f.nearfields.argtypes=[i,i,p,p,p,d,d,i,p,p,p]
    f.nearfields.restype=f.assemble.restype=f.evaluate.restype=None
    return f

rwg._lib=lib
K,ETA=engine.K,engine.ETA
Q=1j*K/ETA
sys.path.insert(0,str(HERE.parent))
import design
sys.path.insert(0,str(HERE))
A=design.active
SIGMA=.0004
P=engine.perm(A)
FREQ=3.
B=P[4:]
TEST=np.triu_indices(8)
FIT=np.triu_indices(4)
RMS=lambda x: float(np.sqrt(np.mean(abs(x)**2)))
REL=lambda a,b: float(la.norm(a-b)/max(la.norm(b),1e-30))
RSS=engine.rss
dump,table=engine.dump,engine.table
IDS=[f'p6v2_star_{j:02d}' for j in range(1,7)]
def load(path):
    with np.load(path,allow_pickle=False) as z: return dict(z)
class Cost:
    def __init__(self): self.start=time.perf_counter(),time.process_time()
    def read(self): return dict(wall_s=time.perf_counter()-self.start[0],cpu_s=time.process_time()-self.start[1],rss_mib=RSS())


@functools.lru_cache(None)
def settings(name='S1'):
    import hardware as h
    c,r,w=h.plan(name,FREQ)
    l,ix=h.states(FREQ,c,r)
    assert np.all(ix==np.asarray(A)[None,:]) and np.isclose(np.sum(w),20)
    assert SIGMA==h.SIG
    return l,ix,np.asarray(w)

def train(z,name='S1'):
    import hardware as h
    l,ix,w=settings(name)
    s,i=h.drive(z,l,ix)
    return s[:,FIT[0],FIT[1]].ravel()
def full(z):
    import hardware as h
    return h.read(z,FREQ)
def held(z): return full(z)[np.ix_(B,B)][TEST]
def validate(z):
    # Independent 50-ohm test of the bare 12-port at the dipole cuts.
    u=np.eye(12)-100*la.inv(z+50*np.eye(12))
    return dict(reciprocity=REL(z,z.T),smax=la.svdvals(u)[0],rzmin=la.eigvalsh(.5*(z+z.conj().T))[0])
def geo(name):
    if name=='S1': return design.array_geo()
    return json.loads((design.DATA/'geometry.json').read_text())[name]
class Metal:
    def __init__(self, name='S1', level='main'):
        stamp=Cost()
        self.name,self.level=name,level
        grid=design.levels[level]
        self.grid=grid
        self.g=geo(name)
        self.mesh,self.b,self.wall=design.structure(self.g,nw=grid[0],ns=grid[1],width=grid[2])
        m=self.mesh
        self.z=rwg.impedance(m,K)+engine.RS*rwg.mass(m)
        self.count=len(self.z)
        self.factor=la.lu_factor(self.z)
        W=la.lu_solve(self.factor,self.b)
        self.z0=la.inv(self.b.T@W)
        self.J=W@self.z0
        self.info=dict(mesh=f'{grid[0]}-{grid[1]}x{grid[2]}',unknowns=self.count,
                       raw_sym=REL(self.z,self.z.T) if level!='fine' else None,**validate(self.z0),**stamp.read())

    def T(self,rhs):
        y=la.lu_solve(self.factor,rhs,check_finite=False)
        return y-self.J@(self.b.T@y)
    def fields(self,points):
        xyz=np.ascontiguousarray(points,float)
        e=np.zeros((len(xyz),3,self.count),complex)
        h=np.zeros_like(e)
        lib().nearfields(*rwg._base(self.mesh,K,ETA),len(xyz),xyz.ctypes.data,e.ctypes.data,h.ctypes.data)
        return e,h   # E and eta0 H

# Four star families, in global Cartesian coordinates. Derivatives below
# are ambient gradients; tangential components are taken in the Piola map.
R0=np.array([[.10,.15,.24],[-.32,.11,-.15],[.26,.21,-.32],[.23,-.36,.08]])
POLY=np.array([[.200,-.155,-.045, .045, .0],
               [-.155,.19,-.035,.0,-.075],
               [-.13,-.07,.20,-.045,.0],
               [.045,.005,-.05,.16,.085]])
def geometry(family,scale,center,rot=np.zeros(3)):
    # family=-1 gives a sphere, used only by the qualification test.
    return np.r_[int(family),scale,center,rot].astype(float)
def shape(u,p):
    j=int(p[0])
    if j<0: return np.ones(len(u)),np.zeros_like(u)
    R=Rotation.from_rotvec(R0[j]+p[5:8]).as_matrix()
    x,y,z=(u@R).T
    a,b,c,d,e=POLY[j]
    radial=1+a*x*x+b*y*y+c*z*z+d*(x**3-3*x*y*y)+e*5*x*y*z
    gradient=np.column_stack((2*a*x+3*d*(x*x-y*y)+5*e*y*z,
                              2*b*y-6*d*x*y+5*e*x*z,2*c*z+5*e*x*y))
    return radial,gradient@R.T
def library():
    return np.array([geometry(j,r,c*np.array([1.,-.75,.60])) for j in range(4)
                     for r in (.064,.074,.084) for c in (-.014,0.,.014)])
def occupancy(x,p):
    d=x-p[2:5]
    r=la.norm(d,axis=1)
    g,_=shape(d/np.maximum(r[:,None],1e-15),p)
    return r<=p[1]*g
