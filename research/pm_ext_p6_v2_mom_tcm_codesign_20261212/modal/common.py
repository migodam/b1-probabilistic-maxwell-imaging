"""Single-thread utilities for P6-v2 modal analysis."""
import os, sys, pathlib, time, resource, tempfile, json
sys.dont_write_bytecode=True
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
FIG=ROOT/'figures'
KERNEL=ROOT.parent/'kernel'
sys.path[:0]=[str(ROOT.parent),str(KERNEL)]
import rwg
import engine
# In a read-only kernel tree, build the same source into a short-lived cache.
# CDLL stays mapped when its temporary directory is released.
def kernel_ready():
    src=KERNEL/'rwg_kernel.cpp'
    dll=KERNEL/'__pycache__'/('rwg_kernel'+('.dylib' if sys.platform=='darwin' else '.so'))
    if dll.exists() and dll.stat().st_mtime_ns>=src.stat().st_mtime_ns:
        rwg._lib()
        return
    import shutil
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='.compile-') as work:
        old=rwg.__file__
        try:
            rwg.__file__=str(Path(work)/'rwg.py')
            shutil.copy2(src,work)
            rwg._lib()
        finally: rwg.__file__=old
DATA.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
def now(): return (time.perf_counter(),time.process_time())
def cost(t):
    return dict(wall_s=time.perf_counter()-t[0],cpu_s=time.process_time()-t[1],
                cumulative_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024))
def rel(x,y): return float(la.norm(x-y)/max(la.norm(y),1e-28))
def table(fn,rows):engine.table(DATA/fn,rows)
def save(fn,v):engine.dump(DATA/fn,v)
def spherebox(delta,n,loaded=False):
    """One uniform, symmetric mesh for all comparisons. Scale only wall nodes."""
    g=dict(engine.BASE,pol=15)
    m,b,wall=engine.structure(g,nw=n,ns=10,width=2,kind='array' if loaded else 'wall')
    dims=np.array([.71*np.exp(delta),.71*np.exp(-delta),.63])
    vertices=m.vertices.copy()
    vertices[np.unique(m.faces[:wall])]*=dims/engine.DIMS
    return rwg.Mesh(vertices,m.faces),b,wall,dims
def scale_columns(a):
    return a/np.maximum(la.norm(a,axis=0),1e-27)
def match(old,new,mass):
    """Assign normalized modal currents via their physical sheet L2 overlap."""
    ma=mass@old; mb=mass@new
    d0=np.sqrt((old*ma).sum(0));d1=np.sqrt((new*mb).sum(0))
    cross=(ma.T@new)/d0[:,None]/d1[None,:]
    r,c=linear_sum_assignment(-abs(cross)**2)
    if len(r)!=old.shape[1]:raise RuntimeError('mode window too small')
    return c,cross[r,c],cross
