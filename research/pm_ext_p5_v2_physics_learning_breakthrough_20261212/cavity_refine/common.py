"""Shared closed PEC VIE for the refinement. Sources are the published operators and one contract."""
from pathlib import Path
from time import perf_counter as clock, process_time as cpu, time as epoch
import os,sys,json,csv,itertools
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=Path(os.environ.get('P5R_OUT',ROOT/'.artifacts'/HERE.parent.name/HERE.name))
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,str(HERE.parent/'cavity'))
from engine import (np,scipy,ARMS,IDS,KEY,DATA,ACTIVE,SCHEDULE,BUDGET,make_model,read_json,write_json,as_json,
                    save_npz,save_csv,threadpool_limits,z_to_s,load,upper,rms,_Waves,_material_problem,bounded_qp,H2_FREQUENCY,loads)
from scipy.linalg import lu_factor,lu_solve
from scipy.linalg.blas import zgemm
from scipy.ndimage import gaussian_filter
from functools import lru_cache
OUT.mkdir(parents=True,exist_ok=True)

@lru_cache(None)
def contract():return read_json(DATA/'contract.json')

@lru_cache(None)
def model(n,group='fit'):
    c=contract()
    assert c['geometry']=='closed_modal' and n in (6,12)
    return make_model(c['geometry'],H2_FREQUENCY if group=='h2' else 1.,fine=n==12,holdout=group=='h1',
                      geometry_config=c['geometry_config'])

def state(m,x,jac=True):
    """Mixed precision LU and residual refinement on the *exact* nonzero support."""
    tic=clock()
    flat=np.asarray(x,dtype=float).reshape(-1)
    assert np.isfinite(flat).all() and flat.min()>=0. and flat.max()<=4.
    occ=np.flatnonzero(flat)
    ids=(3*occ[:,None]+np.arange(3)).ravel()
    rhs=m._b[ids]
    beta=m._beta*np.repeat(flat[occ],3)
    e=m._b.copy()
    it=err=0
    if len(ids):
        G=m._g[:,ids]
        mat=(-G[ids]*beta).astype(np.complex64,order='F')
        mat.flat[::len(mat)+1]+=1.
        LU=lu_factor(mat,overwrite_a=True,check_finite=False)
        def solve(b):return lu_solve(LU,np.asfortranarray(b,dtype=np.complex64),overwrite_b=False,check_finite=False)
        field=solve(rhs).astype(complex)
        for it in range(4):
            extended=m._b+G@(beta[:,None]*field)
            gap=extended[ids]-field
            err=float(np.linalg.norm(gap)/max(np.linalg.norm(rhs),1e-30))
            if err<1e-10:break
            if it<3:field+=solve(gap)
        if not np.isfinite(err) or err>1e-7:raise ArithmeticError(f'VIE audit failed {err}')
        e=extended
        e[ids]=field
    z=m._feed+m._c[:,ids]@(beta[:,None]*e[ids])
    dz=None
    if jac:
        f=e.reshape(-1,3,m.ports)
        dz=-m.gain*m.voxel*m._beta*np.einsum('mci,mcj->ijm',f,f)
    s,ds=z_to_s(z,dz)
    sv=float(np.linalg.norm(s,2))
    if not np.isfinite(sv) or sv>1+1e-8:raise ArithmeticError(f'passivity {sv}')
    return s,ds,dict(active=int(len(occ)),pde=err,sv=sv,refinements=it,vie_s=clock()-tic)

# Optional extra control for the unweighted mean when marginalization was selected.
if (HERE/'LOCK.json').is_file() and read_json(HERE/'LOCK.json')['beta']>0.:
    ARMS=('C','D','B','C0')
    SCHEDULE=(('C','D','B','C0'),('D','C0','C','B'),('B','C','C0','D'),('C0','B','D','C'),
              ('C','C0','D','B'),('B','D','C0','C'))
NA=len(ARMS)
NPOINTS=6*NA
