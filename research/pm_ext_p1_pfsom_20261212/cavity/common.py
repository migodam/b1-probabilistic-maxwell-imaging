"""Frozen material/port model and legal input boundary for the 3 GHz arm."""
from pathlib import Path
import sys, os, json
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT/'.artifacts'/HERE.parent.name/'cavity'
PARENT = ROOT/'.artifacts'/'port_maxwell_highq_parasitic_20261209'
ANCHOR = ROOT/'.artifacts'/'port_maxwell_sensitivity_and_nullspace_20261210'/'jacobian_nullspace'
sys.path[:0] = [str(ROOT/'research'/name) for name in (
    'port_maxwell_vvna_strong_controls_20261210', 'port_maxwell_highq_parasitic_20261209',
    'port_maxwell_parasitic_ceiling_break_20261209','port_maxwell_sensitivity_and_nullspace_20261210')]
from time import perf_counter
from threadpoolctl import threadpool_limits, threadpool_info
import numpy as np
import scipy
from scipy import linalg
import campaign as ctl
from network import load, load_transfer, upper, z_to_s, passive_indices
from window import make_model, read_npz, read_json, EmptyCalibratedModel
METHODS = ('dbim','passive','som','tsom','pf-a','pf','pf-dbim')
LABELS = ('DBIM','P+Fisher','SOM','TSOM','PF-A','PF-SOM','PF→DBIM')
GEOS = ('closed_modal','near')
COND = 'p4_k20_s70_r2_l1'
LIMIT = 12.
MAX_N = 45
RTOL = .01

def study_for(geometry):
    base = PARENT/geometry
    contract = read_json(base/'contract.json')
    assert contract['coarse_n']==6 and contract['conditions'][COND]['time_s']==12.
    keys = ('objects','axes','p4_active','z_empty_coarse','z_empty_fine',COND+'_raw',COND+'_gamma')
    with np.load(base/'legal.npz',allow_pickle=False) as z:
        inp = {k: z[k] for k in keys}
    assert inp['objects'].tolist()==contract['observations'] and len(inp['objects'])==6
    np.testing.assert_array_equal(inp['p4_active'],ctl.prior_window.ACTIVE[4])
    t = perf_counter()
    model = make_model(geometry, geometry_config=contract['geometry_config'])
    np.testing.assert_allclose(model.axes,inp['axes'],rtol=0,atol=1e-14)
    model = EmptyCalibratedModel(model,inp['z_empty_fine']-inp['z_empty_coarse'])
    return ctl.LegalStudy(base,contract,inp,model,perf_counter()-t)

def save(path,**payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.writing.npz')
    np.savez_compressed(tmp,**payload)
    tmp.replace(path)

def endpoint(geom,idx,method,kind='fits'):
    return CACHE/kind/f'{geom}__{idx:02}__{method}.npz'

def normsq(x):
    return float(np.vdot(x,x).real)

def sym(x):
    return .5*(x+x.T)

def vscale(x):
    return np.repeat(x,3)[:,None]

def effective_waves(m,active):
    """P = x E. Parent stores beta P and its original C and G."""
    src = m.model
    z0 = src._feed + m.offset
    T = np.linalg.inv(np.eye(m.ports)+z0)
    G = src._g
    if G is None:
        G = src._restricted_volume.restricted(src._volume_cells, src._volume_cells)
    B = 2*src._b@T
    C = (T@src._c)*src._beta
    G = G*src._beta-src._b@C
    S0 = np.eye(m.ports)-2*T
    # Order active columns first. The working fixtures have full port rank.
    perm = np.r_[active,passive_indices(m.ports,active)]
    Q,R = np.linalg.qr(C[perm].conj().T,mode='reduced')
    if np.min(np.abs(R.diagonal())) < 1e-10*np.max(np.abs(R)):
        raise ArithmeticError('fixture lost port row rank')
    return S0,B,C,np.ascontiguousarray(G),Q

def solve_current(B,G,x):
    xx = vscale(x)
    A = -xx*G
    A.flat[::len(A)+1] += 1
    return linalg.solve(A,xx*B,check_finite=False,overwrite_a=True)
