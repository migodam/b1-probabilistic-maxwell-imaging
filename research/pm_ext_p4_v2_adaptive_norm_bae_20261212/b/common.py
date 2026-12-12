"""P4-v2 B. Forward model shared by isolated acquisition, fit and validation commands."""
import sys,os,json,csv,time
from pathlib import Path
from time import perf_counter as wall, process_time as cpu
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STUDY=HERE.parent.name
OUT=Path(os.getenv('B2_OUT',ROOT/'.artifacts'/STUDY/'b'))
OUT.mkdir(exist_ok=True,parents=True)
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl'))
R=ROOT/'research'
E=R/'port_maxwell_full_audit_remediation_20261211'
H=R/'port_maxwell_highq_parasitic_20261209'
ED=ROOT/'.artifacts'/E.name/'closed75_phasor'
HD=ROOT/'.artifacts'/H.name/'closed_modal'
P4=R/'pm_ext_p4_noise_norm_bae_20261212'/'b'
sys.path[:0]=[str(H),str(HD.parent/'bridge_deps'),str(E)]
import numpy as np
import scipy
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits
import bridge,design,window
import inverse as inv
from network import load_transfer,load,passive_indices,upper,upper_jac,z_to_s,real_rows
from fit import EmptyCalibratedModel
threadlimit=threadpool_limits(1)
FREQ=np.array([1.,.98,1.02])
PHI=np.deg2rad(2.)
AMP=.005
SIGMA_H=np.sqrt(2.)*bridge.HOLDOUT_SIGMA
N=216
SCENES=('legacy','shared','exact')
def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)
def dump(path,**kw):
    path.parent.mkdir(parents=True,exist_ok=True)
    bridge.save_npz(path,kw)
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def write_json(path,d):
    path.write_text(json.dumps(bridge._py_value(d),indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def configuration():
    return json.loads((ED/'canonical_instrument/bridge_contract.json').read_text())
def model(f,fine=False,hold=False):
    assert f<=1.03
    return window.make_model('closed_modal',f,fine=fine,holdout=hold,geometry_config=configuration()['geometry_config'])
def loads(codes,f,tol=None):
    return design.loads(codes,frequency=f,ron=2.,loss=2.,tolerance=tol)
def hardware(f):
    return tuple(x.conj() for x in bridge._hardware(f,4,0.))
def clean_plane(f):
    board,_,feed=hardware(f)
    return bridge._absolute_plane(board[0],feed)
def lookup(codes):
    return codes.astype(int)+3*np.arange(8)[None,:]
def matrix(tab,codes):
    return tab.reshape(len(tab),24)[:,lookup(codes)]
def states(codes,gamma):
    # Distinct contact settings, not 20 independent observations of each contact.
    vals=np.empty((len(gamma),8,3),complex)
    for p in range(8):
        for s in range(3):
            subset=gamma[:,codes[:,p]==s,p]
            assert subset.shape[1]>0 and np.max(np.abs(subset-subset[:,:1]))<1e-11
            vals[:,p,s]=subset[:,0]
    return vals
def loggamma_jac(S,active,gamma,codes,plane,q):
    """Columns ordered as Re logGamma[port,state], Im logGamma[port,state]."""
    b=S[passive_indices(len(S),active)] @ load_transfer(S,active,gamma)
    dp=np.eye(24)[lookup(codes)]*gamma[...,None]
    gram=(b.transpose(0,2,1)[:,:,:,None]*b[:,None,:,:]).transpose(0,1,3,2)
    dq=gram @ dp[:,None,:,:]
    dj=upper_jac(plane.predict(q,dq)[1])
    return real_rows(np.concatenate((dj,1j*dj),axis=-1))
def event_model(A,B):
    u,s,_=np.linalg.svd(A,full_matrices=False)
    take=s>1e-9*s[0]
    basis=u[:,take]
    P=lambda X:X-basis@(basis.T@X)
    C=P(B)
    t=np.linalg.svd(C,compute_uv=False)
    return P,dict(rank=int(sum(take)),max_s=float(s[0]),min_s=float(s[take][-1]),orthogonal_retention=np.linalg.norm(C)**2/np.linalg.norm(B)**2,
                  tau_rank=int((t>1e-7*np.linalg.norm(B,2)).sum()),tau_min=float(t[-1]),tau_max=float(t[0]))
def timing():
    return design.time_budget(4,20,75,n_blank=len(bridge.STATES))
def design_phase(freq):
    F=len(freq)
    T=np.zeros((48*F,8))
    for l,f in enumerate(freq):
        T[48*l+24:48*(l+1),:]=np.eye(8).repeat(3,axis=0)*f
    return T
