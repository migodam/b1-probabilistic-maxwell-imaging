"""Admissible inputs, frozen vector-Maxwell physics and current backprojections."""
from pathlib import Path
import json,sys,os,csv
for var in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
from functools import lru_cache
from time import perf_counter as clock,process_time as cpu
import numpy as np
from scipy import linalg, sparse
from scipy.ndimage import gaussian_filter
U=Path(__file__).resolve().parent
ROOT=U.parents[1]
H=U.parent/'port_maxwell_highres_3d_benchmark_20261211'
P=U.parent/'pm_ext_p5_physics_learning_20261212'
J=Path(os.environ.get('PM2_ROOT',ROOT/'.artifacts'/U.name))
E=U/'evidence'
sys.path[:0]=[str(H),str(P)]
from contract import (coded,take_upper,held_probe_response,FREQUENCIES,FIT_FREQS,NC,UPPER,TARGETS,
                      DEFAULT_ARTIFACTS,write_json,write_npz,acquisition_times)
from physics import Fixture
import rf
SRC=Path(os.environ.get('PM3D_STORE',DEFAULT_ARTIFACTS))
S70=float(acquisition_times(70)['coded']['thermal_sigma'])
Q=2.**-28
N=12
NV=N**3
def quant(y):
    return (np.rint(y.real/Q)+1j*np.rint(y.imag/Q))*Q
def rel(v,w):
    return float(np.linalg.norm(v-w)/max(1e-18,np.linalg.norm(w)))
def realblock(y):
    z=y.reshape(len(y),-1)
    return np.concatenate((z.real,z.imag),axis=1).ravel()
def write_csv(path,rows):
    with Path(path).open('w',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
@lru_cache(None)
def design():
    with np.load(SRC/'legal/design.npz') as d:
        assert int(d['n'])==12 and int(d['n_truth'])==24 and tuple(d['frequency_ghz'])==FIT_FREQS
        g=d['gamma']
        return g,rf.mirror(np.asarray([coded(s,h) for s,h in zip(d['background_s'],g)]))
def frontend(y,arm):
    y=rf.mirror(y)
    metrics=dict(calibration_s=0.,simulate_s=0.)
    if arm=='RAW':
        t=clock()
        _,raw=rf.acquire(y,design()[1],FIT_FREQS)
        metrics.update(simulate_s=clock()-t,raw_rel=rf.relative(raw-y,y))
        return quant(raw),metrics
    if arm=='CAL':
        cal,raw,metrics=rf.replay(y,design()[1])
        metrics['rounded_equal']=bool(np.array_equal(quant(cal),quant(y)))
        metrics['q_rel']=rel(quant(cal),y)
        boundaries=abs(np.concatenate((y.real.ravel(),y.imag.ravel()))/Q)
        metrics['margin']=float(Q*np.min(abs(boundaries-np.floor(boundaries)-.5)))
        y=cal
    return quant(y),metrics
@lru_cache(None)
def models(n=12,held=False,backend='cpu'):
    if backend=='mps':
        from support import choose_factory
        factory=choose_factory()
    elif backend=="cuda":
        from gpu import CUDAFixture as factory
    else:
        assert backend=="cpu"
        factory=Fixture
    return tuple(factory(n,f,held=held,fine=n==24) for f in (FREQUENCIES if held else FIT_FREQS))
def mean12(x):
    return np.asarray(x).reshape(12,2,12,2,12,2).mean((1,3,5))
def data_vec(y):
    return realblock(np.array([take_upper(v) for v in y]))/S70
def tangent(ds,net):
    z=net@ds[UPPER]
    return np.concatenate((z.real,z.imag),axis=0)/S70
@lru_cache(None)
def empty():
    H0=[]
    for i,m in enumerate(models()):
        s,ds,_,_=m.evaluate(np.zeros(NV),jac=True)
        _,net=coded(s,design()[0][i],derivative=True)
        H0.append(tangent(ds,net))
    return np.stack(H0)
def weighted_inverse(a,sm,lam):
    # B = C A^T (A C A^T + lambda I)^(-1), C a symmetric Gaussian
    # on Neumann grid, scaling lambda relative to mean observation sensitivity.
    at=gaussian_filter(a.reshape(-1,N,N,N),[0,sm,sm,sm],mode='reflect',truncate=3.).reshape(a.shape)
    G=a@at.T
    G.flat[::len(G)+1]+=lam*np.trace(G)/len(G)
    return linalg.cho_solve(linalg.cho_factor(G,check_finite=False),at,check_finite=False)
def make_bps():
    t=clock()
    A=empty()
    result={}
    for i,block in enumerate(A):
        R=weighted_inverse(block,.74,.013)
        result['f'+str(i)]=R
    for bands,scale,reg,key in [(2,.85,.021,'low'),(4,.55,.02,'full'),(4,.93,.19,'broad')]:
        result[key]=weighted_inverse(A[:bands].reshape(-1,NV),scale,reg)
    result['norm']=np.sqrt((A**2).sum((0,1)))
    (J/'temp').mkdir(exist_ok=True,parents=True)
    np.savez(J/'temp'/'bps.npz',**{k:v.astype(np.float32) for k,v in result.items()})
    write_json(J/'temp'/'bps.json',dict(setup_s=clock()-t,min_sensitivity=result['norm'].min(),
              max_sensitivity=result['norm'].max(),ref_sigma=S70))
    print((J/'temp'/'bps.json').read_text())
@lru_cache(None)
def projectors():
    if not (J/'temp'/'bps.npz').is_file():make_bps()
    return dict(np.load(J/'temp'/'bps.npz'))
def bps(y,already_rounded=False):
    B=projectors()
    d=data_vec((y if already_rounded else quant(y))-design()[1]).reshape(4,-1).astype(np.float32)
    z=[]
    for i in range(4):
        # Real and quadrature Born inverses give estimates of phase delay.
        v=d[i].reshape(2,-1)
        z.extend([d[i]@B['f'+str(i)],np.r_[v[1],-v[0]]@B['f'+str(i)]])
    for name in ('low','full','broad'):
        mat=B[name]
        z.append(d.ravel()[:len(mat)]@mat)
    z.append(np.log(B['norm']/np.median(B['norm'])))
    return np.clip(np.stack(z),-6,6).reshape(-1,N,N,N)
def initial(z):
    # Approximate depolarization x/(1+x/3), only as a proposal.
    a=np.clip(.5*z[8]+.3*z[10]+.2*z[9],0,1.55)
    return (a/(1-a/3.)).astype(float)
if __name__=='__main__':
    make_bps()
    for p in sorted((J/'data/val').glob('*.npz'))[:5]:
        with np.load(p) as d:
            x=d['x12'].astype(float)
            z=bps(d['y'])
            print(p.name,d['family'],float(d['snr']),x.max().round(2),(x>.3).sum(),z.reshape(len(z),-1).max(1).round(2),
                  'initial',round(rel(initial(z),x),3),'signal',round(np.mean(data_vec(d['y']-design()[1])**2)**.5,2))
