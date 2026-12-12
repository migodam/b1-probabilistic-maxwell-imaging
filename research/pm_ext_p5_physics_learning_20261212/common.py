"""Paths, the exact discrete Maxwell layer and two local material priors."""
import os
for var in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import sys
from functools import lru_cache
from time import perf_counter as wall, process_time as cpu
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PARENT=HERE.parent/'port_maxwell_highres_3d_benchmark_20261211'
sys.path.insert(0,str(PARENT))
from contract import (coded, acquisition_times, FIT_FREQS, NC, MATERIAL_BOUNDS,
                      take_upper, write_json, write_npz, ACTIVE_UPPER)
from reconstruct import MaterialObjective, fixtures, estimate, original_mvp, ledger_sum
from material_polish import _lbfgsb_step, polish
ART=Path(os.environ.get('P5_STORE',ROOT/'.artifacts'/HERE.name))
SRC=Path(os.environ.get('PM3D_STORE',ROOT/'.artifacts'/PARENT.name))
EVIDENCE=HERE/'evidence'
N=12
BANDS=(1,1,2,2,4,4)
ARMS=('C','B','A','A_cal','A_raw','A_noise','A_drift')
SNRS=(70,80)
SPLIT=32
TOTAL=40
SEED=51212000
@lru_cache(None)
def design():
    with np.load(SRC/'legal/design.npz') as d:
        assert N==int(d['n']) and int(d['n_truth'])==24
        assert tuple(d['frequency_ghz'])==tuple(FIT_FREQS)
        gamma=d['gamma']
        blank=np.array([coded(s,g) for s,g in zip(d['background_s'],gamma)])
    return gamma,blank

def make_problem(y,sigma):
    return MaterialObjective(fixtures(N),'pm_one_stage',design()[0],y,sigma,None)

def start():
    return np.full(N**3,.025)

def symmetric(y):
    m=np.zeros_like(y)
    i,j=ACTIVE_UPPER
    m[...,i,j]=m[...,j,i]=y[...,i,j]
    return m

def gn(obj,x,t):
    obj.use_bands(BANDS[t])
    r,J=obj.evaluate(x)
    grad=J.rmatvec(r)
    # Penalty in the parent is divided by NC. This ridge acts on the step only.
    damp=(24.,12.,8.,4.,2.,1.)[t]/NC
    d,stats=_lbfgsb_step(J,grad,x,np.maximum(x-.8,0),np.minimum(x+.8,5.5),damp,60)
    z=np.clip(x+.9*d,0.,5.5)
    stats.update(t=t+1,bands=BANDS[t],ridge=damp,objective=float(.5*r@r),step=float(np.linalg.norm(d)))
    return z,stats

def denoise(z):
    v=z.reshape((N,)*3)
    out=v.copy()
    for a in range(3):
        u,w=np.moveaxis(v,a,0),np.moveaxis(out,a,0)
        delta=np.diff(u,axis=0)
        flux=(.35/6)*np.exp(-.5*(delta/.35)**2)*delta
        w[:-1]+=flux
        w[1:]-=flux
    return out.ravel()

def faces(u):
    # Neumann boundary, batch axis first. Six-fold face stencil is O_h invariant.
    w=np.zeros_like(u)
    for axis in (1,2,3):
        v,q=np.moveaxis(u,axis,0),np.moveaxis(w,axis,0)
        q[1:]+=v[:-1]
        q[:-1]+=v[1:]
        q[0]+=v[0]
        q[-1]+=v[-1]
    return w/6

def features(x,z):
    u=x.reshape(-1,N,N,N)
    v=z.reshape(-1,N,N,N)
    mu=faces(v)
    return np.stack([u,v,v-u,faces(u),mu,faces(mu),
                     np.sqrt(np.maximum(faces(v*v)-mu**2,0)),v-mu],axis=-1)

def learned(x,z,params):
    h=features(x,z).reshape(-1,8)
    for i in range(3):
        h=h@params[f'w{i}']+params[f'b{i}']
        if i<2: h=np.maximum(h,0.)
    return np.clip(z+.35*np.tanh(h.reshape(z.shape)),0.,5.5)
