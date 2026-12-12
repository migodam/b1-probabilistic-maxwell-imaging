"""Full 24^3 integrated Maxwell box. Dynamically zero currents are eliminated exactly.

Only legal PP training and empty acquisition keys are used. The active set is recomputed
for every proposal and does not restrict the domain of any material gradient.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace as Obj
import json
import numpy as np
import cupy as cp
from scipy.fft import ifftn
from kernel3 import Kernel3
from fresnel_dbim import FIT_MHZ, HELD_MHZ, Calibration, FresnelPorts, wave_number
from cie3d import CIEBlock, pack_fresnel_training
from batched_vie import DyadicGPU, restarted_gmres, bicgstab_rows

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
TARGETS=('target-01','target-03')
SIDE=.16
TOL=1e-5
DENSE=2400
def sync():cp.cuda.get_current_stream().synchronize()
def save_json(p,data):
    p=Path(p)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False,default=lambda obj: obj.item()))
    tmp.replace(p)
def rows(a):
    return cp.ascontiguousarray(a.transpose(0,2,3,4,1)).reshape(len(a),-1)
def power(a):
    return cp.vdot(a,a).real
def host(x):return cp.asnumpy(x)
def fit_packet(t):
    assert t in TARGETS
    with np.load(DATA/f'{t}_fit.npz') as p:k,y=p['keys'],p['waveform']
    assert tuple(np.unique(k[:,0]))==FIT_MHZ and not k[:,4].any()
    return k,y
def request_packet(t):
    assert t in TARGETS
    with np.load(DATA/f'{t}_predict_keys.npz') as p:
        assert set(p.files)=={'keys'}
        return p['keys']
def split(k):
    return {int(f): np.flatnonzero(k[:,0]==f) for f in np.unique(k[:,0])}
def to_colmajor(x):
    return cp.ascontiguousarray(x.T).T

# Lookup the six components of the integrated stencil. A voxel owns three consecutive rows.
_LOOKUP=cp.RawKernel(r"""
extern "C" __global__ void compact(const int *idx, const double2 *st,
     const int n, const int p, const int m, double2 *g){
  const int s=blockIdx.x*blockDim.x+threadIdx.x;
  if(s>=m*m) return;
  int col=s%m, row=s/m;
  int a=idx[row/3],b=idx[col/3];
  int x=(p+a/(n*n)-b/(n*n))%p,y=(p+(a/n)%n-(b/n)%n)%p,z=(p+a%n-b%n)%p;
  int i=row%3,j=col%3;
  if(i>j){int t=j; j=i; i=t;}
  int k=i==0? j : (i==1? j+2 :5);
  g[s]=st[6*((x*p+y)*p+z)+k];
}
""","compact")
class Green:
    def __init__(self,n,f,plans):
        self.n=n
        self.kernel=k=Kernel3(n,SIDE,wave_number(f))
        self.fft=DyadicGPU(k,plans)
        self.st=cp.asarray(np.ascontiguousarray(ifftn(k.hat,axes=(0,1,2))))
        self.calls=Counter()
    def matrix(self,idx):
        m=len(idx)*3
        g=cp.empty((m,m),dtype='D')
        _LOOKUP(((m*m+255)//256,),(256,),(idx,self.st,np.int32(self.n),
                    np.int32(self.kernel.pad),np.int32(m),g))
        return g
    def apply(self,a,adjoint=False):
        audit=(a.dtype==cp.complex128)
        width=16 if audit else 32
        y=cp.empty_like(a,order='C')
        for start in range(0,len(a),width):
            cut=slice(start,start+width)
            y[cut]=self.fft.apply(a[cut],audit=audit,adjoint=adjoint)
        return y
    def _dense(self,x,idx,inc):
        sel=(3*idx[:,None]+cp.arange(3,dtype=cp.int32)).ravel()
        X=cp.repeat(x[idx].astype('d'),3)
        g=self.matrix(idx)
        b=inc[:,sel]*X
        A=-g.astype('F')*X[None,:].astype('f')  # transpose system for rows
        A.ravel()[::len(A)+1]+=1
        # State columns solve (I-XG)J=Xi; G is symmetric.
        j=cp.linalg.solve(A.T,b.astype('F').T).T
        res=b-j+(j.astype('D')@g.T)*X
        rel=cp.linalg.norm(res,axis=1)/cp.maximum(cp.linalg.norm(b,axis=1),1e-30)
        if not float(rel.max())<=TOL:
            j+=cp.linalg.solve(A.T,res.astype('F').T).T
            res=b-j+(j.astype('D')@g.T)*X
            rel=cp.linalg.norm(res,axis=1)/cp.maximum(cp.linalg.norm(b,axis=1),1e-30)
            self.calls['refined']+=1
        self.calls['dense_rhs']+=len(j)
        return Obj(ids=sel,j=j,res=host(rel),kind='LU')
    def _fft(self,x,inc):
        X=cp.repeat(x,3)
        d=cp.asarray(1/(1-X*self.kernel.self_term),dtype='F')
        y=cp.empty(inc.shape,dtype='F')
        rel=np.empty(len(inc))
        def op(q):
            j=d*q
            return j-X*self.apply(j)
        for start in range(0,len(inc),32):
            cut=slice(start,start+32)
            b=inc[cut]*X
            # Adaptively restart only a failed row batch. Recheck against original FP64 G.
            z,counts=restarted_gmres(cp,op,b.astype('F'),restart=14,max_steps=106,
                                    first_restart=8,rtol=4e-6)
            self.calls['fft_gmres']+=int(counts.sum())
            j=z*d
            for retry in range(2):
                r=b-j+X*self.apply(j.astype('D'))
                ratios=cp.linalg.norm(r,axis=1)/cp.maximum(cp.linalg.norm(b,axis=1),1e-30)
                if float(ratios.max())<=TOL or retry:break
                z,counts=restarted_gmres(cp,op,r.astype('F'),restart=20,max_steps=100,rtol=.002)
                self.calls['fft_refine']+=int(counts.sum())
                j+=d*z
            y[cut]=j
            rel[cut]=host(ratios)
        self.calls['fft_rhs']+=len(y)
        return Obj(ids=slice(None),j=y,res=rel,kind='FFT')
    def solve(self,x,idx,inc,*,force_fft=False):
        if not len(idx):return Obj(ids=idx,j=cp.empty((len(inc),0),dtype='F'),res=np.zeros(len(inc)),kind='air')
        sol=self._fft(x,inc) if len(idx)>DENSE or force_fft else self._dense(x,idx,inc)
        if not np.all(np.isfinite(sol.res)) or sol.res.max()>TOL:
            raise ArithmeticError(f"VIE {sol.kind} original residual {sol.res.max():.3g}")
        return sol
    def full_field(self,sol,inc):
        if sol.kind=='air':return inc.astype('F')
        if sol.kind=='FFT':j=sol.j
        else:
            j=cp.zeros_like(inc,dtype='F')
            j[:,sol.ids]=sol.j
        return inc.astype('F')+self.apply(j)

class Experiment:
    """An unscaled H = receive dipole rows. PP gain and rx_scale remain outside H."""
    def __init__(self,cal,n,k,g,y=None):
        self.f=int(k[0,0]);self.n=n
        self.cal=instrument=cal.by_frequency[self.f]
        self.k=k
        p=FresnelPorts(cal.geometry(n,SIDE),k,cp,np.complex128)
        self.green=g
        self.tx=rows(p.tx_incident);self.H=rows(p.rx_incident)
        self.ix=cp.asarray(p.receive_rows),cp.asarray(p.source_rows)
        self.scale=p.rx_scale
        if y is not None:
            pkt=pack_fresnel_training(k,y,self.f)
            physical=pkt.observed/instrument.gain_pp
            if instrument.conjugate_model:physical=physical.conj()
            self.data=cp.asarray(physical/self.scale)
            self.mask=cp.asarray(pkt.mask)
            self.weight=abs(instrument.gain_pp*self.scale*instrument.fit_weight)**2
            self.size=float(np.linalg.norm(y)**2*instrument.fit_weight**2)
            self.observed=y
    def block(self):
        op=self.green
        return CIEBlock(self.tx.astype('F').T,self.data*self.scale,(self.H*self.scale).astype('F'),
                        lambda j:op.apply(j.T).T,lambda j:op.apply(j.T,True).T,self.mask,self.f)
    def audit(self,x,idx,linearize=False,force_fft=False):
        nr=len(self.H)
        inc=cp.concatenate((self.H,self.tx)) if linearize else self.H
        s=self.green.solve(x,idx,inc,force_fft=force_fft)
        rectangle=s.j[:nr].astype('D')@self.tx[:,s.ids].T
        out=Obj(pred=rectangle,res=s.res,kind=s.kind)
        if linearize:
            fields=self.green.full_field(s,inc)
            out.R,out.E=fields[:nr],fields[nr:]
            direct=self.H[:,s.ids]@s.j[nr:].astype('D').T
            out.reciprocal=float(cp.linalg.norm(rectangle-direct)/cp.maximum(cp.linalg.norm(rectangle),1e-30))
        return out

def active(x):return cp.flatnonzero(x).astype(cp.int32)
def train(target,n,tones):
    calibration=Calibration.load(DATA/'calibration.json')
    keys,y=fit_packet(target)
    plans={}
    return [Experiment(calibration,n,keys[idx],Green(n,f,plans),y[idx])
            for f,idx in split(keys).items() if f in tones]
def readout(target,x):
    """Predict all requested rows with raw physical, before-leak and calibrated views."""
    cal=Calibration.load(DATA/'calibration.json')
    keys=request_packet(target)
    idx=active(x)
    plans={}
    results={name:np.empty(len(keys),complex) for name in ('physical','noleak','waveform')}
    logs=[]
    for f,ix in split(keys).items():
        tic=clock()
        k=keys[ix]; pp=k.copy();pp[:,-1]=0
        union,inverse=np.unique(np.r_[k,pp],axis=0,return_inverse=True)
        b=Experiment(cal,24,union,Green(24,f,plans))
        s=b.audit(x,idx)
        raw=host(s.pred[b.ix])*b.scale
        u,v=np.split(raw[inverse.ravel()],2)
        noleak=b.cal.map_wave(u,k[:,-1])
        calibrated=b.cal.map_wave(u,k[:,-1],v)
        results['physical'][ix],results['noleak'][ix],results['waveform'][ix]=u,noleak,calibrated
        logs.append(dict(f=f,kind=s.kind,res=s.res.tolist(),seconds=clock()-tic))
    return dict(keys=keys,**results),logs

