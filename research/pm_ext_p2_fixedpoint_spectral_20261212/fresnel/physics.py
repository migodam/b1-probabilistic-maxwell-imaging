"""Online physical operators for the 2009 PP-only paired study."""
from pathlib import Path
import json, os, sys, time
from types import SimpleNamespace as S
import numpy as np
from scipy.fft import ifftn
from scipy.linalg import lu_factor,lu_solve
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'.artifacts/port_maxwell_gpu_fresnel_20261207'
ONLINE=OLD/'online_verified/iop_processed'
OUT=Path(os.environ.get("FRESNEL_P2_OUT",ROOT/'.artifacts'/HERE.parent.name/'fresnel'))
SRC=ROOT/'research/port_maxwell_gpu_fresnel_20261207/refine'
sys.path.insert(0,str(SRC))
from fresnel_dbim import Calibration,FresnelPorts,wave_number,FIT_MHZ
from kernel3 import Kernel3
from cie3d import fresnel_cie_block

N=24
L=.16
K=320
BETA=.5
GAMMA=.5
STEPS=8
CAP=210
ARMS=('DBIM','CIE-I','PS-CIE-I','CIE','PS-CIE','DR','Port-DR')
TARGETS=('target-01','target-03')
I=np.eye(K*3,dtype=complex)
def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.with_suffix('.tmp').write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False))
    path.with_suffix('.tmp').replace(path)

def load_fit(target):
    with np.load(ONLINE/f'{target}_fit.npz') as z: return z['keys'],z['waveform']

def support_green(kern,idx):
    coords=np.array(np.unravel_index(idx,(N,)*3)).T
    delta=(coords[:,None,:]-coords[None,:,:])%kern.pad
    stencil=ifftn(kern.hat,axes=(0,1,2))
    samples=stencil[tuple(delta.transpose(2,0,1))]
    return samples[:,:,[[0,1,2],[1,3,4],[2,4,5]]].transpose(0,2,1,3).reshape(3*K,3*K)

def ports(cal,keys,f):
    return FresnelPorts(cal.geometry(N,L),keys[keys[:,0]==f],np,np.complex128)

def build(target):
    start=time.perf_counter(); cpu=time.process_time()
    folder=OUT/target/'input'; folder.mkdir(parents=True,exist_ok=True)
    keys,y=load_fit(target)
    cal=Calibration.load(ONLINE/'calibration.json')
    # (d Wave / d chi)^H y in the deconjugated measurement convention.
    sal=np.zeros(N**3,complex)
    for f in FIT_MHZ:
        p=ports(cal,keys,f)
        b=fresnel_cie_block(p,y[keys[:,0]==f],cal.by_frequency[f],None,None)
        pulled=b.receiver.conj().T@b.observed
        sal+=abs(cal.by_frequency[f].gain_pp)**2*(b.incident.conj()*pulled).reshape(N**3,3,-1).sum((1,2))
    idx=np.sort(np.argsort(-abs(sal),kind='stable')[:K])
    np.savez(folder/'support.npz',idx=idx,sal=sal)
    rows=(3*idx[:,None]+np.arange(3)).ravel()
    counts=[]
    for f in FIT_MHZ:
        p=ports(cal,keys,f)
        b=fresnel_cie_block(p,y[keys[:,0]==f],cal.by_frequency[f],None,None)
        g=support_green(Kernel3(N,L,wave_number(f)),idx)
        assert np.max(abs(g-g.T))<1e-12
        np.savez(folder/f'{f}.npz',g=g,e=b.incident[rows],h=b.receiver[:,rows],data=b.observed,
                 mask=b.mask,scale=p.rx_scale,weight=abs(cal.by_frequency[f].gain_pp)**2,
                 src=p.source_rows,rx=p.receive_rows)
        counts.append(int(b.mask.sum()))
    receipt=dict(setup_wall=time.perf_counter()-start,setup_cpu=time.process_time()-cpu,
                 fit_rows=counts,grid=N,active=K,calibration=cal.id)
    dump(folder/'shared.json',receipt)
    print(target,receipt,flush=True)

def read(target):
    folder=OUT/target/'input'
    with np.load(folder/'support.npz') as z: idx=z['idx']
    fs=[]
    for f in FIT_MHZ:
        with np.load(folder/f'{f}.npz') as z: fs.append(S(f=f,**dict(z)))
    return idx,fs

def shape(b,loaded):
    g=b.g
    if loaded:
        rec=(b.h/b.scale).T
        q=np.linalg.svd(np.c_[rec.real,rec.imag],full_matrices=False)[0][:,:8]
        eig,u=np.linalg.eigh(q.T@g.imag@q)
        # normalized port units: D = i B B^T
        B=(q@u)*np.sqrt(.5*np.maximum(eig,0))
    else: B=np.empty((3*K,0),float)
    b.B=B
    b.gv=g-1j*B@B.T if loaded else g
    return b

def cayley(b):
    b.R=lu_solve(lu_factor(b.gv+1j*GAMMA*I),I)
    b.U=I-2j*GAMMA*b.R

def norm(A): return np.linalg.norm(A)
def exact(g,x,E):
    if not x.any(): return np.zeros_like(E),0.
    xc=x.repeat(3)[:,None]
    rhs=xc*E
    J=lu_solve(lu_factor(I-xc*g,check_finite=False),rhs,check_finite=False)
    r=np.linalg.norm(J-rhs-xc*(g@J),axis=0)/np.maximum(np.linalg.norm(rhs,axis=0),1e-30)
    assert np.max(r)<1e-5
    return J,float(np.max(r))

def recover(B,J):
    if B.shape[1]==0: return J
    Y,V=J[:,:-B.shape[1]],J[:,-B.shape[1]:]
    return Y+V@np.linalg.solve(np.eye(B.shape[1])-1j*B.T@V,1j*B.T@Y)

def audit(fs,x):
    pred=[]; rmax=0; ss=0.; energy=0.
    for b in fs:
        # Reciprocity, using the 36 receiver modes as RHS.
        j,r=exact(b.g,x,(b.h/b.scale).T)
        p=b.scale*(j.T@b.e)
        rmax=max(rmax,r)
        ss+=float(b.weight)*norm((p-b.data)[b.mask])**2
        energy+=float(b.weight)*norm(b.data[b.mask])**2
        pred.append(p)
    return float(np.sqrt(ss/energy)),rmax,pred

if __name__=='__main__':
    for t in TARGETS: build(t)
