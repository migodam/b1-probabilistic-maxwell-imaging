"""Dimensionless full PEC dyadic integral and finite reciprocal electric current ports."""
from pathlib import Path
import os,sys
from time import perf_counter as time
import numpy as np
from numpy.linalg import norm
from scipy.linalg import lu_factor,lu_solve
import dyad
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'.artifacts'/HERE.name
ROOT.mkdir(exist_ok=True,parents=True)
L=np.array([1.,1.075,.95])
fc=1.49896229*norm(1/L[:2])
# Frequencies in GHz. Assumed e^{-iwt}, base length 0.10 m.
F=fc*np.array([.981,1.022,1.067,1.151,1.246,1.318])
M=16
R=.005
H0=.1
GAIN=-2j*H0/(1+R)
ZERO=(R-1)/(1+R)
ROI=.30
N=6
NT=12
QMAIN=300
SNR=60
def loss(freq):
    return 1+1j*.004*fc/np.atleast_1d(freq)
def ports(width=ROI,p=.094):
    # Normal current pulses on the six faces of a standoff frame inside the PEC.
    # The two last electrodes are undriven and open.
    out=[]
    offsets=[
      [(-.27,-.23),(.26,-.20),(-.02,.273),(.32,.28)],
      [(-.26,.26),(.23,.21),(.0,-.26),(-.34,-.22)],
      [(-.21,-.246),(.258,-.21),(-.016,.237)],
      [(-.25,.19),(.25,.242),(.046,-.28)],
      [(-.212,-.124),(.231,.165),(-.249,.254)],
      [(.212,-.17),(-.235,.16),(.18,.236)]]
    for i,rows in enumerate(offsets):
        for u,v in rows:
            d=i//2
            xyz=np.roll([(-1 if i%2 else 1)*(.5*(width+p)+.007),width*u,width*v],d)
            out.append((xyz+L/2,d))
    out=[out[j] for j in [0,1,2,4,5,6,8,9,10,11,12,13,14,15,17,18,16,19]]
    xyz,pol=map(np.array,zip(*out))
    assert np.max(abs(xyz[:,None]-xyz),axis=-1)[np.triu_indices(len(out),1)].min()>=p
    return xyz,np.full(len(out),p),pol
def basis(n,roi=ROI,mask=None,p=.094):
    a=(np.arange(n)+.5-n/2)*roi/n
    grid=np.stack(np.meshgrid(a,a,a,indexing='ij'),axis=-1).reshape(-1,3)+L/2
    if mask is not None:grid=grid[np.asarray(mask).ravel()]
    m=len(grid)
    pos,w,d=ports(roi,p)
    return (np.vstack((np.repeat(grid,3,axis=0),pos)),np.r_[np.full(3*m,roi/n),w],np.r_[np.tile([0,1,2],m),d],L)
def cavity(n,Q,roi=ROI,f=F,mask=None,p=.094,level=0):
    k=np.pi*np.atleast_1d(f)/1.49896229
    return dyad.operators(*basis(n,roi,mask,p),k,1+1j/np.asarray(Q),level)
def match(raw,h=H0):
    n=len(raw)-M-2
    B=raw[:n,n:];T=raw[n:,n:]+np.eye(M+2)/3
    # Open undriven probes, all 16 physical ports matched throughout.
    D=np.linalg.inv(np.eye(M)-1j*h*T[:M,:M])
    J=1j*h*D
    G=raw[:n,:n]+B[:,:M]@J@B[:,:M].T
    Bm=B+B[:,:M]@J@T[:M,:]
    Tm=T+T[:,:M]@J@T[:M,:]
    return G,Bm,Tm
def cal(T):
    return ZERO*np.eye(M)+GAIN*T[...,:M,:M]
def readout(t):
    return cal(t),GAIN*t[...,M:,:M]
def direct(raw,x,alpha,cert=False):
    # Independent fine-grid current elimination directly in the open basis;
    # deliberately form and match the final port block only after scattering.
    x=np.repeat(x,3)*alpha
    n=len(x)
    G=raw[:n,:n]
    B=raw[:n,n:]
    T=raw[n:,n:]+np.eye(M+2)/3
    Z=np.asfortranarray(-x[:,None]*G)
    Z.ravel(order='F')[::n+1]+=1
    J=lu_solve(lu_factor(Z,overwrite_a=True,check_finite=False),x[:,None]*B[:,:M],check_finite=False)
    dif=J-x[:,None]*(G@J+B[:,:M])
    res=(norm(dif,axis=0)/norm(x[:,None]*B[:,:M],axis=0)).max()
    U=T[:,:M]+B.T@J
    H=U@np.linalg.inv(np.eye(M)-1j*H0*U[:M])
    assert res<1.e-8,(res,n)
    return H,res
def solve(core,x,alpha):
    G,B,T=core
    xx=np.repeat(x,3)*alpha;n=len(xx)
    A=np.asfortranarray(-G*xx)
    A.ravel(order='F')[::n+1]+=1.
    lu=lu_factor(A,overwrite_a=True,check_finite=False)
    W=lu_solve(lu,B[:,:M],check_finite=False)
    P=xx[:,None]*W
    err=np.max(norm(W-G@P-B[:,:M],axis=0)/norm(B[:,:M],axis=0))
    return T[:,:M]+B.T@P,W,lu,err
def build(n=N,q=QMAIN,roi=ROI,f=F,level=0):
    return [match(A) for A in cavity(n,q,roi,f,level=level)]
def empty(core):
    return np.array([c[2][:,:M] for c in core])
def noise(s,b,snr,seed):
    e=s-b
    if np.isinf(snr):return s.copy()
    rng=np.random.default_rng(seed)
    w=rng.normal(size=e.shape)+1j*rng.normal(size=e.shape)
    return s+norm(e)*10**(-snr/20)*w/norm(w)
def save_csv(path,rows):
    import csv
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
if __name__=='__main__':
    print(fc,ports()[0])
    x=np.linspace(0,8.,8)
    for raw,a in zip(cavity(2,300,f=F[:2]),loss(F)):
        A,r=direct(raw,x,a)
        C,_,_,e=solve(match(raw),x,a)
        print(norm(A-C)/norm(A),r,e,np.linalg.eigvalsh(raw.imag).min())
        assert norm(A-C)<1.e-10
