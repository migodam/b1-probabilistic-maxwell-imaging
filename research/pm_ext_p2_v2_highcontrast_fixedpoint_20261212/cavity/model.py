"""A passive vector PEC modal Galerkin system. The fit sees no geometry of objects."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from numpy.linalg import solve,norm
from pathlib import Path
import sys,json,csv
from time import perf_counter
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]/'.artifacts'/HERE.parent.name/'cavity'
FREQ=np.array([1.80,2.19,2.64,3.04,3.51,3.96,4.23])
L=np.array([1.,1.08,.94])
BOX=.70
Q=500.
N=6
M=16
W=.10
R=.003
H0=W**2/(1+R)
NOISE=10**-3.5
S0=(R-1)/(R+1)
GAIN=-2j*W**2/(1+R)**2
def grid(n):
    q=(np.arange(n)+.5)/n-.5
    return np.stack(np.meshgrid(q,q,q,indexing='ij'),-1).reshape(-1,3)
def save_csv(filename,rows):
    filename.parent.mkdir(exist_ok=True,parents=True)
    with filename.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def basis(n,extra=0):
    # Normalized E_x = cos(k_x x) sin(k_y y) sin(k_z z) and cyclic partners.
    trans,grad=[],[]
    for idx in np.ndindex(6,6,6):
        v=np.array(idx)
        if (v>0).sum()<2:continue
        k=v/L
        u=k/norm(k)
        if not np.all(v):
            pol=[(v==0).astype(float)]
        else:
            p=np.cross(u,[1.,0.,0.]);p/=norm(p)
            pol=[p,np.cross(u,p)]
            grad.append((norm(k),idx,u))
        for a in pol:
            trans.append((norm(k),idx,a))
    trans.sort(key=lambda r:r[0]);grad.sort(key=lambda r:r[0])
    trans=trans[:20+extra];grad=grad[:6+extra]
    coord=.5+BOX*grid(n)/L
    fields=[]
    for _,idx,a in trans+grad:
        v=np.array(idx)
        theta=np.pi*v*coord
        s=np.sin(theta)
        c=np.cos(theta)
        f=a*c*np.roll(s,1,axis=1)*np.roll(s,-1,axis=1)
        fields.append(f*np.sqrt(np.prod(np.where(v==0,1.,2.)/L)*(BOX/n)**3))
    return (np.stack(fields,axis=-1),
            np.r_[[(1.5*k)**2 for k,_,_ in trans],np.zeros(len(grad))])
def aggregate(phi,ns):
    # Integrate the material on its own smaller voxels by grouping quadrature points.
    n=round(len(phi)**(1/3))
    assert n%ns==0
    labels=np.ravel_multi_index((((grid(n)+.5)*ns).astype(int)).T,(ns,)*3)
    f=phi[np.argsort(labels,kind='stable')].reshape(ns**3,-1,phi.shape[-1])
    return np.ascontiguousarray(f.transpose(0,2,1)@f)
def virtual(T,h):
    """Resolvable when h >= h0 and T is passive. Works with noisy matrix too."""
    return solve(np.eye(M)-1j*(h-H0)*T,T)
def sym(T):
    return .5*(T+T.swapaxes(-1,-2))
def port_y(h):
    return h/(W*W-R*h)
def matrices(freq,lam,V,h):
    alpha=1+.002j*3/freq
    A=np.eye(len(lam))*(lam[None,:]/freq[:,None]**2-1-1j/Q)[:,None,:]-alpha[:,None,None]*V
    A[:,:M,:M]-=1j*h*np.eye(M)
    return A,alpha
def evaluate(f,lam,V,h=H0,check=False):
    A,a=matrices(f,lam,V,h)
    I=np.broadcast_to(np.eye(len(lam),M),A.shape[:2]+(M,))
    F=solve(A,I)
    T=F[:,:M]
    if check:
        rel=norm(A@F-I,axis=1).max()
        op=A.copy();op[:,:M,:M]+=1j*h*np.eye(M)
        Z=R*np.eye(M)-1j*W**2*solve(op,I)[:,:M]
        S=np.eye(M)-2*np.linalg.inv(np.eye(M)+Z)
        comp=S0*np.eye(M)+GAIN*virtual(T,H0) if h==H0 else S0*np.eye(M)+GAIN*solve(np.eye(M)+1j*(h-H0)*T,T)
        rec=norm(comp-S)/norm(S)
        assert rel<1e-9 and rec<1e-9
        return T,F,dict(residual=rel,recovery=rec,smax=float(np.linalg.svd(S,compute_uv=False).max()))
    return T,F
def measure(f,lam,V):
    T,F,audit=evaluate(f,lam,V,check=True)
    S=S0*np.eye(M)+GAIN*T
    # Two open probes. Their field vectors remain the same for the cutoff audit.
    probes=np.random.default_rng(98807).normal(size=(2,20))
    probes=probes/norm(probes,axis=1)[:,None]
    H=-2j*W**2/(1+R)*probes@F[:,:20]
    return S,H,audit
def graph():
    H=np.arange(N**3).reshape((N,)*3)
    i=np.concatenate([np.take(H,np.arange(N-1),axis=j).ravel() for j in range(3)])
    j=np.concatenate([np.take(H,np.arange(1,N),axis=j).ravel() for j in range(3)])
    return np.eye(N**3)[i]-np.eye(N**3)[j]
class Fit:
    def __init__(self,obs):
        self.obs=obs
        self.noise2=NOISE**2
        phi,self.lam=basis(2*N)
        self.basis=aggregate(phi,N)
        self.v=self.basis.reshape(N**3,-1)
        self.k=len(self.lam)
        self.true=sym((obs-S0*np.eye(M))/GAIN)  # measured calibrated quantity only
    def calc(self,x,count,h,deriv=False):
        f=FREQ[:count]
        V=(x@self.v).reshape(self.k,self.k)
        T,F=evaluate(f,self.lam,V,h)
        if not deriv:return T
        # Symmetric reciprocity, no conjugation of either field in the derivative.
        alpha=1+.002j*3/f
        i,j=np.triu_indices(M)
        G=F.swapaxes(1,2)
        U=G[:,i,:,None]*G[:,j,None,:]*alpha[:,None,None,None]
        U=U.reshape(count*len(i),-1)
        J=(U.real@self.v.T+1j*(U.imag@self.v.T))
        return T,J
    def physical(self,x):
        return S0*np.eye(M)+GAIN*self.calc(x,len(self.obs),H0)

