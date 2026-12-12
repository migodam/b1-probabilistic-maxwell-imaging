"""A conservative, signed-permutation equivariant 12-to-24 material map.

NumPy / SciPy only. The returned Jacobian has one row per 24-grid cell in C order.
No code from the project is imported, and no data are read except the chosen weights.
"""
from itertools import permutations, product
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix

N, LIMIT, MID = 12, 5.5, 13
COARSE = np.arange(N**3, dtype=np.int32).reshape((N,)*3)
FINE = np.arange((2*N)**3, dtype=np.int32).reshape((N,2)*3)
CHILD = FINE.transpose(0,2,4,1,3,5).reshape(-1,8)
STENCIL = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(
    np.pad(COARSE,1,mode='edge'),(3,)*3).reshape(-1,27))
POSITIONS = np.array(list(product([-1,0,1],repeat=3)),dtype=np.int32)
ORIENT = np.array([[(POSITIONS[:,axes]*s+1) @ np.array([9,3,1])
                   for axes in permutations(range(3))]
                   for s in product((-1,1),repeat=3)],dtype=np.int32)
ORDER = ORIENT.reshape(48,27)
BACK = (ORDER.argsort(axis=1)+np.arange(48)[:,None]*27).ravel()
BASE = .19*POSITIONS.sum(axis=1)*(np.abs(POSITIONS).sum(axis=1)==1)
# Fixed slope is already invariant to all six axis orderings.
LINEAR_GRAD = BASE[ORIENT[:,0,:].argsort(axis=1)]
LINEAR_GRAD -= LINEAR_GRAD.mean(axis=0,keepdims=True)


class Lift:
    __slots__ = ("material","jac","mean_err")
    def __init__(self,material,jac,mean_err):
        self.material = material
        self.jac = jac
        self.mean_err = mean_err
    def pullback(self,w):
        return (self.jac.T @ w.T).T


def project(v,mean):
    """Capped simplex projection and free mask, for strictly interior coarse means."""
    total = 8.*mean
    # A bracket is identified from the 16 exact breakpoints of the monotone mass.
    events = np.sort(np.concatenate([v-LIMIT,v],axis=1),axis=1)
    mass = np.clip(v[:,None,:]-events[:,:,None],0,LIMIT).sum(axis=2)
    hi = np.clip((mass>total[:,None]).sum(axis=1),1,15)
    r = np.arange(len(v))
    probe = .5*(events[r,hi-1]+events[r,hi])
    tmp = v-probe[:,None]
    keep = (tmp>0)&(tmp<LIMIT)
    high = tmp>=LIMIT
    count = keep.sum(axis=1)
    level = ((v*keep).sum(axis=1)+LIMIT*high.sum(axis=1)-total)/np.maximum(count,1)
    if (count==0).any():
        level[count==0] = probe[count==0]
    y = np.clip(v-level[:,None],0,LIMIT)
    # At an ordinary kink, average all tied coordinates identically. A fully
    # pinned integer mass uses the feasible derivative toward increasing mean.
    free = (y>2e-13)&(y<LIMIT-2e-13)
    flat = ~free.any(axis=1)
    if flat.any():
        a = v[flat]
        b = y[flat] <= 2e-13
        direction = np.where(b,a,-np.inf)
        free[flat] = b & (a>=direction.max(axis=1,keepdims=True)-2e-13)
    count = free.sum(axis=1)
    y = np.clip(y+free*((total-y.sum(axis=1))/np.maximum(count,1))[:,None],0,LIMIT)
    # Within roundoff of complete saturation every child can be marked upper.
    # Use the limiting tile derivative there. No value or learned weight changes.
    free[count==0] = True
    return y,free


def field(z,pars):
    """Return the eight invariant corner responses and derivatives wrt z."""
    a,b,c,d,e = pars
    m = len(z)
    f = np.take(z, ORDER.ravel(),axis=1).reshape(-1,27)
    h = np.tanh(f@a+b)
    t = np.tanh(h@c+d)
    value = (t@e + f@BASE).reshape(m,8,6).mean(axis=2)
    grad = ((((1-t*t)*e)@c.T)*(1-h*h))@a.T + BASE
    # Undo all 48 oriented stencils before averaging over the six permutations.
    grad = np.take(grad.reshape(m,-1),BACK,axis=1).reshape(m,8,6,27).mean(axis=2)
    return value-value.mean(axis=1,keepdims=True), grad-grad.mean(axis=1,keepdims=True)


def local(p,pars,eps,gate,linear=False):
    s = np.sqrt(eps**2 + (p*p).sum(axis=1)/8)
    z = p/s[:,None]
    x = p[:,MID]
    a = x*(1-x/LIMIT)
    den = a*a+(gate*s)**2
    g = a*a/den
    if linear:
        # Exactly the e=0 field. Skip evaluating hidden units with zero readout.
        q = z@LINEAR_GRAD.T
        dq = np.broadcast_to(LINEAR_GRAD,(len(p),8,27))
    else:
        q,dq = field(z,pars)
    y,free = project(x[:,None]+(s*g)[:,None]*q,x)
    q_s = (g*(2*g-1))[:,None]*q - g[:,None]*np.einsum('ijk,ik->ij',dq,z)
    dv = g[:,None,None]*dq + q_s[:,:,None]*(z/8)[:,None,:]
    # The common derivative of x is applied once in the mass constraint below.
    factor = 2*s*a*(1-2*x/LIMIT)*(gate*s)**2 / den**2
    dv[:,:,MID] += factor[:,None]*q
    count = np.maximum(free.sum(axis=1),1)
    dv *= free[:,:,None]
    shift = -dv.sum(axis=1)
    shift[:,MID] += 8.
    dv += free[:,:,None]*(shift/count[:,None])[:,None,:]
    return y,dv


def load(path, *, linear=False):
    """Return op(x) -> Lift. With linear=True only the learned readout is disabled."""
    with np.load(Path(path),allow_pickle=False) as f:
        if int(f["version"])!=1:
            raise ValueError("Unsupported cell model version")
        pars = tuple(np.array(f[k],dtype=np.float64,order="C") for k in ("a","b","c","d","e"))
        eps, gate = float(f["eps"]), float(f["gate"])
    a,b,c,d,e = pars
    assert a.shape==(27,len(b)) and c.shape==(len(b),len(d)) and e.shape==d.shape
    assert min(eps,gate)>0 and all(np.isfinite(p).all() for p in pars)
    if linear:
        pars = (*pars[:-1],np.zeros_like(e))

    def op(x):
        x = np.asarray(x,dtype=np.float64).reshape(N**3)
        if not np.isfinite(x).all() or np.min(x)<-1.e-12 or np.max(x)>LIMIT+1.e-12:
            raise ValueError("Coarse contrast must be in [0,5.5]")
        x = x.clip(0,LIMIT)
        active = (x>0)&(x<LIMIT)
        ids = np.flatnonzero(active)
        other = np.flatnonzero(~active)
        y = np.empty((2*N)**3)
        y[CHILD[other]] = x[other,None]
        grad = np.empty((len(ids),8,27))
        for start in range(0,len(ids),128):
            k = slice(start,start+128)
            u = ids[k]
            y[CHILD[u]],grad[k] = local(x[STENCIL[u]],pars,eps,gate,linear=linear)
        row = np.concatenate((np.repeat(CHILD[ids].ravel(),27),CHILD[other].ravel()))
        col = np.concatenate((np.repeat(STENCIL[ids],8,axis=0).ravel(),np.repeat(other,8)))
        val = np.concatenate((grad.ravel(),np.ones(8*len(other))))
        jac = csr_matrix((val,(row,col)),shape=(len(y),len(x)))
        jac.eliminate_zeros()
        mismatch = float(np.abs(y[CHILD].mean(axis=1)-x).max())
        if mismatch>1e-12:
            raise ArithmeticError(f"Coarse conservation failed at {mismatch:g}")
        return Lift(y.reshape((2*N,)*3),jac,mismatch)
    return op
