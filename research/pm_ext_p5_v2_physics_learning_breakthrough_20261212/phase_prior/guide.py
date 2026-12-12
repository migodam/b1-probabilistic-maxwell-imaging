"""Frozen eight-phase 3-D prior. NumPy plus the standard library, no global settings.

make(model_npz, kind) returns a thread-safe callable. It accepts 24**3 real
contrasts in [0, 5.5] in any C-order shape, and returns float64 with that shape.
Only make reads a file. No measurement, reference object, or forward model is used.
"""
from itertools import permutations, product
import numpy as np

_N, _UP = 24, 5.5
_POS = np.array(list(product((-1,0,1),repeat=3)),dtype=np.int32)
_ORDER = np.array([[(_POS[:,axes]*s+1) @ np.array([9,3,1])
                    for axes in permutations(range(3))]
                   for s in product((-1,1),repeat=3)],dtype=np.int32)
_BASE = .19*_POS.sum(axis=1)*(np.abs(_POS).sum(axis=1)==1)
_SLOPE = _BASE[_ORDER[:,0,:].argsort(axis=1)]
_SLOPE -= _SLOPE.mean(axis=0,keepdims=True)
_PERMUTE = _ORDER.ravel()


def _layout(single):
    # All 23³ complete block origins interlaced by parity. At the edge of
    # one parity sublattice, use its own nearest block, never the other side.
    sliding = np.lib.stride_tricks.sliding_window_view
    ids = np.arange(_N**3,dtype=np.int32).reshape((_N,)*3)
    children = sliding(ids,(2,)*3)
    if single:
        children = children[::2,::2,::2]
    children = np.ascontiguousarray(children.reshape(-1,8))
    m = 12 if single else 23
    i = np.arange(m**3,dtype=np.int32).reshape((m,)*3)
    if single:
        stencil = sliding(np.pad(i,1,mode="edge"),(3,)*3)
    else:
        pad = np.r_[0,1, np.arange(m), m-2,m-1]
        stencil = sliding(i[np.ix_(pad,pad,pad)],(5,)*3)[...,::2,::2,::2]
    stencil = np.ascontiguousarray(stencil.reshape(-1,27))
    absent = (8-np.bincount(children.ravel(),minlength=_N**3)) if not single else None
    return children,stencil,absent


def _project(v,mean):
    # Value part of cell.neural.project. Locate the affine mass interval
    # using the sixteen exact breakpoints; all means here are interior.
    total = 8.*mean
    events = np.sort(np.concatenate([v-_UP,v],axis=1),axis=1)
    mass = np.clip(v[:,None,:]-events[:,:,None],0,_UP).sum(axis=2)
    hi = np.clip((mass>total[:,None]).sum(axis=1),1,15)
    r = np.arange(len(v))
    probe = .5*(events[r,hi-1]+events[r,hi])
    tmp = v-probe[:,None]
    keep = (tmp>0)&(tmp<_UP)
    high = tmp>=_UP
    count = keep.sum(axis=1)
    level = ((v*keep).sum(axis=1)+_UP*high.sum(axis=1)-total)/np.maximum(count,1)
    level[count==0] = probe[count==0]
    y = np.clip(v-level[:,None],0,_UP)
    free = (y>2e-13)&(y<_UP-2e-13)
    flat = ~free.any(axis=1)
    if flat.any():
        a = v[flat]
        b = y[flat]<=2e-13
        direction = np.where(b,a,-np.inf)
        free[flat] = b & (a>=direction.max(axis=1,keepdims=True)-2e-13)
    count = free.sum(axis=1)
    return np.clip(y+free*((total-y.sum(axis=1))/np.maximum(count,1))[:,None],0,_UP)


def _field(z,pars):
    # Same ordering as the original signed-permutation average. Skip Jacobians.
    a,b,c,d,e = pars
    f = np.take(z,_PERMUTE,axis=1).reshape(-1,27)
    h = f@a
    h += b
    np.tanh(h,out=h)
    t = h@c
    t += d
    np.tanh(t,out=t)
    v = (t@e+f@_BASE).reshape(len(z),8,6).mean(axis=2)
    return v-v.mean(axis=1,keepdims=True)


def make(path_to_cell_model_npz,kind):
    """Use 'learned', 'linear' (zero learned readout), or 'single' (phase 000)."""
    if kind not in ("learned","linear","single"):
        raise ValueError("kind must be 'learned', 'linear' or 'single'")
    with np.load(path_to_cell_model_npz,allow_pickle=False) as f:
        if int(f["version"])!=1:
            raise ValueError("Unsupported cell model version")
        pars = tuple(np.array(f[k],dtype=np.float64,order="C") for k in ("a","b","c","d","e"))
        eps,gate = float(f["eps"]),float(f["gate"])
    a,b,c,d,e = pars
    if (a.shape!=(27,len(b)) or c.shape!=(len(b),len(d)) or e.shape!=d.shape
            or not np.isfinite([eps,gate]).all() or min(eps,gate)<=0
            or not all(np.isfinite(p).all() for p in pars)):
        raise ValueError("Malformed cell model")
    single = kind=="single"
    linear = kind=="linear"
    children,stencil,absent = _layout(single)

    def op(u):
        arg = np.asarray(u)
        if arg.size!=_N**3 or np.iscomplexobj(arg):
            raise ValueError("Expected 24**3 real contrasts")
        x = np.asarray(arg,dtype=np.float64).reshape(-1)
        if not np.isfinite(x).all() or x.min()<-1.e-12 or x.max()>_UP+1.e-12:
            raise ValueError("Contrast must be in [0,5.5]")
        x = x.clip(0,_UP)
        means = x[children].mean(axis=1)
        values = np.repeat(means[:,None],8,axis=1)
        active = np.flatnonzero((means>0)&(means<_UP))
        for i in range(0,len(active),128 if not linear else 2048):
            ids = active[i:i+(128 if not linear else 2048)]
            p = means[stencil[ids]]
            center = p[:,13]
            scale = np.sqrt(eps**2+(p*p).sum(axis=1)/8)
            z = p/scale[:,None]
            amp = center*(1-center/_UP)
            blend = amp**2/(amp**2+(gate*scale)**2)
            q = z@_SLOPE.T if linear else _field(z,pars)
            values[ids] = _project(center[:,None]+(scale*blend)[:,None]*q,center)
        if single:
            y = np.empty_like(x)
            y[children] = values
        else:
            # For each incomplete phase at this site, retain its original value.
            y = np.bincount(children.ravel(),weights=values.ravel(),minlength=x.size)
            y = np.clip((y+absent*x)/8.,0.,_UP)
        return y.reshape(arg.shape)

    return op
