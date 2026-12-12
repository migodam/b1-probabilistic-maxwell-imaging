"""Piecewise planar, common spectral convex reconstruction. No material labels or holdout fit."""
import numpy as np
from itertools import product
NEAR=np.array(list(product((-1,0,1),repeat=3)))
OCT=np.array(list(product((-1,1),repeat=3)))
# The plane integration rule is fixed independently of the generating raster.
POINTS=(OCT[:,None,:]/4+
        (np.array(list(product(range(6),repeat=3)))[None,:,:]+.5-3)/12).reshape(-1,3)
def fractions(normal,mean):
    # Fraction of the high phase in each octant, using a common cut-plane offset.
    val=np.round(POINTS@normal,12)
    count=len(val)*mean
    inside=int(np.clip(np.floor(count),0,len(val)-1))
    level=np.partition(val,len(val)-1-inside)[len(val)-1-inside]
    high=val>level
    match=val==level
    w=high+(count-high.sum())/match.sum()*match
    return np.clip(w.reshape(8,-1).mean(axis=1),0.,1.)
def prolong(eps16):
    """Produce all seven frequencies. Derive the reconstruction weights only from rows 0:6."""
    eps=np.asarray(eps16)
    if eps.ndim!=4 or eps.shape[0]<6:raise ValueError('Need at least six spectral entries and a 3-D grid')
    X=np.moveaxis(eps,0,-1)
    shape=X.shape[:-1]
    z=np.broadcast_to(X[...,None,:],(*shape,8,X.shape[-1])).copy()
    pad=np.pad(X,((1,1),(1,1),(1,1),(0,0)),mode='edge')
    for ix in np.ndindex(shape):
        box=pad[tuple(slice(i,i+3) for i in ix)].reshape(27,-1)
        f=box[:,:6]
        d=f-f[13]
        real=np.column_stack((d.real,d.imag))
        # Two sweeps approximate the diameter of the local spectral point cloud.
        a=int(np.argmax(np.sum(real**2,axis=1)))
        b=int(np.argmax(np.sum((real-real[a])**2,axis=1)))
        direction=real[b]-real[a]
        s=direction@direction
        if s<1e-12:continue
        u=(real-real[a])@direction/s
        t=u[13]
        if t<=1e-9 or t>=1-1e-9:continue
        dist2=np.sum((real[a]+t*direction)**2)/s
        blend=max(0.,1.-dist2/.05**2)**2
        if blend<1.e-12:continue
        normal=NEAR.T@np.clip(u,0,1)
        length=np.linalg.norm(normal)
        if length<1.e-10:continue
        weights=fractions(normal/length,t)
        pair=(1-weights[:,None])*box[a]+weights[:,None]*box[b]
        z[ix]=(1-blend)*X[ix]+blend*pair
    n,m,l=shape
    y=z.reshape(n,m,l,2,2,2,-1).transpose(6,0,3,1,4,2,5).reshape(len(eps),2*n,2*m,2*l)
    assert np.min(y.real)>=np.min(eps.real)-1e-10 and np.min(y.imag)>=np.min(eps.imag)-1e-10
    return y
def restrict(x):
    f,n,m,l=x.shape
    return x.reshape(f,n//2,2,m//2,2,l//2,2).mean(axis=(2,4,6))
if __name__=='__main__':
    d=np.zeros((5,5,5));d[2]=.41;d[3:]=1
    bg=np.full((7,5,5,5),16.+0j)
    x=bg+np.linspace(-2+1j,3+2j,7)[:,None,None,None]*d
    y=prolong(x)
    np.testing.assert_allclose(restrict(y),x,atol=1e-11)
    np.testing.assert_allclose(y[:,4],bg[:,0].repeat(2,1).repeat(2,2),atol=1e-11)
    x[6]*=1.5
    np.testing.assert_array_equal(prolong(x)[:6],y[:6])
    np.testing.assert_allclose(prolong(x)[6],1.5*y[6],atol=1e-11)
    print('Planar conservation and no holdout leakage checks passed')
