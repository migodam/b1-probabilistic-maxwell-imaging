"""Conservative volume transfer on the same physical box. No interpolated nodal fields."""
import functools
import numpy as np
@functools.lru_cache(None)
def overlap(n,m):
    i=np.arange(n)[None,:];j=np.arange(m)[:,None]
    W=np.maximum(np.minimum((i+1)*m,(j+1)*n)-np.maximum(i*m,j*n),0)/n
    np.testing.assert_allclose(W.sum(1),1.)
    np.testing.assert_allclose(W.sum(0),m/n)
    return W
def move(x,m):
    w=overlap(len(x),m)
    return np.einsum('ia,jb,kc,abc->ijk',w,w,w,x,optimize=True)
