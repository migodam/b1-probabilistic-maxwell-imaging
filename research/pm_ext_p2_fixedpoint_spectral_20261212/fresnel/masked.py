"""One virtual feedback per Fresnel source. No access to missing PP or TP values."""
import numpy as np
from cie3d import CIEBlock

def reference(b):
    H=b.h/b.scale
    y=b.data/b.scale
    d=.5/np.linalg.eigvalsh(H@H.conj().T)[-1]
    apply=lambda z:H.T@(b.mask*(H@z))
    adjoint=lambda z:H.conj().T@(b.mask*(H.conj()@z))
    eprime=b.e+1j*d*H.T@np.where(b.mask,y,0)
    def green(j):
        return b.g@j-1j*d*apply(j)
    def green_adjoint(j):
        return b.g.conj().T@j+1j*d*adjoint(j)
    # Preserve the physical incident field in the CIE normalization weights.
    block=CIEBlock(b.e,b.data,b.h,green,green_adjoint,b.mask,b.f)
    return block,eprime,d
