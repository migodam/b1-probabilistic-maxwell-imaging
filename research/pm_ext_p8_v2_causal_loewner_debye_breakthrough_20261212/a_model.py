"""Frequency API and pole-group Hankel tests, e^{+i omega t}, s = i f_GHz."""
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap, svdvals

P8 = Path(__file__).resolve().parent.parent/"pm_ext_p8_causal_loewner_debye_20261212"
sys.path.insert(0, str(P8))
import a_vf as vf

def evaluate(z, method, f_ghz, pre=False):
    """Reassemble either coefficient table on a list of positive GHz frequencies."""
    f = np.atleast_1d(f_ghz)
    if np.any(f <= 0):
        raise ValueError("positive frequencies required")
    c = z[method + ("_pre_coeff" if pre else "_coeff")]
    return vf.matrices(vf.basis(1j*f, z[method+"_poles"])@c, int(z["n"]))


def gram_root(G):
    e, V = np.linalg.eigh((G+G.T)*.5)
    return V*np.sqrt(np.maximum(e, 0.))


def hankel(poles, coeff, n):
    """HSV of the strictly proper pole group. D, E, K are excluded."""
    if not len(poles):
        return np.empty(0)
    a, b = vf.state(poles)
    A = np.kron(a, np.eye(n))
    B = np.kron(b[:,None], np.eye(n))
    C = np.hstack(vf.matrices(coeff, n)*vf.state_weights(poles)[:,None,None])
    P = gram_root(lyap(A, -(B@B.T)))
    Q = gram_root(lyap(A.T, -(C.T@C)))
    return svdvals(Q.T@P)


def mode_metrics(poles, c, n, scale):
    """Pole damping, Q, largest group HSV and slope on a 25 MHz cell."""
    j = 3
    stats = []
    for i, p in enumerate(poles):
        size = 1 + int(p.imag != 0)
        cc = c[j:j+size]
        h = hankel([p],cc,n)
        M = vf.matrices(cc,n)
        r = M[0] if size==1 else M[0]+1j*M[1]
        # ||dY/df|| at the center, multiplied by one frequency increment.
        w = 1j*p.imag
        d = -1j*r/(w-p)**2
        if size==2:
            d -= 1j*r.conj()/(w-p.conjugate())**2
        stats.append(dict(i=i, start=j, size=size, center=float(p.imag),
                          damping=float(-p.real), q=float(abs(p)/(-2*p.real)),
                          first_hsv=float(h[0]), hnorm=float(h[0]/scale),
                          slope=float(.025*np.linalg.norm(d)/scale),
                          residue_norm=float(np.linalg.norm(r))))
        j += size
    assert j == len(c)
    return stats
