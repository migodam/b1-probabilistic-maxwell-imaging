"""Predeclared synthetic control, not a study object.
The incidence-plane Mie evaluator below is the independent PDNI reference,
verbatim from prepare_data.py (2026-12-06). It is never imported by fit.py.
"""
from scipy.special import spherical_jn, spherical_yn
import numpy as np
import json
from pmchwt import Surface, K
from volume import Voxel
from fit import LEGAL, DATA, load, Cost


def mie_amplitudes(radius, eps, cosines, order):
    x = K * radius
    m = np.sqrt(eps)
    n = np.arange(1, order + 1)

    def psi(z, outgoing=False):
        f = spherical_jn(n, z)
        f_prime = spherical_jn(n, z, derivative=True)
        if outgoing:
            f = f + 1j * spherical_yn(n, z)
            f_prime = f_prime + 1j * spherical_yn(n, z, derivative=True)
        return z * f, f + z * f_prime

    px, dx = psi(x)
    p, dp = psi(m * x)
    h, dh = psi(x, outgoing=True)
    a = (m * p * dx - px * dp) / (m * p * dh - h * dp)
    b = (p * dx - m * px * dp) / (p * dh - m * h * dp)
    previous = np.zeros_like(cosines)
    pi_n = np.ones_like(cosines)
    s1 = np.zeros_like(cosines, dtype=complex)
    s2 = np.zeros_like(s1)
    for ell, ae, bm in zip(n, a, b, strict=True):
        tau = ell * cosines * pi_n - (ell + 1) * previous
        weight = (2 * ell + 1) / (ell * (ell + 1))
        s1 += weight * (ae * pi_n + bm * tau)
        s2 += weight * (ae * tau + bm * pi_n)
        previous, pi_n = pi_n, ((2 * ell + 1) * cosines * pi_n - (ell + 1) * previous) / ell
    return s1, s2


def mie_far(radius, eps, center, tx, tx_pol, rx, rx_pol, order=18):
    cosine = np.clip(rx @ tx.T, -1, 1)
    s1, s2 = mie_amplitudes(radius, eps, cosine, order)
    cross = np.cross(tx[None], rx[:, None])
    norm = np.linalg.norm(cross, axis=-1)
    normal = cross / np.where(norm > 1e-10, norm, 1)[..., None]
    normal = np.where((norm > 1e-10)[..., None], normal, tx_pol[None])
    incident_parallel = np.cross(normal, tx[None])
    scattered_parallel = np.cross(normal, rx[:, None])
    shift = np.exp(1j * K * ((tx @ center)[None, :] - (rx @ center)[:, None]))
    p1 = np.einsum("rsc,sc->rs", normal, tx_pol) * np.einsum("rsc,rc->rs", normal, rx_pol)
    p2 = np.einsum("rsc,sc->rs", incident_parallel, tx_pol) * np.einsum("rsc,rc->rs", scattered_parallel, rx_pol)
    return (1j / K) * shift * (s1 * p1 + s2 * p2)


def main():
    z=load(LEGAL/'mie_test_00_free.npz')
    r,eps,c=.17,8.1+.16j,np.array([.07,-.08,.02])
    m=mie_far(r,eps,c,z['tx'],z['tx_pol'],z['rx'],z['rx_pol'])
    rel=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(b))
    checks=[]
    t=Cost()
    for L in (2,4,6,8,12):
        s=Surface(z,L)
        wave,tr,d=s.evaluate(np.r_[r,eps.real,eps.imag,c],True)
        checks.append(dict(L=L,mie_rel=rel(wave,m),**d))
    assert checks[-1]['mie_rel']<1e-12
    # Both tangent polarizations and nontrivial center phase. No symmetrization.
    reciprocal = dict(tx=z['tx'],tx_pol=z['tx_pol'],rx=-z['tx'],rx_pol=z['tx_pol'])
    s=Surface(reciprocal,12)
    w=s.evaluate(np.r_[r,eps.real,eps.imag,c],True)[0]
    reciprocal_error=rel(w,w.T)
    assert reciprocal_error<1e-12
    direct=[]
    for crop in (True,False):
        op=Voxel(z,16,r,c,crop=crop)
        direct.append(op.solve(eps,tol=1e-10)[0])
    crop_err=rel(*direct)
    assert crop_err<1e-10
    weak=1.0001+.00001j
    vw=Voxel(z,16,r,c,quadrature=8).solve(weak,tol=1e-10)[0]
    mw=mie_far(r,weak,c,z['tx'],z['tx_pol'],z['rx'],z['rx_pol'])
    assert rel(vw,mw)<.03
    output=dict(control=checks,reciprocity=reciprocal_error,crop_rel=crop_err,
                weak_contrast_fft_rel=rel(vw,mw),**t.read())
    (DATA/'control.json').write_text(json.dumps(output,indent=2)+'\n')
    print('Passed Mie, reciprocity, FFT embedding and weak-sphere checks',flush=True)


if __name__=='__main__':
    main()
