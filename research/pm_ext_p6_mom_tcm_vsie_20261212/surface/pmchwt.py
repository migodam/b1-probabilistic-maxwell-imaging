"""Tangential vector-harmonic Galerkin PMCHWT for one homogeneous sphere.
Time convention exp(-i omega t), lengths in wavelengths. No Lorenz-Mie
coefficient ratio enters this code. The radial Calderon blocks are exact.
"""
import numpy as np
from scipy.special import sph_harm_y, spherical_jn, spherical_yn
from scipy.spatial.transform import Rotation

K = 2 * np.pi
Q = Rotation.from_rotvec([.417, -.835, .123]).as_matrix()  # avoid polar axes


def angular(ell, m, directions, polarizations):
    """Dot products of X=n x grad_s Y / sqrt(l(l+1)), T=n x X with pol."""
    n, p = directions @ Q, polarizations @ Q
    theta, phi = np.arccos(n[:, 2]), np.arctan2(n[:, 1], n[:, 0])
    assert np.min(np.sin(theta)) > 1e-7
    _, dg = sph_harm_y(ell[:, None], m[:, None], theta, phi, diff_n=1)
    ep = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    et = np.cross(ep, n)
    sins = np.sin(theta)[None, :, None]
    X = (dg[..., :1]*ep - dg[..., 1:]*et/sins) / np.sqrt(ell*(ell+1))[:,None,None]
    T = np.cross(n, X)
    return np.stack(((X*p).sum(-1), (T*p).sum(-1)))  # pol basis, lm, wave


def projector(order, x, m):
    """Outgoing Calderon projector, regular trace, outgoing coefficient dual.

    t = (E_t, eta0 n x H); H = -i m/eta0 N for a unit TE M wave.
    """
    z = m*x
    j = spherical_jn(order, z)
    dj = j/z + spherical_jn(order, z, derivative=True)
    h = j + 1j*spherical_yn(order, z)
    dh = dj + 1j*(spherical_yn(order, z, derivative=True) + spherical_yn(order, z)/z)
    # TE and TM tangential Dirichlet & scaled Neumann traces.
    def columns(f, df):
        return np.array([[f, 1j*m*df], [df, -1j*m*f]]).transpose(0, 2, 1)
    reg, out = columns(j, dj), columns(h, dh)
    # Rows of [reg,out]^{-1} using the 2x2 determinant. Avoid a ratio
    # of Bessel traces at interior resonances.
    dual = np.stack((-reg[...,1], reg[...,0]), -1)
    dual /= (dual*out).sum(-1)[...,None]
    return out[..., :, None]*dual[...,None,:], reg, dual


class Surface:
    def __init__(self, geometry, L=8):
        self.L = L
        self.order = np.arange(1, L+1)
        self.ell = np.repeat(self.order, 2*self.order+1)
        self.m = np.concatenate([np.arange(-l,l+1) for l in self.order])
        tx, rx = geometry['tx'], geometry['rx']
        self.delta = 1j*K*(tx[None]-rx[:,None])
        phase = np.array([1., -1j])[:,None,None]
        inc = angular(self.ell,self.m,tx,geometry['tx_pol']).conj()
        far = angular(self.ell,self.m,rx,geometry['rx_pol'])
        self.inc = 4*np.pi*(1j**self.ell)[:,None]*phase*inc
        self.far = ((-1j)**(self.ell+1))[:,None]*phase.conj()*far/K
        # Precontract the m degeneracy exactly for optimization.
        self.transfer = np.stack([
            np.einsum('pir,pit->prt',self.far[:,self.ell==l],self.inc[:,self.ell==l])
            for l in self.order], axis=1)
        self.dof = 4*L*(L+2)
        self.calls = 0

    def assemble(self, r, eps):
        p0, reg0, dual0 = projector(self.order,K*r,1.)
        p1, _, _ = projector(self.order,K*r,np.sqrt(eps))
        return np.eye(2)-p0-p1, reg0, dual0, p0, p1

    def radial(self, r, eps):
        self.calls += 1
        mat, rhs, dual, *_ = self.assemble(r,eps)
        trace = np.linalg.solve(mat, rhs[...,None])[...,0]
        scattered = np.sum(dual*trace,-1)
        return np.einsum('pl,plrt->rt',scattered,self.transfer)

    def evaluate(self, params, full=False):
        r, er, ei, *center = params
        eps = er+1j*ei
        shift = np.exp(self.delta@center)
        if not full:
            return self.radial(r,eps)*shift
        # Explicit 4L(L+2) unknowns per wave, including all m. t is expressed
        # in the phase reference of the center (before incoming translation).
        mat, rhs, dual, p0, p1 = self.assemble(r,eps)
        j = self.ell-1
        rhs = rhs[:,j,:,None]*self.inc[:,:,None,:]
        t = np.linalg.solve(mat[:,j],rhs)
        outgoing = np.einsum('pli,plit->plt',dual[:,j],t)
        wave = shift * np.einsum('plr,plt->rt',self.far,outgoing)
        rel = lambda x: float(np.linalg.norm(x)/np.linalg.norm(rhs))
        checks = dict(system=rel(mat[:,j]@t-rhs),
                      exterior=rel((np.eye(2)-p0[:,j])@t-rhs), interior=rel(p1[:,j]@t),
                      projector=float(max(np.max(abs(p@p-p)) for p in (p0,p1))),
                      worst_block_cond=float(np.max(np.linalg.cond(mat))),
                      reduction=float(np.linalg.norm(self.evaluate(params)-wave)/np.linalg.norm(wave)))
        return wave, t, checks
