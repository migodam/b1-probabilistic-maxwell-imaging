"""Open Maxwell transmission by a shared E/H trace on nested star surfaces.

Each homogeneous domain uses regular or outgoing transverse vector waves. No
Mie amplitudes enter assembly. Radii are in units of the base vacuum wavelength.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lu_factor, lu_solve
from scipy.special import sph_harm_y, spherical_jn, spherical_yn


@dataclass
class Angular:
    """Vector spherical harmonics in an orthonormal spherical frame."""

    direction: np.ndarray
    frame: np.ndarray
    ell: np.ndarray
    y: np.ndarray
    a: np.ndarray
    b: np.ndarray


def harmonics(direction, degree):
    direction = np.asarray(direction, dtype=float)
    sin_theta = np.hypot(direction[:, 0], direction[:, 1])
    theta = np.arctan2(sin_theta, direction[:, 2])
    phi = np.arctan2(direction[:, 1], direction[:, 0])
    cos_theta, cos_phi, sin_phi = np.cos(theta), np.cos(phi), np.sin(phi)
    polar = np.column_stack((cos_theta * cos_phi, cos_theta * sin_phi, -sin_theta))
    azimuth = np.column_stack((-sin_phi, cos_phi, np.zeros(len(phi))))
    ell, m = np.asarray([(n, i) for n in range(1, degree + 1) for i in range(-n, n + 1)]).T
    y, derivative = sph_harm_y(ell[None, :], m[None, :], theta[:, None], phi[:, None], diff_n=1)
    dtheta = derivative[..., 0]
    dazimuth = np.empty_like(y)
    nonpole = sin_theta > 1e-13
    dazimuth[nonpole] = 1j * m[None] * y[nonpole] / sin_theta[nonpole, None]
    dazimuth[~nonpole] = 1j * (m * (abs(m) == 1))[None] * dtheta[~nonpole] * cos_theta[~nonpole, None]
    norm = np.sqrt(ell * (ell + 1))
    a = np.stack((dtheta, dazimuth), axis=1) / norm
    b = np.stack((-a[:, 1], a[:, 0]), axis=1)
    return Angular(direction, np.stack((polar, azimuth), axis=1), ell, y, a, b)


@dataclass
class TraceGrid:
    basis: Angular
    weight: np.ndarray
    test: np.ndarray


@lru_cache(maxsize=16)
def trace_grid(degree, rule=None):
    ntheta = max(degree + 6, 16) if rule is None else rule
    z, theta_weight = leggauss(ntheta)
    nphi = 2 * ntheta + 1
    phi = 2 * np.pi * np.arange(nphi) / nphi
    z, phi = np.meshgrid(z, phi, indexing="ij")
    xy = np.sqrt(1 - z**2)
    xyz = np.stack((xy * np.cos(phi), xy * np.sin(phi), z), axis=-1).reshape(-1, 3)
    weights = np.repeat(theta_weight * (2 * np.pi / nphi), nphi)
    basis = harmonics(xyz, degree)
    vectors = np.concatenate((basis.a, basis.b), axis=-1)
    test = (vectors.conj() * weights[:, None, None]).reshape(2 * len(weights), -1).T.copy()
    return TraceGrid(basis, weights, test)


def star_modes(grid):
    """Real shape modes and their spherical tangent gradients."""
    x, y, z = grid.direction.T
    zero, one = np.zeros_like(x), np.ones_like(x)
    modes = (x*x-y*y, 3*z*z-1, 2*x*y, 2*x*z, 2*y*z,
             x**4+y**4+z**4-.6, x*(5*z*z-1), 4*x*y*z)
    grad = ((2*x, -2*y, zero), (zero, zero, 6*z), (2*y, 2*x, zero),
            (2*z, zero, 2*x), (zero, 2*z, 2*y), (4*x**3, 4*y**3, 4*z**3),
            (5*z*z-one, zero, 10*x*z), (4*y*z, 4*x*z, 4*x*y))
    grad = np.asarray(grad).transpose(2, 1, 0)
    return np.stack(modes, axis=1), np.einsum("qtd,qdp->qtp", grid.frame, grad)


@dataclass
class Surface:
    r: np.ndarray
    slope: np.ndarray


def star_surface(grid, radius, modes):
    basis, gradient = star_modes(grid.basis)
    p = len(modes)
    return Surface(radius * np.exp(basis[:, :p] @ modes), gradient[:, :, :p] @ modes)


def radial(ell, z, outgoing):
    value = spherical_jn(ell[None, :], z[:, None])
    prime = spherical_jn(ell[None, :], z[:, None], derivative=True)
    if outgoing:
        value = value + 1j * spherical_yn(ell[None, :], z[:, None])
        prime = prime + 1j * spherical_yn(ell[None, :], z[:, None], derivative=True)
    return value, prime


def traces(grid, surface, index, k, outgoing, reference, change=None):
    """Projected E/H traces of M and N, plus an optional real directional derivative."""
    basis, proj = grid.basis, grid.test
    q = k * index * surface.r
    value, prime = radial(basis.ell, q, outgoing)
    q = q[:, None]
    ell2 = (basis.ell * (basis.ell + 1))[None, :]
    norm = np.sqrt(ell2)
    z0, dz0 = radial(basis.ell, np.array([k * reference]), outgoing)
    scale = 1 / np.maximum(abs(z0[0]) + abs(dz0[0]), 1e-200)
    value, prime = value * scale, prime * scale
    # M = -z B, N = curl M / (k*index), eta_0 H = -i*index*curl(E)/(k*index).
    m = -value[:, None, :] * basis.b
    nr = norm * value / q * basis.y
    n = (prime + value / q)[:, None, :] * basis.a + surface.slope[:, :, None] * nr[:, None, :]
    modes = len(basis.ell)

    def test(block):
        return proj @ block.reshape(-1, modes)

    em, en = test(m), test(n)
    if change is None:
        top = np.concatenate((em, en), axis=1)
        bottom = -1j * index * np.concatenate((en, em), axis=1)
        return np.concatenate((top, bottom), axis=0), scale

    dr, dslope, dindex = change
    dq = k * (index * dr + surface.r * dindex)[:, None]
    second = -2 * prime / q - (1 - ell2 / q**2) * value
    dvalue_per_q = prime / q - value / q**2
    dnr = norm * basis.y * dvalue_per_q * dq
    dm = -(prime * dq)[:, None, :] * basis.b
    dn = ((second + dvalue_per_q) * dq)[:, None, :] * basis.a + (
        surface.slope[:, :, None] * dnr[:, None, :] + dslope[:, :, None] * nr[:, None, :])
    dem, den = test(dm), test(dn)
    top = np.concatenate((dem, den), axis=1)
    bottom = -1j * (index * np.concatenate((den, dem), axis=1) +
                    dindex * np.concatenate((en, em), axis=1))
    return np.concatenate((top, bottom), axis=0), scale


def incident_trace(grid, surface, centre, tx, pol, k, change=None):
    basis = grid.basis
    points = centre[None] + surface.r[:, None] * basis.direction
    phase = np.exp(1j * k * points @ tx.T)
    frame = basis.frame + surface.slope[:, :, None] * basis.direction[:, None, :]
    e, h = frame @ pol.T, frame @ np.cross(tx, pol).T
    if change is not None:
        dr, dslope, dc = change
        dpoints = dc[None] + dr[:, None] * basis.direction
        dframe = dslope[:, :, None] * basis.direction[:, None, :]
        dphase = 1j * k * dpoints @ tx.T
        e = dframe @ pol.T + e * dphase[:, None, :]
        h = dframe @ np.cross(tx, pol).T + h * dphase[:, None, :]
    fields = [grid.test @ (t * phase[:, None, :]).reshape(-1, len(tx)) for t in (e, h)]
    return -np.vstack(fields)


def far_matrix(degree, rx, pol, k, centre, scale):
    grid = harmonics(rx, degree)
    components = np.einsum("rti,ri->rt", grid.frame, pol)
    a = np.einsum("rti,rt->ri", grid.a, components)
    b = np.einsum("rti,rt->ri", grid.b, components)
    f = (-1j)**(grid.ell + 1) * scale / k
    return np.concatenate((-b*f, 1j*a*f), axis=1) * np.exp(-1j * k * (rx @ centre))[:, None]


class Transmission:
    """Couple the same tangential electric and magnetic fields at every surface."""

    def __init__(self, surfaces, epsilon, grid, k, centre, tx, tx_pol, rx, rx_pol):
        self.surfaces, self.k, self.centre = surfaces, k, np.asarray(centre)
        self.epsilon = np.asarray(epsilon, dtype=complex)
        self.index = np.sqrt(np.r_[1.+0j, self.epsilon])
        self.grid, self.tx, self.tx_pol = grid, tx, tx_pol
        self.rx = rx
        self.m = len(grid.basis.ell)
        # A column block describes one regular/outgoing family in one region.
        self.ref = [.17 / (1 + .34 * j) for j in range(len(surfaces))]
        neighbourhood = [(0, True)] + [(j, kind) for j in range(1, len(surfaces))
                                      for kind in (False, True)] + [(len(surfaces), False)]
        self.field_blocks = [(region, outgoing, self.ref[min(region, len(self.ref)-1)])
                             for region, outgoing in neighbourhood]
        self.system, self.right, scale = self.assemble()
        self.factor = lu_factor(self.system, check_finite=False)
        self.coefficients = lu_solve(self.factor, self.right, check_finite=False)
        self.receiver = far_matrix(int(grid.basis.ell[-1]), rx, rx_pol, k, self.centre, scale)
        self.response = self.receiver @ self.coefficients[:2*self.m]

    def assemble(self, change=None):
        n = len(self.surfaces)
        width = 2 * self.m
        dim = 2 * width * n
        system = np.zeros((dim, dim), dtype=complex)
        right = np.zeros((dim, len(self.tx)), dtype=complex)
        scale = None
        for i, surface in enumerate(self.surfaces):
            rows = slice(i * 2 * width, (i + 1) * 2 * width)
            for j, (region, outgoing, reference) in enumerate(self.field_blocks):
                if region not in (i, i+1):
                    continue
                cols = slice(j * width, (j+1) * width)
                delta = None
                if change is not None:
                    dindex = change[1][region-1] / (2*self.index[region]) if region else 0.
                    delta = (*change[0][i], dindex)
                values, current_scale = traces(self.grid, surface, self.index[region], self.k,
                                               outgoing, reference, delta)
                system[rows, cols] = values if region == i else -values
                if j == 0:
                    scale = current_scale
            if i == 0:
                delta = (*change[0][i], change[2]) if change is not None else None
                right[rows] = incident_trace(self.grid, surface, self.centre, self.tx,
                                             self.tx_pol, self.k, delta)
        return system, right, scale

    def tangent(self, geometry, epsilon, centre):
        ds, db, _ = self.assemble((geometry, epsilon, centre))
        dr = db - ds @ self.coefficients
        dfar = -1j * self.k * (self.rx @ centre)[:, None] * self.receiver
        delta = lu_solve(self.factor, dr, check_finite=False)
        return self.receiver @ delta[:2*self.m] + dfar @ self.coefficients[:2*self.m]

    def jacobian(self, geometry, epsilon, centre):
        """Exact analytic coefficient tangent, contracted before block solves."""
        cols = len(self.tx)
        p = centre.shape[1]
        basis, grid = self.grid.basis,self.grid
        width = 2*self.m
        all_rhs = np.zeros((len(self.system),cols,p),dtype=complex)

        def project(value):
            return (grid.test @ value.reshape(2*len(grid.weight),cols*p)).reshape(width,cols,p)

        def factor(value, coefficient):
            return np.einsum('qti,is->qts',value,coefficient,optimize=True)

        ell2 = (basis.ell*(basis.ell+1))[None]
        for i,surface in enumerate(self.surfaces):
            s = surface.slope[:,:,None]
            dr,ds = geometry[i]
            de = np.zeros((len(grid.weight),2,cols,p),dtype=complex)
            dh = de.copy()
            for j,(region,outgoing,reference) in enumerate(self.field_blocks):
                if region not in (i,i+1):
                    continue
                m,n = np.split(self.coefficients[j*width:(j+1)*width],2)
                index = self.index[region]
                dindex = epsilon[region-1]/(2*index) if region else np.zeros(p)
                q = (self.k*index*surface.r)[:,None]
                value,prime = radial(basis.ell,q[:,0],outgoing)
                z0,dz0 = radial(basis.ell,np.array([self.k*reference]),outgoing)
                scale = 1/np.maximum(abs(z0[0])+abs(dz0[0]),1e-200)
                value,prime = value*scale,prime*scale
                second = -2*prime/q-(1-ell2/q**2)*value
                zq = value/q
                dzq = prime/q-value/q**2
                radial_value = np.sqrt(ell2)*basis.y*zq
                radial_derivative = np.sqrt(ell2)*basis.y*dzq
                mfield = -value[:,None,:]*basis.b
                nfield = (prime+zq)[:,None,:]*basis.a + s*radial_value[:,None,:]
                d_mfield = -prime[:,None,:]*basis.b
                d_nfield = (second+dzq)[:,None,:]*basis.a + s*radial_derivative[:,None,:]
                dq = self.k*(index*dr+surface.r[:,None]*dindex)
                slope_e = ds[:,:,None,:]*(radial_value @ n)[:,None,:,None]
                slope_h = ds[:,:,None,:]*(radial_value @ m)[:,None,:,None]
                this_e = (factor(d_mfield,m)+factor(d_nfield,n))[...,None]*dq[:,None,None,:]+slope_e
                this_h = (factor(d_mfield,n)+factor(d_nfield,m))[...,None]*dq[:,None,None,:]+slope_h
                this_h = -1j*(index*this_h+(factor(mfield,n)+factor(nfield,m))[...,None]*dindex)
                orientation = -1 if region == i else 1
                de += orientation*this_e
                dh += orientation*this_h
            if i == 0:
                dp = centre[None]+basis.direction[:,:,None]*dr[:,None,:]
                dphase = 1j*self.k*np.einsum('qdp,sd->qsp',dp,self.tx)
                phase = np.exp(1j*self.k*(self.centre[None]+surface.r[:,None]*basis.direction) @ self.tx.T)
                t = basis.frame+surface.slope[:,:,None]*basis.direction[:,None,:]
                for block, source in ((de,self.tx_pol),(dh,np.cross(self.tx,self.tx_pol))):
                    radial_source = basis.direction @ source.T
                    block -= phase[:,None,:,None]*((t @ source.T)[...,None]*dphase[:,None,:,:]+
                                                   ds[:,:,None,:]*radial_source[:,None,:,None])
            rows = slice(i*2*width,(i+1)*2*width)
            all_rhs[rows] = np.vstack((project(de),project(dh)))
        delta = lu_solve(self.factor,all_rhs.reshape(len(self.system),cols*p),check_finite=False)
        far = (self.receiver @ delta[:width]).reshape(len(self.rx),cols,p)
        return far-1j*self.k*(self.rx @ centre)[:,None,:]*self.response[:,:,None]

    def residual(self):
        return np.linalg.norm(self.system @ self.coefficients - self.right) / np.linalg.norm(self.right)
