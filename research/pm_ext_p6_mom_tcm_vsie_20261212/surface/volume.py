"""Three-component FFT-VIE. Reuse of the 2026-12-06 PDNI operators.py
Kernel3, dyadic, cube_self and plane-wave matrices. Only the portions used
for this test are included. Single e^{-i wt} convention. Host is air.
"""
from functools import lru_cache
import numpy as np
from scipy.fft import fftn, ifftn, next_fast_len
from scipy.sparse.linalg import LinearOperator, gmres
from pmchwt import K

SIDE3 = 0.8
def dyadic(offset, k):
    """SRAP free-space dyadic with an explicit frequency."""
    radius = np.linalg.norm(offset, axis=-1)
    unit = offset / radius[..., None]
    outward = unit[..., :, None] * unit[..., None, :]
    return (np.exp(1j * k * radius) / (4 * np.pi * radius))[..., None, None] * (
        k**2 * (np.eye(3) - outward)
        + (1j * k / radius - 1 / radius**2)[..., None, None] * (np.eye(3) - 3 * outward)
    )


def cube_self(h, k):
    """Cube self term by its exact dyadic trace and scalar Duffy quadrature."""
    u, w = np.polynomial.legendre.leggauss(16)
    u, v, w_coord = np.meshgrid((1 + u) / 2, (1 + u) / 2, (1 + u) / 2, indexing="ij")
    weights = np.einsum("i,j,k->ijk", w, w, w) / 8
    radius = (h / 2) * u * np.sqrt(1 + v**2 + w_coord**2)
    integral = 24 * (h / 2)**3 * np.sum(weights * u**2 * np.exp(1j * k * radius) / (4 * np.pi * radius))
    return (2 * k**2 * integral - 1) / 3


class Kernel3:
    def __init__(self, n, side=SIDE3, k=K, chart="integrated"):
        self.n, self.side, self.k = n, side, k
        self.h = side / n
        offsets = np.arange(1 - n, n)
        centers = (np.arange(n) + 0.5 - n / 2) * self.h
        self.points = np.stack(np.meshgrid(centers, centers, centers, indexing="ij"), -1).reshape(-1, 3)
        offsets_xyz = np.stack(np.meshgrid(offsets, offsets, offsets, indexing="ij"), -1)
        off = np.any(offsets_xyz != 0, axis=-1)
        kernel = np.zeros(off.shape + (3, 3), dtype=complex)
        locations = self.h * offsets_xyz[off]
        kernel[off] = self.h**3 * dyadic(locations, k)
        if chart == "integrated":
            near = off & (np.max(abs(offsets_xyz), axis=-1) <= 2)
            xyz = self.h * offsets_xyz[near]
            u, w = np.polynomial.legendre.leggauss(4)
            points = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)
            weights = np.einsum("i,j,k->ijk", w, w, w).ravel() / 8
            kernel[near] = self.h**3 * np.einsum(
                "q,xqij->xij", weights, dyadic(xyz[:, None] - 0.5 * self.h * points, k)
            )
            self.self_term = cube_self(self.h, k)
        else:
            self.self_term = -1 / 3 + 1j * k**3 * self.h**3 / (6 * np.pi)
        kernel[~off] = self.self_term * np.eye(3)
        self.pad = next_fast_len(2 * n - 1)
        ix = offsets % self.pad
        shape = (self.pad,) * 3 + (6,)
        stencil = np.zeros(shape, dtype=complex)
        r, c = np.triu_indices(3)
        stencil[np.ix_(ix, ix, ix)] = kernel[..., r, c]
        self.hat = fftn(stencil, axes=(0, 1, 2))
        self.hat_h = self.hat.conj()

    def apply(self, field, adjoint=False):
        n = self.n
        axes = (0, 1, 2)
        field = field.reshape(n, n, n, 3, -1)
        x = fftn(field, s=(self.pad,) * 3, axes=axes)
        c = self.hat_h if adjoint else self.hat
        c = c[..., None]
        y = np.empty_like(x)
        y[..., 0, :] = c[..., 0, :] * x[..., 0, :] + c[..., 1, :] * x[..., 1, :] + c[..., 2, :] * x[..., 2, :]
        y[..., 1, :] = c[..., 1, :] * x[..., 0, :] + c[..., 3, :] * x[..., 1, :] + c[..., 4, :] * x[..., 2, :]
        y[..., 2, :] = c[..., 2, :] * x[..., 0, :] + c[..., 4, :] * x[..., 1, :] + c[..., 5, :] * x[..., 2, :]
        return ifftn(y, axes=axes)[:n, :n, :n].reshape(n**3 * 3, -1)


def incident(kernel, dirs, polar):
    plane = np.exp(1j * kernel.k * (kernel.points @ dirs.T))
    return (plane[:, None, :] * polar.T).reshape(3 * len(plane), -1)


def far_receiver(kernel, dirs, polar):
    phase = np.exp(-1j * kernel.k * (dirs @ kernel.points.T))
    cell = np.prod(np.sinc(kernel.k * kernel.h * dirs / (2 * np.pi)), axis=1)
    scale = kernel.k**2 / (4 * np.pi) * kernel.h**3 * cell
    return ((phase * scale[:, None])[..., None] * polar[:, None, :]).reshape(len(dirs), -1)


def bins(n=16):
    """Distinct occupancy plateaus; take their midpoint for continuous scoring."""
    h = SIDE3/n
    points = 2*np.arange(n)+1-n
    squares = sum(ax**2 for ax in np.meshgrid(points,points,points,indexing='ij'))
    edges = np.sqrt(np.unique(squares))*h/2
    edges = np.r_[.08,edges[(edges>.08)&(edges<.259)],.259]
    return .5*(edges[1:]+edges[:-1])


def occupancy(n, r, center, quadrature=1):
    h = SIDE3/n
    axis = (np.arange(n)+.5-n/2)*h
    xyz = np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
    q = xyz-center
    fill = (np.linalg.norm(q,axis=1)<=r).astype(float)
    if quadrature>1:
        boundary = np.abs(np.linalg.norm(q,axis=1)-r)<=h*np.sqrt(3)/2
        a = (np.arange(quadrature)+.5)/quadrature-.5
        u = h*np.stack(np.meshgrid(a,a,a,indexing='ij'),-1).reshape(-1,3)
        fill[boundary] = (np.linalg.norm(q[boundary,None,:]+u[None,:,:],axis=2)<=r).mean(axis=1)
    return fill.reshape((n,n,n))


class Voxel:
    """Cut only cells proven zero by the mask; the same infinite-space
    Toeplitz submatrix is applied to active cells with smaller FFTs."""
    def __init__(self, geometry, n, r, center=np.zeros(3), quadrature=1, crop=True):
        self.h = h = SIDE3/n
        self.n = n
        self.delta = 1j*K*(geometry['tx'][None]-geometry['rx'][:,None])
        occ = occupancy(n,r,center,quadrature)
        lo, hi = np.array([f(np.argwhere(occ>0),axis=0) for f in (np.min,np.max)])
        nc = int(max(hi-lo+1)) if crop else n
        if not crop:
            lo = np.zeros(3,dtype=int)
        lo = np.minimum(lo,n-nc)
        shift = (lo+(nc-n)*.5)*h
        self.crop, self.shift = nc, shift
        cut = occ[tuple(slice(x,x+nc) for x in lo)].ravel()
        self.mask = np.repeat(cut>0,3)
        self.dof = int(self.mask.sum())
        self.fill = np.repeat(cut[cut>0],3)
        self.kernel = kernel = Kernel3(nc, h*nc)
        self.src = incident(kernel,geometry['tx'],geometry['tx_pol'])[self.mask]
        self.recv = far_receiver(kernel,geometry['rx'],geometry['rx_pol'])[:,self.mask]
        self.count = 0

    def green(self, J):
        self.count += J.shape[1]
        full = np.zeros((len(self.mask),J.shape[1]),complex)
        full[self.mask] = J
        return self.kernel.apply(full)[self.mask]

    def solve(self, eps, center_shift=np.zeros(3), tol=1e-8):
        chi = (eps-1)*self.fill
        rhs = self.src*chi[:,None]
        def mv(v):
            return v-chi*self.green(v[:,None])[:,0]
        mat = LinearOperator((self.dof,self.dof), matvec=mv, dtype=complex)
        diagonal = 1-chi*self.kernel.self_term
        pre = LinearOperator(mat.shape, matvec=lambda v:v/diagonal,dtype=complex)
        state = np.empty_like(rhs)
        for i,b in enumerate(rhs.T):
            state[:,i],status = gmres(mat,b,M=pre,rtol=tol/2,atol=0,restart=90,maxiter=10)
            if status != 0:
                raise RuntimeError(f'GMRES failed after {status} cycles on wave {i}')
        residual = state - chi[:,None]*self.green(state) - rhs
        err = np.max(np.linalg.norm(residual,axis=0)/np.linalg.norm(rhs,axis=0))
        assert err<tol, err
        phase = np.exp(self.delta@(self.shift+center_shift))
        return phase*(self.recv @ state), float(err)


class Family:
    """One common centered staircase mask, all complex contrasts by shifted
    global Arnoldi on the original FFT. The basis is retained for the original equation audit.
    """
    def __init__(self,geometry,r,n=16,order=100):
        op = Voxel(geometry,n,r)
        assert np.max(abs(op.shift)) < 1e-12 and np.all(op.fill==1.)
        self.delta = op.delta
        self.r = r
        f = op.src
        V = np.zeros((order+1, f.size),complex)
        H = np.zeros((order+1,order),complex)
        B = np.zeros((op.recv.shape[0], f.shape[1], order),complex)
        self.beta = np.linalg.norm(f)
        V[0] = f.ravel()/self.beta
        for j in range(order):
            vj = V[j].reshape(f.shape)
            B[...,j] = op.recv @ vj
            w = op.green(vj).ravel()
            W = V[:j+1]
            for _ in range(2):
                coeff = (W @ w.conj()).conj()
                w -= coeff @ W
                H[:j+1,j] += coeff
            H[j+1,j] = np.linalg.norm(w)
            if H[j+1,j].real < 5e-14:
                break
            V[j+1] = w/H[j+1,j]
        self.order, self.dof = j+1, op.dof
        self.H = H[:j+1,:j+1]
        self.B = B[...,:j+1]
        self.end = H[j+1,j]
        self.rhs = np.zeros(j+1,complex)
        self.rhs[0] = self.beta
        self.index = np.diag_indices(j+1)
        self.calls = 0
        self.total_fft = op.count
        self._V = V[:j+1]
        self.op = op

    def transfer(self, eps):
        self.calls += 1
        mat = -self.H
        mat[self.index] += 1/(eps-1)
        x = np.linalg.solve(mat,self.rhs)
        return self.B@x, float(abs(self.end*x[-1])/self.beta)

    def evaluate(self, params):
        r, er, ei, *center = params
        assert abs(self.r-r) < 1e-12
        wave, _ = self.transfer(er+1j*ei)
        return wave*np.exp(self.delta@center)

    def audit(self, params):
        r, er, ei, *center = params
        chi = er + 1j*ei - 1
        mat = -self.H
        mat[self.index] += 1/chi
        x = np.linalg.solve(mat,self.rhs)
        op = self.op
        j = (x@self._V).reshape(op.src.shape)
        rhs = chi*op.src
        residual = j - chi*op.green(j) - rhs
        err = np.max(np.linalg.norm(residual,axis=0)/np.linalg.norm(rhs,axis=0))
        phase = np.exp(self.delta@center)
        return phase*(op.recv@j), float(err)
