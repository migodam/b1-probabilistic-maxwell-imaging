"""Fixed orthogonal current projection onto skew(J.T @ B) == 0.

All arrays must already use reciprocal quadrature coordinates. Transpose is
bilinear transpose; conjugation enters only through the Hilbert projection.
No measured data are used in constructing this projector.
"""
from __future__ import annotations
import numpy as np


def skew(a):
    return 0.5 * (a - a.T)


class ReciprocityProjector:
    """Stable SVD implementation; never form (B^* B)^-1.

    Project matrix J of shape (n,s). Use a *single scalar* line search / CG
    alpha across all source columns: columnwise scaling generally breaks the
    reciprocal subspace. rcond is solely numerical rank tolerance, not a new
    reconstruction hyperparameter.
    """
    def __init__(self, B, rcond=None):
        self.B = np.asarray(B, dtype=np.complex128)
        n, s = self.B.shape
        W, sig, Vh = np.linalg.svd(self.B, full_matrices=(n < s))
        if rcond is None:
            rcond = np.finfo(float).eps * max(n, s)
        self.threshold = rcond * (sig[0] if sig.size else 0.0)
        self.rank = int(np.count_nonzero(sig > self.threshold))
        self.sigma = sig[:self.rank]
        self.W = W[:, :self.rank]
        self.Vh = Vh
        self.V = Vh.conj().T
        self.n, self.s = n, s
        self.ii, self.jj = np.triu_indices(self.rank, 1)
        if self.ii.size:
            si, sj = self.sigma[self.ii], self.sigma[self.jj]
            scale = np.maximum(si, sj)
            si, sj = si / scale, sj / scale
            denom = si*si + sj*sj
            self.pair_ii = sj*sj / denom
            self.pair_ij = si*sj / denom
            self.pair_jj = si*si / denom
        self.constraint_rank = self.rank*s - self.rank*(self.rank+1)//2

    def __call__(self, J):
        J = np.asarray(J, dtype=np.complex128)
        if J.shape != (self.n, self.s):
            raise ValueError(f'Expected {(self.n,self.s)}, got {J.shape}')
        if self.rank == 0:
            return J.copy()
        beta = self.W.T @ J @ self.V
        projected = beta.copy()
        if self.ii.size:
            a, b = beta[self.ii,self.jj], beta[self.jj,self.ii]
            projected[self.ii,self.jj] = self.pair_ii*a + self.pair_ij*b
            projected[self.jj,self.ii] = self.pair_ij*a + self.pair_jj*b
        projected[:, self.rank:] = 0.0
        return J + self.W.conj() @ (projected-beta) @ self.Vh

    def defect(self, J):
        return np.linalg.norm(skew(np.asarray(J).T @ self.B))

    def nonzero_constraint_singular_values(self):
        """Frobenius input/output norm; skew includes its factor 1/2."""
        a = np.sqrt((self.sigma[self.ii]**2+self.sigma[self.jj]**2)/2)
        b = np.repeat(self.sigma / np.sqrt(2), self.s-self.rank)
        return np.sort(np.concatenate([a,b]))[::-1]


def projected_cg(matvec, rhs, x0, project, maxiter=30, rtol=1e-8,
                 precondition=None):
    """Frobenius CG on range(project), single global scalar per iteration.

    matvec must be Hermitian positive definite on that range. A valid optional
    preconditioner is fixed Hermitian positive definite; the code sandwiches
    it with the orthogonal projector. Per-source adaptive beta/alpha is not
    valid here. Returns x and a small diagnostic dict.
    """
    x = project(x0)
    b = project(rhs)
    r = b - project(matvec(x))
    def pre(r):
        return project(r if precondition is None else precondition(r))
    z = pre(r)
    p = z.copy()
    rz = float(np.vdot(r,z).real)
    bnorm = max(np.linalg.norm(b), np.finfo(float).tiny)
    it = 0
    for it in range(1,maxiter+1):
        if np.linalg.norm(r) <= rtol*bnorm:
            it -= 1
            break
        Hp = project(matvec(p))
        curvature = float(np.vdot(p,Hp).real)
        if curvature <= 0:
            return x, {'iterations':it-1,'relative_residual':np.linalg.norm(r)/bnorm,
                       'stop':'nonpositive curvature'}
        alpha = rz / curvature
        x += alpha*p
        r -= alpha*Hp
        z = pre(r)
        rz_new = float(np.vdot(r,z).real)
        if rz <= np.finfo(float).tiny:
            break
        p = z + (rz_new/rz)*p
        rz = rz_new
    return x, {'iterations':it,'relative_residual':np.linalg.norm(r)/bnorm,
               'stop':'tolerance' if np.linalg.norm(r)<=rtol*bnorm else 'iteration budget'}
