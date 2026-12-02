"""Operators for the original disk VIE and the auxiliary Helmholtz response."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import fft, linalg, sparse
from scipy.sparse.linalg import splu
from scipy.special import jv

HERE = Path(__file__).resolve().parent
PART2 = HERE / "vendor/part2"
if not PART2.is_dir():
    PART2 = HERE.parent / "va_cie_tap_20261201/part2_large_scale_engine"
PART1 = HERE / "vendor/part1"
if not PART1.is_dir():
    PART1 = PART2.parent / "part1_current_space"
ROUTE_A = HERE / "vendor/route_a"
if not ROUTE_A.is_dir():
    ROUTE_A = HERE.parent / "pcie_fft_tsom_20261202"
for path in (PART2, PART1, ROUTE_A):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import assets  # Locate the inherited sparse factor interface.
from large_helmholtz import _components


@contextmanager
def timed(counts, item):
    start = perf_counter()
    try:
        yield
    finally:
        counts[item + "_seconds"] += perf_counter() - start


def norm(x):
    return float(np.linalg.norm(np.asarray(x).ravel()))


def relative(x, denominator):
    return norm(x) / max(norm(denominator), np.finfo(float).tiny)


def adjoint_error(forward, adjoint, x, y):
    left = np.vdot(forward(x), y)
    right = np.vdot(x, adjoint(y))
    return float(abs(left - right) / max(abs(left), abs(right), 1.))


class Disk:
    def __init__(self, case, counts=None):
        self.case, self.counts = case, Counter() if counts is None else counts
        self._matrix = None

    def green(self, value, adjoint=False):
        self.counts["original_adjoint_RHS" if adjoint else "original_forward_RHS"] += value.shape[1]
        self.counts["original_green_2D_transforms"] += 2 * value.shape[1]
        with timed(self.counts, "original_green"):
            return self.case.G.apply(value, adjoint=adjoint)

    def action(self, value, m, adjoint=False):
        if adjoint:
            return value - self.green(m[:, None].conj() * value, adjoint=True)
        return value - m[:, None] * self.green(value)

    def matrix(self):
        if self._matrix is None:
            with timed(self.counts, "dense_original_setup"):
                self._matrix = self.case.G.dense_matrix()
        return self._matrix


class ExactResponse:
    """Full physical inverse used offline to test whether useful responses exist."""
    def __init__(self, disk, material):
        self.counts = disk.counts
        matrix = disk.matrix()
        with timed(self.counts, "dense_original_LU"):
            operator = np.array(-material[:, None] * matrix, order="F")
            operator[np.diag_indices_from(operator)] += 1
            self.factor = linalg.lu_factor(operator, overwrite_a=True, check_finite=False)
        self.counts["dense_original_LU_count"] += 1
        self.storage_bytes = sum(x.nbytes for x in self.factor)

    def apply(self, value, adjoint=False):
        self.counts["dense_adjoint_RHS" if adjoint else "dense_forward_RHS"] += value.shape[1]
        with timed(self.counts, "dense_original_solve"):
            return linalg.lu_solve(self.factor, value, trans=2 if adjoint else 0, check_finite=False)


class HelmholtzResponse:
    """Freeze the factor and its matching outer contrast together."""
    def __init__(self, case, material, counts, *, order=4, loss=1., local=0, device="cpu"):
        self.material = np.array(material, dtype=np.float64, copy=True).reshape(-1)
        self.material.setflags(write=False)
        self.case, self.counts, self.local = case, counts, int(local)
        self.device, self.backend = str(device), None
        k, length = float(case.k0), float(case.roi_L)
        rng = float(case.radius)
        kr = k * rng
        height, width = case.shape
        self.q = float(np.pi*rng**2*height*width/length**2*(2*jv(1, kr)/kr if kr else 1.)*k*k)
        with timed(counts, "stencil_setup"):
            self.background, self.operator = _components(case.shape, self.material, k, length, rng, order)
            if loss != 1.:
                shift = (k + 1j*loss/length)**2 - (k + 1j/length)**2
                eye = sparse.eye(self.material.size, format="csc")
                self.background = (self.background + shift*eye).tocsc()
                self.operator = (self.operator + shift*eye).tocsc()
            self.diagonal = self.operator.diagonal()
            self.offdiag = self.operator.tocsr() - sparse.diags(self.diagonal, format="csr")
        self.storage_bytes = 0
        if self.local:
            self.storage_bytes = self.offdiag.data.nbytes + self.offdiag.indices.nbytes + self.offdiag.indptr.nbytes + self.diagonal.nbytes
            return
        if self.device.startswith("cuda"):
            import torch
            from cudss_factor import CudaHelmholtz
            setup = {}
            with timed(counts, "sparse_LU"):
                self.backend = CudaHelmholtz(self.background, self.operator, torch.device(device),
                                             torch.complex128, counts, setup)
                for matrix in (self.operator, self.background):
                    counts["basis_stencil_H2D_bytes"] += (
                        matrix.data.nbytes + 4*(len(matrix.indices)+len(matrix.indptr)))
                torch.cuda.synchronize(device)
            self.storage_bytes = setup.get("cudss_memory_estimates_bytes", {}).get("permanent_device")
            return
        with timed(counts, "sparse_LU"):
            self.factor = splu(self.operator)
        counts["LU"] += 1
        counts["sparse_LU"] += 1
        low, high = self.factor.L, self.factor.U
        self.storage_bytes = sum(a.nbytes for m in (low, high) for a in (m.data, m.indices, m.indptr))
        self.storage_bytes += self.factor.perm_r.nbytes + self.factor.perm_c.nbytes

    def inverse(self, value, adjoint=False):
        if self.local:
            self.counts["local_stencil_RHS"] += value.shape[1] * self.local
            with timed(self.counts, "local_stencil"):
                # B_t = sum (I-KL)^p K has a true adjoint even if D and L do not commute.
                k = (.5 / self.diagonal)[:, None]
                x = np.zeros_like(value)
                if adjoint:
                    accum = value.copy()
                    term = value
                    for _ in range(1, self.local):
                        term = term - self.operator.conj().T @ (k.conj()*term)
                        accum += term
                    return k.conj()*accum
                for _ in range(self.local):
                    x += k*(value-self.operator @ x)
                return x
        if self.backend is not None:
            import torch
            from cudss_factor import _SOLVE
            factor = self.backend
            with timed(self.counts, "sparse_triangular"):
                self.counts["basis_triangular_H2D_bytes"] += value.nbytes
                self.counts["sparse_LU_adjoint_RHS" if adjoint else "sparse_LU_forward_RHS"] += value.shape[1]
                with torch.cuda.stream(factor.stream):
                    host = torch.as_tensor(np.ascontiguousarray(value), device=self.device, dtype=torch.complex128)
                    target, output, rhs, result = factor._dense_buffers(value.shape[1])
                    target.copy_(host.T.conj() if adjoint else host.T)
                    factor._execute(_SOLVE, result, rhs)
                    ans = output.T.conj() if adjoint else output.T
                    data = ans.resolve_conj().cpu().numpy().copy()
                self.counts["basis_triangular_D2H_bytes"] += data.nbytes
                return data
        self.counts["sparse_LU_adjoint_RHS" if adjoint else "sparse_LU_forward_RHS"] += value.shape[1]
        with timed(self.counts, "sparse_triangular"):
            return self.factor.solve(value, trans="H" if adjoint else "N")

    def apply(self, value, adjoint=False):
        d = self.q*self.material[:, None]
        if adjoint:
            return value-self.inverse(d.conj()*value, adjoint=True)
        return value-d*self.inverse(value)

    def multiply_form(self, value):
        return self.background @ self.inverse(value)

    def close(self):
        if self.backend is not None:
            self.backend.close()
            self.backend = None


def fourier(side, columns, *, start=0):
    """Deterministic radial order, in exact double precision and unitary scaling."""
    a = np.fft.fftfreq(side)*side
    y, x = np.meshgrid(a, a, indexing="ij")
    indices = np.arange(side*side)
    take = np.lexsort((indices, x.ravel()**2+y.ravel()**2))[start:start+columns]
    iy, ix = np.divmod(take, side)
    yy, xx = np.indices((side, side), dtype=np.float64)
    angle = (yy.reshape(-1, 1)*a[iy] + xx.reshape(-1, 1)*a[ix])*(2*np.pi/side)
    return np.exp(1j*angle)/side


@dataclass(frozen=True)
class Receiver:
    columns: np.ndarray
    s: np.ndarray
    visible: np.ndarray
    driven: np.ndarray

    def project(self, value):
        return value - self.visible @ (self.visible.conj().T @ value)


def receivers(case, rank, counts):
    groups, anchor = [], np.zeros_like(case.B, dtype=np.complex128)
    unique, membership = np.unique(case.mask.T, axis=0, return_inverse=True)
    for i, mask in enumerate(unique):
        cols = np.flatnonzero(membership == i)
        s = case.S[mask].astype(np.complex128, copy=False)
        y = case.Y[np.ix_(mask, cols)]
        with timed(counts, "receiver_SVD"):
            ul, sv, vr = linalg.svd(s, full_matrices=False, check_finite=False)
        counts["receiver_SVD_count"] += 1
        keep = min(rank, int(np.count_nonzero(sv > sv[0]*1e-12))) if sv.size else 0
        v = vr[:keep].conj().T
        j_d = v @ ((ul[:, :keep].conj().T @ y)/sv[:keep, None])
        anchor[:, cols] = j_d
        groups.append(Receiver(cols, s, v, j_d))
    return groups, anchor


def remove(basis, v):
    if not basis.shape[1] or not v.shape[1]:
        return v
    for _ in range(2):
        v = v-basis @ (basis.conj().T @ v)
    return v


def dominant(candidate, rank, scale, counts):
    if rank == 0 or candidate.shape[1] == 0:
        return candidate[:, :0].copy(), candidate[:0, :0].copy(), np.empty(0)
    with timed(counts, "basis_SVD"):
        left, val, right = linalg.svd(candidate, full_matrices=False, check_finite=False, lapack_driver="gesvd")
    counts["basis_SVD_count"] += 1
    keep = min(rank, int(np.count_nonzero(val > 1e-10*max(scale, val[0]))))
    return left[:, :keep], (right[:keep].conj().T/val[:keep]), val


@dataclass(frozen=True)
class Basis:
    dark: np.ndarray
    protected: int
    response: int
    fallback: int
    singular: np.ndarray
    transition: np.ndarray
    seed: np.ndarray | None

    def full(self, receiver, soft):
        return np.column_stack((self.dark, receiver.visible)) if soft else self.dark


def build_basis(receiver, bank, rank, protected, counts, *, response=None, raw=None, seed=None):
    """Retain the exact dark rank. Supplement missing innovations in frozen Fourier order."""
    with timed(counts, "receive_projection"):
        head = receiver.project(bank[:, :protected])
    counts["receiver_projection_RHS"] += protected
    safe, _, _ = dominant(head, protected, 1., counts)
    if safe.shape[1] != protected:
        raise ValueError("Frozen protected Fourier bank did not attain requested dark rank")
    if response is not None:
        if raw is None:
            raw = response(seed)
        with timed(counts, "receive_projection"):
            novel = remove(safe, receiver.project(raw))
        counts["receiver_projection_RHS"] += raw.shape[1]
        # Use the pre-response scale so zero innovation cannot promote noise to directions.
        scale = np.sqrt(seed.shape[1]) if seed is not None else 1.
        added, transition, singular = dominant(novel, rank-protected, scale, counts)
    else:
        added, transition, singular = bank[:, :0], np.empty((0, 0), complex), np.empty(0)
    u = np.column_stack((safe, added))
    missing = rank-u.shape[1]
    index = protected
    start = perf_counter()
    added_fourier = 0
    n_qr = 0
    while missing and index < bank.shape[1]:
        end = min(index + max(16, missing+8), bank.shape[1])
        candidates = remove(u, receiver.project(bank[:, index:end]))
        counts["receiver_projection_RHS"] += end-index
        batch = min(missing, candidates.shape[1])
        nxt, triangle = linalg.qr(candidates[:, :batch], mode="economic", check_finite=False)
        if np.all(np.abs(np.diag(triangle)) > 1e-10):
            nxt, _ = linalg.qr(remove(u, nxt), mode="economic", check_finite=False)
            u = np.column_stack((u, nxt))
            added_fourier += batch
            missing -= batch
        else:
            # Rare degeneracies retain the first independent Fourier columns in order.
            for c in candidates.T:
                res = remove(u, c[:, None])
                mag = norm(res)
                if mag > 1e-10:
                    u = np.column_stack((u, res/mag))
                    added_fourier += 1
                    missing -= 1
                    if not missing:
                        break
        n_qr += 1
        index = end
    counts["basis_QR_seconds"] += perf_counter()-start
    counts["basis_QR_batches"] += n_qr
    counts["basis_QR_accepted"] += added_fourier
    if missing:
        raise ValueError(f"Could not match rank {rank}. Found {u.shape[1]}")
    return Basis(u, protected, added.shape[1], added_fourier, singular, transition, seed)


class CompatibleResponse:
    def __init__(self, apply, receiver, material, beta, counts):
        self.apply_response = apply
        self.receiver = receiver
        if receiver.visible.shape[1] == 0:
            self.bv, self.chol = None, None
            return
        v = receiver.visible
        weight_inverse_sq = (1.+beta*material[:, None])**2
        self.bv = apply(weight_inverse_sq*apply(v, adjoint=True))
        h = v.conj().T @ self.bv
        with timed(counts, "receive_compatible_Cholesky"):
            self.chol = linalg.cho_factor((h+h.conj().T)*.5, check_finite=False)
        counts["receive_compatible_Cholesky_count"] += 1

    def __call__(self, rhs):
        value = self.apply_response(rhs)
        if self.chol is not None:
            value = value-self.bv @ linalg.cho_solve(self.chol, self.receiver.visible.conj().T @ value,
                                                   check_finite=False)
        return value


def readout(j, e, beta, lower, upper, previous):
    z = e+beta*j
    aa = np.sum(np.abs(z)**2, axis=1)
    bb = np.sum((z.conj()*j).real, axis=1)
    tlo, thi = lower/(1+beta*lower), upper/(1+beta*upper)
    t = np.divide(bb, aa, out=previous/(1+beta*previous), where=aa>0.)
    t = np.clip(t, tlo, thi)
    return t/(1-beta*t)
