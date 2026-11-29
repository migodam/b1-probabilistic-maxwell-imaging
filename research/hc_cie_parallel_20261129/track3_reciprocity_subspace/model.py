"""Scalar reciprocal TM operator, physical audits and the common CIE readout."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import linalg as la
from scipy.fft import fftn, ifftn
from scipy.optimize import _lbfgsb
from scipy.special import hankel1, jv

from subspaces import relative_defect
from vendor.physics import Regularizer


@dataclass
class Acquisition:
    B: np.ndarray
    S: np.ndarray
    Y: np.ndarray
    mask: np.ndarray
    shape: tuple
    kdx: complex

    @classmethod
    def training(cls, path):
        with np.load(path, allow_pickle=False) as z:
            B, S, Y = (np.asarray(z[key], complex) for key in ("E", "S", "Y"))
            mask, shape = z["mask"].astype(bool), tuple(map(int, z["shape"]))
            kdx = complex(z["kdx"].item())
        if mask.shape != Y.shape or Y.shape != (S.shape[0], B.shape[1]):
            raise ValueError("Receiver, data, mask and source dimensions disagree")
        if B.shape[0] != np.prod(shape) or S.shape[1] != B.shape[0] or not np.all(mask.any(axis=0)):
            raise ValueError("Invalid physical grid or empty training source")
        if not np.isfinite(Y[mask]).all() or np.any(Y[~mask] != 0):
            raise ValueError("Training data must be finite and zero outside the training mask")
        rows = mask.any(axis=1)
        return cls(B, S[rows], Y[rows], mask[rows], shape, kdx)


class DiskPhysics:
    """Same equal-area pulse Green kernel as R8, with batched FFT propagation."""

    def __init__(self, shape, kdx, contract):
        self.shape = shape
        self.pad = tuple(1 << (2 * n - 2).bit_length() for n in shape)
        self.n = int(np.prod(shape))
        ay, ax = (np.arange(1 - n, n) for n in shape)
        y, x = np.meshgrid(ay, ax, indexing="ij")
        distance = np.hypot(y, x)
        zero = distance == 0
        a = kdx / np.sqrt(np.pi)
        kernel = 0.5j * np.pi * a * jv(1, a) * hankel1(0, kdx * np.where(zero, 1, distance))
        kernel[zero] = 0.5j * np.pi * a * hankel1(1, a) - 1
        self.kernel = np.zeros(self.pad, complex)
        self.kernel[y % self.pad[0], x % self.pad[1]] = kernel
        self.spectrum = fftn(self.kernel)
        self.spectrum_h = self.spectrum.conj()
        self.reg = Regularizer(shape, smooth=contract["smooth"], tv=contract["tv"])
        self._dense = None
        self.counts = Counter()

    @property
    def dense(self):
        if self._dense is None:
            y, x = np.indices(self.shape).reshape(2, -1)
            self._dense = self.kernel[(y[:, None] - y) % self.pad[0], (x[:, None] - x) % self.pad[1]]
        return self._dense

    def apply(self, J, adjoint=False):
        ns = J.shape[1]
        ny, nx = self.shape
        z = np.zeros((ns,) + self.pad, complex)
        z[:, :ny, :nx] = J.T.reshape(ns, ny, nx)
        H = self.spectrum_h if adjoint else self.spectrum
        freq = fftn(z, axes=(-2, -1), overwrite_x=True)
        freq *= H
        zz = ifftn(freq, axes=(-2, -1), overwrite_x=True)
        self.counts["green_adjoint" if adjoint else "green_forward"] += 1
        self.counts["green_transforms"] += 2 * ns
        return np.ascontiguousarray(zz[:, :ny, :nx]).reshape(ns, self.n).T

    def factor(self, material):
        matrix = np.empty((self.n, self.n), dtype=complex, order="F")
        np.multiply(-material[:, None], self.dense, out=matrix)
        matrix.flat[::self.n + 1] += 1
        self.counts["physical_LU"] += 1
        return la.lu_factor(matrix, overwrite_a=True, check_finite=False)

    def current(self, material, B, factor=None):
        if not np.any(material):
            return np.zeros_like(B)
        if factor is None:
            factor = self.factor(material)
        self.counts["physical_RHS"] += B.shape[1]
        return la.lu_solve(factor, material[:, None] * B, check_finite=False)

    def physical_audit(self, material, acq):
        J = self.current(material, acq.B)
        pred = acq.S @ J
        delta = np.where(acq.mask, pred - acq.Y, 0)
        train_residual = float(la.norm(delta) / la.norm(acq.Y))
        prior = self.reg.evaluate(material)[0]
        Q = acq.B + self.apply(J)
        defect = float(la.norm(J - material[:, None] * Q) / max(la.norm(J), 1e-300))
        if not np.isfinite(train_residual) or defect > 1e-8:
            raise FloatingPointError(f"Original physical solve residual {defect:.3g}")
        return 0.5 * train_residual ** 2 + prior, train_residual, defect, relative_defect(J, acq.B)


class MaterialReadout:
    """Algebraically contracted version of the archived direct LS + L-BFGS-B."""

    def __init__(self, reg, contract, n, counts):
        self.reg, self.counts = reg, counts
        self.lo, self.hi = (np.full(n, v) for v in contract["material_box"])
        self.inner_maxiter = contract["material_inner_maxiter"]
        self.factr = contract["material_inner_ftol"] / np.finfo(float).eps
        self.pgtol = contract["material_inner_gtol"]
        self.memory = 10
        self.nbd = np.full(n, 2, dtype=np.int32)

    def fit(self, objective, start):
        """Same SciPy L-BFGS-B kernel with fixed finite bounds already packed."""
        x, memory = start.copy(), self.memory
        n = x.size
        f, g = 0.0, np.zeros(n)
        wa = np.zeros((2 * memory + 5) * n + 11 * memory ** 2 + 8 * memory)
        iwa, task, ln_task, lsave, isave = [np.zeros(k, np.int32) for k in (3 * n, 2, 2, 4, 44)]
        dsave = np.zeros(29)
        nit = 0
        while True:
            _lbfgsb.setulb(memory, x, self.lo, self.hi, self.nbd, f, g, self.factr,
                           self.pgtol, wa, iwa, task, lsave, isave, dsave, 20, ln_task)
            if task[0] == 3:
                f, g = objective(x)
            elif task[0] == 1:
                nit += 1
                if nit >= self.inner_maxiter:
                    task[:] = (5, 504)
            else:
                return x, nit, task[0] == 4

    def __call__(self, J, Q, material, beta, w):
        Z = Q + beta * J
        T = beta * J
        a = np.sum(w * np.abs(Z) ** 2, axis=1)
        b = np.sum(w * (Z.conj() * T).real, axis=1)
        previous = beta * material / (1 + beta * material)
        center = np.divide(b, a, out=previous, where=a > np.finfo(float).tiny)
        c = np.sum(w * np.abs(T) ** 2, axis=1)
        constant = 0.5 * float(np.sum(c - b * center))
        r = np.clip(center, beta * self.lo / (1 + beta * self.lo), beta * self.hi / (1 + beta * self.hi))
        seed = np.clip(r / (beta * (1 - r)), self.lo, self.hi)

        def objective(m):
            denom = 1 + beta * m
            residual = beta * m / denom - center
            e = a * residual
            val, grad, _ = self.reg.evaluate(m)
            self.counts["material_evaluations"] += 1
            return constant + 0.5 * np.dot(e, residual) + val, beta * e / denom ** 2 + grad

        f_old = objective(material)[0]
        f_seed = objective(seed)[0]
        start = seed if f_seed < f_old else material
        self.counts["material_readouts"] += 1
        fitted, nit, success = self.fit(objective, start)
        self.counts["material_inner_steps"] += nit
        if not success:
            self.counts["material_inner_budget_or_stop"] += 1
        if not np.all(np.isfinite(fitted)) or objective(fitted)[0] > min(f_old, f_seed):
            self.counts["material_inner_rejected"] += 1
            return start.copy()
        return fitted


def start_material(name, acq, contract):
    n, ns = acq.B.shape
    if name == "zero":
        return np.zeros(n)
    if name == "homogeneous":
        return np.full(n, 0.75)
    if name == "born":
        jd = np.zeros_like(acq.B)
        for col in range(ns):
            row = acq.mask[:, col]
            U, sigma, Vh = la.svd(acq.S[row], full_matrices=False, check_finite=False)
            threshold = np.finfo(float).eps * max(acq.S[row].shape) * sigma[0]
            r = min(contract["initial_born_rank"], int(np.count_nonzero(sigma > threshold)))
            jd[:, col] = Vh[:r].conj().T @ ((U[:, :r].conj().T @ acq.Y[row, col]) / sigma[:r])
        w = 1.0 / np.sum(np.abs(acq.B) ** 2, axis=0)
        out = np.sum(w * (acq.B.conj() * jd).real, axis=1) / np.sum(w * np.abs(acq.B) ** 2, axis=1)
        return np.clip(out, *contract["material_box"])
    seed = {"smooth_a": 32857, "smooth_b": 72931}[name]
    noise = np.random.default_rng(seed).standard_normal(acq.shape)
    from subspaces import disk_mask
    amplitude = fftn(noise) * disk_mask(acq.shape, 2)
    smoothed = ifftn(amplitude).real
    return (0.15 + 2.35 * (smoothed - smoothed.min()) / np.ptp(smoothed)).ravel()
