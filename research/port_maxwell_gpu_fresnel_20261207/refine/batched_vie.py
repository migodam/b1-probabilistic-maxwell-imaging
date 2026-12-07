"""Independent batched GMRES with a shared dyadic FFT and a CPU FP64 audit."""
from collections import Counter
import math

import numpy as np


def host_array(xp, value):
    return np.asarray(value) if xp is np else xp.asnumpy(value)


def restarted_gmres(xp, apply, rhs, restart=24, max_steps=240, rtol=5e-6, first_restart=None):
    """Right-preconditioned solve, with independent Arnoldi bases per source.

    apply(z) is the original operator applied to P^{-1} z. Restart decisions
    use the unscaled residual in that equation. No sources are shared between
    Krylov spaces. The runner separately checks the original FP64 residual.
    """
    solution = xp.zeros_like(rhs)
    residual = rhs.copy()
    scales = xp.linalg.norm(rhs, axis=1)
    active = np.flatnonzero(host_array(xp, scales) > 0)
    matvecs = np.zeros(len(rhs), dtype=int)

    first = 0
    while first < max_steps and len(active):
        length = min(first_restart if first == 0 and first_restart else restart, max_steps-first)
        first += length
        r = residual[active]
        beta = xp.linalg.norm(r, axis=1)
        basis = xp.empty((len(active), length + 1, rhs.shape[1]), dtype=rhs.dtype)
        basis[:, 0] = r / beta[:, None]
        h = xp.zeros((len(active), length + 1, length), dtype=rhs.dtype)

        for j in range(length):
            work = apply(basis[:, j])
            prefix = basis[:, :j + 1]
            # The conjugation falls on a work vector rather than the whole basis.
            dots = xp.matmul(prefix, work.conj()[:, :, None])[:, :, 0].conj()
            work -= xp.matmul(dots[:, None, :], prefix)[:, 0]
            correction = xp.matmul(prefix, work.conj()[:, :, None])[:, :, 0].conj()
            work -= xp.matmul(correction[:, None, :], prefix)[:, 0]
            norm = xp.linalg.norm(work, axis=1)
            h[:, :j + 1, j] = dots + correction
            h[:, j + 1, j] = norm
            # Exact happy breakdown leaves the Krylov span unchanged.
            basis[:, j + 1] = work / xp.where(norm > 0, norm, 1)[:, None]

        small = host_array(xp, h).astype(np.complex128)
        beta_host = host_array(xp, beta)
        coefficients = np.empty((len(active), length), dtype=rhs.dtype)
        for jj, hj in enumerate(small):
            target = np.zeros(length + 1, dtype=np.complex128)
            target[0] = beta_host[jj]
            coefficients[jj] = np.linalg.lstsq(hj, target, rcond=None)[0]
        updates = xp.matmul(xp.asarray(coefficients)[:, None, :], basis[:, :length])[:, 0]
        solution[active] += updates
        rec = rhs[active] - apply(solution[active])
        residual[active] = rec
        matvecs[active] += length + 1
        error = host_array(xp, xp.linalg.norm(rec, axis=1) / scales[active])
        active = active[np.isfinite(error) & (error > rtol)]

    return solution, matvecs


def bicgstab_rows(xp, apply, rhs, max_steps=192, rtol=4e-6):
    """Independent BiCGSTAB recurrences sharing the batched right operator."""
    x = xp.zeros_like(rhs)
    r = rhs.copy()
    shadow = r.copy()
    res_scale = xp.maximum(xp.linalg.norm(rhs, axis=1), 1e-25)
    p = xp.zeros_like(rhs)
    v = xp.zeros_like(rhs)
    one = xp.ones(len(rhs), dtype=rhs.dtype)
    previous_rho, alpha, omega = one.copy(), one.copy(), one.copy()
    active = xp.linalg.norm(rhs, axis=1) > 0

    def inner(a,b):
        return xp.sum(a.conj()*b,axis=1)

    def divide(a,b):
        return a / xp.where(abs(b)>1e-27,b,1e-27)

    for step in range(max_steps):
        rho = inner(shadow,r)
        beta = divide(rho,previous_rho) * divide(alpha,omega)
        p = xp.where(active[:,None],r+beta[:,None]*(p-omega[:,None]*v),0)
        v = apply(p)
        alpha = divide(rho,inner(shadow,v))
        s = r - alpha[:,None]*v
        t = apply(xp.where(active[:,None],s,0))
        omega = divide(inner(t,s),inner(t,t))
        update = alpha[:,None] * p + omega[:,None] * s
        x = xp.where(active[:,None],x+update,x)
        r = xp.where(active[:,None],s-omega[:,None]*t,r)
        previous_rho = rho
        active = active & (xp.linalg.norm(r,axis=1) > rtol*res_scale)
        if (step+1)%8==0:
            true = rhs-apply(x)
            if bool(xp.all(xp.linalg.norm(true,axis=1) <= rtol*res_scale)):
                break
            # An inaccurate recursive residual needs a true residual restart.
            restart = (~active) & (xp.linalg.norm(true,axis=1) > rtol*res_scale)
            if bool(xp.any(restart)):
                active |= restart
                r = xp.where(restart[:,None],true,r)
                shadow = xp.where(restart[:,None],true,shadow)
                p = xp.where(restart[:,None],0,p)
                v = xp.where(restart[:,None],0,v)
                previous_rho = xp.where(restart,1,previous_rho)
                alpha = xp.where(restart,1,alpha)
                omega = xp.where(restart,1,omega)
    return x


class DyadicGPU:
    def __init__(self, physical, shared_plans=None):
        import cupy as cp
        from cupy.cuda import cufft
        from cupyx.scipy.fft import get_fft_plan
        from bench_dyadic import KERNEL

        self.cp, self.cufft, self.get_fft_plan = cp, cufft, get_fft_plan
        self.n, self.p = physical.n, physical.pad
        self.volume = self.p**3
        self.spectrum = cp.asarray(np.ascontiguousarray(physical.hat.transpose(3, 0, 1, 2)),
                                   dtype=cp.complex64)
        self.multiply = cp.RawKernel(KERNEL, "dyadic")
        self.multiply64 = cp.RawKernel(KERNEL.replace("complex<float>", "complex<double>"), "dyadic")
        self.physical = physical
        self.spectrum64 = None
        self.plans = {} if shared_plans is None else shared_plans
        self.calls = Counter()

    def apply(self, field, spectrum=None, adjoint=False, audit=False):
        cp, n, p = self.cp, self.n, self.p
        active = len(field)
        width = 1 << (active - 1).bit_length()
        key = (p, width, "fp64") if audit else (p, width)
        if key not in self.plans:
            dtype = cp.complex128 if audit else cp.complex64
            padded = cp.empty((width, 3, p, p, p), dtype=dtype)
            self.plans[key] = padded, self.get_fft_plan(padded, axes=(-3, -2, -1), value_type="C2C")
        padded, plan = self.plans[key]
        volume = self.volume
        if audit:
            self.calls["fp64_batches"] += 1
            self.calls["fp64_rhs_mvp"] += active
            self.calls["fp64_padded_rhs_mvp"] += width
            if self.spectrum64 is None:
                self.spectrum64 = cp.asarray(np.ascontiguousarray(self.physical.hat.transpose(3, 0, 1, 2)))
            symbol, multiply = self.spectrum64, self.multiply64
        else:
            self.calls["batches"] += 1
            self.calls["active_rhs_mvp"] += active
            self.calls["padded_rhs_mvp"] += width
            symbol, multiply = self.spectrum if spectrum is None else spectrum, self.multiply
        if spectrum is not None:
            self.calls["bulk_rhs_mvp"] += active
            self.calls["bulk_batches"] += 1
        if adjoint:
            self.calls["adjoint_rhs_mvp"] += active
        padded.fill(0)
        inside = padded[:active, :, :n, :n, :n]
        inside[...] = field.reshape(active, n, n, n, 3).transpose(0, 4, 1, 2, 3)
        plan.fft(padded, padded, self.cufft.CUFFT_FORWARD)
        tasks = width * volume
        multiply(((tasks + 255) // 256,), (256,),
                 (padded, symbol, np.int32(volume), np.int32(tasks), np.int32(adjoint)))
        plan.fft(padded, padded, self.cufft.CUFFT_INVERSE)
        out = cp.ascontiguousarray(inside.transpose(0, 2, 3, 4, 1)).reshape(active, -1)
        out *= (1/volume) if audit else np.float32(1/volume)
        return out


def peak_model_mib(n, padding, width, restart=24):
    """One FFT owner plus retained smaller plans and GMRES work arrays."""
    width_sum = 2 * width - 1
    spectrum_bytes = 48 * padding**3
    # A single in-place CUDA C2C buffer and the cuFFT work-area upper model.
    fft_bytes = 9 * 24 * width_sum * padding**3
    state_bytes = (restart + 1 + 12) * 24 * width * n**3
    return math.ceil((spectrum_bytes + fft_bytes + state_bytes) / 2**20)

