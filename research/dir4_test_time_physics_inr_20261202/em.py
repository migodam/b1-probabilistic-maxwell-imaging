"""Lossless scalar-TM volume-current equation with exact material derivatives."""
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
from scipy import fft, linalg
from scipy.special import hankel1, jv


class PhysicsError(RuntimeError):
    """A solve failed its original-equation audit."""


@dataclass
class State:
    m: np.ndarray
    j: np.ndarray
    u: np.ndarray
    y: np.ndarray
    factor: object
    residual: float


def centers(n, side=1.):
    axis = side * ((np.arange(n) + .5) / n - .5)
    return np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)


def disk_kernel(n, k, side):
    h = side / n
    idx = np.arange(1 - n, n)
    dist = h * np.hypot(idx[:, None], idx[None, :])
    ka = k * h / np.sqrt(np.pi)
    dist[n-1, n-1] = h
    kernel = .5j * np.pi * ka * jv(1, ka) * hankel1(0, k * dist)
    kernel[n-1, n-1] = .5j * np.pi * hankel1(1, ka) * ka - 1
    return kernel


def inherited_nine_point():
    path = Path(__file__).resolve().parents[2] / "va_cie_tap_20261201/part2_large_scale_engine"
    root = Path(os.environ.get("DIR4_NINE_POINT", path))
    if not (root / "volume_engine.py").is_file():
        raise FileNotFoundError(f"Could not locate inherited nine-point backend at {root}")
    sys.path.insert(0, str(root))
    from volume_engine import VolumeEngine
    return VolumeEngine


class Wave:
    def __init__(self, problem, backend="auto", *, deadline=None, rtol=1e-9):
        self.n = int(problem["n"])
        self.shape = (self.n, self.n)
        self.size = self.n**2
        self.chi_max = float(problem["chi_max"])
        self.k, self.side = float(problem["k"]), float(problem["side"])
        self.noise_relative = float(problem["noise_relative"])
        self.b = np.ascontiguousarray(problem["b"], dtype=np.complex128)
        self.s = np.ascontiguousarray(problem["s"], dtype=np.complex128)
        self.mask = np.ascontiguousarray(problem["train_mask"], dtype=bool)
        self.goal = np.ascontiguousarray(problem["y_train"], dtype=np.complex128)
        self.kernel = np.asarray(problem["kernel"], dtype=np.complex128)
        if self.b.shape != (self.size, self.mask.shape[0]) or self.goal.shape != self.mask.shape:
            raise ValueError("Invalid registered incident or training port shape")
        if self.s.shape not in ((self.mask.shape[1], self.size), (*self.mask.shape, self.size)):
            raise ValueError("Invalid registered receiver shape")
        if self.kernel.shape != (2*self.n-1, 2*self.n-1):
            raise ValueError("Wrong centered Green kernel shape")
        if not self.mask.any() or np.any(self.goal[~self.mask] != 0):
            raise ValueError("Fitting input must expose exclusively legal training ports")
        self.y2 = float(np.vdot(self.goal, self.goal).real)
        if not np.isfinite(self.y2) or self.y2 <= 0:
            raise ValueError("Training field energy must be positive and finite")
        if backend not in ("auto", "dense", "fft", "dense_cuda", "nine_cpu", "nine_cuda"):
            raise ValueError(f"Unsupported backend {backend}")
        self.backend = backend
        self.device = "cuda" if backend.endswith("cuda") else "cpu"
        self.deadline, self.rtol = deadline, rtol
        self.counts = Counter()
        self.errors = []
        self.dense_green = self.dense_device = self.nine = None
        self.pad = fft.next_fast_len(2*self.n-1)
        lag = np.arange(1-self.n, self.n) % self.pad
        self.wrapped = np.zeros((self.pad, self.pad), dtype=np.complex128)
        self.wrapped[np.ix_(lag, lag)] = self.kernel
        self.spectrum = fft.fft2(self.wrapped)
        self.active_tx = np.any(self.mask, axis=1)
        if self.s.ndim == 2:
            self.s_h = self.s.conj().T.copy()
            by_source = self.mask.astype(np.float64) @ np.square(np.abs(self.s))
        else:
            self.s_h = self.s.conj()
            by_source = np.einsum("tr,trp->tp", self.mask, np.square(np.abs(self.s)))
        self.receiver_energy = by_source.T
        self.born_diag = np.sum(self.receiver_energy * np.abs(self.b)**2, axis=1) / self.y2

    def green(self, values, adjoint=False):
        self.counts["green"] += 1
        self.counts["green_rhs"] += 1 if values.ndim == 1 else values.shape[1]
        cells = values.T.reshape(-1, self.n, self.n)
        spec = self.spectrum.conj() if adjoint else self.spectrum
        out = fft.ifft2(fft.fft2(cells, s=(self.pad, self.pad)) * spec)
        out = out[..., :self.n, :self.n].reshape(-1, self.size).T
        return out[:, 0] if values.ndim == 1 else out

    def ports(self, current):
        if self.s.ndim == 2:
            return (self.s @ current).T
        return np.einsum("trp,pt->tr", self.s, current, optimize=False)

    def ports_adjoint(self, cotangent):
        if self.s.ndim == 2:
            return self.s_h @ cotangent.T
        return np.einsum("trp,tr->pt", self.s_h, cotangent, optimize=False)

    def _dense(self, active):
        if active is None and self.dense_green is not None:
            return self.dense_green
        cells = np.arange(self.size) if active is None else active
        x, y = cells // self.n, cells % self.n
        values = self.kernel[x[:, None]-x[None, :]+self.n-1, y[:, None]-y[None, :]+self.n-1]
        if active is None:
            self.dense_green = values
        return values

    def _factor(self, m, method):
        active = np.flatnonzero(m)
        if active.size == 0:
            return ("air",)
        if method == "auto":
            method = "dense" if self.n <= 36 or active.size <= 700 else "fft"
        if method == "fft":
            return ("fft",)
        if method.startswith("nine"):
            if self.nine is None:
                self.nine = inherited_nine_point()
            engine = self.nine(self.wrapped, self.shape, m, k=self.k, side_length=self.side,
                               radius=self.side/(self.n*np.sqrt(np.pi)), device=self.device,
                               backend="cudss" if self.device == "cuda" else "scipy",
                               reduce_to_support=True)
            self.counts["nine_factor"] += 1
            return (method, engine)
        if method == "dense_cuda":
            import torch
            if self.dense_device is None:
                self.dense_device = torch.as_tensor(self._dense(None), device=self.device)
            matrix = -torch.as_tensor(m, device=self.device)[:, None] * self.dense_device
            matrix.diagonal().add_(1)
            lu, pivot, info = torch.linalg.lu_factor_ex(matrix)
            if int(info) != 0:
                raise PhysicsError(f"CUDA LU info {int(info)}")
            self.counts["dense_cuda_factor"] += 1
            return (method, lu, pivot)
        full = active.size == self.size
        green = self._dense(None if full else active)
        a = np.array(-m[active, None]*green, order="F")
        a.flat[::active.size+1] += 1
        with warnings.catch_warnings():
            warnings.simplefilter("error", linalg.LinAlgWarning)
            try:
                lu = linalg.lu_factor(a, overwrite_a=True, check_finite=False)
            except linalg.LinAlgWarning as error:
                raise PhysicsError(str(error)) from error
        self.counts["dense_cpu_factor"] += 1
        outside = None if full else np.flatnonzero(m == 0)
        return ("dense", active, outside, lu)

    def _original(self, m, x, adjoint):
        if adjoint:
            return x - self.green(m[:, None] * x, adjoint=True)
        return x - m[:, None] * self.green(x)

    def _bicgstab(self, m, rhs, adjoint):
        stopping = self.rtol * .15 * np.linalg.norm(rhs, axis=0)
        tiny = np.finfo(np.float64).tiny
        main = (1 - m * self.kernel[self.n-1, self.n-1])[:, None]
        if adjoint:
            main = main.conj()

        def dot(a, b):
            return (a.conj()*b).sum(axis=0)

        x = np.zeros_like(rhs)
        for _ in range(2):
            r = rhs - self._original(m, x, adjoint)
            reference = r.copy()
            p = np.zeros_like(r)
            v = np.zeros_like(r)
            rho_old = alpha = omega = np.ones(rhs.shape[1], dtype=rhs.dtype)
            for _ in range(48):
                active = np.linalg.norm(r, axis=0) > stopping
                if not active.any():
                    return x
                if self.deadline is not None and perf_counter() >= self.deadline:
                    raise PhysicsError("wall deadline during original FFT solve")
                rho = dot(reference, r)
                valid = active & (np.abs(rho) > tiny) & (np.abs(rho_old*omega) > tiny)
                if not valid.any():
                    break
                beta = np.divide(rho*alpha, rho_old*omega, out=np.zeros_like(rho), where=valid)
                p = np.where(valid, r + beta * (p - omega*v), 0.)
                phat = p / main
                v = self._original(m, phat, adjoint)
                denom = dot(reference, v)
                valid &= np.abs(denom) > tiny
                alpha = np.divide(rho, denom, out=np.zeros_like(rho), where=valid)
                slip = np.where(valid, r - alpha*v, 0.)
                shat = slip / main
                t = self._original(m, shat, adjoint)
                squared = np.square(np.abs(t)).sum(axis=0)
                omega = np.divide(dot(t, slip), squared, out=np.zeros_like(rho), where=valid & (squared > tiny))
                x += alpha * phat + omega * shat
                r = np.where(valid, slip - omega*t, r)
                rho_old = rho
                self.counts["fft_bicgstab_iterations"] += 1
        return x

    def _solve(self, m, rhs, factor, adjoint=False):
        method = factor[0]
        if method == "air":
            return rhs, 0.
        nonzero = np.any(rhs != 0, axis=0)
        if not nonzero.any():
            return rhs.copy(), 0.
        all_nonzero = nonzero.all()
        subset = rhs if all_nonzero else rhs[:, nonzero]
        self.counts["adjoint_rhs" if adjoint else "forward_rhs"] += subset.shape[1]
        if method == "dense":
            _, active, outside, lu = factor
            if outside is None:
                solved = linalg.lu_solve(lu, subset, trans=2 if adjoint else 0, check_finite=False)
            else:
                exterior = np.zeros_like(subset)
                exterior[outside] = subset[outside]
                target = subset[active]
                if not adjoint and np.any(exterior):
                    target += m[active, None]*self.green(exterior)[active]
                solved = exterior
                solved[active] = linalg.lu_solve(lu, target, trans=2 if adjoint else 0, check_finite=False)
                if adjoint:
                    solved[outside] += self.green(m[:, None]*solved, adjoint=True)[outside]
        elif method == "fft":
            solved = self._bicgstab(m, subset, adjoint)
        elif method == "dense_cuda":
            import torch
            _, lu, pivot = factor
            tensor = torch.as_tensor(subset, device=self.device)
            solved = torch.linalg.lu_solve(lu, pivot, tensor, adjoint=adjoint).cpu().numpy()
        else:
            _, engine = factor
            result = engine.solve(subset, adjoint=adjoint, rtol=self.rtol*.35, maxiter=128,
                                  restart=64, deadline=self.deadline)
            self.counts["nine_iterations_sum"] += int(result.source_iterations.sum())
            self.counts["nine_calls"] += 1
            self.counts.update({f"nine_{key}": value for key, value in result.ledger["counts"].items()})
            solved = result.solution.detach().cpu().numpy()
        err = np.linalg.norm(self._original(m, solved, adjoint) - subset, axis=0)
        err /= np.linalg.norm(subset, axis=0)
        maxerr = float(err.max())
        if not np.isfinite(maxerr) or maxerr > self.rtol:
            kind = "adjoint" if adjoint else "forward"
            raise PhysicsError(f"{method} original {kind} residual {maxerr:.3g}")
        if not all_nonzero:
            full = np.zeros_like(rhs)
            full[:, nonzero] = solved
            solved = full
        return solved, maxerr

    def solve(self, material):
        self.counts["state"] += 1
        m = np.asarray(material, dtype=np.float64).reshape(-1).copy()
        if m.size != self.size or np.any(~np.isfinite(m)) or m.min() < -1e-12 or m.max() > self.chi_max+1e-12:
            raise PhysicsError("Material lies outside the declared real box")
        m = m.clip(0, self.chi_max)
        rhs = m[:, None]*self.b
        try:
            factor = self._factor(m, self.backend)
            j, err = self._solve(m, rhs, factor)
        except PhysicsError as error:
            self.errors.append(str(error))
            if self.backend not in ("auto", "fft", "nine_cuda") or (self.deadline and perf_counter() >= self.deadline):
                raise
            self.counts["dense_forward_recovery"] += 1
            recovery = "dense_cuda" if self.backend == "nine_cuda" else "dense"
            factor = self._factor(m, recovery)
            j, err = self._solve(m, rhs, factor)
        return State(m, j, self.b + self.green(j), self.ports(j), factor, err)

    def _directional_solve(self, state, rhs, adjoint=False):
        try:
            result, _ = self._solve(state.m, rhs, state.factor, adjoint)
        except PhysicsError as error:
            self.errors.append(str(error))
            failed_method = state.factor[0]
            if failed_method not in ("fft", "nine_cuda") or (self.deadline and perf_counter() >= self.deadline):
                raise
            self.counts["dense_directional_recovery"] += 1
            recovery = "dense_cuda" if failed_method == "nine_cuda" else "dense"
            state.factor = self._factor(state.m, recovery)
            result, _ = self._solve(state.m, rhs, state.factor, adjoint)
        return result

    def jvp(self, state, dm):
        self.counts["tangent"] += 1
        rhs = state.u * np.asarray(dm).reshape(-1, 1)
        rhs[:, ~self.active_tx] = 0.
        return np.where(self.mask, self.ports(self._directional_solve(state, rhs)), 0.)

    def vjp(self, state, cotangent):
        self.counts["adjoint"] += 1
        rhs = self.ports_adjoint(np.where(self.mask, cotangent, 0.))
        dual = self._directional_solve(state, rhs, adjoint=True)
        return np.sum((dual.conj()*state.u).real, axis=1)

    def loss(self, state):
        residual = np.where(self.mask, state.y-self.goal, 0.)
        return .5 * float(np.vdot(residual, residual).real) / self.y2

    def grad(self, state):
        return self.vjp(state, (state.y-self.goal) / self.y2)
