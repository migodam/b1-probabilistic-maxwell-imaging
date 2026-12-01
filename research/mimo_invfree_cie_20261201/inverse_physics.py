"""Coarse scalar TM CIE current equilibrium for the reciprocal point-port model."""

from collections import Counter

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.linalg import lu_factor, lu_solve
from scipy.special import hankel1, jv


def point_green(receivers, sources, k):
    """Outgoing e^(-iωt) 2-D Green between distinct points."""
    delta = np.asarray(receivers)[:, None, :] - np.asarray(sources)[None, :, :]
    return 0.25j * hankel1(0, k * np.linalg.norm(delta, axis=2))


class CurrentOperator:
    """Exact-state CIE using self absorption and a finite-domain Green FFT.

    J = τ [G_IO + G_off J], with τ = k² h² χ / (1 - k² h² χ G_self).
    The adjoint material pullback is evaluated by reciprocity, using the
    resulting total fields for the same fully addressed ports.
    """

    def __init__(self, side, width, k, positions, rtol=2e-8, max_fft_iterations=24):
        self.side = side
        self.n = side**2
        self.width = width
        self.k = k
        self.rtol = rtol
        self.max_fft_iterations = max_fft_iterations
        self.count = Counter()
        h = width / side
        self.coeff = (k * h)**2
        radius = h / np.sqrt(np.pi)
        grid = np.arange(side)
        ay, ax = np.meshgrid(grid, grid, indexing="ij")
        centers = (np.column_stack([ax.ravel(), ay.ravel()]) + 0.5) * h - width / 2
        self.centers = centers
        self.illumination = point_green(centers, positions, k)
        offset = np.arange(1 - side, side)
        oy, ox = np.meshgrid(offset, offset, indexing="ij")
        distance = h * np.hypot(oy, ox)
        distance[side - 1, side - 1] = h
        # Integrated disk-pulse kernel from R8 paper_2d_forward divided by k²h².
        kernel = 0.5j * np.pi * k * radius * jv(1, k * radius) * hankel1(0, k * distance)
        self.diagonal = (0.5j * np.pi * k * radius * hankel1(1, k * radius) - 1) / self.coeff
        self.kernel = kernel / self.coeff
        self.kernel[side - 1, side - 1] = 0
        self.pad = next_fast_len(2 * side - 1)
        embedded = np.zeros((self.pad, self.pad), complex)
        embedded[oy % self.pad, ox % self.pad] = self.kernel
        self.spectrum = fft2(embedded)
        self.count["setup_fft"] += 1
        self.dense = None
        self.fft_cooldown = 0
        self.warm = None
        self.last_x = None
        self.last_state = None
        self.max_relative_residual = 0.0
        self.last_residual = 0.0

    def off_apply(self, values):
        side = self.side
        batch = np.ascontiguousarray(values.T).reshape(-1, side, side)
        transformed = fft2(batch, s=(self.pad, self.pad), axes=(-2, -1))
        propagated = ifft2(transformed * self.spectrum, axes=(-2, -1))
        self.count["fft_green_actions"] += 1
        self.count["fft_green_complex_rhs"] += len(batch)
        return propagated[:, :side, :side].reshape(-1, side**2).T.copy()

    def fft_solve(self, tau, rhs):
        """Independent BiCGSTAB recurrences batched over source columns."""
        def apply(vec):
            return vec - tau[:, None] * self.off_apply(vec)

        x = np.zeros_like(rhs) if self.warm is None else self.warm.copy()
        if self.warm is None:
            residual = rhs.copy()
        else:
            residual = rhs - apply(x)
        shadow = residual.copy()
        source_norm = np.maximum(np.linalg.norm(rhs, axis=0), 1e-300)
        relative = np.linalg.norm(residual, axis=0) / source_norm
        active = relative > self.rtol
        direction = np.zeros_like(x)
        image = np.zeros_like(x)
        rho = np.ones(x.shape[1], complex)
        alpha = np.ones_like(rho)
        omega = np.ones_like(rho)

        for _ in range(self.max_fft_iterations):
            if not np.any(active):
                return x
            self.count["bicgstab_batch_iterations"] += 1
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                new_rho = np.sum(shadow.conj() * residual, axis=0)
                beta = np.divide(new_rho * alpha, rho * omega, out=np.zeros_like(rho), where=active)
                direction = residual + beta * (direction - omega * image)
                direction[:, ~active] = 0
                image = apply(direction)
                alpha = np.divide(new_rho, np.sum(shadow.conj() * image, axis=0),
                                  out=np.zeros_like(rho), where=active)
                gap = residual - image * alpha
                x += direction * alpha
                active &= np.linalg.norm(gap, axis=0) / source_norm > self.rtol / 2
                if not np.any(active):
                    return x if np.all(np.isfinite(x)) else None
                gap[:, ~active] = 0
                correction = apply(gap)
                omega = np.divide(np.sum(correction.conj() * gap, axis=0),
                                  np.sum(abs(correction)**2, axis=0),
                                  out=np.zeros_like(rho), where=active)
                x += gap * omega
                residual = gap - correction * omega
                rho = new_rho
                active &= np.linalg.norm(residual, axis=0) / source_norm > self.rtol / 2
                if not np.all(np.isfinite(x)):
                    return None
        return x if not np.any(active) else None

    def direct_solve(self, tau, rhs):
        """Same discrete CIE solved on its nonzero material support."""
        if self.dense is None:
            axis = np.arange(self.side)
            ay, ax = np.meshgrid(axis, axis, indexing="ij")
            dy = ay.ravel()[:, None] - ay.ravel()[None, :] + self.side - 1
            dx = ax.ravel()[:, None] - ax.ravel()[None, :] + self.side - 1
            self.dense = self.kernel[dy, dx]
            self.count["dense_green_creations"] += 1
        indices = np.flatnonzero(tau)
        matrix = -tau[indices, None] * self.dense[np.ix_(indices, indices)]
        matrix.flat[::len(matrix) + 1] += 1
        factor = lu_factor(matrix, check_finite=False, overwrite_a=True)
        x = np.zeros_like(rhs)
        x[indices] = lu_solve(factor, rhs[indices], check_finite=False)
        self.count["current_LU"] += 1
        self.count["current_LU_complex_rhs"] += rhs.shape[1]
        self.count["current_LU_unknowns_sum"] += len(indices)
        return x

    def state(self, chi):
        """Return the exact-state port feedback and total interior field."""
        if self.last_x is not None and np.array_equal(chi, self.last_x):
            self.count["state_cache_hits"] += 1
            return self.last_state
        self.count["current_states"] += 1
        contrast = self.coeff * np.asarray(chi)
        illumination = self.illumination
        tau = contrast / (1 - contrast * self.diagonal)
        if not np.any(tau):
            current = np.zeros_like(illumination)
            total = illumination
            relative = 0.0
        else:
            rhs = tau[:, None] * illumination
            current = None
            if self.fft_cooldown == 0:
                current = self.fft_solve(tau, rhs)
                if current is None:
                    self.count["failed_fft_solves"] += 1
                    self.fft_cooldown = 4
            else:
                self.fft_cooldown -= 1
            if current is None:
                current = self.direct_solve(tau, rhs)
            total = illumination + self.off_apply(current) + self.diagonal * current
            relative = self.residual(current, contrast, total)
            if not np.isfinite(relative) or relative > 8 * self.rtol:
                self.count["current_residual_retries"] += 1
                current = self.direct_solve(tau, rhs)
                total = illumination + self.off_apply(current) + self.diagonal * current
                relative = self.residual(current, contrast, total)
            if not np.isfinite(relative) or relative > 8 * self.rtol:
                raise FloatingPointError(f"Current equilibrium residual {relative:.4g}")
        self.last_residual = float(relative)
        self.max_relative_residual = max(self.max_relative_residual, self.last_residual)
        self.warm = current
        feedback = illumination.T @ current
        self.last_x = np.array(chi, copy=True)
        self.last_state = feedback, total
        return self.last_state

    @staticmethod
    def residual(current, contrast, total):
        return np.max(np.linalg.norm(current - contrast[:, None] * total, axis=0)
                      / np.maximum(np.linalg.norm(current, axis=0), 1e-300))

    def pullback(self, total, cotangent):
        """Re <cotangent, dH> with H = G_IO^T J, no separate adjoint solves."""
        return self.coeff * np.real(np.sum((total @ cotangent.conj()) * total, axis=1))
