"""Shared original and complex TM operators for the selective loss experiments."""

from pathlib import Path
import sys

import numpy as np
from scipy.fft import fft2, next_fast_len
from scipy.special import hankel1, jv

PARENT = Path(__file__).resolve().parents[1] / "tm_scattering_pathology_20261202"
sys.path.insert(0, str(PARENT))
from physics import CoarseTM, incident_waves, points

# Inherited convolution and state solver. The parent real-material cast is
# bypassed, so both the same Green kernel and the complex material reach LU.
class StageTM(CoarseTM):
    def __init__(self, n, width, k, tx_angles, rx_xy, incident_scale, alpha_rel):
        self.k0 = k
        self.alpha_rel = alpha_rel
        self.real_incident = incident_scale * incident_waves(points(n, width), tx_angles, k)
        if alpha_rel == 0:
            super().__init__(n, width, k, tx_angles, rx_xy)
        else:
            self._assemble_complex(n, width, k * (1 + 1j * alpha_rel), tx_angles, rx_xy)
        self.incident = self.real_incident
        self.forward_calls = 0
        self.jacobian_calls = 0
        self.factor_sizes = []
        self.G_calls = 0
        self.GH_calls = 0

    def _assemble_complex(self, n, width, k, tx_angles, rx_xy):
        self.n, self.size, self.width, self.k = n, n * n, width, k
        self.tx_angles, self.rx_xy = np.asarray(tx_angles), np.asarray(rx_xy)
        h = width / n
        self.centers = points(n, width)
        ka = k * h / np.sqrt(np.pi)
        scale = 0.5j * np.pi * ka * jv(1, ka)
        diagonal = 0.5j * np.pi * ka * hankel1(1, ka) - 1
        distances = np.linalg.norm(self.rx_xy[:, None] - self.centers[None, :], axis=2)
        self.port = scale * hankel1(0, k * distances)
        offsets = np.arange(1 - n, n)
        dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
        distances = h * np.hypot(dy, dx)
        distances[n - 1, n - 1] = h
        kernel = scale * hankel1(0, k * distances)
        kernel[n - 1, n - 1] = diagonal
        y, x = np.divmod(np.arange(self.size), n)
        self.dense_green = kernel[y[:, None] - y + n - 1, x[:, None] - x + n - 1]
        self.pad = next_fast_len(2 * n - 1)
        embedding = np.zeros((self.pad, self.pad), complex)
        embedding[np.ix_(offsets % self.pad, offsets % self.pad)] = kernel
        self.Ghat = fft2(embedding)
        self._factor_chi = None
        self.state_factorizations = 0
        self.state_rhs = 0

    def _factor(self, chi):
        before = self.state_factorizations
        active, lu = super()._factor(chi)
        if self.state_factorizations != before:
            self.factor_sizes.append(len(active))
        return active, lu

    def G(self, values):
        self.G_calls += 1
        return super().G(values)

    def GH(self, values):
        self.GH_calls += 1
        return super().GH(values)

    def solve(self, chi, rhs=None, transpose=False):
        chi = np.asarray(chi, dtype=np.complex128).reshape(self.size)
        rhs = self.incident if rhs is None else np.asarray(rhs)
        if rhs.ndim == 1:
            return self.solve(chi, rhs[:, None], transpose)[:, 0]
        if transpose:
            return rhs + chi[:, None] * self.solve(chi, self.G(rhs))
        # Avoid CoarseTM.solve, which casts the material to float.
        active, factor = self._factor(chi)
        if factor is None:
            return rhs.copy()
        from scipy.linalg import lu_solve

        self.state_rhs += rhs.shape[1]
        if len(active) == self.size:
            return lu_solve(factor, rhs, check_finite=False)
        interior = lu_solve(factor, rhs[active], check_finite=False)
        if len(active) < self.size // 3:
            total = rhs + self.dense_green[:, active] @ (chi[active, None] * interior)
        else:
            contrast_source = np.zeros(rhs.shape, complex)
            contrast_source[active] = chi[active, None] * interior
            total = rhs + self.G(contrast_source)
        total[active] = interior
        return total

    def forward(self, chi):
        self.forward_calls += 1
        return super().forward(chi)

    def jacobian(self, chi, field=None):
        self.jacobian_calls += 1
        return super().jacobian(chi, field)


def build_operator(n, width, k, tx_angles, rx_xy, incident_scale=1.0, alpha_rel=0.0):
    """Held-fixed public incident normalization and consistent complex port kernels."""
    return StageTM(n, width, k, np.asarray(tx_angles), np.asarray(rx_xy), incident_scale, alpha_rel)


def effective_contrast(coordinate, arm, dose):
    if arm == "selective":
        return (1 + 1j * dose) * np.asarray(coordinate).real
    if arm == "free_complex" and dose > 0:
        return np.asarray(coordinate, dtype=complex)
    return np.asarray(coordinate).real
