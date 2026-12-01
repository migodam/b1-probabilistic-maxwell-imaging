"""Scalar TM volume integral operators in units of the operating wavelength."""

from pathlib import Path

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.linalg import lu_factor, lu_solve
from scipy.special import hankel1, j1


def points(side, width):
    axis = (np.arange(side) + 0.5) * width / side - width / 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack((x.ravel(), y.ravel()))


def incident_waves(centers, angles, k, cellwidth=0.0):
    directions = np.stack((np.cos(angles), np.sin(angles)))
    phases = np.exp(-1j * k * (centers @ directions))
    mean = np.prod(np.sinc(k * cellwidth * directions / (2 * np.pi)), axis=0)
    return phases * mean


class CoarseTM:
    """Disk-pulse center collocation, with exact discrete LU state equations."""

    def __init__(self, n, width, k, tx_angles, rx_xy):
        self.n = n
        self.size = n * n
        self.width = width
        self.k = k
        self.tx_angles = np.asarray(tx_angles)
        self.rx_xy = np.asarray(rx_xy)
        h = width / n
        self.centers = points(n, width)
        self.incident = incident_waves(self.centers, self.tx_angles, k)
        disk_radius = h / np.sqrt(np.pi)
        ka = k * disk_radius
        disk_factor = 0.5j * np.pi * ka * j1(ka)
        self_term = 0.5j * np.pi * ka * hankel1(1, ka) - 1
        self.port = disk_factor * hankel1(
            0, k * np.linalg.norm(self.rx_xy[:, None] - self.centers[None, :], axis=-1),
        )
        offsets = np.arange(1 - n, n)
        dy, dx = np.meshgrid(offsets, offsets, indexing="ij")
        distances = h * np.hypot(dy, dx)
        distances[n - 1, n - 1] = h
        kernel = disk_factor * hankel1(0, k * distances)
        kernel[n - 1, n - 1] = self_term
        axis = np.arange(self.size)
        y, x = np.divmod(axis, n)
        self.dense_green = kernel[y[:, None] - y + n - 1, x[:, None] - x + n - 1]
        self.pad = next_fast_len(2 * n - 1)
        embedding = np.zeros((self.pad, self.pad), complex)
        embedding[np.ix_(offsets % self.pad, offsets % self.pad)] = kernel
        self.Ghat = fft2(embedding)
        self._factor_chi = None
        self.state_factorizations = 0
        self.state_rhs = 0

    def _propagate(self, values, spectrum):
        values = np.asarray(values)
        fields = np.ascontiguousarray(values.T).reshape(-1, self.n, self.n)
        padded = fft2(fields, s=(self.pad, self.pad), axes=(-2, -1), workers=1)
        result = ifft2(padded * spectrum, axes=(-2, -1), workers=1)
        return result[:, :self.n, :self.n].reshape(-1, self.size).T.reshape(values.shape)

    def G(self, values):
        return self._propagate(values, self.Ghat)

    def GH(self, values):
        return self._propagate(values, self.Ghat.conj())

    def _factor(self, chi):
        if self._factor_chi is None or not np.array_equal(chi, self._factor_chi):
            active = np.flatnonzero(chi)
            if len(active):
                block = self.dense_green if len(active) == self.size else self.dense_green[np.ix_(active, active)]
                matrix = np.asfortranarray(-block * chi[active])
                matrix.flat[::len(active) + 1] += 1
                factor = lu_factor(matrix, overwrite_a=True, check_finite=False)
                self.state_factorizations += 1
            else:
                factor = None
            self._factor_chi = chi.copy()
            self._active, self._lu = active, factor
        return self._active, self._lu

    def solve(self, chi, rhs=None, transpose=False):
        """Solve (I-G diag(chi)) U=rhs, or the literal transpose equation."""
        chi = np.asarray(chi, dtype=float).reshape(self.size)
        rhs = self.incident if rhs is None else np.asarray(rhs)
        if rhs.ndim == 1:
            return self.solve(chi, rhs[:, None], transpose)[:, 0]
        if transpose:
            return rhs + chi[:, None] * self.solve(chi, self.G(rhs))
        active, factor = self._factor(chi)
        if factor is None:
            return rhs.copy()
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
        chi = np.asarray(chi).reshape(self.size)
        field = self.solve(chi)
        current = chi[:, None] * field
        return self.port @ current, current, field

    def forward_tangent(self, chi, direction, field=None):
        field = self.solve(chi) if field is None else field
        tangent_current = np.asarray(direction).reshape(self.size, 1) * field
        field_change = self.solve(chi, self.G(tangent_current))
        return self.port @ (tangent_current + np.asarray(chi).reshape(self.size, 1) * field_change)

    def jacobian(self, chi, field=None):
        field = self.solve(chi) if field is None else field
        receiver_field = self.solve(chi, self.port.T)
        return np.einsum("nr,ns->rsn", receiver_field, field)

    def physical_gradient(self, chi, residual, field, normalization):
        receiver_field = self.solve(chi, self.port.T)
        product = (receiver_field @ residual.conj()) * field
        return 2 * product.sum(axis=1).real / normalization


def load_model(public_path):
    with np.load(Path(public_path), allow_pickle=False) as data:
        model = CoarseTM(int(data["n"]), float(data["width"]), float(data["k"]),
                         data["tx_angles"], data["rx_xy"])
        model.noise_sigma = float(data["noise_sigma"])
        model.noise_relative = float(data["noise_relative"])
    return model
