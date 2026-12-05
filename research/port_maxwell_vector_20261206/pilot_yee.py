"""Uniform rectangular PEC box, e^(-i omega t), mu=1.

Cell-current density is deposited to Yee edges by P.T, propagated with the
frequency-domain edge curl-curl inverse and sampled at centers by P. Both
interpolations use four tangential edge neighbors. Coefficients include the
voxel response to unit current density (no additional volume on the source).
"""

from functools import cached_property
from itertools import product
from operator import index

import numpy as np


class YeeBox:
    """Cell-center electric Green map on a rectangular Yee mesh."""

    def __init__(self, lengths, shape, omega, epsilon_b):
        self.shape = tuple(index(n) for n in shape)
        self.lengths = np.asarray(lengths, dtype=float)
        self.omega = float(omega)
        self.epsilon_b = complex(epsilon_b)
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError("shape must contain three positive integers")
        if self.lengths.shape != (3,) or not np.all(np.isfinite(self.lengths) & (self.lengths > 0)):
            raise ValueError("lengths must contain three finite positive dimensions")
        if not np.isfinite(self.omega) or self.omega <= 0 or not np.isfinite(self.epsilon_b) or self.epsilon_b == 0:
            raise ValueError("positive finite omega and nonzero finite epsilon_b are required")
        self.spacing = self.lengths / self.shape
        self.period = tuple(2 * n for n in self.shape)

    @cached_property
    def _symbol(self):
        k, c = [], []
        for axis, (n, h) in enumerate(zip(self.period, self.spacing)):
            angle = np.pi * np.fft.fftfreq(n)
            cosine = np.cos(angle)
            cosine[n // 2] = 0.0
            dims = [1, 1, 1]
            dims[axis] = n
            k.append((2 * np.sin(angle) / h).reshape(dims))
            c.append(cosine.reshape(dims))
        weights = [c[1] * c[2], c[0] * c[2], c[0] * c[1]]
        k0_sq = self.omega**2 * self.epsilon_b
        denominator = sum(v * v for v in k) - k0_sq
        if np.any(denominator == 0):
            raise np.linalg.LinAlgError("the periodic Yee inverse has a lossless pole")
        factor = 1j * self.omega / denominator
        return {
            (i, j): factor * weights[i] * weights[j] * (float(i == j) - k[i] * k[j] / k0_sq)
            for i in range(3) for j in range(i, 3)
        }

    def _extend(self, source):
        """Normal electric component even, tangential components odd at a PEC wall."""
        value = source
        for axis in range(3):
            parity = -np.ones(3)
            parity[axis] = 1
            value = np.concatenate((value, np.flip(value, axis=axis) * parity[:, None]), axis=axis)
        return value

    def apply(self, source):
        """Apply to source of shape (Nx,Ny,Nz,3) or (Nx,Ny,Nz,3,nrhs)."""
        source = np.asarray(source)
        if source.ndim not in (4, 5) or source.shape[:4] != self.shape + (3,):
            raise ValueError("source must have shape (*shape,3) or (*shape,3,nrhs)")
        single = source.ndim == 4
        extended = self._extend(source[..., None] if single else source)
        axes = (0, 1, 2)
        current = np.fft.fftn(extended, axes=axes)
        field = np.zeros_like(current)
        for (i, j), value in self._symbol.items():
            field[..., i, :] += value[..., None] * current[..., j, :]
            if i != j:
                field[..., j, :] += value[..., None] * current[..., i, :]
        physical = tuple(slice(0, n) for n in self.shape)
        field = np.fft.ifftn(field, axes=axes)[physical]
        return field[..., 0] if single else field

    @cached_property
    def _periodic_kernel(self):
        return {pair: np.fft.ifftn(multiplier) for pair, multiplier in self._symbol.items()}

    def _points(self, points):
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] != 3 or not np.issubdtype(points.dtype, np.integer):
            raise ValueError("indices must be an integer array of shape (n,3)")
        if np.any(points < 0) or np.any(points >= self.shape):
            raise IndexError("cell index outside the physical box")
        return points

    def restricted(self, receiver_indices, source_indices):
        """Dense (3*nrecv,3*nsrc) response; cell-major, xyz within each cell."""
        recv = self._points(receiver_indices)
        src = self._points(source_indices)
        field = np.zeros((len(recv), 3, len(src), 3), dtype=complex)
        if not len(recv) or not len(src):
            return field.reshape(3 * len(recv), 3 * len(src))
        # Bound workspace for pairwise image offsets (the output itself is dense).
        tile_size = max(1, 65536 // len(src))
        for reflection in product((False, True), repeat=3):
            reflected = np.asarray(reflection)
            image = np.where(reflected, -1 - src, src)
            sign = (-1.0) ** (sum(reflection) - reflected.astype(int))
            for start in range(0, len(recv), tile_size):
                rows = slice(start, min(start + tile_size, len(recv)))
                offset = (recv[rows, None, :] - image[None, :, :]) % self.period
                indices = tuple(offset[..., axis] for axis in range(3))
                for (i, j), kernel in self._periodic_kernel.items():
                    block = kernel[indices]
                    field[rows, i, :, j] += sign[j] * block
                    if i != j:
                        field[rows, j, :, i] += sign[i] * block
        return field.reshape(3 * len(recv), 3 * len(src))


def _stencil_check():
    """Independent real-space, periodic edge-incidence matrix and direct solve."""
    box = YeeBox((1.1, 0.9, 1.3), (3, 2, 3), 4.0, 1.4 + 0.09j)
    rng = np.random.default_rng(2701)
    src = rng.normal(size=box.shape + (3,))
    extended = box._extend(src[..., None])[..., 0]
    count = 3 * np.prod(box.period)
    basis = np.eye(count).reshape(box.period + (3, count))
    curl = np.empty_like(basis)
    rhs = np.empty_like(extended)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        d_j = (np.roll(basis[..., k, :], -1, axis=j) - basis[..., k, :]) / box.spacing[j]
        d_k = (np.roll(basis[..., j, :], -1, axis=k) - basis[..., j, :]) / box.spacing[k]
        curl[..., i, :] = d_j - d_k
        average = extended[..., i]
        for tangent in (j, k):
            average = (average + np.roll(average, 1, axis=tangent)) / 2
        rhs[..., i] = average
    curl = curl.reshape(count, count)
    operator = curl.T @ curl - (box.omega**2 * box.epsilon_b) * np.eye(count)
    edge_e = np.linalg.solve(operator, 1j * box.omega * rhs.ravel()).reshape(box.period + (3,))
    center_e = np.empty_like(edge_e)
    for i in range(3):
        average = edge_e[..., i]
        for tangent in ((i + 1) % 3, (i + 2) % 3):
            average = (average + np.roll(average, -1, axis=tangent)) / 2
        center_e[..., i] = average
    center_e = center_e[tuple(slice(n) for n in box.shape)]
    return float(np.linalg.norm(box.apply(src) - center_e) / np.linalg.norm(center_e))


def verify():
    """Check real-space stencil, a PEC mode, source impulses, power, reciprocity."""
    box = YeeBox((1.13, 0.87, 1.21), (7, 6, 8), 4.7, 1.3 + 0.08j)
    rng = np.random.default_rng(13664)
    cell = [(np.arange(n) + 0.5) * h for n, h in zip(box.shape, box.spacing)]
    modes = np.array([1, 0, 2])
    wave = np.pi * modes / box.lengths
    k_discrete = 2 * np.sin(wave * box.spacing / 2) / box.spacing
    p_y = np.prod(np.cos(wave[[0, 2]] * box.spacing[[0, 2]] / 2))
    multiplier = 1j * box.omega * p_y**2 / (np.dot(k_discrete, k_discrete) - box.omega**2 * box.epsilon_b)
    mode = np.zeros(box.shape + (3,))
    mode[..., 1] = np.sin(wave[0] * cell[0])[:, None, None] * np.sin(wave[2] * cell[2])[None, None, :]
    expected = multiplier * mode
    mode_error = np.linalg.norm(box.apply(mode) - expected) / np.linalg.norm(expected)

    recv = np.stack([rng.integers(n, size=6) for n in box.shape], axis=1)
    src = np.unique(np.stack([rng.integers(n, size=9) for n in box.shape], axis=1), axis=0)
    restricted = box.restricted(recv, src)
    values = rng.normal(size=(len(src), 3, 2)) + 1j * rng.normal(size=(len(src), 3, 2))
    impulses = np.zeros(box.shape + (3, 2), dtype=complex)
    impulses[tuple(src.T)] = values
    field = box.apply(impulses)
    expected_submatrix = field[tuple(recv.T)].reshape(3 * len(recv), 2)
    direct = restricted @ values.reshape(3 * len(src), 2)
    restriction_error = np.linalg.norm(direct - expected_submatrix) / np.linalg.norm(expected_submatrix)
    reciprocity_error = np.linalg.norm(restricted - box.restricted(src, recv).T) / np.linalg.norm(restricted)
    power = -np.real(np.sum(impulses.conj() * field, axis=(0, 1, 2, 3))) * np.prod(box.spacing)
    stencil_error = _stencil_check()
    for error in (stencil_error, mode_error, restriction_error, reciprocity_error):
        if not error < 2e-12:
            raise AssertionError(f"Yee relative check failed: {error}")
    if not np.all(power > 0):
        raise AssertionError(f"lossy-power sign failed: {power}")
    return {
        "edge_curlcurl_direct_relative_error": stencil_error,
        "manufactured_pec_mode_relative_error": float(mode_error),
        "restricted_impulses_relative_error": float(restriction_error),
        "reciprocal_transpose_relative_error": float(reciprocity_error),
        "minus_real_power_pair": power.tolist(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(verify(), indent=2))
