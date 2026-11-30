"""Common real-box CIE update and the overlapping block geometry."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft, linalg


def sqnorm(value):
    return float(np.vdot(value, value).real)


def column_energy(value):
    return np.einsum("ij,ij->j", value.real, value.real) + np.einsum(
        "ij,ij->j", value.imag, value.imag)


def row_energy(value, weights):
    return np.einsum("ij,j,ij->i", value.real, weights, value.real) + np.einsum(
        "ij,j,ij->i", value.imag, weights, value.imag)


def stabilized_weights(value):
    norms = column_energy(value)
    return 1. / np.maximum(norms, max(.02 * float(np.median(norms)), 1e-300))


def receiver_basis(s, y, counts, threshold):
    # The receiver Gram matrix is small. Construct only stable right modes.
    gram = s @ s.conj().T
    eigen, modes = linalg.eigh(gram, check_finite=False)
    eigen, modes = eigen[::-1], modes[:, ::-1]
    rank = int(np.count_nonzero(eigen > threshold**2 * eigen[0]))
    if rank == 0:
        return np.zeros((s.shape[1], y.shape[1]), complex), np.empty((s.shape[1], 0), complex)
    sigma, u = np.sqrt(eigen[:rank]), modes[:, :rank]
    v = (s.conj().T @ u) / sigma
    counts["receiver_gram_eigh"] += 1
    return v @ ((u.conj().T @ y) / sigma[:, None]), v


class CurrentSpace:
    """Plane Fourier current space, optionally joined with the receiver modes."""

    def __init__(self, side, band, v, counts, circular=False):
        self.side, self.counts = side, counts
        grid = np.abs(fft.fftfreq(side) * side)
        if circular:
            self.mask = np.hypot(grid[:, None], grid) <= band + 1e-8
        else:
            self.mask = (grid[:, None] <= band + 1e-8) & (grid <= band + 1e-8)
        self.extra = np.empty((side * side, 0), dtype=complex)
        if v.shape[1] and not self.mask.all():
            rem = v - self.lowpass(v)
            gram = rem.conj().T @ rem
            eigen, vec = linalg.eigh(gram, check_finite=False)
            keep = eigen > 1e-16
            self.extra = (rem @ vec[:, keep]) / np.sqrt(eigen[keep])
            counts["soft_span_gram_eigh"] += 1
        self.star = self.extra.conj().T.copy()

    def lowpass(self, value):
        rhs = value.shape[1]
        grid = value.T.reshape((rhs, self.side, self.side))
        spec = fft.fft2(grid, workers=1)
        spec[:, ~self.mask] = 0
        self.counts["current_subspace_FFT_2D_transforms"] += 2 * rhs
        return fft.ifft2(spec, overwrite_x=True, workers=1).reshape(rhs, -1).T

    def project(self, value):
        projected = self.lowpass(value)
        if self.extra.shape[1]:
            projected += self.extra @ (self.star @ value)
        return projected


def material_readout(current, field, old, beta, weights, upper):
    target = beta * current
    basis = field + target
    den = row_energy(basis, weights)
    num = np.einsum("ij,j,ij->i", basis.real, weights, target.real) + np.einsum(
        "ij,j,ij->i", basis.imag, weights, target.imag)
    previous = beta * old / (1. + beta * old)
    fraction = np.divide(num, den, out=previous, where=den > 1e-300)
    fraction = np.clip(fraction, 0., beta * upper / (1. + beta * upper))
    return fraction / (beta * (1. - fraction))


class CIEStep:
    """Global PR+ current update and exact pixelwise real material block.

    The current is relative to the frozen material background. Its state defect
    is u - (m-base)*E and the CIE denominator always uses total nonnegative m.
    """

    def __init__(self, green, s, residual, ebase, base, current, m, space, weights_data, counts):
        self.green, self.s, self.sh = green, s, s.conj().T.copy()
        self.data, self.base, self.m = residual, base, m
        self.j, self.space, self.counts = space.project(current), space, counts
        self.e = ebase + green.apply(self.j)
        self.d = s @ self.j - residual
        self.wd, self.ws = weights_data, stabilized_weights(ebase)
        self.grad, self.direction = None, None
        counts["cie_receiver_forward_RHS"] += current.shape[1]

    def step(self, beta_j, beta_m, upper):
        contrast = (self.m - self.base)[:, None]
        shrink = (beta_j / (1. + beta_j * self.m))[:, None]
        q = ((self.j - contrast * self.e) * shrink**2) * self.ws
        gradient = self.space.project(self.sh @ (self.d * self.wd)
                                      + q - self.green.adjoint(contrast * q))
        self.counts["cie_receiver_adjoint_RHS"] += gradient.shape[1]
        direction = -gradient
        if self.grad is not None:
            gamma = max(0., np.vdot(gradient, gradient - self.grad).real /
                        max(sqnorm(self.grad), 1e-300))
            direction += gamma * self.direction
            if np.vdot(gradient, direction).real >= 0.:
                direction = -gradient
        de = self.green.apply(direction)
        dd = self.s @ direction
        curvature = (column_energy(dd) @ self.wd +
                     column_energy(shrink * (direction - contrast * de)) @ self.ws)
        length = -np.vdot(gradient, direction).real / max(curvature, 1e-300)
        self.j += length * direction
        self.e += length * de
        self.d += length * dd
        self.grad, self.direction = gradient, direction
        total_block_current = self.j + self.base[:, None] * self.e
        self.m = material_readout(total_block_current, self.e, self.m, beta_m, self.ws, upper)
        self.counts["cie_receiver_forward_RHS"] += gradient.shape[1]
        self.counts["material_readouts"] += 1


@dataclass(frozen=True)
class Tile:
    indices: np.ndarray
    weight: np.ndarray
    center: np.ndarray


def tiles(side, electrical, centers):
    size = round(2. * side / electrical)
    stride = round(1.5 * side / electrical)
    starts = sorted(set([*range(0, side - size + 1, stride), side - size]))
    field = np.arange(side**2).reshape(side, side)
    taper = np.sin(np.pi * (np.arange(size) + .5) / size)**2
    weight = np.outer(taper, taper).ravel()
    windows, mass = [], np.zeros(side**2)
    for row in starts:
        for col in starts:
            ids = field[row:row + size, col:col + size].ravel()
            mass[ids] += weight
            windows.append(ids)
    return size, [Tile(ids, weight / mass[ids], centers[ids].mean(axis=0)) for ids in windows]


def weak_prior(material, side):
    m = material.reshape(side, side)
    differences = (np.diff(m, axis=0), np.diff(m, axis=1))
    total_edges = sum(d.size for d in differences)
    return float(1e-4 * sum(np.sum(d*d + np.sqrt(d*d + .01**2) - .01)
                            for d in differences) / total_edges)
