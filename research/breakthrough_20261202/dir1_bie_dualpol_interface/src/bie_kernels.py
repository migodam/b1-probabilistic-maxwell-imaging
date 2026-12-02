"""Helmholtz kernels and stable hypersingular differences for two dimensions."""
from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.special import hankel1, j0, j1, y0, y1


C = 0.25j
INV_TWO_PI = 1 / (2 * np.pi)
HARMONIC = np.r_[0.0, np.cumsum(1 / np.arange(1, 15))]


def _h01(kr):
    if np.iscomplexobj(kr) and np.any(kr.imag):
        return hankel1(0, kr), hankel1(1, kr)
    x = kr.real
    return j0(x) + 1j*y0(x), j1(x) + 1j*y1(x)


def green(k, radius):
    return C * _h01(k * radius)[0]


def radial(k, radius, derivative=False):
    """Return U_j=(r^-1 d/dr)^j G, with U_1...U_3 Laplace part removed.

    The optional k-derivative of U_j has no Laplace part.
    """
    z = radius * radius
    laplace = (None, -INV_TWO_PI / z, 2 * INV_TWO_PI / z**2,
               -8 * INV_TWO_PI / z**3)
    kr = k * radius
    h0, h1 = _h01(kr)
    h2 = 2 * h1 / kr - h0
    vals = [C * h0, C * (-k) * h1 / radius - laplace[1],
            C * k**2 * h2 / z - laplace[2]]
    if derivative:
        h3 = 4 * h2 / kr - h1
        vals.append(C * (-k)**3 * h3 / (radius * z) - laplace[3])
    small = np.abs(kr) < 0.65
    if np.any(small):
        zs = z[small]
        log_z = np.log(zs)
        base = C - INV_TWO_PI * (np.log(k / 2) + np.euler_gamma)
        for j in range(1, len(vals)):
            total = np.zeros_like(zs, dtype=complex)
            for m in range(1, 10):
                coef = (-k * k / 4)**m / factorial(m)**2
                if m < j:
                    term = (-0.5 * INV_TWO_PI * factorial(m) * (-1)**(j-m-1)
                            * factorial(j-m-1) * zs**(m-j))
                else:
                    fall = factorial(m) / factorial(m-j)
                    term = fall * zs**(m-j) * (
                        base + INV_TWO_PI * HARMONIC[m]
                        - 0.5 * INV_TWO_PI * (log_z + HARMONIC[m] - HARMONIC[m-j]))
                total += coef * term
            vals[j][small] = 2**j * total
    k_dot = None
    if derivative:
        k_dot = (-C * radius * h1, -C * k * h0, C * k**2 * h1 / radius)
    return tuple(vals), laplace, k_dot


def full_radial(k, radius, derivative=False):
    """Return unsplit radial kernels for cross-interface/evaluation operators."""
    kr = k * radius
    h0, h1 = _h01(kr)
    h2 = 2 * h1 / kr - h0
    vals = (C * h0, -C * k * h1 / radius, C * k**2 * h2 / radius**2)
    if not derivative:
        return vals, None
    h3 = 4 * h2 / kr - h1
    vals += (-C * k**3 * h3 / radius**3,)
    return vals, (-C * radius * h1, -C * k * h0, C * k**2 * h1 / radius)


def dot(a, b):
    return np.sum(a * b, axis=-1)


@dataclass
class Pair:
    displacement: np.ndarray
    target_normal: np.ndarray
    source_normal: np.ndarray
    radius: np.ndarray
    tx: np.ndarray
    sy: np.ndarray
    nn: np.ndarray

    @classmethod
    def create(cls, x, y, nx, ny, diagonal=False):
        d = x - y
        radius = np.linalg.norm(d, axis=-1)
        if diagonal:
            np.fill_diagonal(radius, 1)
        if (radius == 0).any():
            raise ValueError("Boundary quadrature points or ports must not coincide")
        return cls(d, nx, ny, radius, dot(d, nx), dot(d, ny), dot(nx, ny))

    def variation(self, x_dot, y_dot, nx_dot, ny_dot):
        d_dot = x_dot - y_dot
        return (dot(self.displacement, d_dot),
                dot(d_dot, self.target_normal) + dot(self.displacement, nx_dot),
                dot(d_dot, self.source_normal) + dot(self.displacement, ny_dot),
                dot(nx_dot, self.source_normal) + dot(self.target_normal, ny_dot))
