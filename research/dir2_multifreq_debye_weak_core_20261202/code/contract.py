"""Public geometry, parameter maps, and common physical units for DIR2."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

F_HZ = np.array([.50, .78, 1.18, 1.90, 3.00]) * 1e9
EPS0 = 8.8541878128e-12
C0 = 299_792_458.0
BATH = 3 + 0j
SIDE = .18
N_IMAGE = 32
N_FINE = 96
N_COEF = 16
N_SOURCE = 12
N_RECEIVER = 24
N_HELD_SOURCE = 6
N_HELD_RECEIVER = 12
VIEW_NAMES = ('full05', 'half05', 'full10', 'half10')
ARMS = ('independent', 'hop', 'flat', 'single', 'dual', 'dual_staged')
LOW = (0, 1)
ALL = tuple(range(len(F_HZ)))
# Scaled positive simplex for pole amplitudes, part of the common physical box.
Q_LIMIT = 10.
DELTA_LIMIT = 5.8
SIGMA_LIMIT = .70
SCORE_F = 2
PML = {'pml_gap_m': .017, 'pml_thickness_m': .055, 'pml_round_trip': 1e-4}


def pole(tau_ps):
    return 1 / (1 - 2j * np.pi * F_HZ * tau_ps * 1e-12)


def columns(law):
    if law == 'single':
        poles = [pole(125)]
    elif law == 'dual':
        poles = [pole(70), pole(210)]
    elif law == 'flat':
        poles = []
    else:
        raise ValueError(law)
    return np.column_stack([np.full(len(F_HZ), 4), *[3 * p for p in poles],
                            .20j / (2 * np.pi * F_HZ * EPS0)])


def xy_grid(n):
    x = (np.arange(n) + .5) * SIDE / n - SIDE / 2
    return np.meshgrid(x, x)


def ring(radius, count, offset):
    theta = 2 * np.pi * (np.arange(count) + offset) / count
    return radius * np.column_stack([np.cos(theta), np.sin(theta)])


SOURCE_XY = np.vstack((ring(.143, N_SOURCE, .0), ring(.143, N_HELD_SOURCE, .25)))
RECEIVER_XY = np.vstack((ring(.137, N_RECEIVER, .23), ring(.137, N_HELD_RECEIVER, .68)))
HELD_S = np.arange(N_SOURCE, len(SOURCE_XY))
HELD_R = np.arange(N_RECEIVER, len(RECEIVER_XY))


def view(name):
    if name not in VIEW_NAMES:
        raise ValueError(name)
    full = name.startswith('full')
    ns = np.arange(N_SOURCE)
    nr = np.arange(N_RECEIVER)
    if not full:
        ns = np.sort(np.arange(-N_SOURCE//4, N_SOURCE//4) % N_SOURCE)
        nr = nr[RECEIVER_XY[nr, 0] >= 0]
    dose = 1 / np.sqrt(len(F_HZ) * len(ns))
    return ns, nr, dose, int(name[-2:]) / 100


def mean_downsample(a, stride):
    return a.reshape(a.shape[:-2] + (a.shape[-2] // stride, stride,
                                     a.shape[-1] // stride, stride)).mean(axis=(-3, -1))


def basis_matrix(n=N_IMAGE):
    """Bilinear coefficients on the public field of view, with a fixed wide mask."""
    coords = np.clip((np.arange(n) + .5) * N_COEF / n - .5, 0, N_COEF - 1)
    qx, qy = np.meshgrid(coords, coords)
    ix, iy = np.floor(qx).astype(int), np.floor(qy).astype(int)
    fx, fy = qx - ix, qy - iy
    jx, jy = np.minimum(ix + 1, N_COEF - 1), np.minimum(iy + 1, N_COEF - 1)
    cols = np.stack((iy*N_COEF+ix, iy*N_COEF+jx, jy*N_COEF+ix, jy*N_COEF+jx), -1)
    weights = np.stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy), -1)
    x, y = xy_grid(n)
    weights *= (x*x+y*y <= .087**2)[..., None]
    rows = np.repeat(np.arange(n*n), 4)
    return csr_matrix((weights.ravel(), (rows, cols.ravel())), shape=(n*n, N_COEF**2))
