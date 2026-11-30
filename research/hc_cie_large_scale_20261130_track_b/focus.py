"""Geometry-only source weights, equivalent white virtual sources, and diagnostics."""
from __future__ import annotations

import numpy as np
from scipy import linalg


def plane_wave_row(center, k, angles):
    direction = np.array([np.cos(angles), np.sin(angles)])
    return np.exp(1j * k * (np.asarray(center) @ direction))


def gram_outside(b, centers, center, radius):
    distances = np.linalg.norm(centers - center, axis=1)
    exterior = b[distances > radius]
    return exterior.conj().T @ exterior / len(b), distances


def point_focus(exterior_gram, point, ridge):
    """Minimize exterior power plus ridge * source power at unit focus."""
    loaded = exterior_gram.copy()
    loaded.flat[::len(point) + 1] += ridge
    amplitudes = linalg.solve(loaded, point.conj(), assume_a="pos", check_finite=False)
    return amplitudes / (point @ amplitudes)


def tile_sources(b, centers, k, angles, center, radius, ridge, count):
    """QR preserves the designed subspace and gives equal white noise per column."""
    gram, _ = gram_outside(b, centers, center, radius)
    offsets = np.zeros((count, 2))
    if count > 1:
        theta = np.arange(count - 1) * (2 * np.pi / (count - 1))
        offsets[1:] = .32 * (2 * np.pi / k) * np.c_[np.cos(theta), np.sin(theta)]
    rows = plane_wave_row(center + offsets, k, angles)
    weights = np.column_stack([point_focus(gram, row, ridge) for row in rows])
    return linalg.qr(weights, mode="economic", check_finite=False)[0]


def focus_statistics(field, distances, radius):
    energy = np.abs(field)**2
    total = energy.sum()
    ids = np.argsort(distances)
    encircled = np.cumsum(energy[ids]) / total
    return dict(inside=float(energy[distances <= radius].sum() / total),
                r50=float(distances[ids[np.searchsorted(encircled, .5)]]),
                r80=float(distances[ids[np.searchsorted(encircled, .8)]]))
