"""Analytic specimen definitions and prespecified feature-deletion controls."""

import numpy as np


CASES = ("weak_dual", "austria", "strong_weak", "closed_shell", "open_cavity", "graded_core")
WIDTH = 3.2
K = 2 * np.pi
FINE = 96
COARSE = 32


def disk(x, y, cx, cy, radius):
    return (x - cx)**2 + (y - cy)**2 <= radius**2


def material(case, coordinates, cavity_scale=1.0):
    x, y = coordinates.T
    empty = np.zeros(x.shape, bool)
    cavity = empty.copy()
    annulus = empty.copy()

    if case == "weak_dual":
        feature = disk(x, y, -.63, -.15, .30)
        strong = disk(x, y, .55, .30, .42)
        chi = .5 * feature + 1.0 * strong
        alternate = chi - .5 * feature
    elif case == "austria":
        # R8 Austria ring+disks, scaled by its maximum point-to-point diameter.
        scale = 2.5 / (np.hypot(.30, .80) + .20 + .60)
        x, y = x / scale, y / scale
        disks = disk(x, y, -.30, .60, .20) | disk(x, y, .30, .60, .20)
        feature = disk(x, y, 0, -.20, .30)
        strong = disks | (disk(x, y, 0, -.20, .60) & ~feature)
        chi = 4.0 * strong
        alternate = chi + 4.0 * feature
    elif case == "strong_weak":
        strong = disk(x, y, -.46, -.07, .55)
        radius = np.hypot(x - .47, y + .07)
        feature = radius <= .18
        annulus = (radius >= 1.30 * .18) & (radius <= 2.15 * .18) & ~strong
        chi = 5.0 * strong + .4 * feature
        alternate = chi - .4 * feature
    elif case == "closed_shell":
        radius = np.hypot(x, y)
        inside = radius < .70
        strong = (radius <= .94) & ~inside
        core_radius = np.hypot(x - .14, y + .14)
        feature = core_radius <= .16
        annulus = (core_radius >= 1.30 * .16) & (core_radius <= 2.15 * .16) & inside
        cavity = inside & ~feature
        chi = 4.5 * strong + .6 * feature
        alternate = chi - .6 * feature
    elif case == "open_cavity":
        radius = np.hypot(x, y) / cavity_scale
        angle = np.arctan2(y, x)
        band = (radius >= .50) & (radius <= .82)
        feature = band & (abs(angle) < np.deg2rad(14))
        strong = band & ~feature
        cavity = radius < .50
        annulus = (radius >= .95) & (radius <= 1.25)
        chi = 4.0 * strong
        alternate = chi + 4.0 * feature
    elif case == "graded_core":
        x1, y1 = x + .17, y - .06
        radial = np.sqrt((x1 / 1.27)**2 + (y1 / 1.14)**2)
        envelope = np.where(radial < 1, (1 + np.cos(np.pi * np.minimum(radial, 1))) / 2, 0)
        background = envelope * (.78 + .26 * np.cos(2.1 * x - .9 * y) + .15 * np.sin(1.5 * y + .5))
        feature = disk(x, y, .39, -.29, .22)
        strong = feature.copy()
        chi = np.where(feature, 5.0, background)
        alternate = background
    else:
        raise ValueError(f"Unknown specimen {case}")

    return dict(chi=chi, alternate=alternate, feature=feature, annulus=annulus,
                cavity=cavity, strong=strong, support=chi > 0)


def acquisition():
    tx = -np.pi / 2 + (np.arange(16) + .5) * 2 * np.pi / 16
    rx = -np.pi / 2 + (np.arange(32) + .5) * 2 * np.pi / 32
    probe_tx = tx[::2] + .5 * 2 * np.pi / 16
    probe_rx = rx[::2] + .5 * 2 * np.pi / 32
    rx_all = np.r_[rx, probe_rx]
    return np.r_[tx, probe_tx], 3 * np.column_stack((np.cos(rx_all), np.sin(rx_all)))


VIEWS = {"full": (slice(0, 32), slice(0, 16)), "half": (slice(0, 16), slice(0, 8))}
PROBE = slice(32, 48), slice(16, 24)
OPPOSITE = slice(16, 32), slice(8, 16)


def coarsen(values):
    trailing = values.shape[1:]
    block = FINE // COARSE
    return values.reshape(COARSE, block, COARSE, block, *trailing).mean(axis=(1, 3)).reshape(COARSE**2, *trailing)


def core_microstructure(chi, core):
    """Redistribute fine permittivity while preserving each 32-grid cell mean."""
    eligible = (coarsen(core) == 1).reshape(COARSE, COARSE)
    weights = np.outer([.5, -1, .5], [.5, -1, .5])
    redistribution = .30 * np.kron(eligible, weights)
    return chi + redistribution.ravel(), int(eligible.sum())
