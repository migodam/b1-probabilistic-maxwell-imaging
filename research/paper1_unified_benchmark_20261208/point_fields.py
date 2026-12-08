"""Replace only source/receiver apertures, retaining the measured background Z."""

import numpy as np
from scipy.integrate import quad
from scipy.special import jv


def te_aperture_gain(radius, frequency, eps):
    """Helmholtz mean value of the study's normalized quartic radial taper."""
    kab = 2 * np.pi * frequency * np.sqrt(eps) * radius
    def radial(t):
        return 10 * t * (1-t*t)**4 * jv(0, kab*t)
    return quad(radial, 0, 1, complex_func=True)[0]


def te_point_dyadic(axis_samples, source, length, frequency, eps, modes=192):
    """Electric Green matrix from a point in a PEC square, at disjoint grid sites.

    The source is outside the square of target samples along at least one axis.
    Sum the transverse modes, evaluating the separated one-dimensional Green
    function analytically. Longitudinal terms are its physical derivatives.
    """
    sep = int(np.argmax(np.abs(source)))
    side = 1 - sep
    lower_side = axis_samples[-1] < source[sep]
    if not lower_side and axis_samples[0] <= source[sep]:
        raise ValueError("Point and target must be separated along one coordinate")
    u = axis_samples[:, None] + length / 2
    us = source[sep] + length / 2
    vs = source[side] + length / 2
    a, b = (u, us) if lower_side else (us, u)
    k0 = 2 * np.pi * frequency
    kb2 = k0**2 * eps
    dyadic = np.empty((2, 2, len(u), len(u)), complex)
    for j in range(2):
        # Normal electric components are even at the PEC wall, tangential odd.
        n = np.arange(modes) if j == side else np.arange(1, modes + 1)
        eta = n * np.pi / length
        q = np.sqrt(kb2 - eta**2)
        normalization = np.where(n == 0, 1., 2.) / length
        if j == side:
            values = np.cos(u * eta)
            slopes = -eta * np.sin(u * eta)
            at_source = np.cos(vs * eta)
        else:
            values = np.sin(u * eta)
            slopes = eta * np.cos(u * eta)
            at_source = np.sin(vs * eta)
        r = 1 if j == sep else -1
        ea, eb = r * np.exp(2j * a * q), r * np.exp(2j * (length - b) * q)
        common = (.5j / q) * np.exp(1j * (b - a) * q) / (-np.expm1(2j * length * q))
        common *= normalization * at_source
        wave = common * (1 + ea) * (1 + eb)
        if lower_side:
            slope = common * (1j * q * (ea - 1)) * (1 + eb)
        else:
            slope = common * (1 + ea) * (1j * q * (1 - eb))
        diagonal_wavenumber = q if j == sep else eta
        diag = (wave * (1 - diagonal_wavenumber**2 / kb2)) @ values.T
        cross = (slope / kb2) @ slopes.T
        # Electric stores y as the first grid axis and x as the last.
        dyadic[j, j] = diag.T if sep == 0 else diag
        dyadic[1 - j, j] = cross.T if sep == 0 else cross
    return 1j * k0 * dyadic


def replace_te_aperture(electric, modes=192):
    from rig import BACKGROUND, CENTERS, LENGTH

    if electric.kind != "te":
        raise ValueError("Use this point-field model with the two-component TE state")
    sites = electric.x[electric.roi]
    blocks = [te_point_dyadic(sites, source, LENGTH, electric.f, BACKGROUND, modes)
              for source in CENTERS]
    electric.b = np.concatenate([b.transpose(1, 0, 2, 3) for b in blocks], axis=0).reshape(16, -1)
    return electric


def replace_3d_aperture(fixture, green):
    from pec_vie import IMAGE, REFLECTION

    blocks = []
    for center, axes in zip(fixture.array.centers, fixture.array.axes, strict=True):
        direct = green.green(fixture.points - center)
        reflected = green.green(fixture.points - center * REFLECTION) * IMAGE
        blocks.append((direct + reflected) @ axes.T)
    fixture.drive = np.concatenate(blocks, axis=2)
    fixture.rx = -fixture.h**3 * fixture.drive.reshape(-1, fixture.array.nport).T
    return fixture
