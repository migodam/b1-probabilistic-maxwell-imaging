"""Frozen geometry, acquisition time, switch characteristics and label-free codes."""

from itertools import product

import numpy as np

from network import load, real_rows, upper_jac, z_to_s


SEED = 2026120903
FREQUENCY = 1.0
H2_FREQUENCY = 1.12
HARDWARE_FREQUENCY_HZ = 3e9
TIME_SECONDS = 12.
SOURCE_OVERHEAD = .001
PATTERN_OVERHEAD = .008
REFERENCE_DWELL = .100
BLANK_DWELL = .040
NB_BLANK = 6
HOLDOUT_SIGMA = 2e-4 / np.sqrt(2)
MAIN_SNR = 65
MAIN_RON = 3.5
K_VALUES = (10, 30, 60)
HARDWARE_SNR = (45, 55, 65, 75, 85, 95)
ACTIVE = {'te': {2: (2, 9), 4: (2, 6, 9, 13)},
          '3d': {2: (1, 8), 4: (1, 4, 7, 8)}}
PORTS = {'te': 16, '3d': 12}
NAMES = {'te': ('turned_ellipse', 'unequal_doublet', 'offset_ring', 'elbow',
                'graded_lens', 'tapered_wedge'),
         '3d': ('oblique_ellipsoid', 'offset_unequal_spheres', 'eccentric_shell',
                'crossed_bars', 'graded_capsule', 'three_lobes')}


def time_budget(na, k, snr, mode='internal', n_blank=NB_BLANK):
    """Serial transmit, parallel receive; every charged operation is recorded."""
    if mode == 'full':
        n_blank = 0
    pattern_overhead = PATTERN_OVERHEAD if mode in ('internal', 'switched_external') else 0.
    blank_seconds = n_blank * (pattern_overhead + na * (SOURCE_OVERHEAD + BLANK_DWELL))
    switch_seconds = k * pattern_overhead
    source_seconds = k * na * SOURCE_OVERHEAD
    dwell = (TIME_SECONDS - blank_seconds - switch_seconds - source_seconds) / (k * na)
    if dwell <= 0:
        raise ValueError('switch and calibration schedule exceeds time budget')
    base = 10.**(-snr/20.) / np.sqrt(2)
    return dict(time_s=TIME_SECONDS, blank_s=blank_seconds, switch_s=switch_seconds,
                source_s=source_seconds, dwell_s=dwell, target_integration_s=k*na*dwell,
                thermal_sigma=base*np.sqrt(REFERENCE_DWELL/dwell),
                blank_sigma=base*np.sqrt(REFERENCE_DWELL/BLANK_DWELL))


def loads(codes, frequency=1.0, ron=MAIN_RON, loss=0., tolerance=None):
    """Power reflection coefficients of three finite, passive PIN termination states.

    Element tolerance has shape (ports, 3 states, 3 factors) and is held fixed
    across a complete session. The three factors affect R, L, and C.
    """
    codes = np.asarray(codes, dtype=int)
    n = codes.shape[1]
    factors = np.ones((n, 3, 3)) if tolerance is None else np.asarray(tolerance)
    omega = 2 * np.pi * HARDWARE_FREQUENCY_HZ * frequency
    l_impedance = -1j * omega * .6e-9 * factors[:, :, 1]
    c_mid = 1 / (2 * np.pi * HARDWARE_FREQUENCY_HZ * 50)
    impedance = l_impedance.copy()
    impedance[:, 0] += ron * factors[:, 0, 0]
    impedance[:, 1] += ron * factors[:, 1, 0] + 1j / (omega * c_mid * factors[:, 1, 2])
    impedance[:, 2] += 1 / (1 / (1e5 * factors[:, 2, 0])
                              - 1j * omega * .15e-12 * factors[:, 2, 2])
    gamma = (impedance - 50) / (impedance + 50)
    return gamma[np.arange(n)[None], codes] * 10.**(-loss/20.)


def noise(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def wave_noise(rng, k, na):
    """One complex receiver sample per independent upper-triangular entry."""
    a, b = np.triu_indices(na)
    out = np.empty((k, na, na), complex)
    out[:, a, b] = out[:, b, a] = noise(rng, (k, len(a)))
    return out


def material(model, specimen, samples=5):
    """Average a continuous specimen over each material cell, independently of grid."""
    axes = [((axis - axis.mean()) / ((axis[-1] - axis[0]) / (len(axis)-1)*len(axis)/2))
            for axis in model.axes]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
    offsets = (np.arange(samples)+.5)/samples - .5
    result = np.zeros(model.shape)
    for offset in product(offsets, repeat=len(axes)):
        coords = grid + np.asarray(offset)*2/np.asarray(model.shape)
        if len(axes) == 2:
            coords = coords[..., ::-1]
        result += specimen_value(coords, specimen)
    return result / samples**len(axes)


def _ellipsoid(coords, center, radii, angle=0.):
    point = (coords - center).copy()
    c, s = np.cos(angle), np.sin(angle)
    point[..., 0], point[..., 1] = (c*point[..., 0] + s*point[..., 1],
                                  -s*point[..., 0] + c*point[..., 1])
    return np.sum((point/radii)**2, axis=-1)


def _bar(coords, center, width, angle=0.):
    point = (coords - center).copy()
    c, s = np.cos(angle), np.sin(angle)
    point[..., 0], point[..., 1] = (c*point[..., 0] + s*point[..., 1],
                                  -s*point[..., 0] + c*point[..., 1])
    return np.all(np.abs(point) <= width, axis=-1)


def specimen_value(coords, case):
    if coords.shape[-1] == 2:
        x, y = np.moveaxis(coords, -1, 0)
        if case == -1:
            r = _ellipsoid(coords, (-.05, .12), (.62, .51), .3)
            return 1.65*np.maximum(1-r, 0)**1.3
        if case == 0:
            return 2.4*(_ellipsoid(coords, (-.17, .11), (.55, .29), .67) <= 1)
        if case == 1:
            return (1.85*(_ellipsoid(coords, (-.43, -.24), (.27, .39), .2) <= 1)
                    + 2.8*(_ellipsoid(coords, (.36, .26), (.24, .28), .5) <= 1))
        if case == 2:
            outer = _ellipsoid(coords, (.05, -.04), (.61, .53), .35)
            inner = _ellipsoid(coords, (.16, .015), (.31, .28), .1)
            return 1.65*((outer <= 1) & (inner > 1))
        if case == 3:
            first = _bar(coords, (-.29, -.06), (.18, .60), -.21)
            second = _bar(coords, (.065, -.425), (.47, .145), -.11)
            return 2.7*(first | second)
        if case == 4:
            r = _ellipsoid(coords, (.08, .02), (.63, .40), -.46)
            return 2.5*np.maximum(1-r, 0)**1.15*(1 + .45*x - .22*y)
        return 2.1*((x >= -.60) & (y >= -.46+.41*x) & (y <= .61-.78*x) & (x <= .55))
    x, y, z = np.moveaxis(coords, -1, 0)
    if case == -1:
        r = _ellipsoid(coords, (-.03, .13, -.08), (.63, .55, .66), .3)
        return 1.65*np.maximum(1-r, 0)**1.1
    if case == 0:
        return 2.55*(_ellipsoid(coords, (.08, -.08, -.14), (.66, .41, .53), .64) <= 1)
    if case == 1:
        return (2.2*(_ellipsoid(coords, (-.34, -.21, .22), (.37, .34, .36)) <= 1)
                + 2.85*(_ellipsoid(coords, (.36, .20, -.23), (.36, .32, .36)) <= 1))
    if case == 2:
        outer = _ellipsoid(coords, (-.02, .075, .09), (.66, .57, .59))
        inner = _ellipsoid(coords, (.11, .155, .14), (.32, .33, .36))
        return 1.85*((outer <= 1) & (inner > 1)) + 3.2*(inner <= 1)
    if case == 3:
        first = _bar(coords, (-.18, -.16, .045), (.19, .61, .27), -.3)
        second = _bar(coords, (.075, .20, -.12), (.53, .18, .24), .39)
        return 2.5*(first | second)
    if case == 4:
        r = _ellipsoid(coords, (.12, - .08, .045), (.46, .68, .49), -.26)
        return 2.75*np.maximum(1-r, 0)**.8*(1 + .32*y - .23*z)
    first = _ellipsoid(coords, (-.31, .27, -.26), (.34, .30, .33)) <= 1
    second = _ellipsoid(coords, (.34, .19, -.19), (.36, .36, .34)) <= 1
    third = _ellipsoid(coords, (.02, -.31, .25), (.39, .32, .36)) <= 1
    return 1.7*first + 2.05*second + 2.65*third


def _distinct_codes(rng, n, count, states=(0, 1, 2), exclude=()):
    seen = {tuple(row) for row in exclude}
    keep = []
    while len(keep) < count:
        row = tuple(rng.choice(states, size=n))
        if row not in seen:
            keep.append(row)
            seen.add(row)
    return np.asarray(keep, dtype=np.int8)


def codebook(model, active, rng):
    """Nested greedy log-det designs on empty-fixture material sensitivity."""
    x = np.zeros(np.prod(model.shape))
    s, jac = z_to_s(*model.forward(x, jac=True))
    _, _, vh = np.linalg.svd(real_rows(upper_jac(jac)), full_matrices=False)
    basis = vh[:24].T.copy()
    nb = model.ports - len(active)
    candidates = _distinct_codes(rng, nb, 192)
    _, j = load(s, active, loads(candidates), jac @ basis)
    j = upper_jac(j)
    obs = np.concatenate((j.real, j.imag), axis=1)
    scale = max(np.max(np.linalg.norm(obs, axis=(1, 2))), 1e-12)
    obs = obs / scale
    precision = .0025 * np.eye(basis.shape[-1])
    mask = np.ones(len(obs), dtype=bool)
    picked = []
    for _ in range(max(K_VALUES)):
        variance = np.linalg.inv(precision)
        gram = (obs @ variance) @ obs.transpose(0, 2, 1)
        score = np.linalg.slogdet(np.eye(gram.shape[-1]) + gram)[1]
        score[~mask] = -np.inf
        i = int(np.argmax(score))
        picked.append(i)
        mask[i] = False
        precision += obs[i].T @ obs[i]
    fit = candidates[picked]
    blank = _distinct_codes(rng, nb, NB_BLANK, exclude=fit)
    held = _distinct_codes(rng, nb, 8, exclude=np.concatenate((fit, blank)))
    binary = _distinct_codes(rng, nb, 60, states=(0, 2))
    return fit, blank, held, binary
