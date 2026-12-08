"""Continuous cylinder transmission, with electric and magnetic point bases on both sides."""
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from fresnel_dbim import _basis, transverse_dyadic


# (azimuths, wall levels, cap rings) for equivalent sources and independent collocation.
LEVELS = (
    ((8, 3, 1), (12, 5, 2)),
    ((12, 4, 2), (16, 6, 4)),
    ((16, 5, 2), (20, 8, 5)),
)
RIDGE = 1e-8


@lru_cache(maxsize=24)
def unit_surface(rule, phase, radiation=False):
    """Normalized cylindrical wall and both disks, with the rim excluded from collocation."""
    nphi, nz, nr = rule
    phi = 2 * np.pi * (np.arange(nphi) + phase) / nphi
    c, s = np.cos(phi), np.sin(phi)
    one, zero = np.ones(nphi), np.zeros(nphi)
    radial = np.column_stack((c, s, zero))
    azimuth = np.column_stack((-s, c, zero))
    axis = np.column_stack((zero, zero, one))
    wall_z, wall_w = leggauss(nz)
    cap_r, cap_w = leggauss(nr)
    cap_r = np.sqrt((cap_r + 1) / 2)
    blocks = []
    for z, weight in zip(wall_z, wall_w, strict=True):
        blocks.append((radial + z * axis, azimuth, axis, one * weight, np.ones(nphi, dtype=bool)))
    for sign in (-1, 1):
        for r, weight in zip(cap_r, cap_w, strict=True):
            blocks.append((r * radial + sign * axis, radial, azimuth, one * weight / 4,
                           np.zeros(nphi, dtype=bool)))
        if radiation:
            # A single axial point near each cap enriches its center without a duplicate ring.
            blocks.append((sign * axis[:1], radial[:1], azimuth[:1], one[:1], np.zeros(1, dtype=bool)))
    return tuple(np.concatenate(column) for column in zip(*blocks, strict=True))


def chart(centre, basis, radius, half_length, rule, phase, shift=0., radiation=False):
    q, t1, t2, weight, wall = unit_surface(rule, phase, radiation)
    scale = (radius, radius, half_length)
    normal = q.copy()
    normal[wall, 2] = 0
    normal[~wall, :2] = 0
    normal[~wall, 2] = np.sign(normal[~wall, 2])
    weight = weight * np.where(wall, radius * half_length, radius**2)
    return (centre + (q * scale + shift * normal) @ basis,
            np.stack((t1 @ basis, t2 @ basis), axis=1), np.sqrt(weight / np.mean(weight)))


def dyadics(xp, points, poles, q):
    """G, curl(G)/q for exp(-i ωt), with G=(I+∇∇/q²) exp(iqr)/(4πr)."""
    delta = points[:, None, :] - poles[None, :, :]
    distance = xp.linalg.norm(delta, axis=2)
    unit = delta / distance[..., None]
    qr = q * distance
    green = xp.exp(1j * qr) / (4 * np.pi * distance)
    near = 1j / qr - 1 / qr**2
    dyad = unit[..., :, None] * unit[..., None, :]
    electric = green[..., None, None] * (
        (1 + near[..., None, None]) * xp.eye(3) - (1 + 3 * near[..., None, None]) * dyad
    )
    # Row vectors give output coordinates, column vectors give source orientation.
    cross = xp.cross(unit[..., :, None], xp.eye(3), axisa=-2, axisb=-2, axisc=-2)
    curl = (green * (1j - 1 / qr))[..., None, None] * cross
    return electric, curl


def traces(xp, points, tangent, pole, pole_tangent, k, index):
    e, curl = dyadics(xp, points, pole, k * index)
    e = xp.einsum('ntc,nsci,sji->ntsj', tangent, e, pole_tangent).reshape(len(points)*2, -1)
    curl = xp.einsum('ntc,nsci,sji->ntsj', tangent, curl, pole_tangent).reshape(len(points)*2, -1)
    # Two tangential moment directions for each of the electric and magnetic currents.
    return xp.concatenate((xp.concatenate((e, 1j*curl), axis=1),
                           index * xp.concatenate((-1j*curl, e), axis=1)))


def right_hand_side(xp, points, tangent, source, k, radius, tx_mode):
    direction, polarization = source
    tx, pol = xp.asarray(direction), xp.asarray(polarization)
    if tx_mode == 'plane':
        p = xp.exp(-1j * k * (points @ tx.T))[:, None, :]
        electric = (tangent @ pol.T) * p
        magnetic = (tangent @ xp.cross(-tx, pol).T) * p
    else:
        e, curl = dyadics(xp, points, radius * tx, k)
        # Normalize the dipole to unit transverse incident electric field at the scanner origin.
        norm = k*k / transverse_dyadic(radius, k)
        electric = xp.einsum('ntc,nscj,sj->nts', tangent, e, pol) * norm
        magnetic = xp.einsum('ntc,nscj,sj->nts', tangent, curl, pol) * (-1j*norm)
    return xp.concatenate((electric.reshape(-1, len(tx)), magnetic.reshape(-1, len(tx))))


def axis_frame(azimuth, elevation):
    a, e = np.deg2rad([azimuth, elevation])
    axis = np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
    cross = np.array([-np.sin(a), np.cos(a), 0.])
    return np.stack((cross, np.cross(axis, cross), axis))


class SurfaceSystem:
    def __init__(self, xp, shape, level, k, scanner, source, receiver, audit=False):
        import cupyx
        from cupyx.scipy.linalg import solve_triangular

        centre, frame, radius, half_length, epsilon = shape
        source_rule, fit_rule = LEVELS[level]
        scanner_radius, tx_mode = scanner
        offset = .23 * min(radius, half_length)
        pos_out, pos_tangent, _ = chart(centre, frame, radius, half_length, source_rule, .5, -offset, True)
        poles_out, pole_tangent = xp.asarray(pos_out), xp.asarray(pos_tangent)
        poles_in = xp.asarray(chart(centre, frame, radius, half_length, source_rule, .5, offset, True)[0])

        def problem(rule, phase):
            points, tangent, weights = (xp.asarray(x) for x in chart(centre, frame, radius, half_length,
                                                                     rule, phase))
            weight = xp.tile(xp.repeat(weights, 2), 2)
            index = np.sqrt(epsilon)
            out = traces(xp, points, tangent, poles_out, pole_tangent, k, 1.)
            inside = traces(xp, points, tangent, poles_in, pole_tangent, k, index)
            inp = right_hand_side(xp, points, tangent, source, k, scanner_radius, tx_mode)
            return xp.concatenate((out, -inside), axis=1), -inp, weight[:, None]

        matrix, right, weights = problem(fit_rule, 0.)
        A = matrix * weights
        b = right * weights
        scale = xp.linalg.norm(A, axis=0)
        A /= scale
        gram = A.conj().T @ A
        diag = xp.arange(len(gram))
        gram[diag, diag] += RIDGE
        with cupyx.errstate(linalg='raise'):
            factor = xp.linalg.cholesky(gram)
        normalized = solve_triangular(factor, A.conj().T @ b, lower=True, check_finite=False)
        normalized = solve_triangular(factor, normalized, lower=True, trans='C', check_finite=False)
        coefficient = normalized / scale[:, None]
        n_out = 2 * len(poles_out)
        observation, curl = dyadics(xp, xp.asarray(receiver), poles_out, k)
        electric = xp.einsum('rsi,sji->rsj', observation[:, :, 2, :], pole_tangent)
        magnetic = xp.einsum('rsi,sji->rsj', curl[:, :, 2, :], pole_tangent)
        projected = xp.concatenate((-electric.reshape(len(receiver), n_out),
                                    -1j*magnetic.reshape(len(receiver), n_out)), axis=1)
        self.response = projected @ coefficient[:2*n_out]
        self.metadata = {'rows': matrix.shape[0], 'unknowns': matrix.shape[1],
                         'moment_directions': 'tangential electric and magnetic',
                         'ridge_after_column_normalization': RIDGE}
        if audit:
            def mismatch(system, rhs, w):
                jump = (system @ coefficient - rhs) * w
                rhs = rhs * w
                # Relative to incident traces, per excitation. Report H and E independently.
                e, h = (float(xp.max(xp.linalg.norm(j, axis=0) /
                                     xp.maximum(xp.linalg.norm(ref, axis=0), 1e-15)))
                        for j, ref in zip(xp.split(jump, 2), xp.split(rhs, 2), strict=True))
                return {'electric_max': e, 'magnetic_max': h}

            independent_rule = tuple(v+inc for v, inc in zip(fit_rule, (3, 1, 1), strict=True))
            self.metadata['collocation_jump'] = mismatch(matrix, right, weights)
            self.metadata['off_collocation_jump'] = mismatch(*problem(independent_rule, .37))


def rectangular_ports(keys, geometry):
    angles, inverse = np.unique(keys[:, [1, 2]], return_inverse=True, axis=0)
    receive, rows = np.unique(keys[:, 3], return_inverse=True)
    direction, pp, tp = _basis(angles[:, 0] + geometry.tx_az_offset_deg, angles[:, 1])
    has_tp = np.any(keys[:, 4] == 1)
    if has_tp:
        source = np.concatenate((direction, direction)), np.concatenate((pp, tp))
    else:
        source = direction, pp
    rx, _, _ = _basis(receive + geometry.rx_az_offset_deg, np.full(len(receive), 90))
    return source, rx * geometry.radius_m, inverse, rows, len(direction)
