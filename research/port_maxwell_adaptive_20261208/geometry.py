"""Continuous PEC-cavity specimens, physical aperture modes, and inversion basis."""

from itertools import product

import numpy as np


LENGTHS = {2: (1.12, .92), 3: (1.2, 1.2, 1.2)}
WIDTHS = {2: (.058, .047), 3: (.055, .054, .047)}
ROI = {2: .29, 3: .31}
CENTERS = {
    2: ((-.420, .044), (.029, -.367), (.419, -.064), (-.043, .365)),
    3: ((-.278, -.216, .425), (.253, -.207, .431), (-.241, .241, .415),
        (.239, .267, .407), (.480, .025, .122), (-.037, -.478, .173)),
}
POLARIZATIONS = {2: ((0, 1),) * 4, 3: ((0, 1),) * 4 + ((1, 2), (0, 2))}
NAMES = {
    2: ('concave_polygon', 'turned_corner', 'ellipse', 'graded_ellipse', 'eccentric_ring', 'eccentric_core_shell'),
    3: ('sphere', 'turned_ellipsoid', 'eccentric_core_shell', 'graded_ellipsoid', 'overlapping_bars'),
}
FIT_FREQUENCIES = (.88, 1.)
HELD_FREQUENCY = 1.12
FREQUENCIES = (*FIT_FREQUENCIES, HELD_FREQUENCY)
N_FIT = {2: 6, 3: 8}
REFERENCE = {2: 128, 3: 48}
REFINEMENT = {2: 192, 3: 64}
INVERSION = {2: (32, 48), 3: (16, 24)}
KNOTS = {2: 9, 3: 6}  # includes the fixed zero-valued exterior boundary
ALPHA_MAX = 7.0
SEED = 2026120805


def rotation(angles):
    if np.ndim(angles) == 0:
        z = np.deg2rad(angles)
        c, s = np.cos(z), np.sin(z)
        return np.array([[c, -s], [s, c]])
    z, y, x = np.deg2rad(angles)
    a, b, c = np.cos((z, y, x))
    u, v, w = np.sin((z, y, x))
    return (np.array([[a, -u, 0], [u, a, 0], [0, 0, 1]])
            @ np.array([[b, 0, v], [0, 1, 0], [-v, 0, b]])
            @ np.array([[1, 0, 0], [0, c, -w], [0, w, c]]))


def radial(points, scales):
    return np.sum((points / scales)**2, axis=-1)


def box(points, low, high):
    return np.all((points >= low) & (points <= high), axis=-1)


def polygon(points, vertices):
    x, y = np.moveaxis(points, -1, 0)
    inside = np.zeros(x.shape, dtype=bool)
    for (x1, y1), (x2, y2) in zip(vertices, (*vertices[1:], vertices[0])):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < x1 + (x2 - x1) * (y - y1) / (y2 - y1))
    return inside


def te_material(index, p):
    if index == 0:
        vertices = ((-.225, -.132), (.131, -.161), (.097, -.039), (.219, .134), (-.112, .148), (-.052, .018))
        return 3.15 * polygon(p, vertices)
    if index == 1:
        q = (p - [.023, .012]) @ rotation(-19)
        shape = box(q, [-.194, -.119], [.178, -.028]) | box(q, [-.194, -.119], [-.092, .173])
        return 6.9 * shape
    if index == 2:
        return 2.45 * (radial((p - [-.038, .031]) @ rotation(31), [.217, .083]) <= 1)
    if index == 3:
        q = (p - [.067, -.044]) @ rotation(-43)
        return (5.4 + .90 * q[..., 0] / .168) * (radial(q, [.168, .071]) <= 1)
    if index == 4:
        outer = radial(p - [-.029, -.021], [.202, .202]) <= 1
        inner = radial(p - [.027, -.043], [.105, .105]) <= 1
        return 5.7 * (outer & ~inner)
    q = (p - [.034, .018]) @ rotation(24)
    outer = radial(q, [.218, .170]) <= 1
    inner = radial(q - [.052, .026], [.105, .079]) <= 1
    return outer * np.where(inner, 6.6, 2.8)


def vector_material(index, p):
    if index == 0:
        return 2. * (radial(p - [-.078, .048, .016], [.172]*3) <= 1)
    if index == 1:
        q = (p - [.055, -.052, .027]) @ rotation((28, -20, 14))
        return 6.35 * (radial(q, [.222, .137, .104]) <= 1)
    if index == 2:
        q = (p - [.015, .011, -.025]) @ rotation((21, -13, 12))
        outer = radial(q, [.225, .178, .158]) <= 1
        inner = radial(q - [.048, -.024, .016], [.115, .097, .083]) <= 1
        return outer * np.where(inner, 6.9, 3.45)
    if index == 3:
        q = (p - [.006, -.018, .048]) @ rotation((-17, 11, 25))
        return 6.1 * np.maximum(1 - radial(q, [.237, .197, .173]), 0)**2
    q = (p - [.024, -.018, -.014]) @ rotation((33, 15, -11))
    first = box(q, [-.207, -.043, .006], [.188, .043, .078])
    second = box(q, [-.052, -.171, -.069], [.039, .190, .018])
    return np.maximum(4.65 * first, 6.7 * second)


def material(dimension, index):
    if not 0 <= index < len(NAMES[dimension]):
        raise IndexError(index)
    evaluator = te_material if dimension == 2 else vector_material

    def evaluate(*coordinates):
        points = coordinates[0] if len(coordinates) == 1 else np.stack(np.broadcast_arrays(*coordinates), axis=-1)
        return evaluator(index, np.asarray(points))

    return evaluate


def field_grid(dimension, n):
    axes = [(np.arange(n) + .5) * (length / n) - length / 2 for length in LENGTHS[dimension]]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)


def basis(coordinates):
    """Tensor hats with a tied zero boundary. Input points are flattened internally."""
    dimension = coordinates.shape[-1]
    knots = KNOTS[dimension]
    half = ROI[dimension]
    h = 2 * half / (knots - 1)
    centers = np.linspace(-half, half, knots)[1:-1]
    x = coordinates.reshape(-1, dimension)
    shapes = np.maximum(1. - np.abs(x[..., None] - centers) / h, 0.)
    if dimension == 2:
        values = np.einsum('ni,nj->nij', shapes[:, 0], shapes[:, 1])
    else:
        values = np.einsum('ni,nj,nk->nijk', shapes[:, 0], shapes[:, 1], shapes[:, 2])
    return values.reshape(len(x), -1)


def basis_values(coordinates, coefficients):
    """Same continuous basis evaluated without an all-voxel dense design matrix."""
    dimension = coordinates.shape[-1]
    x = coordinates.reshape(-1, dimension)
    width = KNOTS[dimension] - 1
    values = np.pad(coefficients.reshape((width - 1,) * dimension), 1)
    positions = (x + ROI[dimension]) * (width / (2 * ROI[dimension]))
    lower = np.clip(np.floor(positions).astype(int), 0, width - 1)
    weight = positions - lower
    result = np.zeros(len(x))
    for corner in product((0, 1), repeat=dimension):
        index = lower + corner
        factors = np.where(corner, weight, 1 - weight)
        result += np.prod(factors, axis=1) * values[tuple(index.T)]
    result[np.any((positions < 0) | (positions > width), axis=1)] = 0.
    return result.reshape(coordinates.shape[:-1])
