"""Continuous synthetic materials and comparable real Cartesian material bases."""

from functools import lru_cache

import numpy as np


SIDE = 2.0
K = 2 * np.pi
CHI_MAX = 6.5
SHAPES = ('gaussian', 'ellipse', 'shell', 'corner_gap', 'sparse')
TITLES = ('Smooth Gaussian', 'Step ellipse', 'Sharp-cavity shell', 'Corner and thin gap', 'Separated bodies')
GRIDS = (24, 32)
NOISE = .05
NOISE_SEED = 2026120202
ACTIVE_MODES = 81
INTERFACE_SHAPES = ('shell', 'corner_gap')
FIELD_SOURCES = np.array([2, 5, 8])

OUTER_SHELL = (-.035, .025, .70, .57, .19)
CAVITY = np.array([[-.32, -.18], [.14, -.255], [.36, -.10], [.103, .014],
                   [.265, .27], [-.20, .23], [-.36, .10]])
POLYGON = np.array([[-.72, -.37], [.555, -.295], [-.54, .285], [-.675, .071]])
DISKS = ((-.51, .34, .103, 4.5), (.50, .29, .074, 6.2),
         (.36, -.48, .114, 5.2), (-.30, -.37, .064, 6.8))


def acquisition():
    theta = np.arange(18) * (2 * np.pi / 18) + .17
    angle = np.arange(36) * (2 * np.pi / 36) + .041
    xy = 2.3 * np.column_stack((np.cos(angle), np.sin(angle)))
    pol = np.column_stack((-np.sin(angle), np.cos(angle)))
    return theta, xy, pol, np.flatnonzero(np.arange(18) % 3 != 1), np.flatnonzero(np.arange(36) % 3 != 1)


def ellipse_radius(x, y, cx, cy, a, b, angle):
    c, s = np.cos(angle), np.sin(angle)
    x, y = x - cx, y - cy
    return ((c * x + s * y) / a) ** 2 + ((-s * x + c * y) / b) ** 2


def polygon_mask(x, y, vertices):
    x, y = np.broadcast_arrays(x, y)
    inside = np.zeros(x.shape, dtype=bool)
    for first, second in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
        x0, y0 = first
        x1, y1 = second
        if y0 == y1:
            continue
        near = (y > y0) != (y > y1)
        crossing = (x1 - x0) * (y - y0) / (y1 - y0) + x0
        inside ^= near & (x < crossing)
    return inside


def strip_vertices(center_y):
    corners = np.array([[-.54, -.023], [.54, -.023], [.54, .023], [-.54, .023]])
    a = .126
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return corners @ rotation.T + np.array([.09, center_y])


STRIPS = (strip_vertices(.392), strip_vertices(.479))


def contrast(name, x, y):
    """Physical epsilon minus one at arbitrary broadcast-compatible coordinates."""
    if name == 'gaussian':
        r = np.sqrt(ellipse_radius(x, y, -.13, .12, .217, .148, -.52))
        taper = .5 + .5 * np.cos(np.pi * np.clip((r - 3.) / .8, 0., 1.))
        return 2.25 * np.exp(-r ** 2 / 2) * taper
    if name == 'ellipse':
        return 3.0 * (ellipse_radius(x, y, .12, -.10, .55, .33, .41) <= 1.)
    if name == 'shell':
        return 5.4 * ((ellipse_radius(x, y, *OUTER_SHELL) <= 1.) & ~polygon_mask(x, y, CAVITY))
    if name == 'corner_gap':
        main = 4.8 * polygon_mask(x, y, POLYGON)
        return main + 5.8 * (polygon_mask(x, y, STRIPS[0]) | polygon_mask(x, y, STRIPS[1]))
    if name == 'sparse':
        return sum((eps - 1.) * ((x - x0) ** 2 + (y - y0) ** 2 < radius ** 2)
                   for x0, y0, radius, eps in DISKS)
    raise ValueError(name)


def geometry(name):
    return lambda x, y: (1. + contrast(name, x, y),)


def cell_geometry(m):
    m = np.asarray(m, dtype=float)
    n = int(np.sqrt(m.size))
    eps = 1. + m.reshape(n, n)

    def lookup(x, y):
        ix = np.floor((x / SIDE + .5) * n).astype(int)
        iy = np.floor((y / SIDE + .5) * n).astype(int)
        valid = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        return (np.where(valid, eps[iy.clip(0, n - 1), ix.clip(0, n - 1)], 1.),)

    return lookup


def moments(name, n, sub=32):
    """Physical-cell mean, mean square, and target fractions from mid-point quadrature."""
    axis = ((np.arange(n * sub) + .5) / (n * sub) - .5) * SIDE
    x, y = axis[None, :], axis[:, None]
    image = contrast(name, x, y)

    def mean_cell(value):
        return np.asarray(value).reshape(n, sub, n, sub).mean(axis=(1, 3)).ravel()

    inside = image >= (.225 if name == 'gaussian' else .01)
    cavity = mean_cell(polygon_mask(x, y, CAVITY)) if name == 'shell' else np.zeros(n * n)
    return dict(mean=mean_cell(image), square=mean_cell(image ** 2),
                frac=mean_cell(inside), inside_mean=mean_cell(inside * image),
                inside_square=mean_cell(inside * image**2), cavity=cavity)


def interface_samples(name, per_wavelength=210):
    """Analytic locations and normals. Normals point from dielectric to air."""
    pts, normals, groups, measures = [], [], [], []

    def add(points, normal, label, ds):
        count = len(points)
        pts.extend(points)
        normals.extend(normal)
        groups.extend([label] * count)
        measures.extend(np.broadcast_to(ds, (count,)))

    def polygon(vertices, label, cavity=False):
        nxt = np.roll(vertices, -1, axis=0)
        orientation = np.sign(np.sum(vertices[:, 0] * nxt[:, 1] - vertices[:, 1] * nxt[:, 0]))
        for i, (a, b) in enumerate(zip(vertices, nxt, strict=True)):
            delta = b - a
            length = np.linalg.norm(delta)
            trimmed = min(.034, .235 * length)
            span = length - 2 * trimmed
            count = max(2, int(span * per_wavelength))
            t = (trimmed + (np.arange(count) + .5) / count * span) / length
            normal = orientation * np.array([delta[1], -delta[0]]) / length
            if cavity:
                normal = -normal
            add(a + t[:, None] * delta, np.tile(normal, (count, 1)), f'{label}{i}', span / count)

    if name == 'shell':
        cx, cy, a, b, angle = OUTER_SHELL
        step = 2 * np.pi / 640
        t = (np.arange(640) + .5) * step
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        out = np.column_stack((a * np.cos(t), b * np.sin(t))) @ rotation.T + [cx, cy]
        nvec = np.column_stack((np.cos(t) / a, np.sin(t) / b)) @ rotation.T
        add(out, nvec / np.linalg.norm(nvec, axis=1, keepdims=True), 'outer',
            np.hypot(a * np.sin(t), b * np.cos(t)) * step)
        polygon(CAVITY, 'cavity', cavity=True)
    elif name == 'corner_gap':
        polygon(POLYGON, 'poly')
        for i, vertices in enumerate(STRIPS):
            polygon(vertices, f'strip{i}-')
    else:
        raise ValueError(name)
    return np.asarray(pts), np.asarray(normals), np.asarray(groups), np.asarray(measures)


@lru_cache(maxsize=2)
def fourier_matrix(n):
    t = 2 * np.pi * (np.arange(n) + .5) / n
    vectors = [np.full(n, 1 / np.sqrt(n))]
    for i in range(1, 5):
        vectors.extend([np.sqrt(2 / n) * np.cos(i * t), np.sqrt(2 / n) * np.sin(i * t)])
    q = np.column_stack(vectors)
    return np.kron(q, q)


@lru_cache(maxsize=2)
def haar_matrix(n):
    """Three dyadic Haar levels, with a global mean and orthogonal coarse means."""
    columns, coarse = [], []
    for y in range(0, n, 8):
        for x in range(0, n, 8):
            item = np.zeros((n, n))
            item[y:y + 8, x:x + 8] = 1. / 8
            coarse.append(item.ravel())
    nc = len(coarse)
    helmert = np.zeros((nc, nc))
    helmert[:, 0] = 1 / np.sqrt(nc)
    for i in range(1, nc):
        scale = 1 / np.sqrt(i * (i + 1))
        helmert[:i, i] = scale
        helmert[i, i] = -i * scale
    columns.extend((np.column_stack(coarse) @ helmert).T)
    for width in (8, 4, 2):
        half = width // 2
        signs = np.r_[np.ones(half), -np.ones(half)]
        ones = np.ones(width)
        tiles = (np.outer(signs, ones), np.outer(ones, signs), np.outer(signs, signs))
        for y in range(0, n, width):
            for x in range(0, n, width):
                for tile in tiles:
                    item = np.zeros((n, n))
                    item[y:y + width, x:x + width] = tile / width
                    columns.append(item.ravel())
    return np.column_stack(columns)


def select_haar(n, proxy):
    coeff = np.abs(haar_matrix(n).T @ np.asarray(proxy).ravel())
    best = np.argsort(-coeff[1:], kind='stable')[:ACTIVE_MODES - 1] + 1
    return np.r_[0, np.sort(best)]


def fixed_haar(n):
    """Fixed support with preference for larger scales, independent of every specimen."""
    n_full = n * n
    counts = [(n // 8)**2, 3 * (n // 8)**2, 3 * (n // 4)**2, 3 * (n // 2)**2]
    splits = np.r_[0, np.cumsum(counts)]
    if splits[-1] != n_full:
        raise ValueError('The Haar contract requires n divisible by eight')
    indices = []
    rng = np.random.default_rng(2026120203 + n)
    for start, stop in zip(splits[:-1], splits[1:], strict=True):
        choices = np.arange(start, stop)
        need = ACTIVE_MODES - len(indices)
        if len(choices) > need:
            choices = np.sort(rng.choice(choices, size=need, replace=False))
        indices.extend(choices)
    return np.asarray(indices)


class Material:
    """Real orthonormal coordinates, with all decoded cells in 0 <= chi <= 6.5."""

    def __init__(self, n, kind, support=None):
        self.n, self.kind = n, kind
        self.lo, self.hi = 0., CHI_MAX
        self.support = support
        if kind == 'pulse':
            self.Q = None
        elif kind == 'fourier':
            self.Q = fourier_matrix(n)
        elif kind in ('haar', 'haar_oracle') and support is not None:
            self.Q = haar_matrix(n)[:, support].copy()
        else:
            raise ValueError(f'Unknown basis or missing Haar support: {kind}')
        self.dim = n * n if self.Q is None else self.Q.shape[1]

    def encode(self, m):
        m = np.asarray(m, dtype=float).ravel()
        return m.copy() if self.Q is None else self.Q.T @ m

    pull = encode

    def decode(self, c):
        return np.asarray(c).copy() if self.Q is None else self.Q @ c

    def box(self, c):
        """Cheap feasible contraction preserving every declared basis mode."""
        if self.Q is None:
            return np.clip(c, self.lo, self.hi)
        m = self.decode(c)
        if m.min() >= self.lo and m.max() <= self.hi:
            return c.copy()
        mean = np.mean(m)
        center = np.clip(mean, self.lo, self.hi)
        spread = m - mean
        low, high = -spread.min(), spread.max()
        factor = min(1., (center - self.lo) / low if low > 0 else 1.,
                     (self.hi - center) / high if high > 0 else 1.)
        feasible = c * (factor * (1 - 4 * np.finfo(float).eps))
        feasible[0] += (center - mean * factor * (1 - 4 * np.finfo(float).eps)) * self.n
        return feasible

    def project(self, mean, tolerance=2e-9, max_iter=12000):
        """Dykstra projection onto the material subspace intersected with the box."""
        mean = np.asarray(mean).ravel()
        c = self.encode(mean)
        raw = self.decode(c)
        violation = max(0., self.lo - raw.min(), raw.max() - self.hi)
        if self.Q is None or violation <= tolerance:
            return self.box(c), dict(iterations=0, primal=float(violation), step=0., gap=0.,
                                     raw_min=float(raw.min()), raw_max=float(raw.max()))
        # The subsequent box correction only modifies the intersection iterate.
        dual = np.zeros_like(mean)
        last = raw
        for index in range(1, max_iter + 1):
            in_box = np.clip(last + dual, self.lo, self.hi)
            dual += last - in_box
            c = self.Q.T @ in_box
            projected = self.Q @ c
            primal = np.max(np.abs(projected - in_box))
            step = np.max(np.abs(projected - last))
            last = projected
            if max(primal, step) <= tolerance:
                break
        feasible = self.box(c)
        target = self.encode(mean)
        qt_dual = self.Q.T @ dual
        upper = .5 * np.linalg.norm(feasible - target) ** 2
        lower = target @ qt_dual - .5 * (qt_dual @ qt_dual) - self.hi * np.maximum(dual, 0.).sum()
        gap = max(0., upper - max(0., lower))
        return feasible, dict(iterations=index, primal=float(primal), step=float(step), gap=float(gap),
                              raw_min=float(raw.min()), raw_max=float(raw.max()))


def errors(m, stat):
    """Continuous-domain L2 relative to contrast, including within-cell variance."""
    m = np.asarray(m).ravel()
    e2 = stat['square'] - 2 * m * stat['mean'] + m**2
    in2 = stat['inside_square'] - 2 * m * stat['inside_mean'] + m**2 * stat['frac']
    ref = np.sum(stat['square'])
    return dict(material_rel=float(np.sqrt(max(0., e2.sum()) / ref)),
                inside_rel=float(np.sqrt(max(0., in2.sum()) / stat['inside_square'].sum())),
                background_rel=float(np.sqrt(max(0., (e2 - in2).sum()) / ref)),
                cavity_rms=(float(np.sqrt((m**2 @ stat['cavity']) / stat['cavity'].sum()))
                            if stat['cavity'].sum() else None))
