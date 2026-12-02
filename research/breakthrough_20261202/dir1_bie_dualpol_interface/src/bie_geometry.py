"""Closed interfaces, collocation nodes, and panel product quadrature."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre


@dataclass(frozen=True)
class Boundary:
    """A loop with distinct region IDs on its geometrically inside/outside sides."""

    points: np.ndarray
    inside: int
    outside: int = 0
    kind: str = "smooth"
    panels: int | None = None
    grading: float = 1.0

    def __post_init__(self):
        points = np.array(self.points, dtype=float, copy=True)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError("At least three two-dimensional loop control points are required")
        if not np.isfinite(points).all():
            raise ValueError("Loop coordinates must be finite")
        if np.any(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) <= 0):
            raise ValueError("Adjacent loop vertices must be distinct, including closure")
        if self.inside <= 0 or self.outside < 0 or self.inside == self.outside:
            raise ValueError("Invalid bounded/unbounded region identifiers")
        if self.kind not in ("smooth", "polygon"):
            raise ValueError("Boundary kind must be smooth or polygon")
        if self.panels is not None and (not isinstance(self.panels, (int, np.integer))
                                        or self.panels < len(points)):
            raise ValueError("Refined panels must include all control-point intervals")
        if self.grading < 1 or not np.isfinite(self.grading):
            raise ValueError("Corner grading must be finite and at least one")
        points.flags.writeable = False
        object.__setattr__(self, "points", points)


@lru_cache(maxsize=48)
def _spline_basis(n):
    values = np.eye(n)
    return CubicSpline(np.arange(n + 1), np.vstack((values, values[:1])),
                       bc_type="periodic")


@lru_cache(maxsize=24)
def gauss(n):
    x, w = roots_legendre(n)
    return (x + 1) / 2, w / 2


def _panels(boundary):
    n = len(boundary.points)
    nt = boundary.panels or n
    counts = np.full(n, nt // n)
    counts[:nt % n] += 1
    lower, upper, edges = [], [], []
    for edge, count in enumerate(counts):
        t = np.linspace(0, 1, count + 1)
        if boundary.kind == "polygon" and boundary.grading != 1:
            t = np.where(t <= 0.5, (2 * t) ** boundary.grading / 2,
                         1 - (2 * (1 - t)) ** boundary.grading / 2)
        lower.extend(t[:-1] + edge)
        upper.extend(t[1:] + edge)
        edges.extend([edge] * count)
    return np.array(lower), np.array(upper), np.array(edges, dtype=int)


def _basis(t, edges, n, kind):
    if kind == "smooth":
        spline = _spline_basis(n)
        return spline(t), spline(t, 1)
    endpoint = np.eye(n)[edges]
    next_endpoint = np.eye(n)[(edges + 1) % n]
    slope = next_endpoint - endpoint
    return endpoint + (t - edges)[..., None] * slope, slope


def _rotate(x):
    return np.stack((x[..., 1], -x[..., 0]), axis=-1)


def _quadrature_geometry(basis, scale, orientation, points):
    pos_basis, tangent_basis = basis
    position = pos_basis @ points
    tangent = tangent_basis @ points
    speed = np.linalg.norm(tangent, axis=-1)
    if (speed <= 1e-14).any():
        raise ValueError("Degenerate boundary tangent")
    normal = orientation * _rotate(tangent) / speed[..., None]
    return position, normal, speed * scale, tangent, speed


@dataclass
class CurveNodes:
    x: np.ndarray
    n: np.ndarray
    w: np.ndarray
    tangent: np.ndarray
    speed: np.ndarray
    basis: tuple
    scale: np.ndarray
    orientation: np.ndarray

    @classmethod
    def create(cls, basis, scale, orientation, points):
        return cls(*_quadrature_geometry(basis, scale, orientation, points),
                   basis, scale, orientation)

    def variation(self, points_dot):
        pos_basis, tangent_basis = self.basis
        x_dot = pos_basis @ points_dot
        tangent_dot = tangent_basis @ points_dot
        speed_dot = np.sum(self.tangent * tangent_dot, axis=-1) / self.speed
        n_dot = (self.orientation * _rotate(tangent_dot)
                 - self.n * speed_dot[..., None]) / self.speed[..., None]
        return x_dot, n_dot, speed_dot * self.scale


class Geometry:
    def __init__(self, boundaries, order, near=True):
        self.boundaries = tuple(boundaries)
        if order < 2:
            raise ValueError("Panel quadrature order must be at least 2")
        self.order = order
        sizes = [len(boundary.points) for boundary in boundaries]
        control_starts = np.r_[0, np.cumsum(sizes)]
        self.control_slices = [slice(a, b) for a, b in
                               zip(control_starts[:-1], control_starts[1:])]
        self.points = np.concatenate([b.points for b in boundaries])
        # Concatenation gives one indexing convention for every interface and variation.
        data = [_panels(boundary) for boundary in boundaries]
        starts = np.r_[0, np.cumsum([len(d[0]) for d in data])]
        self.panel_loop = np.repeat(np.arange(len(boundaries)), np.diff(starts))
        self.panel_slices = [slice(a, b) for a, b in zip(starts[:-1], starts[1:])]
        self.node_slices = [slice(a * order, b * order)
                            for a, b in zip(starts[:-1], starts[1:])]
        self.lower, self.upper, self.edges = map(np.concatenate, zip(*data))
        self.panel_count = len(self.lower)
        self.span = self.upper - self.lower
        self.node_loop = np.repeat(self.panel_loop, order)
        self.loop_orientation = np.empty(len(boundaries))
        for i, boundary in enumerate(boundaries):
            x, y = boundary.points.T
            area2 = x @ np.roll(y, -1) - y @ np.roll(x, -1)
            if abs(area2) < 1e-14:
                raise ValueError("Degenerate loop area")
            self.loop_orientation[i] = np.sign(area2)
        self.nodes = self.at_panels(np.repeat(np.arange(self.panel_count), order),
                                    np.tile(gauss(order)[0], self.panel_count),
                                    np.tile(gauss(order)[1], self.panel_count))
        self.n_nodes = len(self.nodes.x)
        if near:
            self._correction()

    def at_panels(self, panels, t, w):
        panels, t, w = np.broadcast_arrays(panels, t, w)
        loops = self.panel_loop[panels]
        params = self.lower[panels] + self.span[panels] * t
        edges = self.edges[panels]
        basis = np.zeros((*t.shape, len(self.points)))
        tangent_basis = np.zeros_like(basis)
        for i, boundary in enumerate(self.boundaries):
            mask = loops == i
            if np.any(mask):
                control_slice = self.control_slices[i]
                pos, derivative = _basis(params[mask], edges[mask],
                                         len(boundary.points), boundary.kind)
                basis[mask, control_slice] = pos
                tangent_basis[mask, control_slice] = derivative
        orientation = self.loop_orientation[loops][..., None]
        return CurveNodes.create((basis, tangent_basis), w * self.span[panels],
                                 orientation, self.points)

    def _correction(self):
        g, _ = gauss(self.order)
        n = self.n_nodes
        p = self.panel_count
        node_panel = np.repeat(np.arange(p), self.order)
        a = self.at_panels(np.arange(p), 0.0, 1.0).x
        b = self.at_panels(np.arange(p), 1.0, 1.0).x
        chord = b - a
        chord2 = np.sum(chord * chord, axis=-1)
        if (chord2 <= 0).any():
            raise ValueError("Degenerate panel chord")
        displacement = self.nodes.x[:, None, :] - a[None, :, :]
        foot = np.clip(np.sum(displacement * chord, axis=-1) / chord2, 0, 1)
        miss = displacement - foot[..., None] * chord
        # Selection chooses a fixed quadrature stencil. It is constant within
        # each smooth branch of the discrete model, and may change at the cutoff.
        nearby = np.sum(miss * miss, axis=-1) < 0.35**2 * chord2[None, :]
        nearby[np.arange(n), node_panel] = True
        row, panel = np.where(nearby)
        self.correction_row = row
        self.correction_col = panel[:, None] * self.order + np.arange(self.order)
        own = node_panel[row] == panel
        q, w = gauss(max(12, 2 * self.order + 4))
        target_t = g[row % self.order, None]
        # The cubic map weakens the leading logarithmic singularity
        # from the product integral while avoiding cancellation at diagonal nodes.
        power = 3
        left = target_t * (1 - q**power)
        right = target_t + (1 - target_t) * q**power
        self_t = np.concatenate((left, right), axis=-1)
        self_w = np.concatenate((target_t * power * q**(power-1) * w,
                                 (1-target_t) * power * q**(power-1) * w), axis=-1)
        # For near off-panel pairs, two fixed endpoint-clustered subpanels.
        q2 = (1 - np.cos(np.pi * q)) / 2
        w2 = np.pi * np.sin(np.pi * q) * w / 2
        near_t = np.concatenate((q2 / 2, (1 + q2) / 2))
        near_w = np.tile(w2 / 2, 2)
        t = np.where(own[:, None], self_t, near_t)
        weights = np.where(own[:, None], self_w, near_w)
        self.correction_nodes = self.at_panels(panel[:, None], t, weights)
        self._self_offsets(own, row, panel, target_t, t)
        self.correction_interp = np.prod(np.where(
            np.eye(self.order, dtype=bool)[None, None],
            1.0,
            (t[..., None, None] - g[None, None, None, :])
            / (g[:, None] - g[None, :] + np.eye(self.order)),
        ), axis=-1)

    def _self_offsets(self, own, row, panel, target_t, t):
        """Stable d, d.n_x, and d.n_y evaluation when target lies on source panel."""
        self.self_correction_rows = np.flatnonzero(own)
        local_t = t[own]
        close_panels = panel[own]
        loops = self.panel_loop[close_panels]
        span = self.span[close_panels, None]
        h = span * (target_t[own] - local_t)
        sy_param = self.lower[close_panels, None] + span * local_t
        tx_param = self.lower[close_panels, None] + span * target_t[own]
        self_basis = self.correction_nodes.basis[1][own]
        dx_basis = h[..., None] * self_basis
        proj_x_basis = np.zeros_like(dx_basis)
        proj_y_basis = np.zeros_like(dx_basis)
        for i, boundary in enumerate(self.boundaries):
            mask = loops == i
            if boundary.kind == "polygon" or not np.any(mask):
                continue
            spline = _spline_basis(len(boundary.points))
            control = self.control_slices[i]
            h2 = h[mask, ..., None]**2 / 2
            h3 = h[mask, ..., None]**3 / 6
            cubic = h3 * spline(sy_param[mask], 3)
            left = h2 * spline(tx_param[mask], 2)
            right = h2 * spline(sy_param[mask], 2)
            proj_x_basis[mask, :, control] = -left + cubic
            proj_y_basis[mask, :, control] = right + cubic
            dx_basis[mask, :, control] += right + cubic
        self.close_basis = dx_basis, proj_x_basis, proj_y_basis

    def self_offsets(self, points):
        return tuple(basis @ points for basis in self.close_basis)

    def sample_loops(self, minimum=160):
        curves = []
        for panel_slice in self.panel_slices:
            panels = np.arange(panel_slice.start, panel_slice.stop)
            count = max(2, int(np.ceil(minimum / len(panels))))
            node_t = np.linspace(0, 1, count, endpoint=False)
            curves.append(self.at_panels(panels[:, None], node_t[None, :], 1.0)
                          .x.reshape(-1, 2))
        return curves

    def regions_at(self, points):
        regions = np.zeros(len(points), dtype=int)
        polygons = self.sample_loops()
        for _ in self.boundaries:
            for boundary, polygon in zip(self.boundaries, polygons):
                x, y = polygon.T
                x1, y1 = np.roll(polygon, -1, axis=0).T
                px, py = points.T[:, :, None]
                horizontal = np.where(np.abs(y1 - y) > 0, y1 - y, 1)
                crossing = ((y > py) != (y1 > py)) & (
                    px < x + (py - y) * (x1 - x) / horizontal)
                inside = (np.sum(crossing, axis=1) % 2) != 0
                regions[inside & (regions == boundary.outside)] = boundary.inside
        return regions
