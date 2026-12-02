"""Continuous nested curves and Boolean events for the blind BIE inverse."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline
from shapely import STRtree, distance as segment_distance, linestrings
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union
from shapely.validation import explain_validity


@dataclass(frozen=True)
class Curve:
    points: np.ndarray
    epsilon: float


def signed_area(points):
    return float(0.5 * np.sum(
        points[:, 0] * np.roll(points[:, 1], -1)
        - points[:, 1] * np.roll(points[:, 0], -1)
    ))


def spline(points):
    return CubicSpline(np.linspace(0.0, 1.0, len(points) + 1),
                       np.vstack((points, points[0])), bc_type='periodic', axis=0)


def sampled(curve, factor=6):
    return spline(curve.points)(np.arange(factor * len(curve.points)) / (factor * len(curve.points)))


def resample(points, count):
    points = np.asarray(points, dtype=float)
    if np.linalg.norm(points[0] - points[-1]) < 1e-12:
        points = points[:-1]
    points = points if signed_area(points) > 0 else points[::-1]
    closed = np.vstack((points, points[0]))
    segment = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    keep = np.r_[True, segment > 1e-13]
    closed = closed[keep]
    arc = np.r_[0.0, np.cumsum(segment)][keep]
    t = np.arange(count) * arc[-1] / count
    return np.column_stack([np.interp(t, arc, closed[:, j]) for j in range(2)])


def circle(center, radius, epsilon, count=12):
    t = 2 * np.pi * np.arange(count) / count
    points = np.asarray(center) + radius * np.column_stack((np.cos(t), np.sin(t)))
    return Curve(points, float(epsilon))


def polygon(curve):
    return Polygon(sampled(curve))


def normals(curve):
    points = curve.points
    t = np.arange(len(points)) / len(points)
    tangent = spline(points)(t, 1)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    return normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _within_piece_crossing(function):
    """Find distinct parameters that map to the same point of one cubic."""
    width = np.diff(function.x)[:, None]
    cubic, quadratic, linear = (function.c[0] * width**3, function.c[1] * width**2,
                                function.c[2] * width)
    determinant = _cross(quadratic, cubic)
    scale = np.linalg.norm(quadratic, axis=1) * np.linalg.norm(cubic, axis=1)
    use = np.abs(determinant) > 64 * np.finfo(float).eps * scale
    if not np.any(use):
        return False
    a, b, c, det = cubic[use], quadratic[use], linear[use], determinant[use]
    total = -_cross(c, a) / det
    quadratic_sum = -_cross(b, c) / det
    separation_sq = 4 * quadratic_sum - 3 * total**2
    separation = np.sqrt(np.maximum(0.0, separation_sq))
    first, second = (total - separation) / 2, (total + separation) / 2
    return bool(np.any((separation > 1e-8) & (first >= 0) & (second <= 1)))


def _dense_spline(curve, roi, wavelength):
    """Check samples from actual cubic pieces and bound between-sample departure."""
    function = spline(curve.points)
    if _within_piece_crossing(function):
        return None, 0.0, 'exact self-crossing inside one periodic cubic piece'
    count = len(curve.points) * int(np.ceil(384 / len(curve.points)))
    while True:
        parameters = np.arange(count + 1) / count
        second = np.linalg.norm(function(parameters, 2), axis=1)
        sag = np.maximum(second[:-1], second[1:]) / (8 * count**2)
        if float(np.max(sag)) <= 1e-4 * wavelength or count >= 3072:
            break
        count *= 2
    points = function(parameters[:-1])
    region = Polygon(points)
    if not region.is_valid:
        return None, 0.0, f'dense spline {explain_validity(region)}'
    if np.sign(signed_area(points)) != np.sign(signed_area(curve.points)):
        return None, 0.0, 'dense spline orientation differs from control polygon'
    max_sag = float(np.max(sag))
    xmin, xmax, ymin, ymax = roi
    lower = np.minimum(points, np.roll(points, -1, axis=0)) - sag[:, None]
    upper = np.maximum(points, np.roll(points, -1, axis=0)) + sag[:, None]
    if np.any(lower < np.array([xmin, ymin]) - 1e-9) or np.any(upper > np.array([xmax, ymax]) + 1e-9):
        return None, 0.0, 'between-sample spline bound outside acquisition ROI'
    chords = linestrings(np.stack((points, np.roll(points, -1, axis=0)), axis=1))
    first, second = STRtree(chords).query(chords, predicate='dwithin', distance=2 * max_sag)
    difference = second - first
    apart = (difference > 1) & (difference < count - 1)
    first, second = first[apart], second[apart]
    if np.any(segment_distance(chords[first], chords[second]) <= sag[first] + sag[second]):
        return None, 0.0, 'nonadjacent spline segments unresolved within the chord error bounds'
    return region, max_sag, None


def inspect(curves, roi, wavelength, topology_clearance=0.003, epsilon_bounds=(1.0, 8.0)):
    """Check true spline traces before assembling a transmission problem."""
    xmin, xmax, ymin, ymax = roi
    domain = box(xmin - 1e-9, ymin - 1e-9, xmax + 1e-9, ymax + 1e-9)
    tolerance = wavelength * topology_clearance
    polygons, dense = [], []
    for index, curve in enumerate(curves):
        if not epsilon_bounds[0] <= curve.epsilon <= epsilon_bounds[1]:
            return [], None, f'loop {index} dielectric outside box'
        poly = polygon(curve)
        if not poly.is_valid:
            return [], None, f'loop {index} spline {explain_validity(poly)}'
        if not domain.covers(poly):
            return [], None, f'loop {index} outside acquisition ROI'
        if poly.area < np.pi * (0.015 * wavelength)**2:
            return [], None, f'loop {index} below geometric resolution'
        lengths = np.linalg.norm(np.roll(curve.points, -1, axis=0) - curve.points, axis=1)
        if np.min(lengths) < 0.006 * wavelength:
            return [], None, f'loop {index} collapsed control segment'
        exact_poly, sag, error = _dense_spline(curve, roi, wavelength)
        if error:
            return [], None, f'loop {index} {error}'
        polygons.append(poly)
        dense.append((exact_poly, sag))
    parent = np.zeros(len(curves), dtype=int)
    for index, poly in enumerate(polygons):
        containers = []
        for other_index, other in enumerate(polygons):
            if index == other_index:
                continue
            fine, sag = dense[index]
            other_fine, other_sag = dense[other_index]
            if min(poly.boundary.distance(other.boundary),
                   fine.boundary.distance(other_fine.boundary) - sag - other_sag) < tolerance:
                return [], None, f'loops {index} and {other_index} touch or cross'
            contained = other.contains(poly)
            if contained != other_fine.contains(fine):
                return [], None, f'loops {index} and {other_index} have inconsistent dense nesting'
            if contained:
                containers.append((other.area, other_index + 1))
        if containers:
            parent[index] = min(containers)[1]
    return polygons, parent, None


def topology(curves, parent):
    epsilon = np.r_[1.0, [c.epsilon for c in curves]]
    interfaces = ['hole' if epsilon[j + 1] == 1.0 else 'material' for j in range(len(curves))]
    return dict(interfaces=len(curves), holes=interfaces.count('hole'),
                material_regions=interfaces.count('material'), parent=np.asarray(parent).tolist())


def from_polygon(region, epsilon, count):
    points = resample(np.asarray(region.exterior.coords), count)
    result = Curve(points, float(epsilon))
    if polygon(result).is_valid:
        return result
    # Lower Fourier smoothing removes ringing at a Boolean event junction.
    coeff = np.fft.rfft(points, axis=0)
    for cutoff in (max(3, count // 3), max(3, count // 5)):
        filtered = coeff.copy()
        filtered[cutoff + 1:] = 0
        result = Curve(np.fft.irfft(filtered, n=count, axis=0), float(epsilon))
        if polygon(result).is_valid:
            return result
    return None


def connected_polygons(region):
    if isinstance(region, Polygon):
        return [] if region.is_empty else [region]
    if isinstance(region, MultiPolygon):
        return list(region.geoms)
    if hasattr(region, 'geoms'):
        return [p for subregion in region.geoms for p in connected_polygons(subregion)]
    return []


def contour_initialization(workspace, image, level, epsilon, wavelength):
    """Trace interpolated level sets, then fit periodic continuous cubic splines."""
    from skimage.measure import find_contours

    x, y = workspace
    pixel_x, pixel_y = x[1] - x[0], y[1] - y[0]
    raw = []
    for contour in find_contours(image, level=level, fully_connected='high'):
        if len(contour) < 10 or np.linalg.norm(contour[0] - contour[-1]) > 1e-9:
            continue
        points = np.column_stack((x[0] + contour[:, 1] * pixel_x,
                                  y[0] + contour[:, 0] * pixel_y))
        region = Polygon(points)
        if region.is_valid and region.area >= np.pi * (0.035 * wavelength)**2:
            raw.append(region)
    raw.sort(key=lambda region: -region.area)
    curves = []
    for region in raw:
        level_index = sum(p.contains(region) for p in raw if p.area > region.area)
        count = int(np.clip(round(region.length / (0.13 * wavelength)), 10, 20))
        curve = from_polygon(region, epsilon if level_index % 2 == 0 else 1.0, count)
        if curve is not None:
            curves.append(curve)
    return tuple(curves)


def material_ids(points, polygons):
    from shapely import contains_xy

    ids = np.zeros(len(points), dtype=int)
    for index in sorted(range(len(polygons)), key=lambda position: -polygons[position].area):
        inside = contains_xy(polygons[index], points[:, 0], points[:, 1])
        ids[inside] = index + 1
    return ids


def clearance(points, polygons, roi):
    from shapely import distance, points as geometry_points

    xmin, xmax, ymin, ymax = roi
    margin = np.min(np.column_stack((points[:, 0] - xmin, xmax - points[:, 0],
                                     points[:, 1] - ymin, ymax - points[:, 1])), axis=1)
    if polygons:
        probes = geometry_points(points)
        for poly in polygons:
            margin = np.minimum(margin, np.asarray(distance(probes, poly.boundary)))
    return margin


def descendants(parent, index):
    removed = {index}
    while True:
        expanded = removed | {j for j, outside in enumerate(parent) if outside - 1 in removed}
        if expanded == removed:
            return removed
        removed = expanded


def delete_region(curves, parent, index):
    removed = descendants(parent, index)
    return tuple(c for j, c in enumerate(curves) if j not in removed)


def carve_split(curves, polygons, index, center, normal, width, wavelength):
    region = polygons[index]
    center = np.asarray(center)
    extent = np.hypot(*np.subtract(region.bounds[2:], region.bounds[:2]))
    knife = LineString([center - extent * normal, center + extent * normal])
    pieces = connected_polygons(region.difference(knife.buffer(width / 2)))
    if len(pieces) < 2:
        return None
    replacements = [
        from_polygon(p, curves[index].epsilon,
                     int(np.clip(round(p.length / (0.13 * wavelength)), 10, 24)))
        for p in pieces if p.area >= np.pi * (0.026 * wavelength)**2
    ]
    if len(replacements) < 2 or any(c is None for c in replacements):
        return None
    return tuple(c for j, c in enumerate(curves) if j != index) + tuple(replacements)


def merge_regions(curves, polygons, indices, width, wavelength):
    from shapely.ops import nearest_points

    i, j = indices
    p, q = nearest_points(polygons[i], polygons[j])
    bridge = LineString([p, q]).buffer(width / 2)
    fused = unary_union((polygons[i], polygons[j], bridge))
    if not isinstance(fused, Polygon):
        return None
    epsilon = np.average([curves[i].epsilon, curves[j].epsilon],
                         weights=[polygons[i].area, polygons[j].area])
    curve = from_polygon(fused, epsilon,
                         int(np.clip(round(fused.length / (0.10 * wavelength)), 12, 32)))
    if curve is None:
        return None
    inner = tuple(
        c for ring in fused.interiors
        if (c := from_polygon(Polygon(ring), 1.0, 12)) is not None
    )
    return tuple(c for idx, c in enumerate(curves) if idx not in indices) + (curve,) + inner


def open_void(curves, polygons, outer, inner, width, wavelength):
    from shapely.ops import nearest_points

    a, b = nearest_points(polygons[outer].boundary, polygons[inner].boundary)
    channel = LineString([a, b]).buffer(width / 2)
    result = polygons[outer].difference(unary_union((polygons[inner], channel)))
    if not isinstance(result, Polygon) or result.interiors:
        return None
    count = int(np.clip(round(result.length / (0.077 * wavelength)), 18, 36))
    boundary = from_polygon(result, curves[outer].epsilon, count)
    if boundary is None:
        return None
    return tuple(c for index, c in enumerate(curves) if index not in (outer, inner)) + (boundary,)


def seal_mouth(curves, polygons, index, width, wavelength):
    filled = polygons[index].buffer(width).buffer(-width)
    if not isinstance(filled, Polygon) or not filled.interiors:
        return None
    count = int(np.clip(round(filled.length / (0.094 * wavelength)), 14, 34))
    boundary = from_polygon(Polygon(filled.exterior), curves[index].epsilon, count)
    holes = []
    for ring in filled.interiors:
        hole = Polygon(ring)
        if hole.area >= np.pi * (0.026 * wavelength)**2:
            count = int(np.clip(round(hole.length / (0.089 * wavelength)), 12, 26))
            inner = from_polygon(hole, 1.0, count)
            if inner is not None:
                holes.append(inner)
    if boundary is None or not holes:
        return None
    return tuple(c for i, c in enumerate(curves) if i != index) + (boundary, *holes)


def reshape(curves, point_deltas, epsilon_deltas, step, epsilon_bounds=(1.0, 8.0)):
    return tuple(replace(c, points=c.points + step * delta,
                         epsilon=float(np.clip(c.epsilon + step * d_eps, *epsilon_bounds)))
                 for c, delta, d_eps in zip(curves, point_deltas, epsilon_deltas))


def flatten(curves, parent, panels):
    points = np.vstack([c.points for c in curves]) if curves else np.empty((0, 2))
    offsets = np.r_[0, np.cumsum([len(c.points) for c in curves], dtype=int)]
    return {'points': points, 'offsets': offsets,
            'epsilon': np.r_[1.0, [c.epsilon for c in curves]],
            'parent': np.asarray(parent, dtype=int), 'panels': np.asarray(panels, dtype=int)}


def unpack(array):
    points, offsets, epsilon = array['points'], array['offsets'], array['epsilon']
    return tuple(Curve(points[offsets[j]:offsets[j + 1]].copy(), float(epsilon[j + 1]))
                 for j in range(len(offsets) - 1))
