"""Known-sphere audit on the native coarse VIE grid, without a Mie trial space.

The Mie series is used only to generate the independent reference waves.
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad_vec
from scipy.linalg import solve


HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / ".artifacts/physics_driven_neural_inversion_20261206/pilot"
sys.path.insert(0, str(PILOT))

from operators import K, SIDE3, cube_self, dyadic
from prepare_data import PORT_SCALE, POSITIONS, ZB, make_measurement, mie_far, polar_modes
from port_maxwell_reference import LFT


CENTER = np.array([0.061, -0.077, 0.049])
RADIUS = 0.173
SIGMA = 0.0002
IDENTITY = np.eye(3)


def breakpoints(a, b, cuts):
    return sorted({a, b, *(float(t) for t in cuts if a < t < b)})


def radial_cuts(radius, *coordinates):
    z = radius**2 - sum(np.asarray(x)**2 for x in coordinates)
    positive = np.sqrt(z[z > 0])
    return np.r_[-positive, positive]


def disk_slice(a, y_bounds, z_bounds):
    """Area, y moment and z moment of a disk intersected by a rectangle."""
    y0, y1 = max(-a, y_bounds[0]), min(a, y_bounds[1])
    if y0 >= y1:
        return np.zeros(3)
    ys = breakpoints(y0, y1, radial_cuts(a, z_bounds))
    area = ym = zm = 0.0
    for low, high in zip(ys[:-1], ys[1:]):
        mid = (low + high) / 2
        cap = np.sqrt(max(0.0, (a - mid) * (a + mid)))
        lower, upper = max(-cap, z_bounds[0]), min(cap, z_bounds[1])
        if lower >= upper:
            continue
        y = np.array([low, high])
        cap_end = np.sqrt(np.maximum(0.0, (a - y) * (a + y)))
        t = np.diff(0.5 * (y * cap_end + a * a * np.arcsin(np.clip(y / a, -1, 1))))[0]
        ty = np.diff(-cap_end**3 / 3)[0]
        t2 = np.diff(a * a * y - y**3 / 3)[0]
        interval = high - low
        first = (high**2 - low**2) / 2
        ua, uy, uz = (t, ty, t2) if cap <= z_bounds[1] else (
            upper * interval, upper * first, upper**2 * interval)
        la, ly, lz = (-t, -ty, t2) if -cap >= z_bounds[0] else (
            lower * interval, lower * first, lower**2 * interval)
        area += ua - la
        ym += uy - ly
        zm += (uz - lz) / 2
    return np.array([area, ym, zm])


def bounding_nodes(radius, low, high):
    x0, x1 = max(low[0], -radius), min(high[0], radius)
    y = [low[1], high[1]] + ([0.] if low[1] < 0 < high[1] else [])
    z = [low[2], high[2]] + ([0.] if low[2] < 0 < high[2] else [])
    yy, zz = np.meshgrid(y, z)
    return breakpoints(x0, x1, radial_cuts(radius, yy, zz))


ANGLE_NODES, ANGLE_WEIGHTS = leggauss(8)


def cut_integrals(radius, offset, h, direction):
    low, high = offset - h / 2, offset + h / 2
    nodes = bounding_nodes(radius, low, high)
    direction = np.asarray(direction) if direction is not None else None

    def section(x):
        a = np.sqrt(max(0.0, (radius - x) * (radius + x)))
        if a == 0:
            return np.zeros(8 if direction is not None else 4)
        area, ym, zm = disk_slice(a, (low[1], high[1]), (low[2], high[2]))
        value = np.r_[area, np.array([x * area, ym, zm]) - offset * area]
        if direction is None:
            return value
        angles = []
        for y in (low[1], high[1]):
            if abs(y) < a:
                angle = np.arccos(y / a)
                angles.extend((angle, 2 * np.pi - angle))
        for z in (low[2], high[2]):
            if abs(z) < a:
                angle = np.arcsin(z / a)
                angles.extend((angle % (2 * np.pi), np.pi - angle))
        angles = breakpoints(0., 2 * np.pi, angles)
        differential = np.zeros(4)
        for left, right in zip(angles[:-1], angles[1:]):
            middle, half = (left + right) / 2, (right - left) / 2
            if not (low[1] <= a * np.cos(middle) <= high[1]
                    and low[2] <= a * np.sin(middle) <= high[2]):
                continue
            theta = middle + half * ANGLE_NODES
            position = np.column_stack((np.full_like(theta, x), a * np.cos(theta), a * np.sin(theta)))
            speed = direction[0] + position @ direction[1:4] / radius
            differential += radius * half * (ANGLE_WEIGHTS * speed) @ np.column_stack(
                (np.ones(len(theta)), position - offset))
        return np.r_[value, differential]

    return quad_vec(section, nodes[0], nodes[-1], points=nodes[1:-1],
                    epsabs=2e-11 * h**3, epsrel=2e-10)[0] / h**3


def cells(n, radius, center, direction=None, indices=None):
    h = SIDE3 / n
    if indices is None:
        indices = np.indices((n, n, n)).reshape(3, -1).T
    points = (indices + 0.5 - n / 2) * h
    offsets = points - center
    inner = np.linalg.norm(np.maximum(abs(offsets) - h / 2, 0), axis=1) < radius
    full = np.linalg.norm(abs(offsets) + h / 2, axis=1) <= radius
    integrals = np.zeros((len(points), 8 if direction is not None else 4))
    integrals[full, 0] = 1
    for i in np.flatnonzero(inner & ~full):
        integrals[i] = cut_integrals(radius, offsets[i], h, direction)
    return indices, points, offsets, integrals


def legacy_fill(offsets, h, radius):
    t, w = leggauss(7)
    sample = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3) * h / 2
    weights = np.einsum("i,j,k->ijk", w, w, w).ravel() / 8
    return (np.linalg.norm(offsets[:, None] + sample, axis=2) <= radius) @ weights


def local_tensor(fill, offsets, epsilon, method, df=None, direction=None):
    length = np.linalg.norm(offsets, axis=1)
    normal = offsets / length[:, None]
    p = normal[:, :, None] * normal[:, None, :]
    tangential = fill * (epsilon - 1)
    normal_eps = 1 / (1 - fill + fill / epsilon)
    tensor = tangential[:, None, None] * IDENTITY
    if method != "scalar":
        tensor = tensor + (normal_eps - 1 - tangential)[:, None, None] * p
    if df is None:
        return tensor, None
    de = direction[4] + 1j * direction[5]
    da = df * (epsilon - 1) + fill * de
    db = normal_eps**2 * ((1 - 1 / epsilon) * df + fill * de / epsilon**2)
    dn = -(direction[1:4] - normal * (normal @ direction[1:4])[:, None]) / length[:, None]
    dp = dn[:, :, None] * normal[:, None, :] + normal[:, :, None] * dn[:, None, :]
    return tensor, da[:, None, None] * IDENTITY + (db - da)[:, None, None] * p + (
        normal_eps - 1 - tangential)[:, None, None] * dp


def differential_dyadic(displacement, variation):
    r = np.linalg.norm(displacement, axis=-1)
    u = displacement / r[:, None]
    dr = np.sum(u * variation, axis=1)
    du = (variation - u * dr[:, None]) / r[:, None]
    outer = np.einsum("ni,nj->nij", u, u)
    douter = np.einsum("ni,nj->nij", du, u) + np.einsum("ni,nj->nij", u, du)
    scale = np.exp(1j * K * r) / (4 * np.pi * r)
    z = 1j * K / r - 1 / r**2
    dz = -1j * K / r**2 + 2 / r**3
    return ((scale * (1j * K - 1/r) * dr)[:, None, None]
            * ((K**2 + z)[:, None, None] * IDENTITY + (-K**2 - 3*z)[:, None, None] * outer)
            + (scale * dz * dr)[:, None, None] * (IDENTITY - 3 * outer)
            + (scale * (-K**2 - 3*z))[:, None, None] * douter)


class CoarseGrid:
    def __init__(self, n, indices, points):
        self.h = SIDE3 / n
        self.points = points
        self.tx, self.pol = polar_modes(POSITIONS)
        factor = np.prod(np.sinc(K * self.h * self.tx / (2 * np.pi)), axis=1)**0.5
        self.source = np.exp(1j * K * (points @ self.tx.T))[:, None, :] * self.pol.T * factor
        self.scale = PORT_SCALE * K**2 * self.h**3 / (4 * np.pi)
        ncell = len(indices)
        integer_offsets = indices[:, None] - indices[None]
        key = np.ravel_multi_index((integer_offsets + n - 1).transpose(2, 0, 1), (2*n-1,)*3)
        keys, inverse = np.unique(key, return_inverse=True)
        sep = np.column_stack(np.unravel_index(keys, (2*n-1,)*3)) - n + 1
        extent = np.max(abs(sep), axis=1)
        stencil = np.zeros((len(keys), 3, 3), dtype=complex)
        stencil[extent > 0] = self.h**3 * dyadic(self.h * sep[extent > 0], K)
        near = (extent > 0) & (extent <= 2)
        t, w = leggauss(4)
        nodes = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
        weights = np.einsum("i,j,k->ijk", w, w, w).ravel() / 8
        stencil[near] = self.h**3 * np.einsum("q,xqij->xij", weights, dyadic(
            self.h * (sep[near, None] - 0.5 * nodes[None]), K))
        stencil[extent == 0] = cube_self(self.h, K) * IDENTITY
        self.green = stencil[inverse.reshape(ncell, ncell)]
        self.well_separated = np.max(abs(integer_offsets), axis=-1) > 2

    def wave(self, offsets, integration, epsilon, method, chart, direction=None):
        fill = integration[:, 0]
        if method == "legacy":
            fill = legacy_fill(offsets, self.h, RADIUS)
        tensor, dt = local_tensor(fill, offsets, epsilon, method,
                                  None if direction is None else integration[:, 4], direction)
        green = self.green
        source = self.source
        dg = db = None
        if method in ("port_moment", "green_moment", "moment"):
            centroid = np.divide(integration[:, 1:4], fill[:, None],
                                 out=np.zeros_like(offsets), where=fill[:, None] > 1e-12)
            if direction is not None:
                ds = np.divide(integration[:, 5:8] - centroid * integration[:, 4, None],
                               fill[:, None], out=np.zeros_like(offsets), where=fill[:, None] > 1e-12)
        if method in ("port_moment", "moment"):
            source = source * np.exp(1j * K * (centroid @ self.tx.T))[:, None, :]
            if direction is not None:
                db = source * (1j * K * (ds @ self.tx.T))[:, None, :]
        if method in ("green_moment", "moment"):
            row, col = np.nonzero(self.well_separated)
            changed = np.max(abs(centroid), axis=1) > 0
            use = changed[row] | changed[col]
            row, col = row[use], col[use]
            sep = self.points[row] - self.points[col]
            shift = centroid[row] - centroid[col]
            green = green.copy()
            green[row, col] += self.h**3 * (dyadic(sep + shift, K) - dyadic(sep, K))
            if direction is not None:
                dg = self.h**3 * differential_dyadic(sep + shift, ds[row] - ds[col])

        rhs = np.einsum("cij,cjs->cis", tensor, source)
        ncell = len(tensor)
        system = -np.einsum("cai,cdib->cadb", tensor, green).reshape(3*ncell, 3*ncell)
        system.flat[::3*ncell+1] += 1
        current = solve(system, rhs.reshape(3*ncell, -1), check_finite=False).reshape(rhs.shape)
        field = source + np.einsum("cdij,djs->cis", green, current)
        residual = current - np.einsum("cij,cjs->cis", tensor, field)
        defect = np.linalg.norm(residual) / np.linalg.norm(rhs)
        dz = self.scale * np.einsum("cir,cis->rs", source, current)
        impedance_inv = np.linalg.inv(ZB + dz)
        bare = impedance_inv - np.linalg.inv(ZB)
        wave = chart.apply(bare)
        if direction is None:
            return wave, defect, None
        tangent = np.einsum("cir,cij,cjs->rs", field, dt, field)
        if db is not None:
            first = np.einsum("cir,cis->rs", db, current)
            tangent += first + first.T
        if dg is not None:
            flux = np.einsum("pir,pij,pjs->rs", current[row], dg, current[col], optimize=True)
            tangent += flux
        exact = chart.jvp(bare, -impedance_inv @ (self.scale * tangent) @ impedance_inv)
        return wave, defect, exact


def audit(out):
    tx, pol = polar_modes(POSITIONS)
    hold = np.triu(np.ones((8, 8), bool)) & (np.arange(8)[None] >= 6)
    rows, derivatives = [], []
    for n in (16, 24):
        t = perf_counter()
        indices, points, offsets, integral = cells(n, RADIUS, CENTER)
        active = integral[:, 0] > 1e-12
        indices, points, offsets, integral = (a[active] for a in (indices, points, offsets, integral))
        volume = sum(integral[:, 0]) * (SIDE3/n)**3
        volume_error = abs(volume / (4*np.pi*RADIUS**3/3) - 1)
        geometry_seconds = perf_counter() - t
        t = perf_counter()
        grid = CoarseGrid(n, indices, points)
        matrix_seconds = perf_counter() - t
        for epsilon in (8.6 + .26j, 12 + .26j):
            dz = PORT_SCALE * mie_far(RADIUS, epsilon, CENTER, tx, pol, -tx, pol)
            dz = (dz + dz.T) / 2
            mapping = make_measurement(ZB, ZB + dz, 71880, "nominal", ideal_standards=True)
            chart = LFT(mapping.truth["ideal_native_map"])
            for method in ("legacy", "scalar", "tensor", "port_moment", "green_moment", "moment"):
                start = perf_counter()
                value, residual, _ = grid.wave(offsets, integral, epsilon, method, chart)
                held = (value - mapping.raw_target_clean)[hold]
                train = (value - mapping.raw_target_clean)[np.triu(np.ones((8, 8), bool)) & ~hold]
                row = dict(n=n, epsilon=[epsilon.real, epsilon.imag], method=method,
                           fit_sigma=float(np.sqrt(np.mean(abs(train)**2)) / SIGMA),
                           hold_sigma=float(np.sqrt(np.mean(abs(held)**2)) / SIGMA),
                           state_residual=float(residual), active_cells=len(integral),
                           cut_cells=int(np.sum(integral[:, 0] < 1 - 1e-10)),
                           geometry_seconds=geometry_seconds, assembly_seconds=matrix_seconds,
                           wave_seconds=perf_counter()-start, volume_relative_error=float(volume_error))
                rows.append(row)
                print(row, flush=True)
                out.write_text(json.dumps(dict(rows=rows, derivatives=derivatives), indent=2) + "\n")
    derivatives = audit_tangent()
    out.write_text(json.dumps(dict(rows=rows, derivatives=derivatives), indent=2) + "\n")


def audit_tangent():
    n, epsilon = 16, 8.6 + .26j
    tx, pol = polar_modes(POSITIONS)
    derivatives = []
    for name, center, direction, steps in (
            ("grazing", CENTER, np.array([.017, .014, -.022, .019, .23, -.071]),
             (3e-5, 3e-6, 3e-7, 1e-7)),
            ("transversal", CENTER + np.array([0., .0007, 0.]),
             np.array([.017, .014, -.022, .019, .23, -.071]), (3e-4, 1e-4, 3e-5, 1e-5))):
        indices, points, offsets, integral = cells(n, RADIUS, center, direction)
        # Retain the union of the active supports along the FD segment, including
        # potentially entering cells at a grazing contact.
        h = SIDE3 / n
        distance = np.linalg.norm(np.maximum(abs(offsets) - h / 2, 0.), axis=1)
        radius_margin = max(steps) * (abs(direction[0]) + np.linalg.norm(direction[1:4]))
        active = distance < RADIUS + radius_margin + 1e-12
        indices, points, offsets, integral = (a[active] for a in (indices, points, offsets, integral))
        grid = CoarseGrid(n, indices, points)
        z = PORT_SCALE * mie_far(RADIUS, epsilon, center, tx, pol, -tx, pol)
        mapping = make_measurement(ZB, ZB + (z + z.T) / 2, 71880, "nominal", ideal_standards=True)
        chart = LFT(mapping.truth["ideal_native_map"])
        exact = {method: grid.wave(offsets, integral, epsilon, method, chart, direction)[2]
                 for method in ("tensor", "moment")}
        for step in steps:
            value = []
            for sign in (1, -1):
                perturbation = sign * step * direction
                _, _, shifted, cut = cells(n, RADIUS + perturbation[0],
                                           center + perturbation[1:4], indices=indices)
                changed_eps = epsilon + perturbation[4] + 1j * perturbation[5]
                value.append({method: grid.wave(shifted, cut, changed_eps, method, chart)[0]
                              for method in exact})
            for method, derivative in exact.items():
                central = (value[0][method] - value[1][method]) / (2*step)
                error = np.linalg.norm(derivative - central) / np.linalg.norm(derivative)
                row = dict(geometry=name, method=method, n=n, epsilon=[epsilon.real, epsilon.imag],
                           step=step, relative_error=float(error), center=center.tolist(), direction=direction.tolist())
                derivatives.append(row)
                print(row, flush=True)
    return derivatives


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "sphere_forward.json")
    parser.add_argument("--derivatives-only", action="store_true")
    args = parser.parse_args()
    if args.derivatives_only:
        previous = json.loads(args.out.read_text())
        previous["derivatives"] = audit_tangent()
        args.out.write_text(json.dumps(previous, indent=2) + "\n")
    else:
        audit(args.out)
