"""Small open-space Maxwell audit on Cartesian RT0 fluxes, in 2D TE and 3D.

D-face coefficients are integrated normal fluxes. Within each material cell,
P is a broken RT0 polynomial with two independent values per component. The
Stokes map integrates curl(S_k P) once per mesh edge (per vertex in 2D).
Only NumPy and SciPy are required. This is a forward discretization test.
"""

import argparse
import json
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import hankel1


@lru_cache(maxsize=None)
def gauss_box(dimension, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    coords = np.stack(np.meshgrid(*([nodes] * dimension), indexing="ij"), axis=-1)
    grid_weights = np.prod(np.meshgrid(*([weights] * dimension), indexing="ij"), axis=0)
    return coords.reshape(-1, dimension), grid_weights.ravel()


def shift(index, axis):
    return tuple(value + (j == axis) for j, value in enumerate(index))


class CartesianComplex:
    def __init__(self, dimension, n):
        self.d = dimension
        self.n = n
        self.h = 1 / n
        self.area = self.h ** (dimension - 1)
        self.cells = list(product(range(n), repeat=dimension))
        self.faces = []
        for normal in range(dimension):
            extents = [range(n + (axis == normal)) for axis in range(dimension)]
            self.faces.extend((normal, point) for point in product(*extents))
        self.face_index = {face: i for i, face in enumerate(self.faces)}
        if dimension == 2:
            self.edges = [(None, p) for p in product(range(n + 1), repeat=2)]
        else:
            self.edges = []
            for axis in range(3):
                extents = [range(n + (j != axis)) for j in range(3)]
                self.edges.extend((axis, p) for p in product(*extents))

        edge_index = {edge: i for i, edge in enumerate(self.edges)}
        self.curl = np.zeros((len(self.faces), len(self.edges)), dtype=int)
        for f, (normal, point) in enumerate(self.faces):
            if dimension == 2:
                tangent = 1 - normal
                sign = 1 if normal == 0 else -1
                self.curl[f, edge_index[None, point]] = -sign
                self.curl[f, edge_index[None, shift(point, tangent)]] = sign
            else:
                a, b = (normal + 1) % 3, (normal + 2) % 3
                for tangent, start, sign in ((a, point, 1), (b, shift(point, a), 1),
                                             (a, shift(point, b), -1), (b, point, -1)):
                    self.curl[f, edge_index[tangent, start]] = sign

        self.div = np.zeros((len(self.cells), len(self.faces)), dtype=int)
        self.restrict = np.zeros((len(self.cells) * 2 * dimension, len(self.faces)))
        for c, cell in enumerate(self.cells):
            for axis in range(dimension):
                for side, point in enumerate((cell, shift(cell, axis))):
                    face = self.face_index[axis, point]
                    self.div[c, face] = (-1, 1)[side]
                    self.restrict[(c * dimension + axis) * 2 + side, face] = 1 / self.area

    def incident_flux(self, k):
        # Unit x-polarized plane wave travelling in the +y direction.
        result = np.zeros(len(self.faces), dtype=complex)
        for f, (axis, point) in enumerate(self.faces):
            if axis == 0:
                result[f] = (self.area * np.exp(1j * k * self.h * (point[1] + .5))
                             * np.sinc(k * self.h / (2 * np.pi)))
        return result


def volume_rule(obs, lo, h, points, weights):
    """Integrate touching cells by a corner Duffy rule, splitting at the edge point."""
    if np.any(obs < lo - 1e-13) or np.any(obs > lo + h + 1e-13):
        return lo + h * points, h ** len(lo) * weights
    spans = [[v for v in (left - x, left + h - x) if abs(v) > 1e-13]
             for x, left in zip(obs, lo)]
    source, mass = [], []
    t = points[:, 0]
    for span in product(*spans):
        for leading_axis in range(len(lo)):
            # Each sector of the unit box has this axis as its largest coordinate.
            u = np.empty_like(points)
            u[:, leading_axis] = t
            u[:, np.arange(len(lo)) != leading_axis] = t[:, None] * points[:, 1:]
            source.append(obs + u * span)
            mass.append(weights * abs(np.prod(span)) * t ** (len(lo) - 1))
    return np.concatenate(source), np.concatenate(mass)


def radial_green(r, k, dim):
    if dim == 2:
        return .25j * hankel1(0, k * r), -.25j * k * hankel1(1, k * r)
    g = np.exp(1j * k * r) / (4 * np.pi * r)
    return g, g * (1j * k - 1 / r)


def circulation_row(mesh, k, obs, edge_axis, points, weights):
    row = np.empty((len(mesh.cells), mesh.d, 2), dtype=complex)
    for cell_no, cell in enumerate(mesh.cells):
        lo = np.asarray(cell) * mesh.h
        source, mass = volume_rule(obs, lo, mesh.h, points, weights)
        delta = obs - source
        r = np.linalg.norm(delta, axis=1)
        _, gp = radial_green(r, k, mesh.d)
        gradient = (gp / r)[:, None] * delta
        local = (source - lo) / mesh.h
        # curl(S_k P) = integral grad(g_k) cross P. Only the edge tangent is needed.
        if mesh.d == 2:
            kernel = np.stack((-gradient[:, 1], gradient[:, 0]), axis=1)
        else:
            kernel = np.cross(np.eye(3)[edge_axis], gradient)
        weighted = mass[:, None] * kernel
        row[cell_no, :, 0] = (weighted * (1 - local)).sum(axis=0)
        row[cell_no, :, 1] = (weighted * local).sum(axis=0)
    return row.ravel()


def flux_map(mesh, k, volume_order, edge_order):
    nodes, mass = gauss_box(mesh.d, volume_order)
    edge_t, edge_w = gauss_box(1, edge_order)
    moments = np.empty((len(mesh.edges), mesh.restrict.shape[0]), dtype=complex)
    for i, (axis, point) in enumerate(mesh.edges):
        vertex = mesh.h * np.asarray(point)
        if mesh.d == 2:
            moments[i] = circulation_row(mesh, k, vertex, None, nodes, mass)
        else:
            direction = mesh.h * np.eye(3)[axis]
            moments[i] = sum(w * mesh.h * circulation_row(
                mesh, k, vertex + t * direction, axis, nodes, mass
            ) for t, w in zip(edge_t[:, 0], edge_w))
    return mesh.curl @ moments


def separated_face_check(mesh, k, flux, order=10):
    """Independent direct dyadic volume/face integrals with disjoint source and face."""
    src, sw = gauss_box(mesh.d, order)
    src, sw = src * mesh.h, sw * mesh.h ** mesh.d
    uv, fw = gauss_box(mesh.d - 1, order)
    point = (mesh.n,) + (mesh.n // 2,) * (mesh.d - 1)
    face = mesh.face_index[0, point]
    obs = np.tile(np.asarray(point, dtype=float), (len(uv), 1))
    obs[:, 1:] += uv
    obs *= mesh.h
    coefficients = np.zeros((len(mesh.cells), mesh.d, 2), dtype=complex)
    # One broken polynomial source, supported wholly in the lower corner cell.
    coefficients[0, :, 0] = np.array([1 + .2j, -.3j, .15])[:mesh.d]
    coefficients[0, :, 1] = np.array([.7, .35 + .5j, -.2j])[:mesh.d]
    local = src / mesh.h
    density = (1 - local) * coefficients[0, :, 0] + local * coefficients[0, :, 1]
    direct = 0j
    for x, w in zip(obs, fw):
        delta = x - src
        r = np.linalg.norm(delta, axis=1)
        u = delta / r[:, None]
        g, gp = radial_green(r, k, mesh.d)
        isotropic = k ** 2 * g + gp / r
        directional = -k ** 2 * g - mesh.d * gp / r
        dx = isotropic * density[:, 0] + directional * u[:, 0] * (u * density).sum(axis=1)
        direct += w * mesh.area * (sw @ dx)
    stokes = flux[face] @ coefficients.ravel()
    return float(abs(stokes - direct) / abs(direct))


def relative(value, reference):
    return float(np.linalg.norm(value) / np.linalg.norm(reference))


def audit(mesh, k):
    start = perf_counter()
    low, high = ((4, 8) if mesh.d == 2 else (3, 6))
    h_low = flux_map(mesh, k, low, low)
    h_high = flux_map(mesh, k, high, high)
    r = mesh.restrict
    b = mesh.incident_flux(k)
    # All air on the left, eps_r=5 on the right. Its outer material faces radiate into air.
    eps_cell = np.array([1. if c[0] < mesh.n // 2 else 5. for c in mesh.cells])
    eps = np.repeat(eps_cell, 2 * mesh.d)
    chi, q = eps - 1, 1 - 1 / eps
    g = r @ h_high - np.eye(len(q))
    d = np.linalg.solve(np.eye(len(b)) - h_high @ (q[:, None] * r), b)
    p_d = q * (r @ d)
    p_e = np.linalg.solve(np.eye(len(q)) - chi[:, None] * g, chi * (r @ b))
    e = r @ b + g @ p_e
    rng = np.random.default_rng(1041 + mesh.d)
    p = rng.standard_normal(len(q)) + 1j * rng.standard_normal(len(q))
    raw = p - chi * (r @ b + g @ p)
    q_residual = p - q * (r @ (b + h_high @ p))
    inc_norm = np.linalg.norm(b)
    face_jump, e_jump, p_jump, normal_samples = [], [], [], []
    cell_index = {cell: i for i, cell in enumerate(mesh.cells)}
    for i, cell in enumerate(mesh.cells):
        if cell[0] != mesh.n // 2 - 1:
            continue
        j = cell_index[shift(cell, 0)]
        minus, plus = 2 * mesh.d * i + 1, 2 * mesh.d * j
        face_jump.append(eps[plus] * e[plus] - eps[minus] * e[minus])
        e_jump.append(e[plus] - e[minus])
        p_jump.append(p_e[plus] - p_e[minus])
        normal_samples.append(eps[minus] * e[minus])
    e_jump, p_jump = np.asarray(e_jump), np.asarray(p_jump)
    spectrum = []
    for beta in (0, .5, 1, 2, 4):
        t = (chi / (1 + beta * chi))[:, None] * (g + beta * np.eye(len(q)))
        spectrum.append({"beta": beta, "rho": float(abs(np.linalg.eigvals(t)).max()),
                         "euclidean_norm": float(np.linalg.norm(t, 2))})
    result = {
        "dimension": mesh.d, "cells_per_axis": mesh.n, "k_times_width": k,
        "material_eps_x_left_right": [1, 5], "flux_faces": len(b),
        "broken_current_coefficients": len(q), "orders": [low, high],
        "integer_div_curl_max": int(np.max(abs(mesh.div @ mesh.curl))),
        "div_H_frobenius_relative": relative(mesh.div @ h_high, h_high),
        "div_inc_over_inc": float(np.linalg.norm(mesh.div @ b) / inc_norm),
        "div_total_over_total": relative(mesh.div @ d, d),
        "original_state_residual": relative(p_d - chi * (r @ b + g @ p_d), p_d),
        "current_D_E_difference": relative(p_d - p_e, p_e),
        "random_off_shell_residual_identity": relative(raw - eps * q_residual, raw),
        "interface_epsE_jump_over_epsE": relative(face_jump, normal_samples),
        "interface_E_jump_over_epsE": relative(e_jump, normal_samples),
        "interface_E_plus_P_jump_over_epsE": relative(e_jump + p_jump, normal_samples),
        "same_mesh_quadrature_map_change_over_fine": relative(h_low - h_high, h_high),
        "separated_direct_dyadic_relative_low": separated_face_check(mesh, k, h_low),
        "separated_direct_dyadic_relative_high": separated_face_check(mesh, k, h_high),
        "fixed_material_picard_broken_coefficients": spectrum,
        "wall_seconds": perf_counter() - start,
    }
    assert result["integer_div_curl_max"] == 0
    for key in ("div_H_frobenius_relative", "div_total_over_total", "original_state_residual",
                "current_D_E_difference", "random_off_shell_residual_identity",
                "interface_epsE_jump_over_epsE", "interface_E_plus_P_jump_over_epsE"):
        assert result[key] < 5e-12, (key, result[key])
    assert result["interface_E_jump_over_epsE"] > .5
    assert result["separated_direct_dyadic_relative_high"] < 5e-5
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=(2, 3), action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "test": "Open-space RT0 / Stokes single-slab forward identity and interface charge",
        "mesh_units": "Unit side; Cartesian x,y[,z]; integrated face flux in +axis orientation",
        "cases": [audit(CartesianComplex(d, 4 if d == 2 else 2), 2.3)
                  for d in args.dimension or (2, 3)],
    }
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
