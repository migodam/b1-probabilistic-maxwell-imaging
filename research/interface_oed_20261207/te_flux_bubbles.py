"""Condense cut-interface slope modes without changing the global 32² trace grid."""

import argparse
import json
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import splu

from te_cut_moments import (CONTRASTS, DEFAULT_ARCHIVE, DEFAULT_OUTPUT, OBS_ID,
                            POLYGONS, WaveSolver, _basis, clip_segment,
                            contrast, cross, rms, scatter_local, score)


def cut_piece(poly, normal, offset, side):
    if len(poly) < 3:
        return poly
    result = []
    first = poly[-1]
    first_gap = side * (np.dot(normal, first) - offset)
    for second in poly:
        second_gap = side * (np.dot(normal, second) - offset)
        if (first_gap > 0) != (second_gap > 0):
            result.append(first + (second - first) * (first_gap / (first_gap - second_gap)))
        if second_gap > 0:
            result.append(second)
        first, first_gap = second, second_gap
    return np.asarray(result).reshape(-1, 2)


class BubbleIntegrals:
    def __init__(self, wave, degree):
        self.wave, self.degree = wave, degree
        self.q_dof = (wave.order + 1) ** 2
        q, w = leggauss(max(6, 2 * wave.order + 1))
        q, w = (1 + q) / 2, w / 2
        u, v = np.meshgrid(q, q)
        self.ref_tri = np.column_stack((u.ravel(), ((1 - u) * v).ravel()))
        self.triangle_weights = (np.outer(w, w) * (1 - u)).ravel()
        self.physical = [(p + wave.side / 2) / wave.h for p in POLYGONS]
        self.names = ["polygon", "strip_1", "strip_2"]

    def lines(self, cell):
        all_lines = []
        for polygon in self.physical:
            if np.any(polygon.max(axis=0) <= cell) or np.any(polygon.min(axis=0) >= cell + 1):
                continue
            for a, b in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
                if clip_segment(a, b, cell, cell + 1) is None:
                    continue
                t = (b - a) / np.linalg.norm(b - a)
                normal = np.array([-t[1], t[0]])
                all_lines.append((normal, float(normal @ (a - cell))))
        return all_lines

    def bases(self, xy, normal, offset):
        x, y = xy.T
        vx, dx = _basis(self.wave.order, x)
        vy, dy = _basis(self.wave.order, y)
        v = (vy[:, :, None] * vx[:, None, :]).reshape(len(xy), self.q_dof)
        gx = (vy[:, :, None] * dx[:, None, :]).reshape(len(xy), self.q_dof)
        gy = (dy[:, :, None] * vx[:, None, :]).reshape(len(xy), self.q_dof)
        if not len(offset):
            return v, gx, gy
        bubble = 16 * x * (1 - x) * y * (1 - y)
        bubble_x = 16 * (1 - 2 * x) * y * (1 - y)
        bubble_y = 16 * x * (1 - x) * (1 - 2 * y)
        signed = xy @ normal.T - offset
        hinge = np.maximum(signed, 0.)
        dx = (signed > 0.) * normal[None, :, 0]
        dy = (signed > 0.) * normal[None, :, 1]
        if self.degree == 1:
            tangent = np.column_stack((normal[:, 1], -normal[:, 0]))
            along = (xy - .5) @ tangent.T
            gx1 = dx * along + hinge * tangent[None, :, 0]
            gy1 = dy * along + hinge * tangent[None, :, 1]
            hinge, dx, dy = np.column_stack((hinge, hinge * along)), np.column_stack((dx, gx1)), np.column_stack((dy, gy1))
        return (np.column_stack((v, bubble[:, None] * hinge)),
                np.column_stack((gx, bubble_x[:, None] * hinge + bubble[:, None] * dx)),
                np.column_stack((gy, bubble_y[:, None] * hinge + bubble[:, None] * dy)))

    def phase(self, point):
        for phase, polygon in enumerate(self.physical):
            signed = cross(np.roll(polygon, -1, axis=0) - polygon, point - polygon)
            if (signed > 0).all() or (signed < 0).all():
                return phase + 1
        return 0

    def local_integrals(self, cell, lines):
        splits = [np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])]
        normal = np.array([a for a, _ in lines]).reshape(-1, 2)
        offset = np.array([b for _, b in lines])
        for a, b in lines:
            local = []
            for piece in splits:
                for side in (-1, 1):
                    region = cut_piece(piece, a, b, side)
                    if len(region) >= 3:
                        local.append(region)
            splits = local
        count = self.q_dof + len(lines) * (1 + self.degree)
        stiffness = np.zeros((4, count, count))
        mass = np.zeros((count, count))
        for region in splits:
            phase = self.phase(region.mean(axis=0) + cell)
            for a, b in zip(region[1:-1], region[2:], strict=True):
                sides = np.array([a - region[0], b - region[0]])
                jac = abs(cross(*sides))
                if jac <= 1e-15:
                    continue
                q = region[0] + self.ref_tri @ sides
                w = (self.triangle_weights * jac)[:, None]
                v, gx, gy = self.bases(q, normal, offset)
                mass += v.T @ (w * v)
                stiffness[phase] += gx.T @ (w * gx) + gy.T @ (w * gy)
        return self.wave.k ** 2 * self.wave.h ** 2 * mass, stiffness


def factor_local(a):
    scale = np.sqrt(-np.diag(a))
    if np.any(scale == 0):
        raise ArithmeticError("Inactive local interface mode")
    z = a / (scale[:, None] * scale[None, :])
    s, q = np.linalg.eigh(-z)
    keep = s >= s[-1] * 1e-11
    u = q[:, keep] / (scale[:, None] * np.sqrt(s[keep])[None, :])
    return -u @ u.T, int((~keep).sum()), float(s[keep][0] / s[-1])


class CondensedWave:
    def __init__(self, wave, degree):
        self.wave = wave
        self.integrator = BubbleIntegrals(wave, degree)
        self.n = wave.state_cells
        self.dof = (wave.order + 1) ** 2
        local, number = [], 0
        for row in range(self.n):
            for col in range(self.n):
                cell = np.array([col, row])
                lines = self.integrator.lines(cell)
                center = (cell + .5) * wave.h - wave.side / 2
                if not lines and contrast("corner_gap", *center) == 0:
                    continue
                mass, stiffness = self.integrator.local_integrals(cell, lines)
                local.append((row * self.n + col, mass, stiffness))
                number += mass.shape[0] - self.dof
        self.modes = local
        self.local_modes = number

    def solve(self, chi, direction=None):
        start = perf_counter()
        wave, q = self.wave, self.dof
        b = 1 / (1 + np.r_[0., chi])
        db = None if direction is None else -np.r_[0., direction] * b ** 2
        blocks = np.zeros((self.n ** 2, q, q))
        rhs_blocks = np.zeros_like(blocks)
        factors = []
        dropped = 0
        min_ratio = 1.
        for cell, mass, stiffness in self.modes:
            a = mass - np.einsum("p,pij->ij", b, stiffness)
            c = -np.einsum("p,pij->ij", b - 1, stiffness)
            blocks[cell] = c[:q, :q]
            rhs_blocks[cell] = c[:q, :q]
            if len(a) > q:
                inv, d, ratio = factor_local(a[q:, q:])
                dropped += d
                min_ratio = min(min_ratio, ratio)
                extension = inv @ a[q:, :q]
                correction = a[:q, q:] @ inv @ c[q:, :q]
                blocks[cell] -= a[:q, q:] @ extension
                rhs_blocks[cell] -= correction
                factors.append((cell, a, c, inv, stiffness))
            elif db is not None:
                factors.append((cell, None, None, None, stiffness))
        a_global = wave.vacuum + scatter_local(wave, blocks)[wave.active][:, wave.active].tocsc()
        rhs_global = -(scatter_local(wave, rhs_blocks) @ wave.incident)[wave.active]
        factor = splu(a_global)
        u = factor.solve(np.asfortranarray(rhs_global))
        error = np.linalg.norm(a_global @ u - rhs_global) / np.linalg.norm(rhs_global)
        y = wave.receiver @ u
        tangent = None
        if direction is not None:
            u_global = np.zeros_like(wave.incident)
            u_global[wave.active] = u
            rhs_derivative = np.zeros_like(wave.incident)
            for cell, a, c, inv, stiffness in factors:
                vertices = wave.elements[cell]
                ui = wave.incident[vertices]
                us = u_global[vertices]
                delta_a = -np.einsum("p,pij->ij", db, stiffness)
                state = ui + us
                if a is None:
                    rhs_local = -(delta_a @ state)
                else:
                    u_condensed = -inv @ (c[q:, :q] @ ui + a[q:, :q] @ us)
                    derivative = delta_a @ np.vstack((state, u_condensed))
                    rhs_local = -derivative[:q] + a[:q, q:] @ inv @ derivative[q:]
                np.add.at(rhs_derivative, vertices, rhs_local)
            tangent = wave.receiver @ factor.solve(np.asfortranarray(rhs_derivative[wave.active]))
        return y, tangent, dict(trace_unknowns=len(wave.active), local_unknowns=self.local_modes,
                                 dropped_local_modes=dropped, min_local_scaled_eval_ratio=min_ratio,
                                 reduced_relative_residual=float(error), wall_s=perf_counter() - start,
                                 active_element_count=len(self.modes), lu_nonzero=factor.nnz)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=type(DEFAULT_ARCHIVE), default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=type(DEFAULT_OUTPUT), default=DEFAULT_OUTPUT.parent / "te_flux_bubbles")
    args = parser.parse_args()
    archive = dict(np.load(args.archive, allow_pickle=False))
    masks = {"fit": np.ix_(archive["rx_train"], archive["tx_train"]),
             "hold_port": np.ix_(archive["rx_out"], archive["tx_out"]), "all": np.s_[:, :]}
    va = WaveSolver("TE", archive["theta"], archive["rx_xy"], archive["rx_pol"], n=32, order=2, exterior_h=.0625)
    rows = []
    arrays = {"truth_109": archive["clean"], "fit_noise": archive["noise"]}
    for degree in (0, 1):
        setup = perf_counter()
        solver = CondensedWave(va, degree)
        setup = perf_counter() - setup
        direction = np.array([.23, -.32, .19])
        y, jac, stats = solver.solve(CONTRASTS, direction)
        audit = []
        for step in (2e-4, 7e-5, 2e-5):
            yp = solver.solve(CONTRASTS + step * direction)[0]
            ym = solver.solve(CONTRASTS - step * direction)[0]
            fd = (yp - ym) / (2 * step)
            audit.append(dict(step=step, relative=float(np.linalg.norm(fd - jac) / np.linalg.norm(jac))))
        arrays[f"degree_{degree}"] = y
        arrays[f"degree_{degree}_tangent"] = jac
        row = dict(degree=degree, precompute_s=setup, vacuum_setup_s=va.setup_stats["wall_s"],
                   **score(y, archive, masks), **stats, analytical_derivative_amplitude=audit)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    result = dict(observation_id=OBS_ID, sigma_fit_rms=rms(archive["noise"]), rows=rows)
    (args.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "arrays.npz", **arrays)


if __name__ == "__main__":
    main()
