"""TE sharp-interface forward replay with shared fitted P2 traces inside a 32² parent grid."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu

from te_cut_moments import (CONTRASTS, DEFAULT_ARCHIVE, DEFAULT_OUTPUT, OBS_ID,
                            POLYGONS, WaveSolver, _basis, cross, rms, scatter_local, score)
from te_flux_bubbles import BubbleIntegrals, cut_piece


def lines_for(polygons, h, side):
    lines = []
    for poly in polygons:
        coord = (poly + side / 2) / h
        for a, b in zip(coord, np.roll(coord, -1, axis=0), strict=True):
            tangent = (b - a) / np.linalg.norm(b - a)
            normal = np.array([-tangent[1], tangent[0]])
            lines.append((normal, float(normal @ a)))
    return lines


def split_cell(col, row, lines):
    cell = np.array([col, row])
    initial = cell + np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    blocks = [initial]
    for normal, b in lines:
        dist = initial @ normal - b
        if dist.min() >= -1e-12 or dist.max() <= 1e-12:
            continue
        next_blocks = []
        for region in blocks:
            for side in (-1, 1):
                piece = cut_piece(region, normal, b, side)
                if len(piece) >= 3:
                    next_blocks.append(piece)
        blocks = next_blocks
    return blocks


def local_triangles(region):
    if len(region) == 3:
        return [region]
    # Fan from the vertex whose worst triangle has the largest twice-area
    # divided by squared edge length. Connectivity is frozen at this chart.
    quality, choices = [], []
    for first in range(len(region)):
        polygon = np.roll(region, -first, axis=0)
        tris = np.stack([np.tile(polygon[0], (len(polygon) - 2, 1)), polygon[1:-1], polygon[2:]], axis=1)
        e = tris[:, 1:] - tris[:, :1]
        a = abs(cross(e[:, 0], e[:, 1]))
        scale = (e ** 2).sum(axis=(1, 2)) + ((e[:, 0] - e[:, 1]) ** 2).sum(axis=1)
        quality.append(np.min(a / scale))
        choices.append(tris)
    return choices[int(np.argmax(quality))]


REF_GRAD = np.array([[-1., -1.], [1., 0.], [0., 1.]])
MIDPOINTS = np.array([[0, 1], [1, 2], [2, 0]])
# For quadratic triangles the exact unit-reference mass is this polynomial
# product integral. Gradients are linear and require only degree-two quadrature.
TRI_REF_MASS = np.array([
    [6, -1, -1, 0, -4, 0],
    [-1, 6, -1, 0, 0, -4],
    [-1, -1, 6, -4, 0, 0],
    [0, 0, -4, 32, 16, 16],
    [-4, 0, 0, 16, 32, 16],
    [0, -4, 0, 16, 16, 32],
]) / 360
TRI_BARY = (np.eye(3) + .3333333333333333) * .5
D_REF = np.concatenate(((4 * TRI_BARY - 1)[:, :, None] * REF_GRAD[None, :, :],
                        4 * (TRI_BARY[:, MIDPOINTS[:, 0], None] * REF_GRAD[None, MIDPOINTS[:, 1], :]
                             + TRI_BARY[:, MIDPOINTS[:, 1], None] * REF_GRAD[None, MIDPOINTS[:, 0], :])), axis=1)


def local_matrices(triangles, velocity=None, step=0., derivative=False):
    # Form B(t)=B(0)+t*dB before any subtraction of nearby physical
    # vertex positions. Use the explicit 2×2 inverse in local precision.
    points = triangles.astype(np.longdouble)
    axes = (points[:, 1:] - points[:, :1]).swapaxes(1, 2)
    dot_axes = None
    if velocity is not None:
        vel = velocity.astype(np.longdouble)
        dot_axes = (vel[:, 1:] - vel[:, :1]).swapaxes(1, 2)
        axes += step * dot_axes
    a, b, c, d = axes.reshape(-1, 4).T
    det = a * d - b * c
    if np.any(det == 0):
        raise ArithmeticError("Degenerate triangle in fitted geometry chart")
    jac = abs(det)
    inv = (np.array([d, -b, -c, a]) / det).T.reshape(-1, 2, 2)
    gradient = np.einsum("qik,tkj->tqij", D_REF, inv)
    metric = np.einsum("tqik,tqjk->tij", gradient, gradient) / 6
    mass = jac[:, None, None] * TRI_REF_MASS
    stiffness = jac[:, None, None] * metric
    if not derivative:
        return mass.astype(float), stiffness.astype(float), None, None
    jac_dot = jac * np.trace(inv @ dot_axes, axis1=1, axis2=2)
    grad_dot = np.einsum("qik,tkj->tqij", D_REF, -inv @ dot_axes @ inv)
    half = np.einsum("tqik,tqjk->tij", grad_dot, gradient) / 6
    ds = jac_dot[:, None, None] * metric + jac[:, None, None] * (half + half.swapaxes(1, 2))
    return mass.astype(float), stiffness.astype(float), (jac_dot[:, None, None] * TRI_REF_MASS).astype(float), ds.astype(float)


def build_interpolation(points, ext_active, global_to_reduced, wave, velocity=None):
    rows, cols, values, dot_values = [], [], [], []
    n_ext = len(ext_active)
    n_roi = wave.state_cells
    count_new = 0
    for i, xy in enumerate(points):
        if (xy > 1e-10).all() and (xy < n_roi - 1e-10).all():
            rows.append(i)
            cols.append(n_ext + count_new)
            values.append(1.)
            dot_values.append(0.)
            count_new += 1
            continue
        side = int(np.argmin(np.minimum(xy, n_roi - xy)))
        edge = int(np.rint(xy[side]))
        along = 1 - side
        walking = int(np.floor(xy[along] + 1e-10).clip(0, n_roi - 1))
        local_coord = (xy[along] - walking).clip(0, 1)
        which = np.zeros(2, dtype=int)
        which[along], which[side] = walking, min(edge, n_roi - 1)
        original = wave.elements[which[1] * n_roi + which[0]].reshape(3, 3)
        index = 2 if edge == n_roi else 0
        source = original[index, :] if side == 1 else original[:, index]
        v, d = _basis(2, np.atleast_1d(local_coord))
        rows.extend([i] * 3)
        cols.extend(global_to_reduced[source])
        values.extend(v.ravel())
        dot_values.extend(d.ravel() * (0. if velocity is None else velocity[i, along]))
    shape = (len(points), n_ext + count_new)
    projection = coo_matrix((values, (rows, cols)), shape=shape).tocsr()
    projection_dot = None if velocity is None else coo_matrix((dot_values, (rows, cols)), shape=shape).tocsr()
    return projection, projection_dot, count_new


def translation_chart(vertices, lines, translation, h):
    normal = np.asarray([normal for normal, _ in lines])
    offset = np.asarray([offset for _, offset in lines])
    moved = translation / h
    distance = vertices @ normal.T - offset
    velocity = np.empty_like(vertices)
    defect = 0.
    for i, p in enumerate(vertices):
        on_interface = abs(distance[i]) <= 1e-10
        on_grid = abs(p - np.rint(p)) <= 1e-10
        rows = np.vstack((normal[on_interface], np.eye(2)[on_grid]))
        rhs = np.r_[normal[on_interface] @ moved, np.zeros(on_grid.sum())]
        velocity[i], _, rank, _ = np.linalg.lstsq(rows, rhs, rcond=None)
        if rank < 2:
            raise ArithmeticError("Cut vertex does not have two independent mesh constraints")
        defect = max(defect, np.linalg.norm(rows @ velocity[i] - rhs))
    if defect > 1e-9:
        raise ArithmeticError(f"Moving line coincides with a topology event, defect {defect:g}")
    # First possible intersection event along the prescribed line in geometry
    # coordinates, in either direction. Include stationary grid constraints.
    changes = (velocity - moved) @ normal.T
    dm = abs(distance) > 1e-10
    with np.errstate(divide="ignore", invalid="ignore"):
        phase_limit = np.min(np.abs(distance[dm] / changes[dm]))
    cell_low = np.where(abs(vertices - np.rint(vertices)) <= 1e-10, 1., vertices - np.floor(vertices))
    with np.errstate(divide="ignore", invalid="ignore"):
        grid_limit = np.min(np.minimum(cell_low, np.where(cell_low == 1., 1., 1 - cell_low)) / abs(velocity))
    return velocity, min(float(phase_limit), float(grid_limit)), float(defect)


class FittedTE:
    def __init__(self, wave, theta, fitted=True):
        start = perf_counter()
        self.wave = wave
        self.theta = theta
        phase_query = BubbleIntegrals(wave, 0)
        lines = lines_for(POLYGONS, wave.h, wave.side) if fitted else []
        self.lines = lines
        tris, phases = [], []
        n = wave.state_cells
        for row in range(n):
            for col in range(n):
                for region in split_cell(col, row, lines):
                    for tri in local_triangles(region):
                        if abs(cross(tri[1] - tri[0], tri[2] - tri[0])) < 1e-11:
                            continue
                        tris.append(tri)
                        phases.append(phase_query.phase(tri.mean(axis=0) if fitted else [col + .5, row + .5]))
        self.triangles = np.stack(tris)
        self.phase = np.array(phases)
        midpoints = self.triangles[:, MIDPOINTS, :].mean(axis=2)
        all_points = np.concatenate((self.triangles, midpoints), axis=1).reshape(-1, 2)
        _, first, ix = np.unique(np.round(all_points, 11), axis=0, return_index=True, return_inverse=True)
        self.points = all_points[first]
        self.connect = ix.reshape(len(tris), 6)

        # Retain exterior Q2, excluding the Q2 ROI state contribution. Fitted
        # P2 interface nodes share a trace and the exterior edge ties are exact.
        all_blocks = wave.integrals[0, :2].sum(axis=0) + wave.k ** 2 * wave.h ** 2 * self.roi_q2_mass()
        subtract = scatter_local(wave, np.broadcast_to(all_blocks, (n*n, 9, 9)))
        vacuum_ext = wave.vacuum - subtract[wave.active][:, wave.active].tocsc()
        jj, ii = wave.active // len(wave.axis), wave.active % len(wave.axis)
        exterior = (np.abs(wave.axis[ii]) >= wave.side / 2 - 1e-12) | (np.abs(wave.axis[jj]) >= wave.side / 2 - 1e-12)
        self.outside = np.where(exterior)[0]
        self.outside_active = wave.active[self.outside]
        self.global_to_reduced = np.full(wave.shape[0], -1, dtype=int)
        self.global_to_reduced[self.outside_active] = np.arange(len(self.outside))
        projection, _, new = build_interpolation(self.points, self.outside_active, self.global_to_reduced, wave)
        self.outer = csr_matrix(projection.shape[1:] * 2, dtype=complex)
        out = vacuum_ext[self.outside][:, self.outside].tocoo()
        self.outer = coo_matrix((out.data, (out.row, out.col)), shape=self.outer.shape).tocsc()
        self.receiver = wave.receiver[:, self.outside]
        self.dropped_receiver_operator_relative = float(np.linalg.norm(wave.receiver[:, ~exterior]) / np.linalg.norm(wave.receiver))
        self.n_outer = len(self.outside)
        self.ext_inc = np.zeros((projection.shape[1], len(theta)), dtype=complex)
        self.ext_inc[:self.n_outer] = wave.incident[self.outside_active]
        self.edge = (self.points < 1e-10).any(axis=1) | (self.points > n - 1e-10).any(axis=1)
        self.direction_cosines = np.stack((np.cos(theta), np.sin(theta)))
        self.roi_forms = self.geometry()
        self.setup_s = perf_counter() - start
        self.roi_unknowns = new

    def roi_q2_mass(self):
        # Integrals of tensor-product one-dimensional Q2 Lagrange functions.
        m = np.array([[4., 2., -1.], [2., 16., 2.], [-1., 2., 4.]]) / 30
        return np.kron(m, m)

    def assemble(self, blocks):
        form = (len(blocks), 6, 6)
        row = np.broadcast_to(self.connect[:, :, None], form)
        col = np.broadcast_to(self.connect[:, None, :], form)
        return coo_matrix((blocks.ravel(), (row.ravel(), col.ravel())),
                          shape=(len(self.points),) * 2).tocsr()

    def moving_geometry(self, translation):
        vertex_ids, idx = np.unique(self.connect[:, :3], return_inverse=True)
        vertex_v, limit, constraint_error = translation_chart(self.points[vertex_ids], self.lines, translation, self.wave.h)
        triangle_v = vertex_v[idx].reshape(self.triangles.shape)
        midpoint_v = triangle_v[:, MIDPOINTS, :].mean(axis=2)
        mesh_v = np.empty_like(self.points)
        mesh_v[self.connect.ravel()] = np.concatenate((triangle_v, midpoint_v), axis=1).reshape(-1, 2)
        return triangle_v, mesh_v, limit, constraint_error

    def geometry(self, chart=None, step=0., derivative=False):
        wave = self.wave
        triangle_v, mesh_v = chart[:2] if chart is not None else (None, None)
        points = self.points if mesh_v is None else self.points + step * mesh_v
        m, k, dm, dk = local_matrices(self.triangles, triangle_v, step, derivative)
        unit = wave.k ** 2 * wave.h ** 2
        projection, projection_dot, _ = build_interpolation(
            points, self.outside_active, self.global_to_reduced, wave, mesh_v if derivative else None)
        incident = np.exp(1j * wave.k * ((points * wave.h - wave.side / 2) @ self.direction_cosines))
        incident[self.edge] = (projection @ self.ext_inc)[self.edge]
        incident_dot = None
        if derivative:
            incident_dot = (1j * wave.k * wave.h) * (mesh_v @ self.direction_cosines) * incident
            incident_dot[self.edge] = (projection_dot @ self.ext_inc)[self.edge]
        return m * unit, k, projection, incident, None if dm is None else dm * unit, dk, projection_dot, incident_dot

    def solve(self, chi, direction=None, geometry=None):
        start = perf_counter()
        mass, stiffness, projection, incident, dm, dk, dp, di = self.roi_forms if geometry is None else geometry
        b = 1 / (1 + np.r_[0., chi])
        coefficient = b[self.phase, None, None]
        form = self.assemble(mass - coefficient * stiffness)
        diff = self.assemble((1 - coefficient) * stiffness)
        sys = self.outer + (projection.T @ form @ projection).tocsc()
        rhs = -projection.T @ (diff @ incident)
        lu = splu(sys)
        state = lu.solve(np.asfortranarray(rhs))
        y = self.receiver @ state[:self.n_outer]
        residual = max(np.linalg.norm(sys @ state - rhs, axis=0) / np.linalg.norm(rhs, axis=0))
        dy, dual_check = None, None
        if direction is not None:
            db = -np.r_[0., direction] * b ** 2
            derivative = -db[self.phase, None, None] * stiffness
            loc_state = projection @ state
            if dk is None:
                tangent_rhs = -projection.T @ (self.assemble(derivative) @ (incident + loc_state))
            else:
                da = self.assemble(dm - coefficient * dk + derivative)
                dc = self.assemble((1 - coefficient) * dk + derivative)
                tangent_rhs = -dp.T @ (diff @ incident + form @ loc_state)
                tangent_rhs -= projection.T @ (dc @ incident + diff @ di + da @ loc_state + form @ (dp @ state))
            direction_state = lu.solve(np.asfortranarray(tangent_rhs))
            dy = self.receiver @ direction_state[:self.n_outer]
            ports = np.zeros((sys.shape[0], self.receiver.shape[0]), dtype=complex)
            ports[:self.n_outer] = self.receiver.T
            transpose = lu.solve(np.asfortranarray(ports), trans="T")
            dual_check = float(np.linalg.norm(dy - transpose.T @ tangent_rhs) / np.linalg.norm(dy))
        return y, dy, dict(matrix_wall_s=perf_counter() - start, relative_state_residual=float(residual),
                           total_nodes=sys.shape[0], roi_inner_dof=self.roi_unknowns, outside_inclusive_dof=self.n_outer,
                           triangles=len(self.triangles), p2_interface_mesh_nodes=len(self.points), nonzero_lu=lu.nnz,
                           roi_square_split_area=float(mass.sum() / self.wave.k ** 2),
                           complex_bilinear_tangent_check=dual_check)

    def conformity(self):
        edge = np.concatenate([self.connect[:, ij] for ij in MIDPOINTS])
        pair, count = np.unique(np.sort(edge, axis=1), axis=0, return_counts=True)
        endpoint = self.points[pair]
        low = (abs(endpoint) < 1e-11).all(axis=1).any(axis=1)
        high = (abs(endpoint - self.wave.state_cells) < 1e-11).all(axis=1).any(axis=1)
        boundary = low | high
        return dict(boundary_edges=int(boundary.sum()), interior_edges=int((~boundary).sum()),
                    wrong_boundary_incidence=int((count[boundary] != 1).sum()),
                    wrong_interior_incidence=int((count[~boundary] != 2).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT.parent / "te_shared_fitted")
    args = parser.parse_args()
    archive = dict(np.load(args.archive, allow_pickle=False))
    part = {"fit": np.ix_(archive["rx_train"], archive["tx_train"]),
            "hold_port": np.ix_(archive["rx_out"], archive["tx_out"]), "all": np.s_[:, :]}
    wave = WaveSolver("TE", archive["theta"], archive["rx_xy"], archive["rx_pol"], n=32, order=2, exterior_h=.0625)
    model = FittedTE(wave, archive["theta"])
    direction = np.array([.23, -.32, .19])
    y, _, receipt = model.solve(CONTRASTS)
    cold = model.setup_s + wave.setup_stats["wall_s"] + receipt["matrix_wall_s"]
    _, tangent, receipt_amplitude = model.solve(CONTRASTS, direction)
    dfd = []
    for step in (2e-4, 7e-5, 2e-5, 7e-6):
        fd = (model.solve(CONTRASTS + step * direction)[0] - model.solve(CONTRASTS - step * direction)[0]) / (2 * step)
        dfd.append(dict(step=step, relative=float(np.linalg.norm(fd - tangent) / np.linalg.norm(tangent))))
    translation = np.array([.03, -.04])
    chart = model.moving_geometry(translation)
    _, tangent_shape, receipt_shape = model.solve(CONTRASTS, direction, model.geometry(chart, derivative=True))
    dfd_shape = []
    for step in (1.5e-4, 7e-5, 5e-5, 3.5e-5, 2.5e-5, 1.5e-5, 5e-6, 1.5e-6):
        if step >= chart[2]:
            continue
        yp = model.solve(CONTRASTS + step * direction, geometry=model.geometry(chart, step))[0]
        ym = model.solve(CONTRASTS - step * direction, geometry=model.geometry(chart, -step))[0]
        fd = (yp - ym) / (2 * step)
        dfd_shape.append(dict(step=step, relative=float(np.linalg.norm(fd - tangent_shape) / np.linalg.norm(tangent_shape))))
    plain = FittedTE(wave, archive["theta"], fitted=False)
    y_plain, _, plain_receipt = plain.solve(CONTRASTS)
    result = dict(observation_id=OBS_ID, mode="shared_fitted_P2_TE", sigma_fit_rms=rms(archive["noise"]),
                  geometry_and_state_setup_s=model.setup_s, vacuum_setup_s=wave.setup_stats["wall_s"], cold_s=cold,
                  reference_q2_dof=len(wave.active), **receipt, **score(y, archive, part),
                  omitted_roi_indirect_receiver_operator_relative=model.dropped_receiver_operator_relative,
                  amplitude_dual_derivatives=dfd,
                  amplitude_bilinear_check=receipt_amplitude["complex_bilinear_tangent_check"],
                  amplitude_and_translation_derivative=dfd_shape,
                  amplitude_and_translation_bilinear_check=receipt_shape["complex_bilinear_tangent_check"],
                  normalized_chart_translation=translation.tolist(), cut_event_distance=chart[2],
                  chart_motion_constraint_defect=chart[3],
                  conformity=model.conformity(),
                  same_P2_backend_center_sample=dict(**plain_receipt, **score(y_plain, archive, part)))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "arrays.npz", y=y, plain_p2=y_plain, tangent=tangent, tangent_shape=tangent_shape,
                        truth=archive["clean"], noise=archive["noise"],
                        points=model.points * wave.h - wave.side / 2, triangles=model.triangles,
                        phase=model.phase, basis=model.connect)


if __name__ == "__main__":
    main()
