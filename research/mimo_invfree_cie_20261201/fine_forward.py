"""Independent square-pulse Galerkin forward solver for the fine TM data."""
from time import perf_counter, process_time

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.special import hankel1
from scipy.sparse.linalg import LinearOperator, gmres


def points(side, width):
    axis = (np.arange(side) + 0.5) * (width / side) - width / 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack((x.ravel(), y.ravel()))


def radial_green(k, radius):
    return 0.25j * hankel1(0, k * radius)


def point_green(k, receivers, sources, *, self_term=False):
    distance = np.linalg.norm(receivers[:, None] - sources[None, :], axis=2)
    coincident = distance == 0
    if coincident.any() and not self_term:
        raise ValueError("Coincident point coordinates require a renormalized self-term")
    green = radial_green(k, np.where(coincident, 1.0, distance))
    green[coincident] = 0.25j
    return green


def gauss01(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes + 1) / 2, weights / 2


def square_point_green(k, centers, external, cellwidth):
    """Mean Green function on each cell, as impressed by an external point."""
    nodes, weights = gauss01(8)
    displacement = centers[:, None] - external[None, :]
    value = np.zeros(displacement.shape[:-1], dtype=complex)
    for x, wx in zip(nodes, weights, strict=True):
        for y, wy in zip(nodes, weights, strict=True):
            offset = cellwidth * np.array([x - 0.5, y - 0.5])
            value += wx * wy * radial_green(k, np.linalg.norm(displacement + offset, axis=2))
    return value


def pair_kernel(k, side, cellwidth):
    """Mean over test and source squares for each nonnegative pair offset."""
    dy, dx = np.indices((side, side))
    value = np.zeros((side, side), complex)
    near = (dx <= 1) & (dy <= 1) & ((dx + dy) > 0)
    far = (dx > 1) | (dy > 1)
    for mask, order in ((far, 6), (near, 32)):
        nodes, weights = gauss01(order)
        nodes = np.concatenate((-nodes, nodes))
        weights = np.tile(weights, 2) * (1 - abs(nodes))
        values = np.zeros(np.count_nonzero(mask), complex)
        x, y = dx[mask], dy[mask]
        for qx, wx in zip(nodes, weights, strict=True):
            for qy, wy in zip(nodes, weights, strict=True):
                radius = cellwidth * np.hypot(x + qx, y + qy)
                values += wx * wy * radial_green(k, radius)
        value[mask] = values

    # Difference variables have a triangular density. Splitting the square
    # into eight triangles and using y=u*v, x=u removes the corner singularity.
    nodes, weights = gauss01(96)
    u, v = np.meshgrid(nodes, nodes, indexing="ij")
    mass = 8 * weights[:, None] * weights[None, :] * u * (1 - u) * (1 - u * v)
    value[0, 0] = np.sum(mass * radial_green(k, cellwidth * u * np.hypot(1, v)))
    return (value + value.T) / 2


class FineInterior:
    """Reusable fine Green setup, with per-object solves on occupied cells."""

    def __init__(self, side, width, k, port_positions, probe_positions):
        wall, cpu = perf_counter(), process_time()
        self.side = side
        self.k = k
        self.cellwidth = width / side
        self.centers = points(side, width)
        self.kernel = pair_kernel(k, side, self.cellwidth)
        self.ports = square_point_green(k, self.centers, port_positions, self.cellwidth)
        self.probes = square_point_green(k, self.centers, probe_positions, self.cellwidth)
        self.pad = next_fast_len(2 * side - 1)
        shifts = np.arange(1 - side, side)
        inds = shifts % self.pad
        embedding = np.zeros((self.pad, self.pad), complex)
        embedding[np.ix_(inds, inds)] = self.kernel[np.ix_(abs(shifts), abs(shifts))]
        self.spectrum = fft2(embedding, workers=1)
        self.setup_wall_s = perf_counter() - wall
        self.setup_cpu_s = process_time() - cpu

    def solve(self, material):
        start_wall, start_cpu = perf_counter(), process_time()
        active = np.flatnonzero(material)
        drive = self.ports[active]
        strength = (self.k * self.cellwidth) ** 2 * material[active]
        workspace = np.zeros((self.pad, self.pad), complex)
        y, x = np.unravel_index(active, (self.side, self.side))

        def state(current):
            workspace[y, x] = current
            field = ifft2(fft2(workspace, workers=1) * self.spectrum, workers=1)
            return current - strength * field[y, x]

        n = len(active)
        total_rhs = drive.shape[1]
        currents = np.empty((n, total_rhs), dtype=complex)
        relative_residual = np.zeros(total_rhs)
        iterations = np.zeros(total_rhs, dtype=np.int64)
        if n:
            operator = LinearOperator((n, n), matvec=state, dtype=np.complex128)
            diagonal = 1 - strength * self.kernel[0, 0]
            preconditioner = LinearOperator(
                (n, n), matvec=lambda z: z / diagonal, dtype=np.complex128,
            )
            for source, field in enumerate(drive.T):
                trace = []
                rhs = strength * field
                solution, status = gmres(
                    operator, rhs, M=preconditioner, restart=80, maxiter=30,
                    rtol=2e-11, atol=0.0, callback=trace.append, callback_type="pr_norm",
                )
                residual = np.linalg.norm(state(solution) - rhs) / np.linalg.norm(rhs)
                if status or not np.isfinite(residual) or residual > 3e-11:
                    raise RuntimeError(f"Fine GMRES source {source}: {status=}, {residual=}")
                currents[:, source] = solution
                relative_residual[source] = residual
                iterations[source] = len(trace)

        # Current and interaction blocks correspond to unit *integrated* point-source
        # strengths. Transposes implement reciprocity in the shared mass convention.
        interaction = drive.T @ currents
        probe_interaction = self.probes[active].T @ currents
        return {
            "fine_active_indices": active,
            "current_per_unit_outer": currents,
            "material_port_interaction": interaction,
            "material_probe_interaction": probe_interaction,
            "gmres_relative_residual": relative_residual,
            "gmres_iterations": iterations,
            "forward_wall_s": perf_counter() - start_wall,
            "forward_cpu_s": process_time() - start_cpu,
        }
