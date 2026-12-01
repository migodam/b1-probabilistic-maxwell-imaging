"""Independent square-pulse Galerkin forward, adapted from MIMO 2026-12-01.

Internal quadrature and singular-cell treatment follow that archived solver.
Here the drives are analytic cell-mean plane waves, and J is current density.
"""

from time import perf_counter, process_time

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.special import hankel1
from scipy.sparse.linalg import LinearOperator, gmres

from physics import incident_waves, points


def radial_green(k, radius):
    return 0.25j * hankel1(0, k * radius)


def gauss01(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes + 1) / 2, weights / 2


def square_point_green(k, centers, external, cellwidth):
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

    nodes, weights = gauss01(96)
    u, v = np.meshgrid(nodes, nodes, indexing="ij")
    mass = 8 * weights[:, None] * weights[None, :] * u * (1 - u) * (1 - u * v)
    value[0, 0] = np.sum(mass * radial_green(k, cellwidth * u * np.hypot(1, v)))
    return (value + value.T) / 2


class FineTM:
    def __init__(self, n, width, k, tx_angles, rx_xy):
        start_wall, start_cpu = perf_counter(), process_time()
        self.n = n
        self.k = k
        self.h = width / n
        self.centers = points(n, width)
        self.incident = incident_waves(self.centers, tx_angles, k, self.h)
        self.mass = (k * self.h)**2
        self.port = (self.mass * square_point_green(k, self.centers, rx_xy, self.h)).T
        self.pad = next_fast_len(2 * n - 1)
        self.kernel = self.mass * pair_kernel(k, n, self.h)
        shifts = np.arange(1 - n, n)
        inds = shifts % self.pad
        embedding = np.zeros((self.pad, self.pad), complex)
        embedding[np.ix_(inds, inds)] = self.kernel[np.ix_(abs(shifts), abs(shifts))]
        self.spectrum = fft2(embedding, workers=1)
        self.setup_wall_s = perf_counter() - start_wall
        self.setup_cpu_s = process_time() - start_cpu

    def solve(self, material):
        """Solve on nonzero material cells, then evaluate fields throughout the ROI."""
        start_wall, start_cpu = perf_counter(), process_time()
        active = np.flatnonzero(material)
        currents = np.zeros_like(self.incident)
        total = self.incident.copy()
        residuals = np.zeros(total.shape[1])
        iterations = np.zeros(total.shape[1], dtype=int)
        y, x = np.unravel_index(active, (self.n, self.n))
        work = np.zeros((self.pad, self.pad), complex)
        chi = material[active]

        def green(current):
            work[y, x] = current
            return ifft2(fft2(work, workers=1) * self.spectrum, workers=1)

        def operator(current):
            return current - chi * green(current)[y, x]

        if len(active):
            state = LinearOperator((len(active), len(active)), matvec=operator, dtype=np.complex128)
            diagonal = 1 - chi * self.kernel[0, 0]
            preconditioner = LinearOperator(state.shape, matvec=lambda v: v / diagonal, dtype=np.complex128)
            for source, drive in enumerate(self.incident[active].T):
                trace = []
                rhs = chi * drive
                current, status = gmres(
                    state, rhs, M=preconditioner, restart=100, maxiter=40, rtol=2e-11,
                    atol=0, callback=trace.append, callback_type="pr_norm",
                )
                relative = np.linalg.norm(operator(current) - rhs) / np.linalg.norm(rhs)
                if status or not np.isfinite(relative) or relative > 3e-11:
                    raise RuntimeError(f"Fine source {source}, GMRES {status}, residual {relative:g}")
                residuals[source], iterations[source] = relative, len(trace)
                currents[active, source] = current
                total[:, source] += green(current)[:self.n, :self.n].ravel()

        return dict(Y=self.port @ currents, J=currents, U=total,
                    max_relative_residual=float(residuals.max(initial=0)),
                    gmres_iterations=iterations.tolist(), wall_s=perf_counter() - start_wall,
                    cpu_s=process_time() - start_cpu)
