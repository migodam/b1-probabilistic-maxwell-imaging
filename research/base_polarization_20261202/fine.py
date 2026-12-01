"""Independent fine-mesh Maxwell reference, one scalar state per polarization.

TE reuses the prior conservative H_z PML finite volumes. For TM only the cell
mass is material weighted. Neither reference calls the volume integral operators.
"""

from time import perf_counter, process_time

import numpy as np
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from materials import K, SIDE
from te_fvm import TEFluxReference


class Fine(TEFluxReference):
    def __init__(self, pitch, pml_start=2.48, pml_width=1.05, damping=5.4):
        super().__init__(pitch, k=K, exterior_ratio=2.5, pml_start=pml_start,
                         pml_width=pml_width, damping=damping)

    def overlap(self, lo, hi, n):
        edges = np.linspace(-SIDE / 2, SIDE / 2, n + 1)
        length = np.maximum(0., np.minimum(hi[:, None], edges[None, 1:]) -
                            np.maximum(lo[:, None], edges[None, :-1]))
        return length / (hi - lo)[:, None]

    def cell_coefficients(self, m):
        """Integrate Cartesian material pieces exactly on every overlap."""
        n = int(np.sqrt(m.size))
        m = np.asarray(m).reshape(n, n)
        a = self.overlap(self.axis[:-1], self.axis[1:], n)
        ends = np.r_[self.axis[0], self.mid, self.axis[-1]]
        b = self.overlap(ends[:-1], ends[1:], n)
        return b @ m @ b.T, 1 + b @ (1 / (1 + m @ a.T) - 1), (1 + b @ (1 / (1 + m.T @ a.T) - 1)).T

    def continuous_mass(self, shape_fn, samples):
        near = np.flatnonzero(np.abs(self.axis) <= 1.04)
        x, y = self.x[np.ix_(near, near)], self.y[np.ix_(near, near)]
        w = self.width[near]
        offsets = (np.arange(samples) + .5) / samples - .5
        average = np.zeros_like(x)
        for dy in offsets:
            for dx in offsets:
                average += shape_fn(x + dx * w[None, :], y + dy * w[:, None])[0] - 1.
        m = np.zeros_like(self.x)
        m[np.ix_(near, near)] = average / samples**2
        return m

    def solve_case(self, pol, theta, shape_fn=None, cell_m=None, samples=8):
        if (shape_fn is None) == (cell_m is None) or pol not in ('TE', 'TM'):
            raise ValueError('Give one continuous or Cartesian material, and TM or TE')
        start = perf_counter(), process_time()
        if cell_m is not None:
            m_nodes, east, north = self.cell_coefficients(cell_m)
        vacuum = diags(self.mass, format='csr')
        if pol == 'TM':
            if cell_m is None:
                m_nodes = self.continuous_mass(shape_fn, samples)
            perturbation = diags(self.mass * m_nodes.ravel(), format='csr')
            operator = self._operator(self.vacuum_east, self.vacuum_north) + vacuum + perturbation
        else:
            if cell_m is None:
                east, north = self._edge_coefficients(shape_fn, samples)
            operator = self._operator(self.vacuum_east * east, self.vacuum_north * north) + vacuum
            perturbation = self._operator(self.vacuum_east * (east - 1), self.vacuum_north * (north - 1))
        phase = self.x[:, :, None] * np.cos(theta) + self.y[:, :, None] * np.sin(theta)
        incident = np.exp(1j * self.k * phase.reshape(-1, len(theta)))
        rhs = -(perturbation @ incident)[self.active]
        interior = operator[self.active][:, self.active].tocsc()
        lu_start = perf_counter(), process_time()
        lu = splu(interior)
        lu_wall, lu_cpu = perf_counter() - lu_start[0], process_time() - lu_start[1]
        scattered_inner = np.ascontiguousarray(lu.solve(np.asfortranarray(rhs)))
        scattered = np.zeros_like(incident)
        scattered[self.active] = scattered_inner
        relative = np.linalg.norm(interior @ scattered_inner - rhs, axis=0) / np.maximum(
            np.linalg.norm(rhs, axis=0), np.finfo(float).tiny)
        shape = (self.n, self.n, len(theta))
        stats = dict(pitch=self.inverse_pitch, nodes=self.n, unknowns=len(self.active), lu_nonzero=lu.nnz,
                     lu_wall_s=lu_wall, lu_cpu_s=lu_cpu, wall_s=perf_counter() - start[0],
                     cpu_s=process_time() - start[1], residual=float(relative.max()))
        return (scattered + incident).reshape(shape), scattered.reshape(shape), stats

    def ports(self, pol, scattered, rx_xy, rx_pol):
        if pol == 'TE':
            return self.receivers(scattered, rx_xy, rx_pol)
        x, y = rx_xy.T
        return np.column_stack([RectBivariateSpline(self.axis, self.axis, values.real).ev(y, x) +
                                1j * RectBivariateSpline(self.axis, self.axis, values.imag).ev(y, x)
                                for values in np.moveaxis(scattered, -1, 0)])


def sample_fields(pol, axis, total, xy, eps):
    """Interpolate on the reference staggered grid, then apply local constitutive law."""
    xy = np.asarray(xy)
    eps = np.broadcast_to(eps, (len(xy),))[:, None, None]
    coords = xy[:, ::-1]
    if pol == 'TM':
        electric = RegularGridInterpolator((axis, axis), total)(coords)[:, None, :]
        return electric, eps * electric
    step = np.diff(axis)
    mid = (axis[1:] + axis[:-1]) / 2
    dx = -1j * np.diff(total, axis=1) / (K * step[None, :, None])
    dy = 1j * np.diff(total, axis=0) / (K * step[:, None, None])
    displacement = np.stack((RegularGridInterpolator((mid, axis), dy)(coords),
                             RegularGridInterpolator((axis, mid), dx)(coords)), axis=1)
    return displacement / eps, displacement


def crop_roi(axis, total):
    idx = np.flatnonzero(np.abs(axis) <= 1 + 3.1 * (axis[len(axis)//2 + 1] - axis[len(axis)//2]))
    lo, hi = idx[0], idx[-1] + 1
    return axis[lo:hi], total[lo:hi, lo:hi]
