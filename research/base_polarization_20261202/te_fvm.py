"""Independent 2D TE forward solve for H_z, with conservative edge fluxes."""
from time import perf_counter, process_time

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu


class TEFluxReference:
    """Node/face finite volumes for div(eps_r^-1 grad H_z)+k² H_z=0.

    H_z is impedance-normalized. A stretched-coordinate PML closes the box.
    The outgoing field is driven only by the contrast operator on an analytic
    incident plane wave, so the discrete vacuum incident residual cannot leak
    in as a domain-wide scattering source.
    """

    def __init__(self, points_per_wavelength=72, k=2 * np.pi, exterior_ratio=2.5,
                 pml_start=2.48, pml_width=1.05, damping=5.4):
        self.k = k
        self.inverse_pitch = points_per_wavelength
        fine_h = 1 / points_per_wavelength
        # H nodes are deliberately not shared with the inverse grid. Splitting
        # the fine interval around zero yields a single central node.
        positive = [i * fine_h for i in range(points_per_wavelength + 1)]
        while positive[-1] < pml_start + pml_width:
            last = positive[-1]
            scale = np.clip((last - 1) / .9, 0., 1.)
            positive.append(last + fine_h * (1 + (exterior_ratio - 1) * scale))
        self.axis = np.r_[-np.asarray(positive[1:])[::-1], positive]
        self.x, self.y = np.meshgrid(self.axis, self.axis)
        self.mid = (self.axis[1:] + self.axis[:-1]) / 2
        self.step = np.diff(self.axis)
        self.width = np.r_[self.step[0] / 2, (self.step[1:] + self.step[:-1]) / 2, self.step[-1] / 2]
        self.pml_start, self.pml_width, self.damping = pml_start, pml_width, damping
        self.stretch_node = self._stretch(self.axis)
        self.stretch_edge = self._stretch(self.mid)
        self.vertex = np.arange(len(self.axis)**2).reshape(len(self.axis), -1)
        self.active = self.vertex[1:-1, 1:-1].ravel()
        pml_area = self.width * self.stretch_node
        self.mass = k**2 * np.multiply.outer(pml_area, pml_area).ravel()
        self.vacuum_east = np.multiply.outer(pml_area, 1 / (self.stretch_edge * self.step))
        self.vacuum_north = self.vacuum_east.T
        self.n = len(self.axis)

    def _stretch(self, x):
        return 1 + 1j * self.damping * np.maximum(np.abs(x) - self.pml_start, 0.)**3 / self.pml_width**3

    def _edge_coefficients(self, shape_fn, samples):
        """Integrate cut edges: harmonic flux across edge, average along face."""
        near = np.flatnonzero(np.abs(self.axis) <= 1.03)
        edges = np.flatnonzero(np.abs(self.mid) <= 1.03)
        midpoint_x = self.mid[edges][None, :]
        midpoint_y = self.axis[near][:, None]
        cell_x = self.step[edges][None, :]
        cell_y = self.width[near][:, None]
        offsets = (np.arange(samples) + .5) / samples - .5
        along_east = np.zeros((len(near), len(edges)))
        along_north_transpose = np.zeros_like(along_east)
        for transverse in offsets:
            eps_east = np.zeros_like(along_east)
            eps_north = np.zeros_like(along_east)
            for longitudinal in offsets:
                x = midpoint_x + longitudinal * cell_x
                y = midpoint_y + transverse * cell_y
                eps_east += shape_fn(x, y)[0]
                eps_north += shape_fn(y, x)[0]
            along_east += 1 / eps_east
            along_north_transpose += 1 / eps_north
        east = np.ones_like(self.vacuum_east.real)
        north = east.T.copy()
        east[np.ix_(near, edges)] = along_east
        north[np.ix_(edges, near)] = along_north_transpose.T
        return east, north

    @staticmethod
    def _stiffness(left, right, weight, size):
        left, right, weight = left.ravel(), right.ravel(), weight.ravel()
        return coo_matrix(
            (np.concatenate((weight, weight, -weight, -weight)),
             (np.concatenate((left, right, left, right)), np.concatenate((right, left, left, right)))),
            shape=(size, size),
        ).tocsr()

    def _operator(self, east, north):
        size = self.n**2
        matrix = self._stiffness(self.vertex[:, :-1], self.vertex[:, 1:], east, size)
        matrix += self._stiffness(self.vertex[:-1, :], self.vertex[1:, :], north, size)
        return matrix

    def solve(self, shape_fn, theta, samples=8):
        theta = np.asarray(theta)
        wall_start, cpu_start = perf_counter(), process_time()
        eta_east, eta_north = self._edge_coefficients(shape_fn, samples)
        east, north = self.vacuum_east * eta_east, self.vacuum_north * eta_north
        operator = self._operator(east, north) + diags(self.mass, format="csr")
        contrast = self._operator(east - self.vacuum_east, north - self.vacuum_north)
        phase = self.x[:, :, None] * np.cos(theta) + self.y[:, :, None] * np.sin(theta)
        incident = np.exp(1j * self.k * phase.reshape(-1, len(theta)))
        rhs = -(contrast @ incident)[self.active]
        interior = operator[self.active][:, self.active].tocsc()
        factor_start, factor_cpu = perf_counter(), process_time()
        lu = splu(interior)
        factor_wall, factor_cpu = perf_counter() - factor_start, process_time() - factor_cpu
        interior_solution = np.ascontiguousarray(lu.solve(np.asfortranarray(rhs)))
        solution = np.zeros(incident.shape, dtype=np.complex128)
        solution[self.active] = interior_solution
        residual = np.linalg.norm(interior @ interior_solution - rhs, axis=0) / np.maximum(
            np.linalg.norm(rhs, axis=0), np.finfo(float).tiny
        )
        total = (solution + incident).reshape(self.n, self.n, len(theta))
        fields = {
            "scattered_h": solution.reshape(self.n, self.n, len(theta)),
            "total_h": total,
            "eta_east": eta_east,
            "eta_north": eta_north,
            "relative_residuals": residual,
        }
        diagnostics = {
            "axis_nodes": self.n, "active_unknowns": len(self.active), "lu_nonzeros": lu.nnz,
            "factorization_wall_seconds": factor_wall,
            "factorization_process_seconds": factor_cpu,
            "wall_seconds": perf_counter() - wall_start,
            "process_seconds": process_time() - cpu_start,
            "relative_residuals": residual.tolist(),
        }
        return fields, diagnostics

    def receivers(self, scattered_h, rx_xy, rx_pol):
        """Differentiate the vacuum H_z spline at physical receivers."""
        x, y = rx_xy.T
        if np.any(np.abs(rx_xy) >= self.pml_start):
            raise ValueError("Receiver lies in PML")
        ports = np.empty((len(rx_xy), scattered_h.shape[-1]), dtype=np.complex128)
        for source, field in enumerate(np.moveaxis(scattered_h, -1, 0)):
            real = RectBivariateSpline(self.axis, self.axis, field.real)
            imag = RectBivariateSpline(self.axis, self.axis, field.imag)
            d_y = real.ev(y, x, dx=1) + 1j * imag.ev(y, x, dx=1)
            d_x = real.ev(y, x, dy=1) + 1j * imag.ev(y, x, dy=1)
            ports[:, source] = (1j / self.k) * (rx_pol[:, 0] * d_y - rx_pol[:, 1] * d_x)
        return ports

    def electric_components(self, fields):
        """Export registered physical E on interlaced faces and Gauss residual."""
        total = fields["total_h"]
        dx_h = np.diff(total, axis=1)
        dy_h = np.diff(total, axis=0)
        dy = self.step[:, None, None]
        dx = self.step[None, :, None]
        dx_d = (-1j / self.k) * dx_h / dx
        dy_d = (1j / self.k) * dy_h / dy
        # Each primary-grid rectangle is one flux control volume for D:
        # upper-minus-lower tangential derivative cancels its side counterpart.
        flux = np.diff(dy_d * dy, axis=1) + np.diff(dx_d * dx, axis=0)
        gauss_flux_scale = np.linalg.norm(dy_d * dy) + np.linalg.norm(dx_d * dx)
        return (
            dy_d * fields["eta_north"][..., None],
            dx_d * fields["eta_east"][..., None],
            float(np.linalg.norm(flux) / max(gauss_flux_scale, np.finfo(float).tiny)),
        )
