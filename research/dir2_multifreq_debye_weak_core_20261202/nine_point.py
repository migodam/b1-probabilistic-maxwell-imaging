"""Compact complex-symmetric TM Helmholtz operator and exact port tangent.

The physical material box is embedded in a square stretched-coordinate PML.
Inside the unstretched box, the dimensionless diagonal/edge/corner stiffness
coefficients are 20/6, -4/6, -1/6. For smooth q=k0^2 epsilon, use the corrected
unknown v=(1+h^2 q/12) u and rational diagonal h^2 q/(1+h^2 q/12).
This gives the fourth-order smooth-interior Mehrstellen equation, by eliminating
the Laplacian of q*u with the corrected unknown. The interface and PML do not
carry a formal fourth-order guarantee.
"""
from time import perf_counter, process_time

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from fine_forward import C0, green, grid_xy


def _stretched_stiffness(axis, h, k_background, pml_start, round_trip):
    """Use a symmetric blend of nodal and Gauss stiffness quadratures."""
    n = axis.size
    extent = axis[-1] + h
    thickness = extent - pml_start
    strength = -2*np.log(round_trip)/thickness

    def stretch(coordinates):
        depth = np.maximum(np.abs(coordinates) - pml_start, 0) / thickness
        return 1 + 1j*strength*depth**3/k_background

    x_origin, y_origin = np.meshgrid(axis[0] + h*np.arange(-1, n),
                                     axis[0] + h*np.arange(-1, n))
    x_origin = x_origin.ravel()
    y_origin = y_origin.ravel()
    local = np.zeros((x_origin.size, 4, 4), dtype=complex)
    gauss = (1/2-1/(2*np.sqrt(3)), 1/2+1/(2*np.sqrt(3)))
    for quadrature in ((0., 1.), gauss):
        for x in quadrature:
            for y in quadrature:
                dx = np.array([-(1-y), 1-y, -y, y])
                dy = np.array([-(1-x), -x, 1-x, x])
                sx = stretch(x_origin + h*x)
                sy = stretch(y_origin + h*y)
                local += ((sy/sx)[:, None, None] * np.outer(dx, dx)
                          + (sx/sy)[:, None, None] * np.outer(dy, dy)) / 8
    ix, iy = np.meshgrid(np.arange(-1, n), np.arange(-1, n))
    ix = ix.ravel()[:, None] + np.array([0, 1, 0, 1])
    iy = iy.ravel()[:, None] + np.array([0, 0, 1, 1])
    inside = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    active = inside[:, :, None] & inside[:, None, :]
    index = iy*n + ix
    rows = np.broadcast_to(index[:, :, None], local.shape)[active]
    cols = np.broadcast_to(index[:, None, :], local.shape)[active]
    stiffness = coo_matrix((local[active], (rows, cols)), shape=(n*n, n*n)).tocsc()
    # The element assembly of transposed entries can differ by final rounding.
    stiffness = (0.5*(stiffness + stiffness.T)).tocsc()
    sx = stretch(axis)
    return stiffness, np.outer(sx, sx).ravel()


class NinePointTM:
    """Point-source TM scattering with a sparse solve and analytic exterior ports."""

    def __init__(self, n, side_m, frequencies_hz, source_xy, receiver_xy,
                 eps_background=3+0j, pml_gap_m=0.023, pml_thickness_m=0.09,
                 pml_round_trip=1e-6, exterior="volume"):
        self.n = int(n)
        self.side_m = float(side_m)
        self.frequencies_hz = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        self.source_xy = np.asarray(source_xy, dtype=float)
        self.receiver_xy = np.asarray(receiver_xy, dtype=float)
        self.eps_background = complex(eps_background)
        self.h = self.side_m/self.n
        self.xy = grid_xy(self.n, self.side_m)
        if exterior not in ("volume", "sample"):
            raise ValueError("exterior must be volume or sample")
        self.exterior = exterior
        self.pml_start = 0.5*self.side_m + pml_gap_m
        if exterior == "sample":
            self.pml_start = max(self.pml_start, float(np.max(np.abs(self.receiver_xy))) + 2*self.h)
        pad = int(np.ceil((self.pml_start+pml_thickness_m-0.5*self.side_m)/self.h))
        self.computational_n = self.n + 2*pad
        self.axis = (np.arange(self.computational_n) + 0.5 - 0.5*self.computational_n)*self.h
        indices = np.arange(self.computational_n**2).reshape(self.computational_n, -1)
        self.material = indices[pad:pad+self.n, pad:pad+self.n].ravel()
        self.pml_round_trip = pml_round_trip
        self._frequencies = {}
        self.last_audit = {}

    def _geometry(self, freq_index):
        if freq_index not in self._frequencies:
            k0 = 2*np.pi*self.frequencies_hz[freq_index]/C0
            squared_step = (k0*self.h)**2
            kb = k0*np.sqrt(self.eps_background)
            stiffness, stretch_area = _stretched_stiffness(
                self.axis, self.h, kb, self.pml_start, self.pml_round_trip
            )
            incident = green(kb, self.xy.reshape(-1, 2)[:, None, :] - self.source_xy)
            if self.exterior == "volume":
                ports = squared_step * green(kb, self.receiver_xy[:, None, :] - self.xy.reshape(-1, 2))
            else:
                index = (self.receiver_xy - self.axis[0])/self.h
                corner = np.floor(index).astype(int)
                fx, fy = (index-corner).T
                ix, iy = corner.T
                sample_weights = np.stack(((1-fy)*(1-fx), (1-fy)*fx, fy*(1-fx), fy*fx), axis=1)
                columns = (iy*self.computational_n + ix)[:, None] + np.array(
                    [0, 1, self.computational_n, self.computational_n+1]
                )
                rows = np.broadcast_to(np.arange(len(index))[:, None], columns.shape)
                ports = coo_matrix((sample_weights.ravel(), (rows.ravel(), columns.ravel())),
                                   shape=(len(index), self.computational_n**2)).tocsr()
            self._frequencies[freq_index] = squared_step, stiffness, stretch_area, incident, ports
        return self._frequencies[freq_index]

    def solve(self, freq_index, eps_map, source_indices=None, receiver_indices=None, derivative=False):
        eps = np.asarray(eps_map, complex)
        if eps.shape != (self.n, self.n) or not np.isfinite(eps).all():
            raise ValueError("epsilon must be a finite (n, n) absolute permittivity map")
        eps = eps.ravel()
        setup_start = perf_counter()
        squared_step, stiffness, stretch_area, incident, ports = self._geometry(freq_index)
        if source_indices is not None:
            incident = incident[:, source_indices]
        if receiver_indices is not None:
            ports = ports[receiver_indices]
        corr = 1+squared_step*eps/12
        corr_b = 1+squared_step*self.eps_background/12
        beta_b = squared_step*self.eps_background/corr_b
        delta_beta = squared_step*eps/corr - beta_b
        diagonal = stretch_area*beta_b
        diagonal[self.material] += delta_beta
        operator = (stiffness-diags(diagonal, format="csc")).tocsc()
        right = np.zeros((operator.shape[0], incident.shape[1]), dtype=complex, order="F")
        v_incident = corr_b*incident
        right[self.material] = delta_beta[:, None]*v_incident

        factor_start = perf_counter()
        process_start = process_time()
        factor = splu(operator, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        factor_seconds = perf_counter() - factor_start
        factor_cpu = process_time() - process_start
        solve_start = perf_counter()
        solve_cpu_start = process_time()
        scattered_v = factor.solve(right)
        total = (scattered_v[self.material] + v_incident)/corr[:, None]

        contrast = eps - self.eps_background
        if self.exterior == "volume":
            data = ports @ (contrast[:, None] * total)
        else:
            data = (ports @ scattered_v)/corr_b
        forward_seconds = perf_counter() - solve_start
        forward_cpu = process_time() - solve_cpu_start
        jacobian = None
        adjoint_seconds = adjoint_cpu = 0.0
        if derivative:
            adjoint_start = perf_counter()
            adjoint_cpu_start = process_time()
            if self.exterior == "volume":
                adjoint_rhs = np.zeros((operator.shape[0], ports.shape[0]), dtype=complex, order="F")
                adjoint_rhs[self.material] = (ports*(contrast/corr)).T
                direct = ports * (1-contrast*squared_step/(12*corr))
            else:
                adjoint_rhs = np.asarray(ports.T.toarray(), order="F")/corr_b
                direct = 0
            adjoint = factor.solve(adjoint_rhs, trans="T")[self.material].T
            jac = (adjoint*(squared_step/corr) + direct)[:, None, :] * total.T[None, :, :]
            jacobian = jac.reshape(ports.shape[0], incident.shape[1], self.n, self.n)
            adjoint_seconds = perf_counter() - adjoint_start
            adjoint_cpu = process_time() - adjoint_cpu_start
        self.last_audit[freq_index] = {
            "setup_wall_s": factor_start-setup_start,
            "factor_wall_s": factor_seconds,
            "factor_cpu_s": factor_cpu,
            "forward_wall_s": forward_seconds,
            "forward_cpu_s": forward_cpu,
            "tangent_wall_s": adjoint_seconds,
            "tangent_cpu_s": adjoint_cpu,
            "computational_shape": (self.computational_n, self.computational_n),
            "operator_nnz": operator.nnz,
            "factor_nnz": factor.nnz,
            "factors": 1,
            "forward_rhs": incident.shape[1],
            "adjoint_rhs": ports.shape[0] if derivative else 0,
        }
        return data, total.reshape(self.n, self.n, -1), jacobian

    def forward_one(self, freq_index, eps_map, return_fields=False):
        data, total, _ = self.solve(freq_index, eps_map)
        return (data, total) if return_fields else data

    def forward(self, eps_by_frequency, return_fields=False):
        eps = np.asarray(eps_by_frequency, dtype=complex)
        if eps.shape != (self.frequencies_hz.size, self.n, self.n):
            raise ValueError("epsilon must have shape (frequency, n, n)")
        outputs = [self.forward_one(i, eps_map, return_fields) for i, eps_map in enumerate(eps)]
        if return_fields:
            data, fields = zip(*outputs)
            return np.stack(data), np.stack(fields)
        return np.stack(outputs)
