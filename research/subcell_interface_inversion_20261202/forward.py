"""Cartesian weak-form TE/TM differential scattering and discrete derivatives."""

from dataclasses import dataclass
from time import perf_counter, process_time

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import make_interp_spline
from scipy.sparse import coo_matrix, kron
from scipy.sparse.linalg import splu


@dataclass
class WaveState:
    y: np.ndarray
    residual: float
    stats: dict
    total: np.ndarray
    scattered: np.ndarray
    lu: object


def _basis(order, nodes):
    reference = np.arange(order + 1) / order
    basis = [Polynomial.fromroots(np.delete(reference, i)) for i in range(order + 1)]
    basis = [p / p(x) for p, x in zip(basis, reference, strict=True)]
    return np.column_stack([p(nodes) for p in basis]), np.column_stack([p.deriv()(nodes) for p in basis])


class WaveSolver:
    """Polynomial H¹ states on a Cartesian material grid with stretched PML.

    TE coefficient order is (xx, yy, xy) for grad H in physical coordinates.
    The reciprocal off-diagonal entries are equal and counted together.
    TM coefficients are relative permittivity. Public port arrays are rx × tx.
    """

    def __init__(self, pol, theta, rx_xy, rx_pol, n=32, refine=1, order=2, k=2*np.pi,
                 side=2., pml_start=2.48, pml_width=1.05, damping=5.4, exterior_ratio=2.5, moments=1,
                 exterior_h=None):
        start = perf_counter(), process_time()
        if pol not in ('TE', 'TM') or order not in (1, 2, 3):
            raise ValueError('Use TE or TM and polynomial order 1, 2, or 3')
        if n < 1 or refine < 1 or moments < 1 or abs(side/2) >= pml_start or pml_width <= 0:
            raise ValueError('The material grid must be inside a positive-width exterior PML')
        self.pol, self.n, self.refine, self.order, self.k, self.side = pol, n, refine, order, k, side
        self.state_cells = n * refine
        self.moments = moments
        self.m = self.state_cells * moments
        self.h = side / self.state_cells
        self.coeff_shape = (self.m, self.m) + ((3,) if pol == 'TE' else ())
        self.exterior_h = self.h if exterior_h is None else float(exterior_h)
        if self.exterior_h <= 0:
            raise ValueError('Exterior element pitch must be positive')
        exterior = [side/2]
        while exterior[-1] < pml_start + pml_width:
            fraction = np.clip((exterior[-1] - side/2) / .9, 0., 1.)
            exterior.append(exterior[-1] + self.exterior_h * (1 + (exterior_ratio - 1) * fraction))
        self.edges = np.r_[-np.asarray(exterior[:0:-1]), np.linspace(-side/2, side/2, self.state_cells+1), exterior[1:]]
        local_axis = self.edges[:-1, None] + np.diff(self.edges)[:, None] * np.arange(order) / order
        self.axis = np.r_[local_axis.ravel(), self.edges[-1]]
        self.active = np.arange(self.axis.size**2).reshape(self.axis.size, self.axis.size)[1:-1, 1:-1].ravel()
        self.elements = self._element_vertices(np.arange(self.state_cells) + len(exterior)-1)
        vertices = (self.state_cells**2, (order+1)**2, (order+1)**2)
        self.rows = np.broadcast_to(self.elements[:, :, None], vertices).ravel()
        self.cols = np.broadcast_to(self.elements[:, None, :], vertices).ravel()
        self.by_moment = np.arange(self.m**2).reshape(
            self.state_cells, moments, self.state_cells, moments
        ).transpose(1, 3, 0, 2).reshape(moments**2, self.state_cells**2)

        q, weights = leggauss(max(2*order+1, 5))
        q, weights = (1.+q)/2, weights/2
        v, d = _basis(order, q)
        width = np.diff(self.edges)
        xq = self.edges[:-1, None] + width[:, None] * q[None, :]
        stretch = 1. + 1j * damping * (np.maximum(abs(xq)-pml_start, 0.) / pml_width)**3
        local_m = np.einsum('q,qi,qj,eq,e->eij', weights, v, v, stretch, width)
        local_k = np.einsum('q,qi,qj,eq,e->eij', weights, d, d, 1/stretch, 1/width)
        one_vertices = np.arange(len(width))[:, None] * order + np.arange(order+1)
        one_rows = np.broadcast_to(one_vertices[:, :, None], local_m.shape)
        one_cols = np.broadcast_to(one_vertices[:, None, :], local_m.shape)
        basis_shape = (len(self.axis), len(self.axis))
        self.shape = (len(self.axis)**2,) * 2
        one_m = coo_matrix((local_m.ravel(), (one_rows.ravel(), one_cols.ravel())), shape=basis_shape).tocsr()
        one_k = coo_matrix((local_k.ravel(), (one_rows.ravel(), one_cols.ravel())), shape=basis_shape).tocsr()
        vacuum = k**2 * kron(one_m, one_m) - kron(one_m, one_k) - kron(one_k, one_m)
        self.vacuum = vacuum.tocsr()[self.active][:, self.active].tocsc()

        self.integrals = self._local_integrals(q, weights)
        self.background = np.array([1., 1., 0.] if pol == 'TE' else [1.])

        theta = np.asarray(theta)
        x, y = np.meshgrid(self.axis, self.axis)
        self.incident = np.exp(1j * k * (x.ravel()[:, None]*np.cos(theta) + y.ravel()[:, None]*np.sin(theta)))
        self.receiver = self._receiver(np.asarray(rx_xy), np.asarray(rx_pol), pml_start)[:, self.active]
        self.setup_stats = dict(wall_s=perf_counter()-start[0], cpu_s=process_time()-start[1])
    def _local_integrals(self, q, weights):
        # State shape functions stay attached to the parent element. Exact
        # polynomial integration incorporates the offset of each subpiece.
        piece = []
        for i in range(self.moments):
            v, d = _basis(self.order, (q+i)/self.moments)
            w = weights[:, None] / self.moments
            piece.append((v.T @ (w*v), d.T @ (w*d), v.T @ (w*d)))
        local = []
        for my, ky, dy in piece:
            for mx, kx, dx in piece:
                if self.pol == 'TE':
                    cross = np.kron(dy, dx.T)
                    local.append(-np.stack((np.kron(my, kx), np.kron(ky, mx), cross+cross.T)))
                else:
                    local.append((self.k**2 * self.h**2 * np.kron(my, mx))[None, :, :])
        return np.stack(local)

    def _element_vertices(self, cell):
        one = cell[:, None] * self.order + np.arange(self.order+1)
        return (one[:, None, :, None] * self.axis.size + one[None, :, None, :]).reshape(len(cell)**2, -1)

    def _receiver(self, xy, pol, pml_start):
        if np.any(abs(xy) >= pml_start):
            raise ValueError('Receiver lies in PML')
        spline = make_interp_spline(self.axis, np.eye(self.axis.size), axis=0)
        x, y = xy.T
        sx, sy = spline(x), spline(y)
        value = sy[:, :, None] * sx[:, None, :]
        if self.pol == 'TE':
            dy = spline(y, nu=1)[:, :, None] * sx[:, None, :]
            dx = sy[:, :, None] * spline(x, nu=1)[:, None, :]
            value = (1j/self.k) * (pol[:, 0, None, None]*dy - pol[:, 1, None, None]*dx)
        return value.reshape(len(xy), -1)

    def _contrast(self, coefficients):
        grouped = np.asarray(coefficients).reshape(self.m**2, -1)[self.by_moment]
        pieces = self.integrals.reshape(self.moments**2, len(self.background), -1)
        assembled = np.matmul(grouped, pieces).sum(axis=0)
        return coo_matrix((assembled.ravel(), (self.rows, self.cols)), shape=self.shape).tocsr()

    def solve(self, coefficients):
        """Factor the material operator and return field and true solve residual."""
        start = perf_counter(), process_time()
        coefficients = np.asarray(coefficients)
        if coefficients.shape != self.coeff_shape:
            raise ValueError(f'Expected coefficient array {self.coeff_shape}')
        contrast = self._contrast(coefficients.reshape(self.m**2, -1) - self.background)
        matrix = self.vacuum + contrast[self.active][:, self.active].tocsc()
        rhs = -(contrast @ self.incident)[self.active]
        factor = perf_counter(), process_time()
        lu = splu(matrix)
        solve_rhs = perf_counter(), process_time()
        inside = lu.solve(np.asfortranarray(rhs))
        port = perf_counter(), process_time()
        scattered = np.zeros_like(self.incident)
        scattered[self.active] = inside
        y = self.receiver @ inside
        audit = perf_counter(), process_time()
        absolute = np.linalg.norm(matrix @ inside - rhs, axis=0)
        rhs_norm = np.linalg.norm(rhs, axis=0)
        relative = max(absolute / np.maximum(rhs_norm, np.finfo(float).tiny))
        roi_nodes = (self.state_cells*self.order+1)**2
        stop = perf_counter(), process_time()
        stats = dict(wall_s=stop[0]-start[0], cpu_s=stop[1]-start[1],
                     assembly_rhs_wall_s=factor[0]-start[0], assembly_rhs_cpu_s=factor[1]-start[1],
                     lu_wall_s=solve_rhs[0]-factor[0], lu_cpu_s=solve_rhs[1]-factor[1],
                     solve_rhs_wall_s=port[0]-solve_rhs[0], solve_rhs_cpu_s=port[1]-solve_rhs[1],
                     port_wall_s=audit[0]-port[0], port_cpu_s=audit[1]-port[1],
                     audit_wall_s=stop[0]-audit[0], audit_cpu_s=stop[1]-audit[1], residual=float(relative),
                     unknowns=len(self.active), material_grid=self.m, order=self.order,
                     nodes=self.axis.size, lu_nonzero=lu.nnz, moments=self.moments,
                     state_grid=self.state_cells, exterior_h=self.exterior_h, pml_outer=float(self.axis[-1]),
                     roi_nodes=roi_nodes, exterior_active_nodes=len(self.active)-roi_nodes)
        return WaveState(y, float(relative), stats, scattered + self.incident, scattered, lu)

    def sample_fields(self, state, coefficients, xy, sources=None):
        """Read physical E and D and the scalar FE state in the material square."""
        xy = np.asarray(xy)
        if np.any(abs(xy) >= self.side/2):
            raise ValueError('Sample points must lie inside the material square')
        position = (xy+self.side/2)/self.h
        base = np.floor(position).astype(int)
        x, y = (position-base).T
        ix, iy = base.T
        nodes = self.elements[iy*self.state_cells + ix]
        all_fields = state.total if sources is None else state.total[:, sources]
        field = all_fields[nodes]
        vx, dx = _basis(self.order, x)
        vy, dy = _basis(self.order, y)

        def local(by, bx):
            return np.einsum('qi,qj,qijs->qs', by, bx,
                             field.reshape(len(x), self.order+1, self.order+1, -1))

        scalar = local(vy, vx)
        cx, cy = np.floor(position*self.moments).astype(int).T
        coefficient = coefficients[cy, cx, ...]
        if self.pol == 'TM':
            electric = scalar[:, None, :]
            displacement = coefficient[:, None, None] * electric
        else:
            grad_x, grad_y = local(vy, dx)/self.h, local(dy, vx)/self.h
            b_xx, b_yy, b_xy = coefficient.T[:, :, None]
            displacement = (1j/self.k)*np.stack((grad_y, -grad_x), axis=1)
            electric = (1j/self.k)*np.stack((b_xy*grad_x+b_yy*grad_y,
                                            -b_xx*grad_x-b_xy*grad_y), axis=1)
        return scalar, electric, displacement

    def jvp(self, state, dcoeff):
        """Apply the complex port Jacobian to a real coefficient direction."""
        direction = self._contrast(dcoeff)
        rhs = -(direction @ state.total)[self.active]
        return self.receiver @ state.lu.solve(np.asfortranarray(rhs))

    def vjp(self, state, weight):
        """Transpose of the real port Jacobian under Re(vdot(weight, dy))."""
        rhs = self.receiver.conj().T @ weight
        adjoint = np.zeros_like(state.total)
        adjoint[self.active] = state.lu.solve(np.asfortranarray(rhs), trans='H')
        field = state.total[self.elements]
        adjoint = adjoint[self.elements].conj()
        gradient = np.empty((self.m**2, len(self.background)), dtype=float)
        for ids, integrals in zip(self.by_moment, self.integrals, strict=True):
            for c, block in enumerate(integrals):
                variation = block @ field
                gradient[ids, c] = -np.einsum('elt,elt->e', adjoint, variation).real
        return gradient.reshape(self.coeff_shape)

    def jacobian(self, state):
        """Complex port Jacobian from one transpose solve per receiver."""
        basis = np.zeros((self.shape[0], self.receiver.shape[0]), dtype=complex)
        basis[self.active] = state.lu.solve(np.asfortranarray(self.receiver.T), trans='T')
        basis, field = basis[self.elements], state.total[self.elements]
        shape = (self.m**2, len(self.background), *state.y.shape)
        jacobian = np.empty(shape, dtype=complex)
        left = -basis.transpose(0, 2, 1)
        for ids, integrals in zip(self.by_moment, self.integrals, strict=True):
            for c, block in enumerate(integrals):
                jacobian[ids, c] = left @ (block @ field)
        return jacobian.reshape(-1, *state.y.shape).transpose(1, 2, 0).reshape(*state.y.shape, *self.coeff_shape)
