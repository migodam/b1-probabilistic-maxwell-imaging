"""Open-space Maxwell inverse-grid operators, with exp(-i omega t).

Rows are cell-major (y, x, component), sources are columns. TM and TE pulse
use total E. TE RT0 uses D/epsilon_0 with four broken traces obtained from
shared +axis face averages. Port data are scattered E projections.

The TE pulse kernel is copied unchanged from d_cie_flux_inversion_20261201.
RT0 uses the same curl/normal orientation as that study's compatible flux
audit. It evaluates the weak curl by integration by parts on each cell.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_matrix
from scipy.special import hankel1, jv

if __package__:
    from .te_operator import TEOperator, _dyadic
else:
    from te_operator import TEOperator, _dyadic


@dataclass
class Solution:
    y: np.ndarray
    u: np.ndarray
    p: np.ndarray
    jac: np.ndarray | None
    residual: float


def _green_2d(dx, dy, k):
    return .25j * hankel1(0, k * np.hypot(dx, dy))


def _tm_regular(dx, dy, h, k, quadrature):
    if quadrature == "disk":
        ka = k * h / np.sqrt(np.pi)
        return h**2 * (2 * jv(1, ka) / ka) * k**2 * _green_2d(dx, dy, k)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    offsets = h * nodes / 2
    result = np.zeros(dx.shape, dtype=np.complex128)
    for ox, wx in zip(offsets, weights, strict=True):
        for oy, wy in zip(offsets, weights, strict=True):
            result += wx * wy * _green_2d(dx - ox, dy - oy, k)
    return k**2 * h**2 / 4 * result


def _tm_self(h, k, quadrature):
    if quadrature == "disk":
        ka = k * h / np.sqrt(np.pi)
        return .5j * np.pi * ka * hankel1(1, ka) - 1
    # Square symmetry, with a Duffy map on one of eight subtriangles.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    u = (nodes[:, None] + 1) / 2
    v = (nodes[None, :] + 1) / 2
    g = _green_2d(h * u / 2, h * u * v / 2, k)
    return k**2 * h**2 / 2 * np.sum(weights[:, None] * weights[None, :] * u * g)


def _cell_offsets(n):
    y, x = np.indices((n, n)).reshape(2, -1)
    return y[:, None] - y[None, :] + n - 1, x[:, None] - x[None, :] + n - 1


def _edge_moments(n, h, k):
    """Horizontal segment integrals of g(r-r') against 1-t and t."""
    delta = np.arange(-n, n + 1)
    dx, dy = np.meshgrid(delta, delta, indexing="xy")
    result = np.zeros(dx.shape + (2,), dtype=np.complex128)
    touching = (dy == 0) & ((dx == 0) | (dx == 1))
    regular_x, regular_y = dx[~touching], dy[~touching]
    nodes, weights = np.polynomial.legendre.leggauss(8)
    t = (nodes + 1) / 2
    basis = np.stack((1 - t, t), axis=1)
    g = _green_2d(h * (regular_x[:, None] - t), h * regular_y[:, None], k)
    result[~touching] = g @ (h * weights[:, None] * basis / 2)
    nodes, weights = np.polynomial.legendre.leggauss(48)
    s = (nodes + 1) / 2
    # Pull the logarithmic singularity through t=s⁴ at touching endpoints.
    t = s**4
    g = _green_2d(h * t, 0, k)
    endpoint = g @ (2 * h * (weights * s**3)[:, None] * np.stack((1 - t, t), axis=1))
    result[n, n] = endpoint
    result[n, n + 1] = endpoint[::-1]
    return result


def _rt0_topology(n, h):
    """A nodal scalar curl onto unique oriented faces, followed by restriction."""
    nodes = np.arange((n + 1)**2).reshape(n + 1, n + 1)
    x_face_nodes = (nodes[:-1, :], nodes[1:, :])
    y_face_nodes = (nodes[:, 1:], nodes[:, :-1])
    negative = np.r_[x_face_nodes[0].ravel(), y_face_nodes[0].ravel()]
    positive = np.r_[x_face_nodes[1].ravel(), y_face_nodes[1].ravel()]
    rows = np.arange(len(negative))
    curl = csr_matrix(
        (np.r_[-np.ones(len(rows)), np.ones(len(rows))] / h,
         (np.r_[rows, rows], np.r_[negative, positive])),
        shape=(len(rows), nodes.size),
    )
    x_faces = np.arange(n * (n + 1)).reshape(n, n + 1)
    y_faces = n * (n + 1) + np.arange(n * (n + 1)).reshape(n + 1, n)
    restriction = np.stack((x_faces[:, :-1], x_faces[:, 1:],
                            y_faces[:-1, :], y_faces[1:, :]), axis=-1)
    return curl, restriction.ravel()


def _rt0_weak_curl(n, h, k):
    """K maps broken cell P to nodal g * curl(P) using the weak curl."""
    vertex_y, vertex_x = np.indices((n + 1, n + 1)).reshape(2, -1)
    cell_y, cell_x = np.indices((n, n)).reshape(2, -1)
    dx = vertex_x[:, None] - cell_x[None, :] + n
    dy = vertex_y[:, None] - cell_y[None, :] + n
    moments = _edge_moments(n, h, k)
    out = np.empty((len(vertex_x), n * n, 4), dtype=np.complex128)
    # RT0 P_x depends on x only, P_y on y only, so the strong in-cell
    # curl vanishes. The boundary terms keep all jumps of tangential P.
    out[:, :, :2] = moments[dy - 1, dx] - moments[dy, dx]
    out[:, :, 2:] = moments[dx, dy] - moments[dx - 1, dy]
    return out.reshape(len(vertex_x), -1)


def _rt0_receivers(dx, dy, rx_pol, h, k):
    nodes, weights = np.polynomial.legendre.leggauss(4)
    t = (nodes + 1) / 2
    result = np.zeros(dx.shape + (4,), dtype=np.complex128)
    pol_x, pol_y = rx_pol[:, 0, None], rx_pol[:, 1, None]
    for tx, wx in zip(t, weights, strict=True):
        for ty, wy in zip(t, weights, strict=True):
            xx, xy, yy = np.moveaxis(_dyadic(dx - h * (tx - .5), dy - h * (ty - .5), k), -1, 0)
            x_part = wx * wy * (pol_x * xx + pol_y * xy)
            y_part = wx * wy * (pol_x * xy + pol_y * yy)
            result[..., 0] += (1 - tx) * x_part
            result[..., 1] += tx * x_part
            result[..., 2] += (1 - ty) * y_part
            result[..., 3] += ty * y_part
    return (h**2 / 4) * result.reshape(len(rx_pol), -1)


def _relative(residual, scale):
    return float(np.linalg.norm(residual) / max(np.linalg.norm(scale), np.finfo(float).tiny))


class Coarse:
    def __init__(self, pol, n, side, k, theta, rx_xy, rx_pol, method="pulse", quadrature="square"):
        if (pol, method) not in (("TM", "pulse"), ("TE", "pulse"), ("TE", "rt0")):
            raise ValueError("Expected TM pulse, TE pulse, or TE rt0")
        if quadrature not in ("square", "disk") or (method == "rt0" and quadrature != "square"):
            raise ValueError("Pulse supports square or disk quadrature. RT0 uses square cells.")
        self.pol, self.method = pol, method
        self.n = int(n)
        self.ncell = self.n**2
        self.side, self.k = float(side), float(k)
        self.h = self.side / self.n
        self.quadrature = quadrature
        self.components = 1 if pol == "TM" else 2 if method == "pulse" else 4
        self.pstate = self.ncell * self.components
        self.cell_index = np.repeat(np.arange(self.ncell), self.components)
        self.theta = np.atleast_1d(np.asarray(theta))
        if self.theta.ndim != 1:
            raise ValueError("Plane-wave angles must be one-dimensional")
        self.nt = len(self.theta)
        self.directions = np.stack((np.cos(self.theta), np.sin(self.theta)))
        rx_xy = np.asarray(rx_xy)
        if rx_xy.ndim != 2 or rx_xy.shape[1] != 2:
            raise ValueError("Receiver positions must have shape (nr, 2)")
        self.nr = len(rx_xy)
        if self.pol == "TE":
            rx_pol = np.asarray(rx_pol)
            if rx_pol.shape != rx_xy.shape:
                raise ValueError("TE receiver polarizations must have shape (nr, 2)")
        self.axis = (np.arange(self.n) + .5 - self.n / 2) * self.h
        x, y = np.meshgrid(self.axis, self.axis, indexing="xy")
        centers = np.stack((x.ravel(), y.ravel()), axis=1)
        dx, dy = (rx_xy[:, None, :] - centers[None, :, :]).transpose(2, 0, 1)
        if method == "rt0":
            self.face_curl, self.face_index = _rt0_topology(self.n, self.h)
            self.trace_curl = self.face_curl[self.face_index]
            self.K = _rt0_weak_curl(self.n, self.h, self.k)
            node = (np.arange(self.n + 1) - self.n / 2) * self.h
            xn, yn = np.meshgrid(node, node, indexing="xy")
            nodes = np.stack((xn.ravel(), yn.ravel()), axis=1)
            incident_potential = (1j / self.k) * self._plane_wave(nodes)
            self.B = (self.face_curl @ incident_potential)[self.face_index]
            self.S = _rt0_receivers(dx, dy, rx_pol, self.h, self.k)
        else:
            self._init_pulse(centers, dx, dy, rx_xy, rx_pol)

    def _plane_wave(self, xy):
        return np.exp(1j * self.k * (xy @ self.directions))

    def _init_pulse(self, centers, dx, dy, rx_xy, rx_pol):
        offset = _cell_offsets(self.n)
        if self.pol == "TM":
            index = np.arange(1 - self.n, self.n) * self.h
            xdist, ydist = np.meshgrid(index, index, indexing="xy")
            regular = (xdist != 0) | (ydist != 0)
            kernel = np.empty(xdist.shape, dtype=np.complex128)
            kernel[regular] = _tm_regular(xdist[regular], ydist[regular],
                                          self.h, self.k, self.quadrature)
            self.self_term = _tm_self(self.h, self.k, self.quadrature)
            kernel[~regular] = self.self_term
            self._dense_green = kernel[offset]
            self.B = self._plane_wave(centers)
            self.S = _tm_regular(dx, dy, self.h, self.k, self.quadrature)
            return
        self._te_pulse = TEOperator(n=self.n, side=self.side, k=self.k,
                                    quadrature=self.quadrature)
        self.self_term = self._te_pulse.self_term
        kernel = self._te_pulse.kernel
        blocks = np.empty((self.ncell, 2, self.ncell, 2), dtype=np.complex128)
        blocks[:, 0, :, 0] = kernel[:, :, 0][offset]
        blocks[:, 0, :, 1] = kernel[:, :, 1][offset]
        blocks[:, 1, :, 0] = blocks[:, 0, :, 1]
        blocks[:, 1, :, 1] = kernel[:, :, 2][offset]
        self._dense_green = blocks.reshape(self.pstate, self.pstate)
        self.B = self._te_pulse.incident(self.theta).reshape(self.pstate, self.nt)
        self.S = self._te_pulse.receivers(rx_xy, rx_pol)

    def law(self, m):
        m = np.asarray(m).reshape(self.ncell)
        return np.repeat(m / (1 + m) if self.method == "rt0" else m, self.components)

    def law_prime(self, m):
        m = np.asarray(m).reshape(self.ncell)
        derivative = (1 + m) ** -2. if self.method == "rt0" else np.ones_like(m)
        return np.repeat(derivative, self.components)

    def green(self, p, adjoint=False):
        """Map broken P to the scattered state, or apply its Hermitian adjoint."""
        p = np.asarray(p)
        if self.method == "rt0":
            if adjoint:
                return (self.K.T @ (self.trace_curl.T @ p).conj()).conj()
            return self.trace_curl @ (self.K @ p)
        if self.pol == "TE":
            operator = self._te_pulse.adjoint if adjoint else self._te_pulse.apply
            field = p.reshape((self.n, self.n, self.components) + p.shape[1:])
            return operator(field).reshape(p.shape)
        if adjoint:
            return (self._dense_green.T @ p.conj()).conj()
        return self._dense_green @ p

    def _forward_pulse(self, q, jac):
        # Solve directly for polarization, so one transposed solve gives the
        # receiver response to a constitutive source at every material cell.
        matrix = np.empty_like(self._dense_green, order="F")
        np.multiply(-q[:, None], self._dense_green, out=matrix)
        matrix.ravel(order="F")[::self.pstate + 1] += 1
        lu = lu_factor(matrix, overwrite_a=True, check_finite=False)
        rhs = q[:, None] * self.B
        p = lu_solve(lu, rhs, check_finite=False)
        u = self.B + self.green(p)
        residual = _relative(p - q[:, None] * u, rhs)
        response = lu_solve(lu, self.S.T, trans=1, check_finite=False).T if jac else None
        return u, p, response, residual

    def _forward_rt0(self, q, jac):
        # ψ=K Q (B+RC ψ). The only dense factorization is nodal.
        KQ = np.ascontiguousarray(self.K * q)
        matrix = -(self.trace_curl.T @ KQ.T).T.copy(order="F")
        node_count = self.K.shape[0]
        matrix.ravel(order="F")[::node_count + 1] += 1
        lu = lu_factor(matrix, overwrite_a=True, check_finite=False)
        rhs = KQ @ self.B
        psi = lu_solve(lu, rhs, check_finite=False)
        u = self.B + (self.face_curl @ psi)[self.face_index]
        p = q[:, None] * u
        residual = _relative(psi - self.K @ p, rhs)
        response = None
        if jac:
            receiver_curl = self.trace_curl.T @ (self.S * q).T
            adjoint = lu_solve(lu, receiver_curl, trans=1, check_finite=False)
            response = self.S + adjoint.T @ self.K
        return u, p, response, residual

    def forward(self, m, jac=False):
        q = self.law(m)
        if not np.any(q):
            u, p = self.B.copy(), np.zeros_like(self.B)
            response = self.S if jac else None
            residual = 0.
        else:
            solve = self._forward_rt0 if self.method == "rt0" else self._forward_pulse
            u, p, response, residual = solve(q, jac)
        y = self.S @ p
        derivative = None
        if jac:
            local = (self.law_prime(m)[:, None] * u).reshape(self.ncell, self.components, self.nt)
            response = response.reshape(self.nr, self.ncell, self.components)
            derivative = np.einsum("ric,ict->rti", response, local, optimize=True)
        return Solution(y, u, p, derivative, residual)

    def sample(self, m, sol, xy):
        """Evaluate the coarse E and D at points inside the square.

        A coordinate exactly on an internal face selects the positive-side
        material cell. RT0's D normal trace is common to both sides.
        """
        xy = np.asarray(xy, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("Sample positions must have shape (npoints, 2)")
        grid = (xy + self.side / 2) / self.h
        # Snap roundoff at a grid face so its one-sided selection is stable.
        nearest = np.rint(grid)
        grid = np.where(np.abs(grid - nearest) <= 8 * np.finfo(float).eps * self.n,
                        nearest, grid)
        if np.any((grid < 0) | (grid > self.n)):
            raise ValueError("Coarse internal fields can only be sampled in the ROI")
        index = np.minimum(np.floor(grid).astype(int), self.n - 1)
        cells = index[:, 1] * self.n + index[:, 0]
        eps = 1 + np.asarray(m).reshape(self.ncell)[cells, None, None]
        state = sol.u.reshape(self.ncell, self.components, self.nt)[cells]
        if self.method == "pulse":
            return state, eps * state
        tx, ty = (grid - index).T[..., None]
        d = np.stack(((1 - tx) * state[:, 0] + tx * state[:, 1],
                      (1 - ty) * state[:, 2] + ty * state[:, 3]), axis=1)
        return d / eps, d
