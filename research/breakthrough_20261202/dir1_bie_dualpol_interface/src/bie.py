"""Scalar Müller transmission for two-dimensional isotropic dielectrics.

The unknowns are the continuous scalar trace u and flux q = a^-1 d_n u,
where a=1 for TM and a=epsilon for TE. Interface normals point from bounded
to unbounded side of each loop. The exterior radiation convention is exp(+ikr).
"""
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from threadpoolctl import threadpool_limits

from bie_geometry import Boundary, Geometry, gauss
from bie_kernels import Pair, dot, full_radial, radial
from incident import Ports, incident


@dataclass
class Medium:
    epsilon: np.ndarray
    k0: float
    pol: str

    def __post_init__(self):
        self.epsilon = np.asarray(self.epsilon, dtype=complex)
        if (not np.isfinite(self.epsilon).all() or self.epsilon.ndim != 1
                or not len(self.epsilon) or (self.epsilon.real <= 0).any()
                or (self.epsilon.imag < 0).any() or self.k0 <= 0):
            raise ValueError("Use positive-real passive relative permittivities and k0 > 0")
        self.k = self.k0 * np.sqrt(self.epsilon)
        self.a = self.epsilon if self.pol == "TE" else np.ones_like(self.epsilon)

    @property
    def electric_scale(self):
        return 1j / (self.k0 * self.epsilon[0])


class TransmissionBlock:
    """Source-target block with cached k-specific radial kernels."""

    def __init__(self, pair, source_regions, target_regions, medium, differentiate,
                 radial_cache=None):
        self.pair = pair
        self.medium = medium
        src_l, src_r = source_regions
        dst_l, dst_r = target_regions
        self.sign = {}
        self.kernels = {}
        radial_by_k = {} if radial_cache is None else radial_cache
        self.coefficients = self._empty(len(_KERNEL_INDEX) + int(differentiate))
        sign_sum = np.zeros(pair.radius.shape)
        scaled_sign_sum = np.zeros(pair.radius.shape, dtype=complex)
        for region in np.unique(np.concatenate((src_l.ravel(), src_r.ravel()))):
            present = (dst_l == region) | (dst_r == region)
            sign = present * ((src_l == region).astype(int) - (src_r == region))
            if not np.any(sign):
                continue
            k = medium.k[region]
            key = (k, True) if (k, True) in radial_by_k else (k, differentiate)
            if key not in radial_by_k:
                if len(radial_by_k) >= 12:
                    radial_by_k.pop(next(iter(radial_by_k)))
                radial_by_k[key] = radial(k, pair.radius, differentiate)
            (u, lap, dk) = radial_by_k[key]
            self.sign[region] = sign
            self.kernels[region] = u, lap, dk
            a = medium.a[region]
            sign_sum += sign
            scaled_sign_sum += a * sign
            factors = (a*u[0], u[1], a*u[1], u[1], u[2])
            if differentiate:
                factors += (u[3],)
            for output, factor in zip(self.coefficients, factors):
                output += sign * factor
        self.coefficients[1] += sign_sum * lap[1]
        self.coefficients[2] += scaled_sign_sum * lap[1]
        self.coefficients[3] += sign_sum * lap[1]
        self.coefficients[4] += sign_sum * lap[2]
        if differentiate:
            self.coefficients[5] += sign_sum * lap[3]
            self._radial_geometry = self._empty(3)
            for region, sign in self.sign.items():
                u, lap, _ = self.kernels[region]
                a = medium.a[region]
                factors = (a*u[1], u[2], a*u[2])
                for output, factor in zip(self._radial_geometry, factors):
                    output += sign * factor
            self._radial_geometry[0] += scaled_sign_sum * lap[1]
            self._radial_geometry[1] += sign_sum * lap[2]
            self._radial_geometry[2] += scaled_sign_sum * lap[2]

    def _empty(self, number):
        return np.zeros((number, *self.pair.radius.shape), dtype=complex)

    def values(self):
        c = self.coefficients
        p = self.pair
        return (-c[1]*p.sy, -c[0], -c[3]*p.nn - c[4]*p.tx*p.sy, -c[2]*p.tx)

    def variation(self, pair_dot, epsilon_dot):
        p = self.pair
        c = self.coefficients
        r_dot, tx_dot, sy_dot, nn_dot = pair_dot
        geom = self._radial_geometry
        c_dot = self._empty(5)
        if np.any(epsilon_dot):
            for region, sign in self.sign.items():
                if epsilon_dot[region] == 0:
                    continue
                u, lap, dk = self.kernels[region]
                k_dot = self.medium.k[region] * epsilon_dot[region] / (2*self.medium.epsilon[region])
                a, a_dot = self.medium.a[region], 0
                if self.medium.pol == "TE":
                    a_dot = epsilon_dot[region]
                factors = (a_dot*u[0] + a*k_dot*dk[0], k_dot*dk[1],
                           a_dot*(u[1]+lap[1]) + a*k_dot*dk[1],
                           k_dot*dk[1], k_dot*dk[2])
                for output, factor in zip(c_dot, factors):
                    output += sign * factor
        c_dot[0] += geom[0]*r_dot
        c_dot[1] += geom[1]*r_dot
        c_dot[2] += geom[2]*r_dot
        c_dot[3] += c[4]*r_dot
        c_dot[4] += c[5]*r_dot
        return (-c_dot[1]*p.sy - c[1]*sy_dot, -c_dot[0],
                -c_dot[3]*p.nn - c[3]*nn_dot - c_dot[4]*p.tx*p.sy
                - c[4]*(tx_dot*p.sy + p.tx*sy_dot),
                -c_dot[2]*p.tx - c[2]*tx_dot)


_KERNEL_INDEX = ("single_a", "double", "adjoint_a", "hypersingular_1",
                 "hypersingular_2")


@lru_cache(maxsize=1)
def _prepared_geometry(interface_keys, order):
    boundaries = [Boundary(np.frombuffer(points).reshape(-1, 2), left, right,
                           kind, panels, grade)
                  for points, left, right, kind, panels, grade in interface_keys]
    parents = {b.inside: b.outside for b in boundaries}
    if len(parents) != len(boundaries):
        raise ValueError("Disconnected bounded regions need separate region IDs")
    for region in parents:
        seen = set()
        while region != 0:
            if region in seen or region not in parents:
                raise ValueError("Region ownership must form nested trees rooted at exterior 0")
            seen.add(region)
            region = parents[region]
    return Geometry(boundaries, order)


def _geometry_for(boundaries, order):
    keys = tuple((b.points.tobytes(), b.inside, b.outside, b.kind, b.panels, b.grading)
                 for b in boundaries)
    return _prepared_geometry(keys, order)


class Transmission:
    def __init__(self, boundaries, epsilon, k0, ports, order, differentiate):
        self.medium = Medium(epsilon, k0, ports.pol)
        self.ports = ports
        self.geometry = geo = _geometry_for(boundaries, order)
        self.n = n = geo.n_nodes
        left = np.array([boundary.inside for boundary in boundaries])[geo.node_loop]
        right = np.array([boundary.outside for boundary in boundaries])[geo.node_loop]
        self.regions = left, right
        if max(left.max(), right.max()) >= len(epsilon):
            raise ValueError("An interface references a missing material")
        v = geo.nodes
        self.row, self.col = geo.correction_row, geo.correction_col
        system_key = (tuple(self.medium.epsilon), k0, ports.pol, differentiate)
        if not hasattr(geo, "systems"):
            geo.systems = OrderedDict()
        if system_key not in geo.systems and not differentiate:
            adj_key = (*system_key[:-1], True)
            if adj_key in geo.systems:
                system_key = adj_key
        if system_key in geo.systems:
            self.base, self.near, self.close_proj, self.matrix, self.lu = geo.systems[system_key]
            geo.systems.move_to_end(system_key)
        else:
            self._system(differentiate)
            if n <= 256:
                while len(geo.systems) >= 2:
                    geo.systems.popitem(last=False)
                geo.systems[system_key] = self.base, self.near, self.close_proj, self.matrix, self.lu
        self.incident, self.inc_gradient, self.inc_hessian = incident(
            ports, self.medium.k[0], v.x, hessian=differentiate)
        ext = ((left == 0) | (right == 0))[:, None]
        self.ext = ext
        self.rhs = np.vstack((ext * self.incident,
                              ext * dot(self.inc_gradient, v.n[:, None])))
        self.density = lu_solve(self.lu, self.rhs, check_finite=False)
        if not np.isfinite(self.density).all():
            raise ArithmeticError("Nonfinite transmission solution")
        self.receiver = Receiver(self, differentiate)

    def _system(self, differentiate):
        geo = self.geometry
        left, right = self.regions
        row, col = self.row, self.col
        n = self.n
        v, w = geo.nodes, geo.correction_nodes
        if not hasattr(geo, "radial_caches"):
            geo.radial_caches = {}, {}
        radial_cache = geo.radial_caches if self.n <= 256 else (None, None)
        base_pair = Pair.create(v.x[:, None], v.x[None, :], v.n[:, None],
                                v.n[None, :], diagonal=True)
        near_pair = Pair.create(v.x[row, None], w.x, v.n[row, None], w.n)
        close = geo.self_correction_rows
        exact_d, proj_x, proj_y = geo.self_offsets(geo.points)
        near_pair.displacement[close] = exact_d
        near_pair.radius[close] = np.linalg.norm(exact_d, axis=-1)
        near_pair.tx[close] = dot(proj_x, near_pair.target_normal[close])
        near_pair.sy[close] = dot(proj_y, near_pair.source_normal[close])
        self.close_proj = proj_x, proj_y
        self.base = TransmissionBlock(base_pair, (left[None, :], right[None, :]),
                                      (left[:, None], right[:, None]), self.medium,
                                      differentiate, radial_cache[0])
        self.near = TransmissionBlock(near_pair, (left[col[:, :1]], right[col[:, :1]]),
                                      (left[row, None], right[row, None]), self.medium,
                                      differentiate, radial_cache[1])
        self.matrix = self._assemble(self.base.values(), self.near.values(), v.w, w.w)
        diag = np.arange(n)
        self.matrix[diag, diag] += 1
        self.matrix[n+diag, n+diag] += (self.medium.a[left] + self.medium.a[right])/2
        self.lu = lu_factor(self.matrix, check_finite=False)

    def _assemble(self, base, near, weights, near_weights):
        n = self.n
        output = np.empty((2*n, 2*n), dtype=complex)
        interp = self.geometry.correction_interp
        blocks = (output[:n, :n], output[:n, n:], output[n:, :n], output[n:, n:])
        for block, standard, corrected in zip(blocks, base, near):
            block[:] = standard * weights
            block[self.row[:, None], self.col] = np.einsum(
                "mq,mq,mqp->mp", corrected, near_weights, interp, optimize=False)
        return output

    def variation(self, coordinates_dot, permittivity_dot):
        geo = self.geometry
        v_dot = geo.nodes.variation(coordinates_dot)
        w_dot = geo.correction_nodes.variation(coordinates_dot)
        x_dot, n_dot, weights_dot = v_dot
        y_dot, m_dot, near_weights_dot = w_dot
        row = self.row
        db = self.base.pair.variation(x_dot[:, None], x_dot[None, :],
                                      n_dot[:, None], n_dot[None, :])
        near_pair = self.near.pair
        dn = near_pair.variation(x_dot[row, None], y_dot, n_dot[row, None], m_dot)
        close = geo.self_correction_rows
        d_dot, px_dot, py_dot = geo.self_offsets(coordinates_dot)
        proj_x, proj_y = self.close_proj
        dn[0][close] = dot(near_pair.displacement[close], d_dot)
        dn[1][close] = (dot(px_dot, near_pair.target_normal[close])
                        + dot(proj_x, n_dot[row[close], None]))
        dn[2][close] = (dot(py_dot, near_pair.source_normal[close])
                        + dot(proj_y, m_dot[close]))
        matrix_dot = self._assemble(
            self.base.variation(db, permittivity_dot),
            self.near.variation(dn, permittivity_dot), geo.nodes.w, geo.correction_nodes.w)
        matrix_dot += self._assemble(self.base.values(), self.near.values(),
                                     weights_dot, near_weights_dot)
        if self.medium.pol == "TE":
            left, right = self.regions
            diag = self.n + np.arange(self.n)
            matrix_dot[diag, diag] += (permittivity_dot[left] + permittivity_dot[right])/2
        inc_dot = dot(self.inc_gradient, x_dot[:, None])
        grad_dot = np.einsum("nsij,nj->nsi", self.inc_hessian, x_dot, optimize=False)
        flux_dot = dot(grad_dot, geo.nodes.n[:, None]) + dot(self.inc_gradient, n_dot[:, None])
        rhs_dot = np.vstack((self.ext*inc_dot, self.ext*flux_dot))
        return rhs_dot - matrix_dot @ self.density, self.receiver.variation(v_dot)

    @property
    def residual(self):
        return float(np.linalg.norm(self.matrix @ self.density - self.rhs)
                     / max(np.linalg.norm(self.rhs), np.finfo(float).tiny))

    @property
    def relative_residual(self):
        return self.residual

    @property
    def prediction(self):
        with threadpool_limits(limits=1, user_api="blas"):
            return (self.receiver.matrix @ self.density).T

    def field(self, points, gradients=True, regions=None, total=True):
        """Evaluate the scalar field and gradient (evaluation point, source, xy).

        Total fields are defined in all connected regions. For total=False the
        returned exterior field is the scattered field. Explicit region IDs can
        be supplied for a one-sided evaluation close to a known interface.
        """
        x = np.asarray(points, dtype=float).reshape(-1, 2)
        ids = self.geometry.regions_at(x) if regions is None else np.asarray(regions)
        ids = np.broadcast_to(ids, (len(x),))
        if (ids < 0).any() or max(ids, default=0) >= len(self.medium.epsilon):
            raise ValueError("Invalid region for field evaluation")
        if not total and np.any(ids):
            raise ValueError("A scattered field is defined in the exterior only")
        data = np.empty((len(x), self.ports.source_count), dtype=complex)
        grad = np.empty((*data.shape, 2), dtype=complex) if gradients else None
        with threadpool_limits(limits=1, user_api="blas"):
            for region in np.unique(ids):
                selection = ids == region
                for batch in np.array_split(np.flatnonzero(selection),
                                             max(1, int(np.ceil(selection.sum()/256)))):
                    fields = self._field_region(x[batch], int(region), gradients)
                    data[batch] = fields[0]
                    if gradients:
                        grad[batch] = np.moveaxis(fields[1:], 0, -1)
            if total and np.any(ids == 0):
                ext = ids == 0
                value0, gradient0, _ = incident(self.ports, self.medium.k[0], x[ext])
                data[ext] += value0
                if gradients:
                    grad[ext] += gradient0
        return (data, grad) if gradients else data

    def _field_region(self, x, region, gradients):
        geo = self.geometry
        left, right = self.regions
        active = (left == region) | (right == region)
        sign = (left == region).astype(float) - (right == region).astype(float)
        cols = np.flatnonzero(active)
        sign = sign[active]
        a, k = self.medium.a[region], self.medium.k[region]
        v = geo.nodes
        # The region representation is s*(a S q - D u).
        standard = _field_coefficients(x[:, None], v.x[None, active],
                                       v.n[None, active], a, k, gradients)
        standard *= v.w[active] * sign
        panel_ids = cols[::geo.order] // geo.order
        row, local_panel, t, w = _field_near_points(geo, x, panel_ids)
        if len(row):
            corrected = geo.at_panels(panel_ids[local_panel, None], t, w)
            terms = _field_coefficients(x[row, None], corrected.x, corrected.n,
                                        a, k, gradients)
            g, _ = gauss(geo.order)
            interp = np.prod(np.where(
                np.eye(geo.order, dtype=bool)[None, None], 1.,
                (t[..., None, None] - g[None, None, None, :])
                / (g[:, None] - g[None, :] + np.eye(geo.order))), axis=-1)
            start_col = local_panel * geo.order
            source_cols = start_col[:, None] + np.arange(geo.order)
            standard[:, :, row[:, None], source_cols] = np.einsum(
                "bamq,mq,mqp->bamp", terms, corrected.w,
                interp, optimize=False) * sign[start_col, None]
        density = self.density[np.r_[cols, self.n + cols]]
        return np.concatenate((standard[:, 0], standard[:, 1]), axis=-1) @ density


def _field_coefficients(x, y, normal, a, k, gradients):
    displacement = x - y
    radius = np.linalg.norm(displacement, axis=-1)
    if np.any(radius == 0):
        raise ValueError("Use one-sided off-interface points for field sampling")
    (g, u1, u2), _ = full_radial(k, radius)
    normal_sep = dot(displacement, normal)
    value = [u1*normal_sep, a*g]
    if not gradients:
        return np.array([value])
    grad_u = u1[..., None]*normal + (u2*normal_sep)[..., None]*displacement
    grad_q = a*u1[..., None]*displacement
    return np.array([value, [grad_u[..., 0], grad_q[..., 0]],
                     [grad_u[..., 1], grad_q[..., 1]]])


def _field_near_points(geometry, points, panels):
    """Locate close observation-panel pairs and apply an off-surface sinh map."""
    lower = geometry.at_panels(panels, 0.0, 1.).x
    upper = geometry.at_panels(panels, 1.0, 1.).x
    delta = upper - lower
    chord2 = dot(delta, delta)
    shift = points[:, None] - lower
    foot = np.clip(dot(shift, delta) / chord2, 0., 1.)
    gap = np.linalg.norm(shift - foot[..., None]*delta, axis=-1)
    row, panel = np.where(gap < 0.8 * np.sqrt(chord2))
    if not len(row):
        return row, panel, None, None
    # Refine the nearest spline parameter using its tangent. The map adapts to
    # the actual distance, including points inside a curved panel's chord.
    t0 = foot[row, panel]
    panel_id = panels[panel]
    for _ in range(4):
        curve = geometry.at_panels(panel_id, t0, 1.)
        velocity = curve.tangent * geometry.span[panel_id, None]
        t0 = np.clip(t0 + dot(points[row]-curve.x, velocity)/dot(velocity, velocity), 0., 1.)
    curve = geometry.at_panels(panel_id, t0, 1.)
    d = np.linalg.norm(points[row]-curve.x, axis=-1)
    if np.any(d <= 1e-13):
        raise ValueError("Use off-interface points for one-sided field sampling")
    scale = d / (curve.speed * geometry.span[panel_id])
    g, w = gauss(max(16, 2 * geometry.order + 6))
    limit = np.arcsinh(np.stack((t0, 1-t0), axis=-1)/scale[:, None])
    angle = limit[..., None] * g
    spread = scale[:, None, None]*np.sinh(angle)
    jacobian = scale[:, None, None]*np.cosh(angle)*limit[..., None]*w
    t = t0[:, None, None] + np.array([-1., 1.])[None, :, None]*spread
    return row, panel, t.reshape(len(row), -1), jacobian.reshape(len(row), -1)


class Receiver:
    def __init__(self, state, differentiate):
        self.k = state.medium.k[0]
        self.a = state.medium.a[0]
        self.nodes = state.geometry.nodes
        self.ports = ports = state.ports
        left, right = state.regions
        self.sign = (right == 0).astype(float) - (left == 0).astype(float)
        receiver = ports.receiver_points
        v = self.nodes
        self.electric = electric = (ports.electric_functional() if ports.pol == "TE"
                                     else np.zeros_like(receiver))
        self.prefactor = state.medium.electric_scale if ports.pol == "TE" else 1
        if ports.receiver_kind == "finite":
            self.pair = Pair.create(receiver[:, None], v.x[None], electric[:, None],
                                    v.n[None])
            self.u, _ = full_radial(self.k, self.pair.radius, differentiate)
        else:
            self.u = None
            self.far_dir = receiver
        self.matrix = self._assembly(self.values(), v.w)

    def _assembly(self, coefficients, w):
        return (self.prefactor
                * np.hstack([c * self.sign * w for c in coefficients]))

    def _far(self):
        k = self.k
        direction = self.far_dir
        g = np.exp(1j*np.pi/4) * np.exp(-1j*k*(direction @ self.nodes.x.T))
        g /= np.sqrt(8*np.pi*k)
        if self.ports.pol == "TE":
            g *= (1j*k*dot(self.electric, direction))[:, None]
        dipole = -1j*k*(direction @ self.nodes.n.T)
        return g, dipole

    def values(self):
        if self.u is None:
            g, dipole = self._far()
            return dipole*g, -self.a*g
        u0, u1, u2 = self.u[:3]
        p = self.pair
        if self.ports.pol == "TM":
            return -u1*p.sy, -self.a*u0
        return -u1*p.nn - u2*p.tx*p.sy, -self.a*u1*p.tx

    def variation(self, nodes_dot):
        x_dot, n_dot, weights_dot = nodes_dot
        a = self.a
        if self.u is None:
            g, dipole = self._far()
            g_dot = -1j*self.k*(self.far_dir @ x_dot.T)*g
            dipole_dot = -1j*self.k*(self.far_dir @ n_dot.T)
            coefficients = (dipole_dot*g + dipole*g_dot, -a*g_dot)
        else:
            _, u1, u2, u3 = self.u
            p = self.pair
            r_dot, tx_dot, sy_dot, nn_dot = p.variation(0, x_dot[None], 0, n_dot[None])
            if self.ports.pol == "TM":
                coefficients = (-u2*r_dot*p.sy - u1*sy_dot, -a*u1*r_dot)
            else:
                coefficients = (-u2*r_dot*p.nn - u1*nn_dot - u3*r_dot*p.tx*p.sy
                                - u2*(tx_dot*p.sy + p.tx*sy_dot),
                                -a*(u2*r_dot*p.tx + u1*tx_dot))
        return (self._assembly(coefficients, self.nodes.w)
                + self._assembly(self.values(), weights_dot))


def _contract(boundaries, epsilon, k0, ports, order, differentiate):
    return Transmission(tuple(boundaries), epsilon, k0, ports, order, differentiate)


def value(boundaries, epsilon, k0, ports, order=4):
    """Return scattered ports indexed by source then receiver."""
    if not len(boundaries):
        return np.zeros((ports.source_count, ports.receiver_count), dtype=complex)
    with threadpool_limits(limits=1, user_api="blas"):
        state = _contract(boundaries, epsilon, k0, ports, order, False)
        return (state.receiver.matrix @ state.density).T


def value_jac(boundaries, epsilon, k0, ports, boundary_directions=None,
              epsilon_directions=None, order=4):
    """Return ports and exact directional derivatives indexed by source/receiver/parameter.

    The known exterior medium is held fixed. Shape derivatives apply on each
    fixed-topology quadrature branch, with the control parametrization transported.
    """
    if boundary_directions is None and epsilon_directions is None:
        data = value(boundaries, epsilon, k0, ports, order)
        return data, np.empty((*data.shape, 0), dtype=complex)
    if epsilon_directions is not None:
        epsilon_directions = np.asarray(epsilon_directions, dtype=complex)
        if epsilon_directions.ndim != 2 or epsilon_directions.shape[1] != len(epsilon):
            raise ValueError("Invalid permittivity direction shape")
        if np.any(epsilon_directions[:, 0]):
            raise ValueError("Exterior epsilon is fixed in the inverse parameterization")
        count = len(epsilon_directions)
    else:
        count = len(boundary_directions[0])
        epsilon_directions = np.zeros((count, len(epsilon)), dtype=complex)
    if boundary_directions is not None:
        boundary_directions = tuple(np.asarray(d, dtype=float) for d in boundary_directions)
        if (len(boundary_directions) != len(boundaries)
                or any(d.shape != (count, len(b.points), 2)
                       for b, d in zip(boundaries, boundary_directions))):
            raise ValueError("One matching control-point direction array per boundary is required")
    if not len(boundaries) or count == 0:
        data = value(boundaries, epsilon, k0, ports, order)
        return data, np.zeros((*data.shape, count), dtype=complex)
    with threadpool_limits(limits=1, user_api="blas"):
        state = _contract(boundaries, epsilon, k0, ports, order, True)
        dots = (np.concatenate(boundary_directions, axis=1)
                if boundary_directions is not None
                else np.zeros((count, len(state.geometry.points), 2)))
        data = (state.receiver.matrix @ state.density).T
        nsrc = ports.source_count
        derivative = np.empty((*data.shape, count), dtype=complex)
        rhs = np.empty((2*state.n, count*nsrc), dtype=complex)
        for i in range(count):
            variation, receiver_dot = state.variation(dots[i], epsilon_directions[i])
            rhs[:, i*nsrc:(i+1)*nsrc] = variation
            derivative[:, :, i] = (receiver_dot @ state.density).T
        density_dot = lu_solve(state.lu, rhs, check_finite=False)
        derivative += (state.receiver.matrix @ density_dot).reshape(
            ports.receiver_count, count, nsrc).transpose(2, 0, 1)
        return data, derivative



def value_vjp(boundaries, epsilon, k0, ports, cotangent, boundary_directions=None,
              epsilon_directions=None, order=4):
    """One direct and one adjoint solve for a real port-loss gradient.

    The real loss differential is Re(sum(conj(cotangent) * delta_ports)).
    A positive cotangent equal to residual gives the half-squared norm.
    """
    cotangent = np.asarray(cotangent, dtype=complex)
    if cotangent.shape != (ports.source_count, ports.receiver_count):
        raise ValueError("Cotangent must have source-by-receiver shape")
    count = (len(epsilon_directions) if epsilon_directions is not None
             else len(boundary_directions[0]) if boundary_directions is not None else 0)
    if not count or not len(boundaries):
        return value(boundaries, epsilon, k0, ports, order), np.zeros(count)
    if epsilon_directions is None:
        epsilon_directions = np.zeros((count, len(epsilon)), dtype=complex)
    else:
        epsilon_directions = np.asarray(epsilon_directions, dtype=complex)
        if epsilon_directions.shape != (count, len(epsilon)) or np.any(epsilon_directions[:, 0]):
            raise ValueError("Provide material derivatives with fixed exterior permittivity")
    with threadpool_limits(limits=1, user_api="blas"):
        state = _contract(boundaries, epsilon, k0, ports, order, True)
        dots = (np.concatenate(boundary_directions, axis=1)
                if boundary_directions is not None
                else np.zeros((count, len(state.geometry.points), 2)))
        if dots.shape != (count, len(state.geometry.points), 2):
            raise ValueError("Invalid boundary direction shape")
        receiver = state.receiver.matrix
        prediction = (receiver @ state.density).T
        adjoint = lu_solve(state.lu, receiver.conj().T @ cotangent.T,
                           trans=2, check_finite=False)
        gradient = np.empty(count)
        for i, (shape_dot, epsilon_dot) in enumerate(zip(dots, epsilon_directions)):
            density_residual, receiver_dot = state.variation(shape_dot, epsilon_dot)
            gradient[i] = (np.vdot(cotangent.T, receiver_dot @ state.density)
                           + np.vdot(adjoint, density_residual)).real
        return prediction, gradient


def solve_state(boundaries, epsilon, k0, ports, order=4):
    """Return the fitted trace and flux, plus the underlying port operator."""
    if not len(boundaries):
        return EmptyState(Medium(epsilon, k0, ports.pol), ports)
    with threadpool_limits(limits=1, user_api="blas"):
        return _contract(boundaries, epsilon, k0, ports, order, False)


@dataclass
class EmptyState:
    medium: Medium
    ports: Ports
    residual: float = 0.0

    @property
    def prediction(self):
        return np.zeros((self.ports.source_count, self.ports.receiver_count),
                        dtype=complex)

    @property
    def relative_residual(self):
        return self.residual

    def field(self, points, gradients=True, regions=None, total=True):
        points = np.atleast_2d(points)
        data, gradient, _ = incident(self.ports, self.medium.k[0], points)
        if not total:
            data.fill(0)
            gradient.fill(0)
        return (data, gradient) if gradients else data
