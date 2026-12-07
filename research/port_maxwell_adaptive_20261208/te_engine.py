"""Finite-current PEC TE engines with independent spectral and conservative Hz states."""

from inspect import signature
from time import perf_counter, process_time

import numpy as np
from scipy.fft import dct, dst, idct, idst
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, bicgstab, gmres, splu


LX, LY = 1.12, .92
SOURCE_CENTERS = ((-.420, .044), (.029, -.367), (.419, -.064), (-.043, .365))
RX, RY = .058, .047
F0_HZ = 299_792_458.
PORTS = 8


class Fields(np.ndarray):
    """Physical total E with optional exact finite-volume cell sensitivity."""

    def __new__(cls, values, sensitivity):
        result = np.asarray(values).view(cls)
        result.sensitivity = sensitivity
        return result

    def __array_finalize__(self, parent):
        self.sensitivity = getattr(parent, 'sensitivity', None)


def _offsets(count):
    return (np.arange(count) + .5) / count - .5


def _profile(x, y, center):
    r2 = ((x - center[0]) / RX)**2 + ((y - center[1]) / RY)**2
    return np.maximum(1 - r2, 0.)**3


def _average(function, x, y, wx, wy, samples):
    result = np.zeros((len(y), len(x)))
    offsets = _offsets(samples)
    for dx in offsets:
        for dy in offsets:
            result += function(x[None, :] + dx * wx, y[:, None] + dy * wy)
    return result / samples**2


def _shape_function(function):
    """Adapt broadcast x,y and common last-axis xy geometry callbacks."""
    try:
        signature(function).bind(None, None)
        split = True
    except TypeError:
        split = False
    except ValueError:
        split = True

    def evaluate(x, y):
        if split:
            value = function(x, y)
        else:
            xx, yy = np.broadcast_arrays(x, y)
            value = function(np.stack((xx, yy), axis=-1))
        if isinstance(value, tuple) and len(value) == 1:
            value = value[0]
        return np.broadcast_to(_real_material(value), np.broadcast_shapes(np.shape(x), np.shape(y)))

    return evaluate


def _real_material(value):
    value = np.asarray(value)
    if np.iscomplexobj(value) or not np.all(np.isfinite(value)):
        raise ValueError('alpha must contain finite real material values')
    return value.astype(float, copy=False)


def _states_relative(residual, rhs):
    return np.linalg.norm(residual, axis=0) / np.maximum(np.linalg.norm(rhs, axis=0), 1e-30)


class Engine:
    """Compute reciprocal TE impedance increments in physical eight-port order.

    ``grid[y,x]`` gives x,y at cell centers. Frequency is f/f0, or MHz/Hz.
    ``solve`` returns Z-Zb, a total E array of shape (n*n,2,8), and timing.
    Material directions for ``derivative`` are d(alpha)/da by default. Set
    ``physical_contrast=True`` for already scaled d(chi)/da. To differentiate
    the Hz discretization exactly, request ``tangent=True`` during its solve.
    """

    def __init__(self, n, frequency, kind='inverse', device='cpu'):
        n = int(n)
        if n < 4 or kind not in ('inverse', 'reference'):
            raise ValueError('need n >= 4 and kind inverse or reference')
        if str(device) != 'cpu':
            raise ValueError('the two-dimensional TE engine uses CPU sparse and spectral solvers')
        f = float(frequency)
        if f > 1e5:
            f /= F0_HZ
        elif f >= 10:
            f /= F0_HZ / 1e6
        if f <= 0 or not np.isfinite(f):
            raise ValueError('frequency must be positive and finite')
        start, cpu_start = perf_counter(), process_time()
        self.n, self.frequency, self.kind, self.device = n, f, kind, str(device)
        self.k = 2 * np.pi * f
        self.eps_b = 1 + .08j / f
        self.chi_per_alpha = 1 + .015j / f
        self.hx, self.hy = LX / n, LY / n
        self.da = self.hx * self.hy
        self.x_nodes = (np.arange(n + 1) - n / 2) * self.hx
        self.y_nodes = (np.arange(n + 1) - n / 2) * self.hy
        self.x = (self.x_nodes[:-1] + self.x_nodes[1:]) / 2
        self.y = (self.y_nodes[:-1] + self.y_nodes[1:]) / 2
        self.grid = np.stack(np.meshgrid(self.x, self.y), axis=-1)
        if kind == 'inverse':
            self._init_spectrum()
        else:
            self._init_flux()
        self.setup_seconds = perf_counter() - start
        self.setup_process_seconds = process_time() - cpu_start

    def _init_spectrum(self):
        n = self.n
        self._kx = (np.arange(n + 1) * np.pi / LX)[None, :, None]
        self._ky = (np.arange(n + 1) * np.pi / LY)[:, None, None]
        q2 = self._kx**2 + self._ky**2
        self._q2 = np.where(q2 == 0, 1., q2)
        self._transverse = 1 / (q2 - self.k**2 * self.eps_b)
        self._projector_difference = -1 / (self.k**2 * self.eps_b) - self._transverse
        self._j = np.zeros((n, n, 2, PORTS))
        for site, center in enumerate(SOURCE_CENTERS):
            mode = _average(lambda x, y: _profile(x, y, center), self.x, self.y, self.hx, self.hy, 8)
            mode /= mode.sum() * self.da
            self._j[:, :, 0, 2 * site] = mode
            self._j[:, :, 1, 2 * site + 1] = mode
        self._incident = 1j * self.k * self._green(self._j)
        self.z_b = -self.da * np.einsum('xyci,xycj->ij', self._j, self._incident)

    def _green(self, field):
        n, nrhs = self.n, field.shape[-1]
        mx = np.zeros((n + 1, n + 1, nrhs), dtype=complex)
        my = np.zeros_like(mx)
        mx[1:, :-1] = dst(dct(field[:, :, 0, :], axis=1, norm='ortho'), axis=0, norm='ortho')
        my[:-1, 1:] = dct(dst(field[:, :, 1, :], axis=1, norm='ortho'), axis=0, norm='ortho')
        projection = (self._kx * mx + self._ky * my) / self._q2
        longitudinal = self._projector_difference * projection
        gx = self._transverse * mx + self._kx * longitudinal
        gy = self._transverse * my + self._ky * longitudinal
        ex = idct(idst(gx[1:, :-1], axis=0, norm='ortho'), axis=1, norm='ortho')
        ey = idst(idct(gy[:-1, 1:], axis=0, norm='ortho'), axis=1, norm='ortho')
        return np.stack((ex, ey), axis=2)

    def _spectral_state(self, alpha):
        support = alpha != 0.
        if not np.any(support):
            return np.zeros_like(self.z_b), self._incident.copy(), {
                'residual': 0., 'residuals': [0.] * PORTS, 'iterations': [0] * PORTS,
                'green_rhs': 0, 'fallbacks': 0, 'support_cells': 0, 'solver': 'BiCGSTAB',
            }
        k2 = self.k**2
        chi = self.chi_per_alpha * alpha
        restricted = chi[support]
        incident = self._incident[support].reshape(-1, PORTS)
        size = incident.shape[0]
        evaluations = 0

        def action(flat):
            nonlocal evaluations
            evaluations += 1
            field = np.zeros((self.n, self.n, 2, 1), dtype=complex)
            field[support, :, 0] = restricted[:, None] * flat.reshape(-1, 2)
            return flat - k2 * self._green(field)[support, :, 0].ravel()

        def regularize(v):
            return (v.reshape(-1, 2) / (1 + restricted[:, None] / (2 * self.eps_b))).ravel()

        matrix = LinearOperator((size, size), matvec=action, dtype=np.complex128)
        preconditioner = LinearOperator((size, size), matvec=regularize, dtype=np.complex128)
        columns, iterations, fallback_count = [], [], 0
        for rhs in incident.T:
            steps = 0

            def advance(_):
                nonlocal steps
                steps += 1

            state, info = bicgstab(matrix, rhs, x0=rhs, M=preconditioner, rtol=5e-10,
                                   atol=0., maxiter=120, callback=advance)
            reached = _states_relative((action(state) - rhs)[:, None], rhs[:, None])[0]
            if info != 0 or not np.isfinite(reached) or reached > 2e-9:
                fallback_count += 1
                if not np.all(np.isfinite(state)):
                    state = rhs
                state, info = gmres(matrix, rhs, x0=state, M=preconditioner, rtol=5e-10, atol=0.,
                                    restart=35, maxiter=8, callback=advance, callback_type='pr_norm')
                reached = _states_relative((action(state) - rhs)[:, None], rhs[:, None])[0]
                if info or not np.isfinite(reached) or reached > 2e-9:
                    raise RuntimeError(f'TE spectral solve incomplete: status {info}, residual {reached:.3g}')
            columns.append(state)
            iterations.append(steps)
        interior = np.stack(columns, axis=-1).reshape(-1, 2, PORTS)
        p = np.zeros_like(self._incident)
        p[support] = restricted[:, None, None] * interior
        field = self._incident + k2 * self._green(p)
        residual = _states_relative(field[support].reshape(-1, PORTS) - interior.reshape(-1, PORTS), incident)
        dz = 1j * self.k * self.da * np.einsum('nci,ncj->ij', self._incident[support], p[support])
        return dz, field, {
            'residual': float(residual.max()), 'residuals': residual.tolist(), 'iterations': iterations,
            'green_rhs': evaluations + PORTS, 'fallbacks': fallback_count,
            'support_cells': int(support.sum()), 'solver': 'BiCGSTAB with GMRES fallback',
        }

    def _init_flux(self):
        n = self.n
        self._wx = np.full(n + 1, self.hx)
        self._wy = np.full(n + 1, self.hy)
        self._wx[[0, -1]] *= .5
        self._wy[[0, -1]] *= .5
        self._x_dual = self.x_nodes.copy()
        self._y_dual = self.y_nodes.copy()
        self._x_dual[[0, -1]] += [.25 * self.hx, -.25 * self.hx]
        self._y_dual[[0, -1]] += [.25 * self.hy, -.25 * self.hy]
        self._vertex = np.arange((n + 1)**2).reshape(n + 1, n + 1)
        self._work_x = self.hy * self._wx[None, :]
        self._work_y = self.hx * self._wy[:, None]
        self._jx = np.zeros((n, n + 1, PORTS))
        self._jy = np.zeros((n + 1, n, PORTS))
        for site, center in enumerate(SOURCE_CENTERS):
            shape = lambda x, y: _profile(x, y, center)
            jx = _average(shape, self._x_dual, self.y, self._wx, self.hy, 8)
            jy = _average(shape, self.x, self._y_dual, self.hx, self._wy[:, None], 8)
            self._jx[:, :, 2 * site] = jx / np.sum(jx * self._work_x)
            self._jy[:, :, 2 * site + 1] = jy / np.sum(jy * self._work_y)
        self.z_b, self._empty, _ = self._flux_state(np.zeros((n, n)), tangent=False)

    def _flux_links(self, alpha, tangent):
        """Return horizontal and vertical inverse permittivities and derivatives."""
        if not callable(alpha):
            eta = 1 / (self.eps_b + self.chi_per_alpha * alpha)
            east = np.concatenate([eta[:1], (eta[1:] + eta[:-1]) / 2, eta[-1:]], axis=0)
            north = np.concatenate([eta[:, :1], (eta[:, 1:] + eta[:, :-1]) / 2, eta[:, -1:]], axis=1)
            if not tangent:
                return east, north, None
            p = -eta**2
            ep = np.pad(p / 2, ((1, 0), (0, 0))), np.pad(p / 2, ((0, 1), (0, 0)))
            np_ = np.pad(p / 2, ((0, 0), (1, 0))), np.pad(p / 2, ((0, 0), (0, 1)))
            ep[0][-1] *= 2
            ep[1][0] *= 2
            np_[0][:, -1] *= 2
            np_[1][:, 0] *= 2
            return east, north, (ep, np_)

        samples = 8
        offsets = _offsets(samples)

        def integrate(x, y, wx, wy, axis):
            weight = np.zeros((len(y), len(x)), dtype=complex)
            lower = np.zeros_like(weight)
            upper = np.zeros_like(weight)
            for transverse in offsets:
                eps = np.zeros_like(weight)
                for along in offsets:
                    dx, dy = (along, transverse) if axis == 0 else (transverse, along)
                    eps += self.eps_b + self.chi_per_alpha * alpha(x[None, :] + dx * wx, y[:, None] + dy * wy)
                eta = samples / eps
                weight += eta / samples
                if tangent:
                    side = lower if transverse < 0 else upper
                    side -= eta**2 / samples
            if axis == 0:
                upper[0] += lower[0]
                lower[-1] += upper[-1]
            else:
                upper[:, 0] += lower[:, 0]
                lower[:, -1] += upper[:, -1]
            return weight, (lower, upper)

        east, east_prime = integrate(self.x, self._y_dual, self.hx, self._wy[:, None], 0)
        north, north_prime = integrate(self._x_dual, self.y, self._wx, self.hy, 1)
        return east, north, (east_prime, north_prime) if tangent else None

    def _flux_state(self, alpha, tangent):
        k, v = self.k, self._vertex
        east, north, primes = self._flux_links(alpha, tangent)

        def stiffness(a, b, weight):
            a, b, w = a.ravel(), b.ravel(), weight.ravel()
            return coo_matrix((np.r_[-w, w, w, -w], (np.r_[a, a, b, b], np.r_[a, b, a, b])),
                              shape=(v.size, v.size)).tocsr()

        operator = stiffness(v[:, :-1], v[:, 1:], east * self._wy[:, None] / self.hx)
        operator += stiffness(v[:-1], v[1:], north * self._wx[None, :] / self.hy)
        operator += diags((k**2 * np.outer(self._wy, self._wx)).ravel())
        flux_y = (north * self._wx[None, :])[..., None] * self._jx
        flux_x = -(east * self._wy[:, None])[..., None] * self._jy
        rhs = np.zeros(v.shape + (PORTS,), dtype=complex)
        rhs[:-1] += flux_y
        rhs[1:] -= flux_y
        rhs[:, :-1] += flux_x
        rhs[:, 1:] -= flux_x
        rhs = rhs.reshape(v.size, PORTS)
        clock = perf_counter()
        lu = splu(operator.tocsc())
        factor_seconds = perf_counter() - clock
        h = lu.solve(rhs)
        residual = _states_relative(operator @ h - rhs, rhs)
        if not np.all(np.isfinite(residual)) or np.max(residual) > 1e-8:
            raise RuntimeError(f'TE finite-volume state residual {np.max(residual):.3g}')
        h = h.reshape(v.shape + (PORTS,))
        dx = (1j / k) * (np.diff(h, axis=0) / self.hy - self._jx)
        dy = (1j / k) * (-np.diff(h, axis=1) / self.hx - self._jy)
        ex, ey = north[..., None] * dx, east[..., None] * dy
        z = -(np.einsum('xyi,xyj->ij', self._jx * self._work_x[..., None], ex)
              + np.einsum('xyi,xyj->ij', self._jy * self._work_y[..., None], ey))
        field = np.stack(((ex[:, :-1] + ex[:, 1:]) / 2, (ey[:-1] + ey[1:]) / 2), axis=2)
        sensitivity = None
        if tangent:
            (e0, e1), (n0, n1) = primes
            px = self._work_x[..., None, None] * dx[..., :, None] * dx[..., None, :]
            py = self._work_y[..., None, None] * dy[..., :, None] * dy[..., None, :]
            sensitivity = -1j * k * (
                n0[:, 1:, None, None] * px[:, 1:] + n1[:, :-1, None, None] * px[:, :-1]
                + e0[1:, :, None, None] * py[1:] + e1[:-1, :, None, None] * py[:-1]
            )
        return z, Fields(field.reshape(-1, 2, PORTS), sensitivity), {
            'residual': float(residual.max()), 'residuals': residual.tolist(),
            'iterations': [0] * PORTS, 'green_rhs': 0, 'factor_nnz': int(lu.nnz),
            'factor_seconds': factor_seconds, 'direct_solves': PORTS, 'solver': 'sparse LU',
        }

    def solve(self, alpha, tangent=False):
        start, cpu_start = perf_counter(), process_time()
        if callable(alpha):
            alpha = _shape_function(alpha)
            if self.kind == 'inverse':
                alpha = _average(alpha, self.x, self.y, self.hx, self.hy, 8)
        else:
            alpha = _real_material(alpha).reshape(self.n, self.n)
        if self.kind == 'reference':
            z, response, stats = self._flux_state(alpha, tangent)
            dz = z - self.z_b
        else:
            dz, response, stats = self._spectral_state(alpha)
            response = response.reshape(-1, 2, PORTS)
        stats.update(seconds=perf_counter() - start, process_seconds=process_time() - cpu_start,
                     krylov_iterations=int(sum(stats['iterations'])), kind=self.kind, n=self.n,
                     frequency_over_center=self.frequency,
                     reciprocity_relative=float(np.linalg.norm(dz - dz.T) / max(np.linalg.norm(dz), 1e-30)))
        return dz, response, stats

    def derivative(self, response, basis, *, physical_contrast=False):
        directions = np.asarray(basis).reshape(self.n**2, -1)
        if not physical_contrast:
            directions = self.chi_per_alpha * directions
        if self.kind == 'reference':
            sensitivity = getattr(response, 'sensitivity', None)
            if sensitivity is None:
                raise ValueError('request tangent=True for an exact Hz finite-volume derivative')
            return (directions.T @ sensitivity.reshape(-1, PORTS**2)).reshape(-1, PORTS, PORTS)
        fields = np.asarray(response).reshape(-1, 2, PORTS)
        reaction = np.einsum('nci,ncj->nij', fields, fields)
        return (1j * self.k * self.da * directions.T @ reaction.reshape(-1, PORTS**2)).reshape(-1, PORTS, PORTS)
