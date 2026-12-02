"""Cell-integrated outgoing Green volume equation for independent TM observations."""
import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.special import hankel1, jv
from scipy.sparse.linalg import LinearOperator, gmres

C0 = 299_792_458.0


def grid_xy(n, side_m):
    axis = (np.arange(n) + 0.5 - 0.5*n) * (side_m / n)
    x, y = np.meshgrid(axis, axis)
    return np.stack((x, y), axis=-1)


def green(k, displacement):
    return 0.25j * hankel1(0, k * np.linalg.norm(displacement, axis=-1))


def cell_integral(k, displacement, h):
    """Square-cell integral with local quadrature and a matched far-field moment.

    Beyond eight cell widths, a disk of radius h/sqrt(3) has the same
    normalized second moments as the square. The exact disk mean for a
    source-free Helmholtz field is 2*J1(kR)/(kR) times the center value.
    The far-cell angular mismatch starts at fourth moment. Near the
    singularity use full square quadrature and a polar self integral.
    """
    squared_distance = np.sum(displacement**2, axis=-1)
    near = squared_distance <= (8*h)**2
    result = np.empty(squared_distance.shape, dtype=complex)
    disk_argument = k*h/np.sqrt(3)
    disk_mean = 2*jv(1, disk_argument)/disk_argument
    result[~near] = h**2*disk_mean*green(k, displacement[~near])
    result[near] = _square_quadrature(k, displacement[near], h)
    return result


def _square_quadrature(k, displacement, h):
    nodes, weights = np.polynomial.legendre.leggauss(4)
    value = np.zeros(displacement.shape[:-1], dtype=complex)
    r2 = np.sum(displacement**2, axis=-1)
    for px, wx in zip(nodes, weights):
        for py, wy in zip(nodes, weights):
            value += wx * wy * green(k, displacement + 0.5*h*np.array([px, py]))
    value *= h**2 / 4
    if np.any(r2 == 0):
        nodes, weights = np.polynomial.legendre.leggauss(24)
        theta = np.pi / 8 * (nodes + 1)
        edge = 0.5*h / np.cos(theta)
        radial = edge*hankel1(1, k*edge)/k + 2j/(np.pi*k**2)
        value[r2 == 0] = 2j * (np.pi/8) * np.sum(weights * radial)
    return value


class _FineFrequency:
    """Reusable fixed-frequency kernel and independently calibrated ports."""

    def __init__(self, xy, frequency_hz, sources, receivers, eps_background):
        self.n = xy.shape[0]
        self.size = next_fast_len(2*self.n-1)
        h = xy[0, 1, 0] - xy[0, 0, 0]
        k0 = 2*np.pi*frequency_hz / C0
        kb = k0*np.sqrt(eps_background)
        self.incident = green(kb, xy[..., None, :] - sources)
        delta = np.arange(1-self.n, self.n)
        dx, dy = np.meshgrid(h*delta, h*delta)
        values = k0**2 * cell_integral(kb, np.stack((dx, dy), axis=-1), h)
        self.self_value = values[self.n-1, self.n-1]
        kernel = np.zeros((self.size, self.size), dtype=complex)
        kernel[np.ix_(delta % self.size, delta % self.size)] = values
        self.kernel = fft2(kernel)
        displacement = receivers[:, None, :] - xy.reshape(-1, 2)
        self.ports = k0**2 * cell_integral(kb, displacement, h)

    def action(self, values):
        shape = values.shape
        lattice = values.reshape(-1, self.n, self.n)
        transformed = fft2(lattice, s=(self.size, self.size), axes=(-2, -1))
        output = ifft2(transformed * self.kernel, axes=(-2, -1))
        return output[..., :self.n, :self.n].reshape(shape)

    def solve(self, contrast, tolerance, maxiter):
        """BiCGSTAB over separate RHS, with a checked GMRES fallback per RHS."""
        contrast = contrast.ravel()
        rhs = self.incident.reshape(self.n**2, -1).T.copy()
        inverse_diagonal = 1 / (1 - self.self_value*contrast)

        def apply(v):
            return (v - self.action(v*contrast)) * inverse_diagonal

        right = rhs * inverse_diagonal
        x = rhs.copy()
        residual = right - apply(x)
        shadow = residual.copy()
        direction = np.zeros_like(x)
        image = np.zeros_like(x)
        alpha = np.ones((x.shape[0], 1), dtype=complex)
        omega = alpha.copy()
        rho_previous = alpha.copy()

        def inner(a, b):
            return np.einsum("ij,ij->i", a.conj(), b)[:, None]

        rhs_norm = np.linalg.norm(rhs, axis=1)
        target = 0.25*tolerance*rhs_norm
        active = np.flatnonzero(np.linalg.norm(residual, axis=1) > target)
        iterations = 0
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for iterations in range(1, maxiter + 1):
                if active.size == 0:
                    break
                rhat = shadow[active]
                r = residual[active]
                rho = inner(rhat, r)
                beta = (rho / rho_previous[active]) * (alpha[active] / omega[active])
                p = r + beta*(direction[active] - omega[active]*image[active])
                v = apply(p)
                a = rho / inner(rhat, v)
                s = r - a*v
                x_candidate = x[active] + a*p
                unfinished = np.linalg.norm(s, axis=1) > target[active]
                w = np.ones_like(a)
                if np.any(unfinished):
                    t = apply(s[unfinished])
                    w[unfinished] = inner(t, s[unfinished]) / inner(t, t)
                    x_candidate[unfinished] += w[unfinished]*s[unfinished]
                    s[unfinished] -= w[unfinished]*t
                finite = np.isfinite(x_candidate).all(axis=1) & np.isfinite(s).all(axis=1)
                valid = active[finite]
                x[valid] = x_candidate[finite]
                residual[valid] = s[finite]
                direction[valid] = p[finite]
                image[valid] = v[finite]
                rho_previous[valid] = rho[finite]
                alpha[valid] = a[finite]
                omega[valid] = w[finite]
                active = active[finite & (np.linalg.norm(s, axis=1) > target[active])]

        def true_residual():
            return np.linalg.norm(x - self.action(x*contrast) - rhs, axis=1) / rhs_norm

        error = true_residual()
        fallback = np.flatnonzero((error > tolerance) | ~np.isfinite(error))
        if fallback.size:
            operator = LinearOperator((contrast.size, contrast.size), matvec=apply, dtype=complex)
            for source in fallback:
                x[source], _ = gmres(
                    operator, right[source], x0=x[source], atol=0.0,
                    rtol=0.25*tolerance, restart=45, maxiter=20,
                )
            error = true_residual()
        if not np.isfinite(error).all() or np.max(error) > tolerance:
            raise RuntimeError(f"Fine volume solve residual {np.max(error):.3g} > {tolerance:g}")
        total = x.T
        data = self.ports @ (contrast[:, None] * total)
        audit = {"maximum_relative_residual": float(np.max(error)),
                 "bicgstab_steps": iterations, "gmres_fallback_rhs": int(fallback.size)}
        return data, total.reshape(self.n, self.n, -1), audit


class FineTM:
    """Full-wave outgoing TM scattering in a homogeneous, possibly lossy bath.

    exp(-i omega t) convention. Input epsilon is absolute and complex. Coordinates
    are meters (x, y), maps are (y, x), and data are (frequency, receiver, source).
    """

    def __init__(self, n, side_m, frequencies_hz, source_xy, receiver_xy,
                 eps_background=3+0j, tolerance=1e-9, maxiter=160):
        self.n = int(n)
        self.xy = grid_xy(self.n, float(side_m))
        self.frequencies_hz = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        self.source_xy = np.asarray(source_xy, dtype=float)
        self.receiver_xy = np.asarray(receiver_xy, dtype=float)
        self.eps_background = np.broadcast_to(
            np.asarray(eps_background, dtype=complex), self.frequencies_hz.shape).copy()
        self.tolerance = tolerance
        self.maxiter = maxiter
        self.last_audit = {}
        self._kernels = {}

    def forward_one(self, freq_index, eps_map, return_fields=False):
        eps_map = np.asarray(eps_map, dtype=complex)
        if eps_map.shape != (self.n, self.n) or not np.isfinite(eps_map).all():
            raise ValueError("epsilon must be a finite (n, n) absolute permittivity map")
        bg = self.eps_background[freq_index]
        if freq_index not in self._kernels:
            self._kernels[freq_index] = _FineFrequency(
                self.xy, self.frequencies_hz[freq_index], self.source_xy, self.receiver_xy, bg
            )
        data, total, audit = self._kernels[freq_index].solve(eps_map-bg, self.tolerance, self.maxiter)
        self.last_audit[freq_index] = audit
        return (data, total) if return_fields else data

    def forward(self, eps_by_frequency, return_fields=False):
        eps = np.asarray(eps_by_frequency, dtype=complex)
        if eps.shape != (self.frequencies_hz.size, self.n, self.n):
            raise ValueError("epsilon must have shape (frequency, n, n)")
        results = [self.forward_one(i, eps_map, return_fields) for i, eps_map in enumerate(eps)]
        if return_fields:
            data, fields = zip(*results)
            return np.stack(data), np.stack(fields)
        return np.stack(results)
