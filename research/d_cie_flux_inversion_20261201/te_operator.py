"""Two-dimensional in-plane electric Maxwell VIE (e^(-i omega t))."""
from time import perf_counter, process_time

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import hankel1, jv


def _dyadic(dx, dy, k):
    """Return k²g+Hess(g) as xx, xy, yy away from the source."""
    radius = np.hypot(dx, dy)
    argument = k * radius
    green = 0.25j * hankel1(0, argument)
    radial = -0.25j * k * hankel1(1, argument) / radius
    directional = -(k * k * green + 2 * radial) / (radius * radius)
    isotropic = k * k * green + radial
    return np.stack(
        (isotropic + directional * dx * dx, directional * dx * dy,
         isotropic + directional * dy * dy),
        axis=-1,
    )


class TEOperator:
    """Cell-integrated k² Green operator for P=(eps_r-1)E.

    Coordinates are fixed to free-space wavelength units. Fields use C order
    (y, x, component, source), with x then y electric components.
    """

    def __init__(self, n=24, side=2.0, k=2 * np.pi, quadrature="disk"):
        self.n = int(n)
        self.side = float(side)
        self.k = float(k)
        self.h = self.side / self.n
        self.axis = (np.arange(self.n) + 0.5 - self.n / 2) * self.h
        self.x, self.y = np.meshgrid(self.axis, self.axis, indexing="xy")
        self.quadrature = quadrature
        index = np.arange(1 - self.n, self.n)
        dx, dy = np.meshgrid(index * self.h, index * self.h, indexing="xy")
        off_center = (dx != 0) | (dy != 0)
        cells = np.zeros(dx.shape + (3,), dtype=np.complex128)
        cells[off_center] = self._integrate_regular(dx[off_center], dy[off_center])
        self.self_term = self._integrate_self()
        cells[~off_center] = [self.self_term, 0, self.self_term]
        self.kernel = cells
        self.fft_n = next_fast_len(2 * self.n - 1)
        wrapped = index % self.fft_n
        stencil = np.zeros((self.fft_n, self.fft_n, 3), dtype=np.complex128)
        stencil[wrapped[:, None], wrapped[None, :], :] = cells
        self.spectrum = fft2(stencil, axes=(0, 1))

    def _integrate_regular(self, dx, dy):
        if self.quadrature == "disk":
            ka = self.k * self.h / np.sqrt(np.pi)
            return (self.h**2 * 2 * jv(1, ka) / ka) * _dyadic(dx, dy, self.k)
        if self.quadrature != "square":
            raise ValueError(f"Unknown quadrature {self.quadrature}")
        nodes, weights = np.polynomial.legendre.leggauss(4)
        offsets = 0.5 * self.h * nodes
        term = np.zeros(dx.shape + (3,), dtype=np.complex128)
        for off_x, weight_x in zip(offsets, weights, strict=True):
            for off_y, weight_y in zip(offsets, weights, strict=True):
                term += weight_x * weight_y * _dyadic(dx - off_x, dy - off_y, self.k)
        return (self.h**2 / 4) * term

    def _integrate_self(self):
        if self.quadrature == "disk":
            ka = self.k * self.h / np.sqrt(np.pi)
            return 0.25j * np.pi * ka * hankel1(1, ka) - 1
        # Tr(k²gI+Hess(g))=k²g-delta. Fourfold symmetry gives half
        # this trace per diagonal. Integrate g with a triangular Duffy map
        # x=(h/2)u, y=(h/2)uv on one of eight identical triangles.
        nodes, weights = np.polynomial.legendre.leggauss(48)
        u = (nodes[:, None] + 1) / 2
        v = (nodes[None, :] + 1) / 2
        radius = (self.h / 2) * u * np.sqrt(1 + v * v)
        green = 0.25j * hankel1(0, self.k * radius)
        integral = (self.h**2 / 2) * np.sum(weights[:, None] * weights[None, :] * u * green)
        return (self.k**2 * integral - 1) / 2

    def _act(self, field, adjoint):
        if field.shape[:3] != (self.n, self.n, 2) or field.ndim not in (3, 4):
            raise ValueError("Expected (y, x, component[, source])")
        vector = field[..., None] if field.ndim == 3 else field
        transformed = fft2(vector, s=(self.fft_n, self.fft_n), axes=(0, 1))
        kxx, kxy, kyy = np.moveaxis(self.spectrum, -1, 0)[..., None]
        if adjoint:
            kxx, kxy, kyy = kxx.conjugate(), kxy.conjugate(), kyy.conjugate()
        result = np.empty_like(transformed)
        result[:, :, 0] = kxx * transformed[:, :, 0] + kxy * transformed[:, :, 1]
        result[:, :, 1] = kxy * transformed[:, :, 0] + kyy * transformed[:, :, 1]
        result = ifft2(result, axes=(0, 1))[:self.n, :self.n]
        return result[..., 0] if field.ndim == 3 else result

    def apply(self, field):
        return self._act(field, adjoint=False)

    def adjoint(self, field):
        return self._act(field, adjoint=True)

    def incident(self, theta):
        theta = np.atleast_1d(theta)
        phase = self.k * (self.x[..., None] * np.cos(theta) + self.y[..., None] * np.sin(theta))
        polarization = np.stack((-np.sin(theta), np.cos(theta)), axis=0)
        return polarization * np.exp(1j * phase[..., None, :])

    def receivers(self, rx_xy, rx_pol):
        rx_xy, rx_pol = np.asarray(rx_xy), np.asarray(rx_pol)
        if rx_xy.shape != rx_pol.shape or rx_xy.ndim != 2 or rx_xy.shape[1] != 2:
            raise ValueError("Expected receiver positions and real polarizations of shape (nr, 2)")
        out = np.empty((len(rx_xy), self.n, self.n, 2), dtype=np.complex128)
        for m, ((x_obs, y_obs), (pol_x, pol_y)) in enumerate(zip(rx_xy, rx_pol, strict=True)):
            kxx, kxy, kyy = np.moveaxis(
                self._integrate_regular(x_obs - self.x, y_obs - self.y), -1, 0
            )
            out[m, ..., 0] = pol_x * kxx + pol_y * kxy
            out[m, ..., 1] = pol_x * kxy + pol_y * kyy
        return out.reshape(len(rx_xy), -1)

    def solve(self, eps, incident, rtol=1e-8, restart=50, maxiter=20):
        """Return total E and physical solve diagnostics, one entry per RHS."""
        eps = np.asarray(eps)
        if eps.shape != (self.n, self.n) or incident.shape[:3] != (self.n, self.n, 2):
            raise ValueError("Unexpected permittivity or incident-field shape")
        if incident.ndim != 4:
            raise ValueError("Expected an explicit incident source axis")
        chi = eps - 1
        active = np.flatnonzero(chi.ravel())
        if len(active) == 0:
            return incident.copy(), [
                {"gmres_info": 0, "iterations": 0, "relative_residual": 0.0,
                 "process_seconds": 0.0, "wall_seconds": 0.0}
                for _ in range(incident.shape[-1])
            ]
        active_chi = chi.ravel()[active, None]
        diagonal_inverse_factor = 1 / (1 - self.self_term * active_chi)
        full = np.zeros((self.n, self.n, 2), dtype=np.complex128)
        flat = full.reshape(-1, 2)

        def matvec(vector):
            flat[active] = active_chi * vector.reshape(-1, 2)
            return vector - self.apply(full).reshape(-1, 2)[active].ravel()

        def diagonal_inverse(vector):
            return (diagonal_inverse_factor * vector.reshape(-1, 2)).ravel()

        size = 2 * len(active)
        operator = LinearOperator((size, size), matvec=matvec, dtype=np.complex128)
        preconditioner = LinearOperator((size, size), matvec=diagonal_inverse, dtype=np.complex128)
        results = []
        field = np.empty_like(incident, dtype=np.complex128)
        for source in range(incident.shape[-1]):
            wall_start, cpu_start = perf_counter(), process_time()
            iterations = []
            rhs = incident[..., source].reshape(-1, 2)[active].ravel()
            x, info = gmres(
                operator, rhs, M=preconditioner, rtol=rtol, atol=0.0,
                restart=restart, maxiter=maxiter, callback=iterations.append,
                callback_type="pr_norm",
            )
            flat[active] = active_chi * x.reshape(-1, 2)
            field[..., source] = incident[..., source] + self.apply(full)
            flat[active] = active_chi * field[..., source].reshape(-1, 2)[active]
            defect = field[..., source] - incident[..., source] - self.apply(full)
            results.append({
                "gmres_info": int(info), "iterations": len(iterations),
                "relative_residual": float(np.linalg.norm(defect) / np.linalg.norm(incident[..., source])),
                "process_seconds": process_time() - cpu_start,
                "wall_seconds": perf_counter() - wall_start,
            })
        return field, results
