"""Native-frequency TM convolution, kept independent of the inverse algorithms."""

from __future__ import annotations

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.linalg import LinAlgError, lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, lgmres


class VolumeGreen:
    """Circular embedding for a cropped linear volume convolution."""

    def __init__(self, kernel, shape):
        self.kernel = np.asarray(kernel, dtype=np.complex128)
        self.shape = tuple(map(int, shape))
        self.pad = self.kernel.shape
        self.n = int(np.prod(self.shape))
        if len(self.shape) != 2 or any(pad < 2 * n - 1 for pad, n in zip(self.pad, self.shape, strict=True)):
            raise ValueError("Kernel is too small for the original VIE grid")
        self.spectrum = fft2(self.kernel, workers=1)

    def _apply(self, v, spectrum):
        v = np.asarray(v)
        as_vector = v.ndim == 1
        matrix = v.reshape(self.n, -1)
        output = np.empty(matrix.shape, dtype=np.complex128)
        chunk = max(1, min(24, 350_000 // int(np.prod(self.pad))))
        for start in range(0, matrix.shape[1], chunk):
            batch = matrix[:, start:start + chunk].T.reshape(-1, *self.shape)
            f = fft2(batch, s=self.pad, workers=1)
            expanded = ifft2(f * spectrum, workers=1)
            cropped = expanded[:, :self.shape[0], :self.shape[1]]
            output[:, start:start + len(batch)] = cropped.reshape(-1, self.n).T
        return output[:, 0] if as_vector else output

    def apply(self, currents):
        return self._apply(currents, self.spectrum)

    def adjoint(self, fields):
        return self._apply(fields, self.spectrum.conj())


def dense_block(kernel, shape, ids):
    """Direct indexing of pair interactions, without FFT or the engine."""
    y, x = np.unravel_index(ids, shape)
    dy = (y[:, None] - y[None, :]) % kernel.shape[0]
    dx = (x[:, None] - x[None, :]) % kernel.shape[1]
    return kernel[dy, dx]


def independent_currents(material, incident, volume, loss=0.0, *, dense_limit=1400):
    """Replay (I-DχG)j=DχE on its exact support using LU or independent LGMRES."""
    chi = np.asarray(material, dtype=float).reshape(-1) * (1.0 + 1j * loss)
    if not np.isfinite(chi).all() or chi.size != volume.n:
        raise ValueError("Invalid material returned for independent VIE replay")
    incident = np.asarray(incident, dtype=np.complex128)
    j = np.zeros_like(incident, dtype=np.complex128)
    active = np.flatnonzero(chi)
    if active.size == 0:
        return j, {"scheme": "zero", "rhs": incident.shape[1], "state_residual": 0.0}
    contrast = chi[active]
    rhs = contrast[:, None] * incident[active]

    def solve_dense():
        system = -contrast[:, None] * dense_block(volume.kernel, volume.shape, active)
        system[np.diag_indices(len(active))] += 1
        result = lu_solve(lu_factor(system, check_finite=False), rhs, check_finite=False)
        return result, system @ result - rhs

    if active.size <= dense_limit:
        solution, residual = solve_dense()
        scheme = "current_lu"
    else:
        def apply(v):
            full = np.zeros(volume.n, dtype=np.complex128)
            full[active] = v
            return v - contrast * volume.apply(full)[active]

        operator = LinearOperator((len(active),) * 2, matvec=apply, dtype=np.complex128)
        diag = 1.0 - contrast * volume.kernel[0, 0]
        diag = np.where(abs(diag) > 1e-9, diag, 1.0)
        preconditioner = LinearOperator(operator.shape, matvec=lambda z: z / diag, dtype=np.complex128)
        solution = np.empty_like(rhs)
        residual = np.empty_like(rhs)
        for col in range(rhs.shape[1]):
            solution[:, col], code = lgmres(operator, rhs[:, col], M=preconditioner,
                                            atol=0.0, rtol=2e-10, maxiter=45, inner_m=45)
            residual[:, col] = apply(solution[:, col]) - rhs[:, col]
            if code < 0:
                raise LinAlgError(f"LGMRES failed with code {code}")
        scheme = "current_lgmres"
    norms = np.maximum(np.linalg.norm(rhs, axis=0), 1e-30)
    error = float(np.max(np.linalg.norm(residual, axis=0) / norms, initial=0.0))
    if scheme == "current_lgmres" and (not np.isfinite(error) or error > 1e-7):
        solution, residual = solve_dense()
        error = float(np.max(np.linalg.norm(residual, axis=0) / norms, initial=0.0))
        scheme = "current_lu_fallback"
    if not np.isfinite(error) or error > 1e-7:
        raise LinAlgError(f"Independent current replay residual {error:.4g}")
    j[active] = solution
    return j, {"scheme": scheme, "rhs": incident.shape[1], "state_residual": error}
