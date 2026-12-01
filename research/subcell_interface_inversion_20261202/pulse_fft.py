"""Matrix-free open-space square-pulse VIE on the same grid as historical Coarse."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres

from research.base_polarization_20261202.coarse import Solution, _tm_regular, _tm_self
from research.base_polarization_20261202.te_operator import TEOperator


class DeadlineExceeded(Exception):
    """An operation could not finish before its declared budget."""


@dataclass
class PulseState:
    y: np.ndarray
    u: np.ndarray
    p: np.ndarray
    residual: float
    contrast: np.ndarray


class PulseTangent:
    """Factorized exact discrete derivative using electric fields and port responses."""

    def __init__(self, source, receiver, ncell, components):
        self.source = source
        self.source_h = source.conj()
        self.receiver = receiver
        self.receiver_h = np.ascontiguousarray(receiver.conj().T)
        self.ncell = ncell
        self.components = components
        self.nr, self.nt = receiver.shape[0], source.shape[1]

    def matvec(self, direction):
        return self.receiver @ (np.repeat(direction, self.components)[:, None] * self.source)

    def rmatvec(self, weight):
        local = (self.receiver_h @ weight) * self.source_h
        return local.real.reshape(self.ncell, -1).sum(axis=1)

    def column_norm_squared(self):
        rx = self.receiver.reshape(self.nr, self.ncell, self.components)
        tx = self.source.reshape(self.ncell, self.components, self.nt)
        rx_gram = np.einsum("ric,rid->icd", rx, rx.conj())
        tx_gram = np.einsum("ict,idt->icd", tx, tx.conj())
        return np.maximum(np.einsum("icd,icd->i", rx_gram, tx_gram).real, 0.0)

    def dense(self):
        rx = self.receiver.reshape(self.nr, self.ncell, self.components)
        tx = self.source.reshape(self.ncell, self.components, self.nt)
        return np.einsum("ric,ict->rti", rx, tx, optimize=True)


class PulseFFT:
    """Square integral, same cell centers, ports, self term and open kernel as Coarse."""

    def __init__(self, pol, n, side, k, theta, rx_xy, rx_pol, *, check_budget=None):
        if pol not in ("TM", "TE"):
            raise ValueError("Expected TM or TE")
        self.pol, self.n, self.side, self.k = pol, int(n), float(side), float(k)
        self.components = 1 if pol == "TM" else 2
        self.h = self.side / self.n
        self.ncell = self.n**2
        self.check_budget = check_budget
        self.stats = dict(green_applications=0, green_rhs=0, bicgstab_iterations=0,
                          gmres_fallback_rhs=0, gmres_inner_iterations=0, rhs_attempted=0,
                          active_lu_factorizations=0, active_lu_rhs=0)
        self.fft_n = next_fast_len(2 * self.n - 1)
        self.last_receiver_p = None
        if pol == "TE":
            op = TEOperator(n=self.n, side=self.side, k=self.k, quadrature="square")
            self.self_term = op.self_term
            self.spectrum = np.ascontiguousarray(np.moveaxis(op.spectrum, -1, 0))
            self.B = op.incident(theta).reshape(-1, len(theta))
            self.S = op.receivers(rx_xy, rx_pol)
        else:
            index = np.arange(1 - self.n, self.n)
            dx, dy = np.meshgrid(index * self.h, index * self.h, indexing="xy")
            regular = (dx != 0) | (dy != 0)
            kernel = np.empty(dx.shape, dtype=np.complex128)
            kernel[regular] = _tm_regular(dx[regular], dy[regular], self.h, self.k, "square")
            self.self_term = _tm_self(self.h, self.k, "square")
            kernel[~regular] = self.self_term
            wrapped = index % self.fft_n
            stencil = np.zeros((self.fft_n, self.fft_n), dtype=np.complex128)
            stencil[wrapped[:, None], wrapped[None, :]] = kernel
            self.spectrum = fft2(stencil)[None, :, :]
            axis = (np.arange(self.n) + 0.5 - self.n / 2) * self.h
            x, y = np.meshgrid(axis, axis, indexing="xy")
            centers = np.stack((x.ravel(), y.ravel()), axis=1)
            theta = np.atleast_1d(theta)
            direction = np.stack((np.cos(theta), np.sin(theta)))
            self.B = np.exp(1j * self.k * (centers @ direction))
            dx, dy = (np.asarray(rx_xy)[:, None] - centers[None, :]).transpose(2, 0, 1)
            self.S = _tm_regular(dx, dy, self.h, self.k, "square")

    def _check(self):
        if self.check_budget is not None:
            self.check_budget()

    def green(self, p):
        """Apply the complex symmetric Green matrix without forming it."""
        self._check()
        self.stats["green_applications"] += 1
        self.stats["green_rhs"] += p.shape[1]
        fields = p.T.reshape(-1, self.n, self.n, self.components).transpose(0, 3, 1, 2)
        transformed = fft2(fields, s=(self.fft_n, self.fft_n), axes=(-2, -1), overwrite_x=True)
        if self.components == 1:
            transformed *= self.spectrum
            convolution = transformed
        else:
            kxx, kxy, kyy = self.spectrum
            convolution = np.empty_like(transformed)
            convolution[:, 0] = kxx * transformed[:, 0] + kxy * transformed[:, 1]
            convolution[:, 1] = kxy * transformed[:, 0] + kyy * transformed[:, 1]
        result = ifft2(convolution, axes=(-2, -1), overwrite_x=True)
        cropped = result[:, :, :self.n, :self.n].transpose(0, 2, 3, 1)
        return cropped.reshape(p.shape[1], -1).T

    def _active_direct(self, active, q_active, rhs):
        """Solve exactly on a compact nonzero support with the same Toeplitz kernel."""
        self._check()
        index, component = np.divmod(active, self.components)
        y, x = np.divmod(index, self.n)
        dy = (y[:, None] - y) % self.fft_n
        dx = (x[:, None] - x) % self.fft_n
        kernel = ifft2(self.spectrum, axes=(-2, -1))
        entry = component[:, None] + component[None, :]
        matrix = np.asfortranarray(-q_active * kernel[entry, dy, dx])
        matrix.ravel(order='F')[::len(active) + 1] += 1.
        factor = lu_factor(matrix, overwrite_a=True, check_finite=False)
        self._check()
        self.stats['active_lu_factorizations'] += 1
        self.stats['active_lu_rhs'] += rhs.shape[1]
        return lu_solve(factor, rhs, check_finite=False)

    def _finish(self, x, active, q_active, load, norm):
        p = np.zeros_like(load)
        p[active] = x
        u = load + self.green(p)
        defect = np.linalg.norm(x - q_active * u[active], axis=0)
        relative = defect / np.maximum(norm, np.finfo(float).tiny)
        return p, u, float(np.max(relative, initial=0.0))

    def _solve_rhs(self, contrast, load, warm=None):
        q = np.repeat(contrast, self.components)
        active = np.flatnonzero(q != 0)
        if active.size == 0:
            return np.zeros_like(load), load.copy(), 0.0
        load_active = load[active]
        q_active = q[active, None]
        rhs = q_active * load_active
        self.stats["rhs_attempted"] += rhs.shape[1]
        invdiag = 1.0 / (1.0 - q_active * self.self_term)
        norm = np.linalg.norm(rhs, axis=0)
        if active.size <= 2300 and q_active.max() >= 4.5:
            x = self._active_direct(active, q_active, rhs)
            return self._finish(x, active, q_active, load, norm)

        def action(v):
            embedded = np.zeros((q.size, v.shape[1]), dtype=np.complex128)
            embedded[active] = v
            return v - q_active * self.green(embedded)[active]

        x = invdiag * rhs if warm is None else warm[active].copy()
        residual = rhs - action(x)
        goal = 3e-10 * np.maximum(norm, np.finfo(float).tiny)
        shadow = residual.copy()
        rho_previous = np.ones(rhs.shape[1], dtype=complex)
        alpha = np.ones_like(rho_previous)
        omega = np.ones_like(rho_previous)
        p = np.zeros_like(residual)
        v = np.zeros_like(residual)
        best_norm = np.linalg.norm(residual, axis=0)
        best_x = x.copy()
        remaining = np.flatnonzero(best_norm > goal)
        tiny = np.finfo(float).tiny

        def keep(cols, defect):
            error = np.linalg.norm(defect, axis=0)
            better = error < best_norm[cols]
            best_norm[cols[better]] = error[better]
            best_x[:, cols[better]] = x[:, cols[better]]
            return error

        # Independent, batched BiCGSTAB chains. Converged or broken chains leave
        # the batch. A true residual below the tolerance is checked again below.
        for _ in range(90):
            if remaining.size == 0:
                break
            self.stats["bicgstab_iterations"] += remaining.size
            cols = remaining
            r, r0 = residual[:, cols], shadow[:, cols]
            rho = np.sum(r0.conj() * r, axis=0)
            beta = np.divide(rho * alpha[cols], rho_previous[cols] * omega[cols],
                             out=np.zeros_like(rho),
                             where=np.abs(rho_previous[cols] * omega[cols]) > tiny)
            safe = np.isfinite(beta) & (np.abs(beta) < 1e8)
            if not np.any(safe):
                break
            cols, r, r0, rho, beta = cols[safe], r[:, safe], r0[:, safe], rho[safe], beta[safe]
            pp = r + beta * (p[:, cols] - omega[cols] * v[:, cols])
            phat = invdiag * pp
            vv = action(phat)
            denominator = np.sum(r0.conj() * vv, axis=0)
            valid = (np.abs(denominator) > tiny) & (np.abs(rho) > tiny)
            aa = np.divide(rho, denominator, out=np.zeros_like(rho), where=valid)
            valid &= np.isfinite(aa) & (np.abs(aa) < 1e8)
            aa = np.where(valid, aa, 0.0)
            s = r - aa * vv
            x[:, cols] += aa * phat
            snorm = keep(cols, s)
            remaining_mask = valid & (snorm > goal[cols]) & (snorm <= 1e8 * norm[cols])
            if not np.any(remaining_mask):
                break
            cols = cols[remaining_mask]
            s = s[:, remaining_mask]
            shat = invdiag * s
            t = action(shat)
            tt = np.sum(np.abs(t) ** 2, axis=0)
            ww = np.divide(np.sum(t.conj() * s, axis=0), tt,
                           out=np.zeros(tt.size, dtype=complex), where=tt > tiny)
            x[:, cols] += ww * shat
            new_residual = s - ww * t
            residual[:, cols] = new_residual
            alpha[cols], omega[cols], rho_previous[cols] = aa[remaining_mask], ww, rho[remaining_mask]
            p[:, cols], v[:, cols] = pp[:, remaining_mask], vv[:, remaining_mask]
            rnorm = keep(cols, new_residual)
            remaining = cols[(np.abs(ww) > tiny) & (rnorm > goal[cols])
                             & (rnorm <= 1e8 * norm[cols])]

        x = best_x
        checked = np.linalg.norm(rhs - action(x), axis=0)
        bad = np.flatnonzero(~np.isfinite(checked) | (checked > goal))
        if bad.size and active.size <= 2300:
            x[:, bad] = self._active_direct(active, q_active, rhs[:, bad])
            return self._finish(x, active, q_active, load, norm)
        if bad.size:
            dim = active.size
            operator = LinearOperator((dim, dim), matvec=lambda v: action(v[:, None])[:, 0],
                                      dtype=np.complex128)
            preconditioner = LinearOperator((dim, dim), matvec=lambda v: invdiag[:, 0] * v,
                                            dtype=np.complex128)

            def count(_):
                self._check()
                self.stats["gmres_inner_iterations"] += 1

            for col in bad:
                self._check()
                self.stats["gmres_fallback_rhs"] += 1
                seed = x[:, col]
                if not np.isfinite(seed).all():
                    seed = (invdiag * rhs[:, col:col+1])[:, 0]
                x[:, col], _ = gmres(
                    operator, rhs[:, col], x0=seed, M=preconditioner,
                    rtol=3e-10, atol=0.0, restart=56, maxiter=7,
                    callback=count, callback_type="pr_norm",
                )
        return self._finish(x, active, q_active, load, norm)

    def solve(self, m, warm=None):
        m = np.asarray(m, dtype=float).reshape(self.ncell)
        p, u, residual = self._solve_rhs(m, self.B, warm=warm)
        return PulseState(self.S @ p, u, p, residual, m.copy())

    def tangent(self, state):
        # X=(I-QG)^-T S^T is equivalently X=S^T+G^T(QX).
        # For the transpose (not Hermitian adjoint), G^T=G by reciprocity.
        receiver_p, receiver, residual = self._solve_rhs(
            state.contrast, self.S.T, warm=self.last_receiver_p,
        )
        if not np.isfinite(residual) or residual > 1e-8:
            raise np.linalg.LinAlgError(f"Square-pulse transpose residual {residual:.3g}")
        self.last_receiver_p = receiver_p
        return PulseTangent(state.u, np.ascontiguousarray(receiver.T),
                            self.ncell, self.components)

    def vacuum_tangent(self):
        return PulseTangent(self.B, self.S, self.ncell, self.components)

    def forward(self, m, jac=False):
        state = self.solve(m)
        derivative = self.tangent(state).dense() if jac else None
        return Solution(state.y, state.u, state.p, derivative, state.residual)
