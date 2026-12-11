"""Reciprocal free-space 3-D Maxwell VIE and normalized terminal model.

Coordinates are measured in wavelengths at 3 GHz. Fields use exp(-i omega t).
The original field equation is T - G(chi T) = B and all port pairings are
bilinear transposes. Terms in the FFT stencil include the source-cell volume.
"""

from collections import Counter
import importlib.util
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import fftn, ifftn, next_fast_len
from scipy.linalg import solve_triangular
from scipy.sparse.linalg import LinearOperator, gmres


SIDE = 1.25
ACTIVE = np.array([0, 4, 8, 12])
_COMPONENTS = np.triu_indices(3)
_FFT_AXES = (-3, -2, -1)
_KERNEL_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "port_maxwell_gpu_fresnel_20261207" / "refine" / "kernel3.py"
)
_KERNEL_SPEC = importlib.util.spec_from_file_location("fresnel_kernel3", _KERNEL_SOURCE)
_KERNEL = importlib.util.module_from_spec(_KERNEL_SPEC)
_KERNEL_SPEC.loader.exec_module(_KERNEL)
dyadic = _KERNEL.dyadic
cube_self = _KERNEL.cube_self


def _cubature(order, *, difference=False):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    if difference:
        half = (nodes + 1) / 2
        tapered = weights * (1 - half) / 2
        nodes = np.r_[-half, half]
        weights = np.r_[tapered, tapered]
    else:
        nodes = nodes / 2
        weights = weights / 2
    locations = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), -1)
    weight_product = np.einsum("i,j,k->ijk", weights, weights, weights)
    return locations.reshape(-1, 3), weight_product.ravel()


def _galerkin_self(h, k):
    nodes, weights = np.polynomial.legendre.leggauss(20)
    nodes = (nodes + 1) / 2
    u, v, w = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    weight_product = np.einsum("i,j,k->ijk", weights, weights, weights) / 8
    radius = h * u * np.sqrt(1 + v**2 + w**2)
    taper = (1 - u) * (1 - u * v) * (1 - u * w)
    scalar = 24 * h**3 * np.sum(
        weight_product * u**2 * taper * np.exp(1j * k * radius) / (4 * np.pi * radius)
    )
    return (2 * k**2 * scalar - 1) / 3


def _port_modes(held):
    azimuth = np.pi * (np.arange(8) / 4 + 1 / 36)
    z = np.array([-.31, .40, .29, -.43, -.32, .46, .26, -.41])
    radial_xy = np.sqrt(1 - z**2)
    direction = np.column_stack((radial_xy * np.cos(azimuth), radial_xy * np.sin(azimuth), z))
    p = np.column_stack((-np.sin(azimuth), np.cos(azimuth), np.zeros(8)))
    sites = np.repeat(1.10 * direction, 2, axis=0)
    polarizations = np.stack((p, np.cross(direction, p)), axis=1).reshape(-1, 3)
    if held:
        sites = np.vstack((sites, [[.22, -.17, 1.01], [-.26, .37, -.96]]))
        probe = np.cross(sites[-2:], [[0, 1, 0], [1, 0, 0]])
        probe /= np.linalg.norm(probe, axis=1, keepdims=True)
        polarizations = np.vstack((polarizations, probe))
    return sites, polarizations


class Fixture:
    """FFT-VIE on a homogeneous Cartesian grid with reciprocal point-dipole ports."""

    def __init__(self, n, freq, *, fine=False, held=False, fft_workers=1):
        started = perf_counter()
        if int(n) != n or n < 2 or not np.isfinite(freq) or freq <= 0:
            raise ValueError("Require integer n >= 2 and positive frequency in GHz")
        self.n, self.freq = int(n), float(freq)
        self.side, self.h = SIDE, SIDE / n
        self.k = 2 * np.pi * self.freq / 3
        self.alpha = 1 + .02j * 3 / self.freq
        self.fine, self.held = bool(fine), bool(held)
        self.fft_workers = fft_workers
        self.port_points, self.port_polarizations = _port_modes(held)
        self.ports = len(self.port_points)
        self.active = ACTIVE.copy()
        self.ledger = Counter()
        self.pad = next_fast_len(2 * self.n - 1)
        self.batch = min(self.ports, max(2, 290000 // self.pad**3))
        self.voxels = self.n**3
        self.shape = (self.n,) * 3
        cell_centers = (np.arange(self.n) + .5 - self.n / 2) * self.h
        self.points = np.stack(np.meshgrid(cell_centers, cell_centers, cell_centers, indexing="ij"), -1)
        self.points = self.points.reshape(-1, 3)
        self.self_term = (
            _galerkin_self(self.h, self.k) if self.fine else cube_self(self.h, self.k)
        )
        self._stencil = self._make_stencil()
        self._kernel = fftn(self._stencil, axes=_FFT_AXES, workers=self.fft_workers)
        self._cached_crop = None
        self._B128 = self._make_incident()
        self._B = self._B128.astype(np.complex64)
        self._B128_t = self._B128.reshape(self.ports, -1)
        radiation = self.k**3 / (6 * np.pi)
        self.coupling = .72 / radiation
        self.port_factor = -1j * self.coupling * self.h**3
        self._Z0 = self._background_impedance(radiation)
        self._P = np.linalg.solve(np.eye(16) + self._Z0[:16, :16], np.eye(16))
        self._matched_basis = (self._P.T @ self._B128_t[:16]).reshape((16, 3) + self.shape)
        self.background_S, _ = self._terminal(self._Z0, None)
        self.last_impedance = self._Z0.copy()
        self.last_audit = {}
        self.ledger["fixture_setup_wall_s"] = perf_counter() - started

    def _make_stencil(self):
        offsets = np.arange(1 - self.n, self.n)
        ix = offsets % self.pad
        stencil = np.zeros((6,) + (self.pad,) * 3, dtype=np.complex64)
        near_nodes, near_weights = _cubature(5 if self.fine else 4, difference=self.fine)
        if self.fine:
            # The difference of two independent uniform cube centers has a
            # product triangular distribution. Two-point cubature in each
            # coordinate matches its variance for the smooth far interactions.
            far_axis = np.array([-1, 1]) / np.sqrt(6)
            far_nodes = np.stack(np.meshgrid(far_axis, far_axis, far_axis, indexing="ij"), -1)
            far_nodes = far_nodes.reshape(-1, 3)
        yz = np.stack(np.meshgrid(offsets, offsets, indexing="ij"), -1).reshape(-1, 2)
        for x in offsets:
            indices = np.column_stack((np.full(len(yz), x), yz))
            nonzero = np.any(indices != 0, axis=-1)
            near = nonzero & (abs(indices).max(axis=1) <= 2)
            far = nonzero & ~near
            values = np.zeros((len(yz), 6), dtype=np.complex128)
            if self.fine:
                for node in far_nodes:
                    values[far] += dyadic(self.h * (indices[far] + node), self.k)[
                        ..., _COMPONENTS[0], _COMPONENTS[1]
                    ] / len(far_nodes)
            else:
                values[far] = dyadic(self.h * indices[far], self.k)[
                    ..., _COMPONENTS[0], _COMPONENTS[1]
                ]
            if np.any(near):
                samples = self.h * (indices[near, None] + near_nodes)
                calls = dyadic(samples, self.k)[..., _COMPONENTS[0], _COMPONENTS[1]]
                values[near] = np.einsum("q,xqj->xj", near_weights, calls)
            values *= self.h**3
            values[~nonzero, :] = self.self_term * (_COMPONENTS[0] == _COMPONENTS[1])
            values = values.T.reshape(6, len(ix), len(ix))
            stencil[:, x % self.pad, ix[:, None], ix] = values
        return stencil

    def _make_incident(self):
        result = np.zeros((self.ports, 3, self.voxels), dtype=np.complex128)
        nodes, weights = _cubature(2) if self.fine else (np.zeros((1, 3)), np.ones(1))
        for port, (position, axis) in enumerate(zip(self.port_points, self.port_polarizations)):
            displacement = self.points - position
            for node, weight in zip(nodes, weights):
                result[port] += weight * (dyadic(displacement + self.h * node, self.k) @ axis).T
        return result.reshape((self.ports, 3) + self.shape)

    def _background_impedance(self, radiation):
        difference = self.port_points[:, None, :] - self.port_points[None, :, :]
        coincident = np.all(difference == 0, axis=2)
        difference[coincident] = [1, 0, 0]
        direct = np.einsum(
            "ra,rsab,sb->rs", self.port_polarizations,
            dyadic(difference, self.k), self.port_polarizations,
        )
        gram_coincident = self.port_polarizations @ self.port_polarizations.T
        direct[coincident] = 1j * radiation * gram_coincident[coincident]
        series = .13 + .18j * (self.freq / 3 - 3 / self.freq)
        return series * np.eye(self.ports) - 1j * self.coupling * direct

    def _apply_green(self, fields, *, kernel=None):
        started = perf_counter()
        self.ledger["green_apply_calls"] += 1
        self.ledger["green_apply_rhs"] += len(fields)
        c = self._kernel if kernel is None else kernel
        self.ledger["green_apply_padded_points"] += len(fields) * c.shape[1] * c.shape[2] * c.shape[3]
        z = fftn(fields, s=c.shape[1:], axes=_FFT_AXES, workers=self.fft_workers)
        out = np.empty_like(z)
        out[:, 0] = c[0] * z[:, 0] + c[1] * z[:, 1] + c[2] * z[:, 2]
        out[:, 1] = c[1] * z[:, 0] + c[3] * z[:, 1] + c[4] * z[:, 2]
        out[:, 2] = c[2] * z[:, 0] + c[4] * z[:, 1] + c[5] * z[:, 2]
        crop = ifftn(out, axes=_FFT_AXES, overwrite_x=True, workers=self.fft_workers)
        nx, ny, nz = fields.shape[2:]
        self.ledger["fft_wall_s"] += perf_counter() - started
        return np.ascontiguousarray(crop[:, :, :nx, :ny, :nz])

    def _crop(self, x):
        occupied = np.nonzero(x.reshape(self.shape))
        low = [int(axis.min()) for axis in occupied]
        high = [int(axis.max()) + 1 for axis in occupied]
        shape = tuple(b - a for a, b in zip(low, high))
        pads = tuple(next_fast_len(2 * count - 1) for count in shape)
        if np.prod(pads) > .66 * self.pad**3:
            return np.s_[:, :, :, :, :], None
        if self._cached_crop is None or self._cached_crop[0] != shape:
            offsets = [np.arange(1 - count, count) for count in shape]
            ix = np.ix_(*(offset % pad for offset, pad in zip(offsets, pads)))
            original = np.ix_(*(offset % self.pad for offset in offsets))
            cropped_stencil = np.zeros((6,) + pads, dtype=np.complex64)
            cropped_stencil[(slice(None),) + ix] = self._stencil[(slice(None),) + original]
            spectrum = fftn(cropped_stencil, axes=_FFT_AXES, overwrite_x=True, workers=self.fft_workers)
            self._cached_crop = shape, spectrum
            self.ledger["cropped_stencil_builds"] += 1
        self.ledger["cropped_solves"] += 1
        return (slice(None), slice(None)) + tuple(slice(a, b) for a, b in zip(low, high)), self._cached_crop[1]

    @staticmethod
    def _inner(a, b):
        return np.einsum("ij,ij->i", a.reshape(len(a), -1).conj(), b.reshape(len(a), -1))

    @classmethod
    def _norms(cls, v):
        return np.sqrt(np.maximum(cls._inner(v, v).real, 0))

    @staticmethod
    def _scale(scalar):
        return scalar[:, None, None, None, None]

    def _gmres_batch(self, operator, diag, rhs, fields, norm_rhs):
        """Independent complex Arnoldi bases with batched VIE applications."""
        columns = len(rhs)
        size = rhs[0].size
        restart = min(48, max(16, 8_000_000 // rhs.size))
        basis = np.empty((columns, restart + 1, size), dtype=np.complex64)
        basis_h = np.empty_like(basis)
        target = 6e-7 * norm_rhs
        for _ in range(6):
            r = rhs - operator(fields)
            beta = self._norms(r)
            pending = beta > target
            if not pending.any():
                break
            basis[:, 0] = r.reshape(columns, size) / np.maximum(beta[:, None], 1e-30)
            basis_h[:, 0] = basis[:, 0].conj()
            H = np.zeros((columns, restart + 1, restart), dtype=np.complex64)
            g = np.zeros((columns, restart + 1), dtype=np.complex64)
            g[:, 0] = beta
            cosines = np.empty((columns, restart), dtype=np.float32)
            sines = np.empty((columns, restart), dtype=np.complex64)
            steps = np.zeros(columns, dtype=int)
            for j in range(restart):
                self.ledger["batched_gmres_steps"] += 1
                v = basis[:, j].reshape(rhs.shape) / diag
                w = operator(v).reshape(columns, size, 1)
                for _ in range(2):
                    projection = basis_h[:, :j + 1] @ w
                    H[:, :j + 1, j] += projection[:, :, 0]
                    w[:, :, 0] -= (projection.transpose(0, 2, 1) @ basis[:, :j + 1])[:, 0]
                hn = self._norms(w)
                H[:, j + 1, j] = hn
                basis[:, j + 1] = w[:, :, 0] / np.maximum(hn[:, None], 1e-30)
                basis_h[:, j + 1] = basis[:, j + 1].conj()
                for i in range(j):
                    top = H[:, i, j].copy()
                    bottom = H[:, i + 1, j]
                    H[:, i, j] = cosines[:, i] * top + sines[:, i] * bottom
                    H[:, i + 1, j] = -sines[:, i].conj() * top + cosines[:, i] * bottom
                f, h = H[:, j, j], H[:, j + 1, j]
                f_abs = abs(f)
                norm = np.maximum(np.hypot(f_abs, abs(h)), 1e-30)
                phase = np.divide(f, f_abs, out=np.ones_like(f), where=f_abs > 0)
                c = f_abs / norm
                s = phase * h.conj() / norm
                cosines[:, j], sines[:, j] = c, s
                H[:, j, j] = c * f + s * h
                g[:, j + 1] = -s.conj() * g[:, j]
                g[:, j] *= c
                steps[pending] = j + 1
                pending &= (abs(g[:, j + 1]) > target) & (hn > 1e-25)
                if not pending.any():
                    break
            for col, nsteps in enumerate(steps):
                if nsteps:
                    update = solve_triangular(
                        H[col, :nsteps, :nsteps], g[col, :nsteps], check_finite=False
                    )
                    fields[col] += (update @ basis[col, :nsteps]).reshape(rhs.shape[1:]) / diag[0]
        return fields

    def _solve_batch(self, chi, rhs, initial, apply):
        def operator(v):
            return v - apply(chi * v)

        diag = 1 - np.complex64(self.self_term) * chi
        norm_rhs = self._norms(rhs)
        tol = 2.5e-7
        if initial is None:
            fields = rhs / diag
        else:
            fields = initial.copy()
        r = rhs - operator(fields)
        shadow = r.copy()
        rho = np.ones(len(rhs), dtype=np.complex64)
        alpha, omega = rho.copy(), rho.copy()
        p, v = np.zeros_like(r), np.zeros_like(r)
        rhs_gate = tol * norm_rhs

        def divide(num, denominator):
            return np.divide(num, denominator, out=np.zeros_like(num), where=abs(denominator) > 1e-30)

        pending = self._norms(r) > rhs_gate
        for _ in range(35):
            if not pending.any():
                break
            self.ledger["bicg_iterations"] += 1
            new_rho = self._inner(shadow, r)
            beta = divide(new_rho, rho) * divide(alpha, omega)
            p = r + self._scale(beta) * (p - self._scale(omega) * v)
            step_p = p / diag
            v = operator(step_p)
            alpha = divide(new_rho, self._inner(shadow, v))
            fields += self._scale(np.where(pending, alpha, 0)) * step_p
            s = r - self._scale(alpha) * v
            pending &= self._norms(s) > rhs_gate
            if not pending.any():
                break
            step_s = s / diag
            t = operator(step_s)
            omega = divide(self._inner(t, s), self._inner(t, t))
            fields += self._scale(np.where(pending, omega, 0)) * step_s
            r = s - self._scale(omega) * t
            r[~pending] = 0
            pending &= self._norms(r) > rhs_gate
            rho = new_rho

        errors = self._norms(operator(fields) - rhs) / norm_rhs
        bad = np.flatnonzero(~np.isfinite(errors) | (errors > 2e-6))
        if len(bad):
            self.ledger["gmres_rhs"] += len(bad)
            guess = fields[bad].copy()
            guess[~np.isfinite(errors[bad])] = (rhs[bad] / diag)[~np.isfinite(errors[bad])]
            fields[bad] = self._gmres_batch(operator, diag, rhs[bad], guess, norm_rhs[bad])
            errors = self._norms(operator(fields) - rhs) / norm_rhs
            bad = np.flatnonzero(~np.isfinite(errors) | (errors > 2e-6))
        if len(bad):
            self.ledger["serial_gmres_rhs"] += len(bad)
            size = rhs[0].size
            field_shape = (1,) + rhs.shape[1:]
            operator_flat = LinearOperator(
                (size, size), matvec=lambda z: operator(z.reshape(field_shape)).ravel(),
                dtype=np.complex64,
            )
            diagonal_flat = np.broadcast_to(diag, field_shape).ravel()
            preconditioner = LinearOperator(
                (size, size), matvec=lambda z: z / diagonal_flat, dtype=np.complex64,
            )
            for column in bad:
                seed = fields[column].ravel() if np.isfinite(errors[column]) else None
                solution, _ = gmres(
                    operator_flat, rhs[column].ravel(), x0=seed, M=preconditioner,
                    restart=30, maxiter=12, rtol=5e-7, atol=0,
                )
                fields[column] = solution.reshape(field_shape[1:])
            errors = self._norms(operator(fields) - rhs) / norm_rhs
        self.ledger["linear_residual_audits"] += 1
        if not np.isfinite(errors).all() or errors.max() > 3e-6:
            raise ArithmeticError(f"Original VIE residual did not reach tolerance: {errors.max():.3g}")
        return fields, errors

    def _field_solutions(self, x, source, initial, *, matched=False):
        started = perf_counter()
        chi = (self.alpha * x).reshape((1, 1) + self.shape).astype(np.complex64)
        columns = len(source)
        fields = np.zeros_like(source)
        residuals = np.empty(columns)
        self.ledger["forward_solve_rhs"] += columns
        crop, kernel = self._crop(x)

        def make_apply(crop_region, spectrum):
            if not matched:
                return lambda polarization: self._apply_green(polarization, kernel=spectrum)
            dipole = np.ascontiguousarray(self._B[crop_region][:16].reshape(16, -1))
            matched_basis = np.ascontiguousarray(
                self._matched_basis[crop_region].reshape(16, -1).astype(np.complex64)
            )
            factor = np.complex64(self.port_factor)

            def apply(polarization):
                free = self._apply_green(polarization, kernel=spectrum)
                feed = polarization.reshape(len(polarization), -1) @ dipole.T
                reaction = (feed @ matched_basis).reshape(polarization.shape)
                return free - factor * reaction

            return apply

        batch = self.batch
        if kernel is not None:
            batch = min(columns, max(2, 290000 // int(np.prod(kernel.shape[1:]))))
        apply_crop = make_apply(crop, kernel)
        for start_rhs in range(0, columns, batch):
            section = slice(start_rhs, start_rhs + batch)
            indices = (section,) + crop[1:]
            seed = None if initial is None else initial[indices]
            fields[indices], residuals[section] = self._solve_batch(
                chi[crop], source[indices], seed, apply_crop
            )
        if kernel is not None:
            # The sparse restriction is exact. Reconstruct exterior E from
            # the full-grid operator before reporting the original residual.
            apply_original = make_apply(np.s_[:, :, :, :, :], None)
            for start_rhs in range(0, columns, self.batch):
                section = slice(start_rhs, start_rhs + self.batch)
                indices = (section,) + crop[1:]
                reconstructed = source[section] + apply_original(chi * fields[section])
                inside = (slice(None),) + crop[1:]
                delta = fields[indices] - reconstructed[inside]
                residuals[section] = self._norms(delta) / self._norms(source[section])
                reconstructed[inside] = fields[indices]
                fields[section] = reconstructed
        if not np.isfinite(residuals).all() or residuals.max() > 3e-6:
            raise ArithmeticError(f"Original full-grid residual: {residuals.max():.3g}")
        self.ledger["original_audit_calls"] += 1
        self.ledger["original_audit_rhs"] += columns
        self.ledger["solve_wall_s"] += perf_counter() - started
        return fields, residuals

    def _terminal(self, Z, dZ):
        training = slice(0, 16)
        matched = np.eye(16) + Z[training, training]
        right = np.linalg.solve(matched, np.eye(16))
        S = np.zeros_like(Z)
        S[training, training] = np.eye(16) - 2 * right
        if self.held:
            S[16:, training] = Z[16:, training] @ right
        if dZ is None:
            return S, None
        dS = np.zeros_like(dZ)
        common_right = np.einsum("rsv,st->rtv", dZ[training, training], right, optimize=True)
        dS[training, training] = 2 * np.einsum("rs,stv->rtv", right, common_right, optimize=True)
        if self.held:
            held_right = np.einsum("rsv,st->rtv", dZ[16:, training], right, optimize=True)
            dS[16:, training] = held_right - np.einsum(
                "rs,stv->rtv", S[16:, training], common_right, optimize=True
            )
        return S, dS

    def evaluate(self, x, jac=False, *, selected=None, cache=None):
        """Return terminal outputs, optional real-material tangent, field cache, and residual.

        The first 16 modes are matched power-wave ports with unit reference
        impedance. H1 rows, if requested, are open-circuit probe voltages / 2
        from the 16 driven modes. The last two columns have no incident wave
        under this convention. Selected drives keep all 16 loading
        conditions, producing the specified S columns and selected square
        tangent block. Remaining entries are zero in selected evaluations.
        A same-fixture cache can seed a solve at another x.
        """
        start = perf_counter()
        x = np.asarray(x)
        if np.iscomplexobj(x) or x.size != self.voxels or not np.isfinite(x).all():
            raise ValueError(f"Expected {self.voxels} finite real contrast values")
        x = np.asarray(x, dtype=float).reshape(-1)
        self.ledger["evaluate_calls"] += 1
        if jac:
            self.ledger["jacobian_calls"] += 1
        if selected is not None:
            indices = tuple(selected)
            if not indices or len(set(indices)) != len(indices) or any(
                int(i) != i or i < 0 or i >= 16 for i in indices
            ):
                raise ValueError("Selected training drives must be distinct indices in [0, 15]")
            return self._evaluate_selected(x, jac, tuple(map(int, indices)), cache, start)
        initial = None
        same = False
        if cache is not None and cache.get("fixture") is self and "selected" not in cache:
            initial = cache["fields"]
            same = np.array_equal(x, cache["x"])
        if same:
            fields, residuals, Z = initial, cache["residuals"], cache["impedance"]
            self.ledger["same_state_cache_hits"] += 1
        elif not np.any(x):
            fields, residuals, Z = self._B, np.zeros(self.ports), self._Z0
            self.ledger["vacuum_evaluations"] += 1
        else:
            fields, residuals = self._field_solutions(x, self._B, initial)
            polarization = (self.alpha * x * fields.reshape(self.ports, 3, -1))
            reaction = self._B128_t @ polarization.reshape(self.ports, -1).T
            Z = self._Z0 + self.port_factor * reaction
        self.last_impedance = Z
        residual = float(residuals.max())
        self.last_audit = {
            "max_original_residual": residual,
            "per_rhs_original_residuals": residuals.tolist(),
            "impedance_reciprocity": float(np.linalg.norm(Z - Z.T) / np.linalg.norm(Z)),
            "main_min_hermitian_z": float(np.linalg.eigvalsh((Z[:16, :16] + Z[:16, :16].conj().T) / 2)[0]),
        }
        new_cache = {"fixture": self, "x": x.copy(), "fields": fields, "residuals": residuals, "impedance": Z}
        dZ = None
        if jac:
            field = fields.reshape(self.ports, 3, self.voxels).astype(np.complex128)
            dZ = (self.port_factor * self.alpha) * np.einsum(
                "rcv,scv->rsv", field, field, optimize=True
            )
        S, dS = self._terminal(Z, dZ)
        self.last_audit["main_spectral_norm_s"] = float(np.linalg.norm(S[:16, :16], ord=2))
        self.ledger["evaluate_wall_s"] += perf_counter() - start
        return S, dS, new_cache, residual

    def _evaluate_selected(self, x, jac, ports, cache, start):
        columns = np.array(ports)
        initial = None
        same = False
        if cache is not None and cache.get("fixture") is self and cache.get("selected") == ports:
            initial = cache["fields"]
            same = np.array_equal(x, cache["x"])
        B_matched = self._matched_basis[columns].astype(np.complex64)
        self.ledger["selected_evaluations"] += 1
        if same:
            fields, residuals = initial, cache["residuals"]
            self.ledger["same_state_cache_hits"] += 1
        elif not np.any(x):
            fields, residuals = B_matched, np.zeros(len(ports))
            self.ledger["vacuum_evaluations"] += 1
        else:
            fields, residuals = self._field_solutions(x, B_matched, initial, matched=True)
        polarization = self.alpha * x * fields.reshape(len(ports), 3, self.voxels)
        reaction = self._B128_t @ polarization.reshape(len(ports), -1).T
        drive = np.eye(16)[:, columns]
        half_current = self._P @ (drive - self.port_factor * reaction[:16])
        S = np.zeros((self.ports, self.ports), dtype=complex)
        S[:16, columns] = drive - 2 * half_current
        if self.held:
            S[16:, columns] = self._Z0[16:, :16] @ half_current + self.port_factor * reaction[16:]
        terminal_error = np.linalg.norm(
            (np.eye(16) + self._Z0[:16, :16]) @ half_current
            + self.port_factor * reaction[:16] - drive, axis=0
        )
        residual = float(np.max(np.maximum(residuals, terminal_error)))
        square = S[np.ix_(columns, columns)]
        self.last_audit = {
            "max_original_residual": residual,
            "per_rhs_original_residuals": residuals.tolist(),
            "max_terminal_residual": float(terminal_error.max()),
            "selected_reciprocity": float(np.linalg.norm(square - square.T) / np.linalg.norm(square)),
            "selected": list(ports),
        }
        new_cache = {"fixture": self, "selected": ports, "x": x.copy(), "fields": fields, "residuals": residuals}
        dS = None
        if jac:
            dS = np.zeros(S.shape + (self.voxels,), dtype=complex)
            field = fields.reshape(len(ports), 3, self.voxels).astype(np.complex128)
            dS[np.ix_(columns, columns)] = 2 * self.port_factor * self.alpha * np.einsum(
                "rcv,scv->rsv", field, field, optimize=True
            )
        self.ledger["evaluate_wall_s"] += perf_counter() - start
        return S, dS, new_cache, residual
