"""Original scalar-TM disk-pulse VIE and qualified frozen-background solves.

Flat cells use C order on (y, x), source columns use the last axis, and
geometry arrays use physical (x, y) coordinates. The Green transform is
zero-padded linear convolution. A shifted sparse Helmholtz factor affects
Krylov directions only, while qualification uses the supplied original VIE.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from time import perf_counter, process_time
from typing import Callable

import numpy as np
from scipy import fft, sparse
from scipy.sparse.linalg import LinearOperator, gcrotmk, gmres, splu
from scipy.special import hankel1, jv


def disk_kernel(distance, k, radius):
    """Outgoing equal-area disk pulse, with the integrated diagonal at r=0."""
    distance = np.asarray(distance, dtype=float)
    argument = k * radius
    zero = distance == 0
    values = .5j * np.pi * argument * jv(1, argument) * hankel1(
        0, k * np.where(zero, 1., distance))
    diagonal = .5j * np.pi * argument * hankel1(1, argument) - 1.
    return np.where(zero, diagonal, values)


def _column_block(value, n):
    a = np.asarray(value, dtype=np.complex128)
    if a.ndim not in (1, 2) or a.shape[0] != n:
        raise ValueError(f'Expected one vector or a column batch with {n} rows')
    return (a[:, None] if a.ndim == 1 else a), a.ndim == 1


class GreenFFT:
    """Exact Toeplitz disk-pulse action, for a physical or explicitly lossy k."""

    def __init__(self, shape, width, k, radius=None, counts=None, workers=1):
        if np.ndim(shape) == 0:
            shape = (shape, shape)
        self.shape = tuple(map(int, shape))
        if len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError('Expected a positive (ny, nx) grid')
        self.n = int(np.prod(self.shape))
        self.extent = tuple(np.broadcast_to(np.asarray(width, dtype=float), (2,)))
        if not all(np.isfinite(v) and v > 0 for v in self.extent):
            raise ValueError('Physical grid extent must be positive')
        self.hy, self.hx = (length / side for length, side in zip(self.extent, self.shape))
        self.width = self.extent[1]
        self.k = complex(k)
        self.k0 = self.k.real
        if not np.isfinite(self.k) or self.k.real <= 0 or self.k.imag < 0:
            raise ValueError('Expected outgoing wavenumber with k.real > 0 and k.imag >= 0')
        self.radius = float(radius if radius is not None else np.sqrt(self.hx * self.hy / np.pi))
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError('Disk radius must be positive')
        self.counts = Counter() if counts is None else counts
        self.workers = int(workers)
        self.pad = tuple(fft.next_fast_len(2 * side - 1) for side in self.shape)
        iy, ix = (np.arange(1 - s, s) for s in self.shape)
        distances = np.hypot(self.hy * iy[:, None], self.hx * ix)
        lags = disk_kernel(distances, self.k, self.radius)
        embedded = np.zeros(self.pad, dtype=np.complex128)
        embedded[np.ix_(iy % self.pad[0], ix % self.pad[1])] = lags
        self.spectrum = fft.fft2(embedded, workers=self.workers)
        self.spectrum_adjoint = self.spectrum.conj()
        self.diagonal = complex(lags[self.shape[0] - 1, self.shape[1] - 1])
        self.counts['Green_kernel_FFT_setup'] += 1
        self.counts['Green_nonperiodic_lags_generated'] += lags.size

    @property
    def is_lossless(self):
        return self.k.imag == 0

    def with_attenuation(self, alpha):
        """A distinct outgoing Green at k0+i*alpha, in inverse length units."""
        alpha = float(alpha)
        if alpha == self.k.imag:
            return self
        return GreenFFT(self.shape, self.extent, self.k0 + 1j * alpha,
                        self.radius, self.counts, self.workers)

    def apply(self, value, *, adjoint=False):
        z, vector = _column_block(value, self.n)
        nrhs = z.shape[1]
        if nrhs == 0:
            return z.copy()
        work = fft.fft2(z.T.reshape((nrhs,) + self.shape), s=self.pad, workers=self.workers)
        work *= self.spectrum_adjoint if adjoint else self.spectrum
        grid = fft.ifft2(work, overwrite_x=True, workers=self.workers)
        out = grid[:, :self.shape[0], :self.shape[1]].reshape(nrhs, self.n).T
        self.counts['Green_adjoint_calls' if adjoint else 'Green_forward_calls'] += 1
        self.counts['Green_FFT_2D_transforms'] += nrhs
        self.counts['Green_IFFT_2D_transforms'] += nrhs
        return out[:, 0] if vector else out

    def adjoint(self, value):
        return self.apply(value, adjoint=True)

    def transpose(self, value):
        return self.apply(value)

    def local_matrix(self, row_ids, column_ids=None):
        """Exact direct disk interactions for a bounded window or verification."""
        rows = np.asarray(row_ids, dtype=int)
        cols = rows if column_ids is None else np.asarray(column_ids, dtype=int)
        if (rows.ndim != 1 or cols.ndim != 1 or
                np.any((rows < 0) | (rows >= self.n)) or np.any((cols < 0) | (cols >= self.n))):
            raise ValueError('Voxel index outside the physical grid')
        row_y, row_x = np.divmod(rows, self.shape[1])
        col_y, col_x = np.divmod(cols, self.shape[1])
        rr = np.hypot(self.hy * (row_y[:, None] - col_y), self.hx * (row_x[:, None] - col_x))
        self.counts['Green_direct_entries'] += rr.size
        return disk_kernel(rr, self.k, self.radius)


class SparseHelmholtz:
    """Fourth-order axial, shifted Helmholtz right preconditioner for I-XG."""

    def __init__(self, green, material, order=4):
        if order not in (2, 4):
            raise ValueError('Helmholtz stencil order must be 2 or 4')
        start_wall, start_cpu = perf_counter(), process_time()
        self.counts = green.counts

        def laplacian_1d(n, step):
            if n == 1:
                return sparse.csc_matrix((1, 1))
            diag = np.full(n, -2.)
            diag[[0, -1]] = -1.
            edge = np.ones(n - 1)
            d2 = sparse.diags((edge, diag, edge), (-1, 0, 1), format='csc') / step**2
            return d2 if order == 2 else d2 - (step**2 / 12.) * (d2 @ d2)

        ny, nx = green.shape
        laplace = sparse.kronsum(laplacian_1d(nx, green.hx),
                                 laplacian_1d(ny, green.hy), format='csc')
        k = green.k0
        alpha = 1. / max(green.extent)
        impedance = np.zeros(green.shape)
        impedance[0, :] += k / green.hy
        impedance[-1, :] += k / green.hy
        impedance[:, 0] += k / green.hx
        impedance[:, -1] += k / green.hx
        addition = (k + 1j * alpha)**2 + 1j * impedance.ravel()
        self.background = (laplace + sparse.diags(addition, format='csc')).tocsc()
        self.background_h = self.background.getH().tocsr()
        ka = k * green.radius
        cell_factor = (np.pi * green.radius**2 / (green.hx * green.hy)) * (2. * jv(1, ka) / ka)
        perturbation = cell_factor * k**2 * material
        perturbed = self.background + sparse.diags(perturbation, format='csc')
        self.counts['helmholtz_factor_attempts'] += 1
        try:
            self.factor = splu(perturbed.tocsc())
        except RuntimeError:
            self.counts['helmholtz_factor_failures'] += 1
            raise
        self.counts['helmholtz_sparse_LU'] += 1
        self.counts[f'helmholtz_order_{order}_LU'] += 1
        self.counts['helmholtz_sparse_LU_nonzeros'] += self.factor.L.nnz + self.factor.U.nnz
        self.wall_s, self.cpu_s = perf_counter() - start_wall, process_time() - start_cpu

    def apply(self, value, *, adjoint=False, transpose=False):
        if adjoint and transpose:
            raise ValueError('Specify either Hermitian adjoint or transpose')
        z = np.asarray(value, dtype=np.complex128)
        self.counts['helmholtz_sparse_LU_RHS'] += 1 if z.ndim == 1 else z.shape[1]
        if adjoint:
            return self.factor.solve(self.background_h @ z, trans='H')
        if transpose:
            return self.factor.solve(self.background @ z, trans='T')
        return self.background @ self.factor.solve(z)


@dataclass(frozen=True)
class LinearResult:
    solution: np.ndarray
    per_source_relative_residual: np.ndarray
    per_source_iterations: np.ndarray
    per_source_batch_iterations: np.ndarray
    per_source_matvecs: np.ndarray
    per_source_info: np.ndarray
    per_source_completed: np.ndarray
    qualified: bool
    rtol: float
    wall_s: float
    cpu_s: float
    counts: dict
    method: str
    operator: str
    model_k: complex
    stop_reason: str
    iteration_semantics: str

    @property
    def converged(self):
        return self.qualified

    @property
    def max_relative_residual(self):
        return float(np.max(self.per_source_relative_residual, initial=0.))

    def receipt(self):
        finite = np.isfinite(self.per_source_relative_residual)
        return dict(qualified=self.qualified, rtol=self.rtol, wall_s=self.wall_s, cpu_s=self.cpu_s,
                    counts=self.counts, method=self.method, operator=self.operator,
                    stop_reason=self.stop_reason, per_source_completed=self.per_source_completed.tolist(),
                    k_real=self.model_k.real, k_imag=self.model_k.imag,
                    max_relative_residual=self.max_relative_residual if finite.all() else None,
                    per_source_relative_residual=[float(x) if ok else None for x, ok in
                                                  zip(self.per_source_relative_residual, finite)],
                    per_source_iterations=self.per_source_iterations.tolist(),
                    per_source_batch_iterations=self.per_source_batch_iterations.tolist(),
                    per_source_matvecs=self.per_source_matvecs.tolist(), iteration_semantics=self.iteration_semantics,
                    per_source_info=self.per_source_info.tolist())


@dataclass(frozen=True)
class ForwardResult:
    current: np.ndarray
    total_field: np.ndarray
    prediction: np.ndarray | None
    solve: LinearResult


class UnqualifiedSolve(RuntimeError):
    """An exact background response was requested and failed its original residual gate."""

    def __init__(self, result):
        self.result = result
        super().__init__(f'{result.operator} {result.stop_reason}: '
                         f'original residual {result.max_relative_residual:.3g}, tolerance {result.rtol:g}')


class _DeadlineReached(Exception):
    pass


def _column_inner(left, right):
    return np.einsum('ij,ij->j', left.conj(), right)


def _safe_ratio(numerator, denominator):
    valid = np.isfinite(denominator) & (abs(denominator) > np.finfo(float).tiny)
    with np.errstate(invalid='ignore', over='ignore'):
        value = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=valid)
    return value, valid & np.isfinite(value)


def _bicgstab_batch(b, x, op, precondition, tolerances, maxiter, iterations):
    """Independent BiCGSTAB recurrences, sharing only batched operator actions."""
    r = b - op(x, np.arange(b.shape[1])) if np.any(x) else b.copy()
    shadow = r.copy()
    p, v = np.zeros_like(r), np.zeros_like(r)
    nrhs = b.shape[1]
    alpha, omega, old_rho = (np.ones(nrhs, dtype=np.complex128) for _ in range(3))
    initial_norm = np.linalg.norm(r, axis=0)
    active = initial_norm > tolerances

    def keep(ids, accepted):
        active[ids[~accepted]] = False
        return ids[accepted]

    for iteration in range(maxiter):
        ids = np.flatnonzero(active)
        if len(ids) == 0:
            break
        iterations[ids] += 1
        rho = _column_inner(shadow[:, ids], r[:, ids])
        nz = np.isfinite(rho) & (abs(rho) > np.finfo(float).tiny)
        ids, rho = keep(ids, nz), rho[nz]
        if len(ids) == 0:
            break
        if iteration:
            beta, valid = _safe_ratio(rho * alpha[ids], old_rho[ids] * omega[ids])
            ids, rho, beta = keep(ids, valid), rho[valid], beta[valid]
            if len(ids) == 0:
                break
            p[:, ids] = r[:, ids] + beta * (p[:, ids] - omega[ids] * v[:, ids])
        else:
            p[:, ids] = r[:, ids]
        old_rho[ids] = rho
        z = precondition(p[:, ids])
        v[:, ids] = op(z, ids)
        updates, valid = _safe_ratio(rho, _column_inner(shadow[:, ids], v[:, ids]))
        ids, z = keep(ids, valid), z[:, valid]
        if not len(ids):
            continue
        alpha[ids] = updates[valid]
        step = alpha[ids] * z
        keep_finite = np.all(np.isfinite(step), axis=0)
        ids, step = keep(ids, keep_finite), step[:, keep_finite]
        x[:, ids] += step
        s = r[:, ids] - alpha[ids] * v[:, ids]
        need = np.linalg.norm(s, axis=0) > tolerances[ids]
        ids, s = keep(ids, need), s[:, need]
        if not len(ids):
            continue
        z = precondition(s)
        t = op(z, ids)
        updates, valid = _safe_ratio(_column_inner(t, s), _column_inner(t, t))
        valid &= abs(updates) > np.finfo(float).tiny
        ids, z, s, t = keep(ids, valid), z[:, valid], s[:, valid], t[:, valid]
        omega[ids] = updates[valid]
        step = omega[ids] * z
        finite = np.all(np.isfinite(step), axis=0)
        ids, step, s, t = keep(ids, finite), step[:, finite], s[:, finite], t[:, finite]
        x[:, ids] += step
        r[:, ids] = s - omega[ids] * t
        keep(ids, np.linalg.norm(r[:, ids], axis=0) > tolerances[ids])
    return x, initial_norm


class BackgroundSolver:
    """Sequential source Krylov solves sharing an optional sparse Helmholtz factor."""

    def __init__(self, green, material, *, rtol=1e-8, restart=64,
                 max_restarts=8, preconditioner='helmholtz', order=4,
                 backend='gmres', recycle_m=24, recycle_k=8, recycle_maxiter=20,
                 batch_rhs=8, batch_maxiter=10, batch_preconditioner='helmholtz',
                 check_budget: Callable[[], None] | None = None):
        start_wall, start_cpu = perf_counter(), process_time()
        before = dict(green.counts)
        original = np.asarray(material)
        if np.iscomplexobj(original) and np.any(original.imag != 0.):
            raise ValueError('Track B material contrast must be real')
        self.material = np.asarray(original.real, dtype=float).reshape(-1).copy()
        if (self.material.shape != (green.n,) or not np.all(np.isfinite(self.material))
                or np.any(self.material < 0)):
            raise ValueError('Expected full finite nonnegative material on the physical grid')
        if not np.isfinite(rtol) or rtol <= 0 or restart <= 0 or max_restarts <= 0:
            raise ValueError('Invalid residual or Krylov budget')
        if preconditioner not in ('helmholtz', 'identity'):
            raise ValueError('Specify helmholtz or identity preconditioner')
        if backend not in ('gmres', 'gcrotmk', 'batch_bicgstab') or min(recycle_m, recycle_k, recycle_maxiter) < 1:
            raise ValueError('Invalid Krylov backend or recycle budget')
        if min(batch_rhs, batch_maxiter) < 1 or batch_preconditioner not in ('helmholtz', 'jacobi', 'identity'):
            raise ValueError('Invalid batched BiCGSTAB configuration')
        self.material.setflags(write=False)
        self.zero = not np.any(self.material)
        self.green, self.counts = green, green.counts
        self.rtol = float(rtol)
        self.restart = min(int(restart), green.n)
        self.max_restarts = int(max_restarts)
        self.backend = backend
        self.recycle_m = min(int(recycle_m), green.n)
        self.recycle_k = min(int(recycle_k), green.n)
        self.recycle_maxiter = int(recycle_maxiter)
        self.batch_rhs, self.batch_maxiter = int(batch_rhs), int(batch_maxiter)
        self.batch_preconditioner = batch_preconditioner
        self._recycling = {}
        self.check_budget = check_budget
        self.preconditioner = None
        self.preconditioner_requested = preconditioner
        self.preconditioner_failure = None
        if preconditioner == 'helmholtz' and not self.zero:
            self._check()
            try:
                self.preconditioner = SparseHelmholtz(green, self.material, order=order)
            except RuntimeError as failure:
                self.preconditioner_failure = str(failure)
        self.setup = dict(wall_s=perf_counter() - start_wall, cpu_s=process_time() - start_cpu,
                          counts=self._count_delta(before), preconditioner_requested=preconditioner,
                          preconditioner_factorized=self.preconditioner is not None,
                          preconditioner_failure=self.preconditioner_failure, backend=backend,
                          recycling=dict(m=self.recycle_m, k=self.recycle_k, maxiter=self.recycle_maxiter)
                          if backend == 'gcrotmk' else None,
                          batch=dict(rhs=self.batch_rhs, maxiter=self.batch_maxiter,
                                     preconditioner=self.batch_preconditioner) if backend == 'batch_bicgstab' else None)

    def _count_delta(self, before):
        return {key: value - before.get(key, 0) for key, value in self.counts.items()
                if value != before.get(key, 0)}

    def _check(self, deadline=None):
        if deadline is not None and perf_counter() >= deadline:
            raise _DeadlineReached()
        if self.check_budget is not None:
            self.check_budget()

    def apply(self, value, *, adjoint=False, transpose=False):
        """Apply A=I-XG, A*=I-G*X, or reciprocal A^T=I-GX."""
        if adjoint and transpose:
            raise ValueError('Specify either Hermitian adjoint or transpose')
        z, vector = _column_block(value, self.green.n)
        rows = self.material[:, None]
        if self.zero:
            answer = z.copy()
        elif adjoint or transpose:
            answer = z - self.green.apply(rows * z, adjoint=adjoint)
        else:
            answer = z - rows * self.green.apply(z)
        return answer[:, 0] if vector else answer

    def solve(self, rhs, *, adjoint=False, transpose=False, initial=None, rtol=None, deadline=None):
        """Solve with a reusable right preconditioner and a post-solve original residual."""
        if adjoint and transpose:
            raise ValueError('Specify either Hermitian adjoint or transpose')
        b, vector = _column_block(rhs, self.green.n)
        if not np.all(np.isfinite(b)):
            raise ValueError('Right-hand side must be finite')
        initial_block = None if initial is None else _column_block(initial, self.green.n)[0]
        if initial_block is not None and (initial_block.shape != b.shape
                                          or not np.all(np.isfinite(initial_block))):
            raise ValueError('Initial field must be finite and match RHS shape')
        tolerance = self.rtol if rtol is None else float(rtol)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('Original residual tolerance must be positive')
        wall0, cpu0, before = perf_counter(), process_time(), dict(self.counts)
        if deadline is not None and np.isnan(float(deadline)):
            raise ValueError('Invalid absolute perf_counter deadline')
        nrhs = b.shape[1]
        operator = 'A*' if adjoint else ('A^T' if transpose else 'A')
        recycling = self.backend == 'gcrotmk'
        batched = self.backend == 'batch_bicgstab'
        iteration_semantics = 'GCROT outer callbacks' if recycling else 'GMRES inner callbacks'
        per_iterations = np.zeros(nrhs, dtype=int)
        per_batch_iterations = np.zeros(nrhs, dtype=int)
        per_matvecs = np.zeros(nrhs, dtype=int)
        per_info = np.full(nrhs, -1, dtype=int)
        per_relative = np.full(nrhs, np.inf)
        per_completed = np.zeros(nrhs, dtype=bool)
        x = np.zeros(b.shape, dtype=np.complex128, order='F')
        norm_b = np.linalg.norm(b, axis=0)
        active = np.flatnonzero(norm_b > 0)
        per_relative[norm_b == 0] = 0.
        per_completed[norm_b == 0] = True
        per_info[norm_b == 0] = 0
        self.counts['physical_linear_RHS_requested'] += nrhs
        self.counts['physical_zero_RHS'] += nrhs - len(active)
        timed_out = False

        if self.zero or not len(active):
            x[...] = b
            per_relative.fill(0.)
            per_completed.fill(True)
            per_info.fill(0)
            method = 'exact_zero_material' if self.zero else 'exact_zero_rhs'
        else:
            krylov = 'GCROTmk' if recycling else 'GMRES'
            method = ('helmholtz_right_' if self.preconditioner is not None else 'identity_') + krylov
            if batched:
                method = 'batch_BiCGSTAB_then_' + method

            def op(value):
                self._check(deadline)
                return self.apply(value, adjoint=adjoint, transpose=transpose)

            def right(value):
                if self.preconditioner is None:
                    return value
                return self.preconditioner.apply(value, adjoint=adjoint, transpose=transpose)

            def matvec(value):
                self._check(deadline)
                result = op(right(value))
                per_matvecs[source] += 1
                self.counts['physical_Krylov_matvec_RHS'] += 1
                return result

            linear = LinearOperator((self.green.n, self.green.n), matvec=matvec, dtype=np.complex128)
            try:
                if batched:
                    if initial_block is not None:
                        x[:, active] = initial_block[:, active]
                    greens_diagonal = self.green.diagonal.conjugate() if adjoint else self.green.diagonal
                    jacobi = 1. - self.material * greens_diagonal
                    if self.batch_preconditioner == 'helmholtz':
                        batch_right = right
                    elif self.batch_preconditioner == 'jacobi':
                        batch_right = lambda value: value / jacobi[:, None]
                    else:
                        batch_right = lambda value: value
                    for start in range(0, len(active), self.batch_rhs):
                        self._check(deadline)
                        columns = active[start:start + self.batch_rhs]
                        batch_steps = np.zeros(len(columns), dtype=int)

                        def batch_action(value, subset):
                            result = op(value)
                            per_matvecs[columns[subset]] += 1
                            self.counts['physical_Krylov_matvec_RHS'] += len(subset)
                            self.counts['physical_batch_BiCGSTAB_matvec_RHS'] += len(subset)
                            return result

                        self.counts['physical_batch_BiCGSTAB_RHS'] += len(columns)
                        try:
                            estimate, initial_norm = _bicgstab_batch(
                                b[:, columns], x[:, columns].copy(), batch_action, batch_right,
                                .8 * tolerance * norm_b[columns], self.batch_maxiter, batch_steps)
                        finally:
                            per_batch_iterations[columns] = batch_steps
                            self.counts['physical_batch_BiCGSTAB_iterations'] += int(batch_steps.sum())
                        residual = np.linalg.norm(op(estimate) - b[:, columns], axis=0) / norm_b[columns]
                        self.counts['physical_residual_RHS'] += len(columns)
                        self._check(deadline)
                        finite_guess = np.all(np.isfinite(estimate), axis=0)
                        accepted = finite_guess & (residual <= tolerance)
                        improved = finite_guess & (residual * norm_b[columns] <= initial_norm)
                        useful = accepted | improved
                        x[:, columns[useful]] = estimate[:, useful]
                        self.counts['physical_batch_BiCGSTAB_warm_rejections'] += int(np.count_nonzero(~useful))
                        passed = columns[accepted]
                        self.counts['physical_batch_BiCGSTAB_qualified_RHS'] += len(passed)
                        per_relative[passed], per_info[passed], per_completed[passed] = residual[accepted], 0, True
                active = active[~per_completed[active]]
                for source in active:
                    self._check(deadline)
                    source_rhs = b[:, source]
                    if batched or initial_block is not None:
                        if not batched:
                            x[:, source] = initial_block[:, source]
                        source_rhs = source_rhs - op(x[:, source])

                    def iteration(_):
                        per_iterations[source] += 1
                        self.counts['physical_GCROT_outer' if recycling else 'physical_GMRES_iterations'] += 1

                    atol = .8 * tolerance * norm_b[source]
                    if recycling:
                        # LAPACK may transform U in place. Keep the previously
                        # audited bank valid if a later source hits its deadline.
                        prior_bank = self._recycling.get(operator, ())
                        bank = [(c, u.copy()) for c, u in prior_bank]
                        self.counts['physical_GCROT_RHS'] += 1
                        self.counts['physical_GCROT_recycled_vectors'] += len(bank)
                        correction, info = gcrotmk(linear, source_rhs, rtol=0., atol=atol, m=self.recycle_m,
                                                   k=self.recycle_k, maxiter=self.recycle_maxiter,
                                                   CU=bank, callback=iteration)
                    else:
                        self.counts['physical_GMRES_RHS'] += 1
                        correction, info = gmres(linear, source_rhs, rtol=0., atol=atol,
                                                 restart=self.restart, maxiter=self.max_restarts,
                                                 callback=iteration, callback_type='pr_norm')
                    x[:, source] += right(correction)
                    per_info[source] = info
                    audited = op(x[:, source]) - b[:, source]
                    self.counts['physical_residual_RHS'] += 1
                    self._check(deadline)
                    per_relative[source] = np.linalg.norm(audited) / norm_b[source]
                    per_completed[source] = True
                    if recycling and per_relative[source] <= tolerance:
                        self._recycling[operator] = bank
            except _DeadlineReached:
                timed_out = True
        qualified = bool(per_completed.all() and np.all(np.isfinite(x)) and np.all(per_relative <= tolerance))
        reason = 'deadline' if timed_out else ('completed' if qualified else 'original_residual')
        self.counts['physical_linear_qualified_RHS'] += int(np.count_nonzero(per_relative <= tolerance))
        return LinearResult(x[:, 0] if vector else x, per_relative, per_iterations, per_batch_iterations, per_matvecs,
                            per_info, per_completed,
                            qualified, tolerance, perf_counter() - wall0, process_time() - cpu0,
                            self._count_delta(before), method, operator, self.green.k, reason, iteration_semantics)

    def forward(self, b, s=None, *, mask=None, initial=None, require_qualified=True, deadline=None):
        """Solve J=X(B+GJ), return J, E, and optional training prediction."""
        incident, vector = _column_block(b, self.green.n)
        rhs = self.material[:, None] * incident
        state = self.solve(rhs, initial=initial, deadline=deadline)
        if require_qualified and not state.qualified:
            raise UnqualifiedSolve(state)
        j = state.solution
        field = incident.copy() if self.zero else incident + self.green.apply(j)
        data = None if s is None else np.asarray(s, dtype=np.complex128) @ j
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if data is None or mask.shape != data.shape:
                raise ValueError('Training mask must match predicted data')
            data = np.where(mask, data, 0.)
        return ForwardResult(j[:, 0] if vector else j, field[:, 0] if vector else field,
                             data[:, 0] if vector and data is not None else data, state)

    def effective_incident(self, b, *, deadline=None):
        """Full E_b for one set of incident sources, with a qualified solve receipt."""
        field = self.forward(b, deadline=deadline)
        return field.total_field, field.solve

    def effective_receivers(self, s, *, deadline=None):
        """Full S_b=S A_b^-1, via one reciprocal solve per receiver row."""
        s = np.asarray(s, dtype=np.complex128)
        if s.ndim != 2 or s.shape[1] != self.green.n:
            raise ValueError('Expected receiver-by-voxel matrix')
        result = self.solve(s.T, transpose=True, deadline=deadline)
        if not result.qualified:
            raise UnqualifiedSolve(result)
        return result.solution.T, result

    def window(self, indices):
        return EffectiveWindow(self, indices)

    def effective_window(self, indices, b, s=None, *, deadline=None):
        """Convenience for a bounded window; cache E_b and S_b across multiple windows."""
        window = self.window(indices)
        field, field_receipt = self.effective_incident(b, deadline=deadline)
        row = ports_receipt = None
        if s is not None:
            ports, ports_receipt = self.effective_receivers(s, deadline=deadline)
            row = ports[:, window.indices]
        return EffectiveBackground(field[window.indices], window, row, field_receipt, ports_receipt)


class EffectiveWindow:
    """Implicit H_b=R G A_b^-1 R^T on a declared window."""

    def __init__(self, background, indices):
        self.background = background
        self.indices = np.asarray(indices, dtype=int).copy()
        if (self.indices.ndim != 1 or not len(self.indices)
                or len(np.unique(self.indices)) != len(self.indices)
                or np.any((self.indices < 0) | (self.indices >= background.green.n))):
            raise ValueError('Window requires unique valid flat voxel indices')
        self.indices.setflags(write=False)
        self.n = len(self.indices)

    def apply(self, value, *, adjoint=False, return_receipt=False, deadline=None):
        z, vector = _column_block(value, self.n)
        green = self.background.green
        rhs = np.zeros((green.n, z.shape[1]), dtype=np.complex128, order='F')
        rhs[self.indices] = z
        if adjoint:
            rhs = green.adjoint(rhs)
        result = self.background.solve(rhs, adjoint=adjoint, deadline=deadline)
        if not result.qualified:
            raise UnqualifiedSolve(result)
        propagated = result.solution if adjoint else green.apply(result.solution)
        restricted = propagated[self.indices]
        out = restricted[:, 0] if vector else restricted
        return (out, result) if return_receipt else out

    def adjoint(self, value):
        return self.apply(value, adjoint=True)

    def dense(self, *, chunk=8, deadline=None):
        """Explicit H_b for a deliberately bounded window, with exact RHS gates."""
        if chunk <= 0:
            raise ValueError('Column chunk must be positive')
        if self.background.zero:
            return self.background.green.local_matrix(self.indices)
        matrix = np.empty((self.n, self.n), dtype=np.complex128)
        for begin in range(0, self.n, chunk):
            columns = np.arange(begin, min(begin + chunk, self.n))
            local = np.zeros((self.n, len(columns)), dtype=np.complex128)
            local[columns, np.arange(len(columns))] = 1.
            matrix[:, columns] = self.apply(local, deadline=deadline)
        return matrix


@dataclass(frozen=True)
class EffectiveBackground:
    E_b: np.ndarray
    H_b: EffectiveWindow
    S_b: np.ndarray | None
    incident_solve: LinearResult
    receiver_solve: LinearResult | None
