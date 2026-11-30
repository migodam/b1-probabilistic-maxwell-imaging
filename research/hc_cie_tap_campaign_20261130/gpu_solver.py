"""Batched Torch operators for the scalar-TM CIE and original-physics audits."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Real

import torch


def as_tensor(array, *, device, dtype):
    """Move external data once. torch.tensor also accepts read-only NumPy arrays."""
    if isinstance(array, torch.Tensor):
        return array.to(device=device, dtype=dtype)
    return torch.tensor(array, device=device, dtype=dtype)


def _real_dtype(complex_dtype):
    if complex_dtype == torch.complex128:
        return torch.float64
    if complex_dtype == torch.complex64:
        return torch.float32
    raise TypeError("The solver requires complex128 or complex64")


def norm2(x, dim=None):
    """Squared Euclidean magnitude, retaining the tensor's dtype and device."""
    return (x.conj() * x).real.sum(dim=dim)


class TorchGreen:
    """Finite-grid block Toeplitz convolution and its Hermitian adjoint."""

    def __init__(self, kernel, shape, counts=None, *, device="cpu", dtype=torch.complex128):
        self.shape = tuple(int(s) for s in shape)
        self.n = math.prod(self.shape)
        self.device, self.dtype = torch.device(device), dtype
        self.real_dtype = _real_dtype(dtype)
        self.counts = Counter() if counts is None else counts
        self.cost = self.counts
        self.kernel = as_tensor(kernel, device=self.device, dtype=dtype)
        self.pad = tuple(self.kernel.shape)
        if len(self.shape) != 2 or len(self.pad) != 2 or any(
            p < 2 * s - 1 for p, s in zip(self.pad, self.shape)
        ):
            raise ValueError("Green's two-dimensional embedding must cover all finite-grid offsets")
        self.spectrum = torch.fft.fftn(self.kernel)
        self.diagonal = self.kernel[0, 0]
        self._circulant_spectrum = None
        self.counts["Green_kernel_FFT_setup"] += 1
        self.counts["Green_kernel_FFT_2D_transforms"] += 1

    def apply(self, current, adjoint=False):
        if current.ndim not in (1, 2) or current.shape[0] != self.n:
            raise ValueError("Expected pixel vector or pixel-by-source current")
        n_rhs = 1 if current.ndim == 1 else current.shape[1]
        batch = current.reshape(self.n, n_rhs).T.reshape((n_rhs,) + self.shape)
        frequency = torch.fft.fftn(batch, s=self.pad, dim=(-2, -1))
        spectrum = self.spectrum.conj() if adjoint else self.spectrum
        image = torch.fft.ifftn(frequency * spectrum, dim=(-2, -1))
        result = image[:, :self.shape[0], :self.shape[1]].reshape(n_rhs, self.n).T
        self.counts["Green_FFT_2D_transforms"] += n_rhs
        self.counts["Green_IFFT_2D_transforms"] += n_rhs
        self.counts["Green_adjoint_calls" if adjoint else "Green_forward_calls"] += 1
        return result.reshape(current.shape)

    def adjoint(self, field):
        return self.apply(field, adjoint=True)

    def dense(self, *, indices=None, row_chunk=128):
        """Materialize the finite-grid matrix in bounded row chunks for small checks."""
        full_grid = indices is None
        if full_grid:
            indices = torch.arange(self.n, device=self.device)
        row, col = indices // self.shape[1], indices % self.shape[1]
        size = indices.numel()
        matrix = torch.empty((size, size), dtype=self.dtype, device=self.device)
        for start in range(0, size, row_chunk):
            group = slice(start, start + row_chunk)
            dy = (row[group, None] - row[None, :]).remainder(self.pad[0])
            dx = (col[group, None] - col[None, :]).remainder(self.pad[1])
            matrix[group] = self.kernel[dy, dx]
        self.counts["dense_green_builds"] += 1
        if not full_grid:
            self.counts["dense_active_green_builds"] += 1
        self.counts["dense_green_entries"] += size**2
        return matrix

    def circulant_preconditioner(self, material, *, adjoint=False):
        """Average the Toeplitz shifts on the original periodic grid for recovery."""
        h, w = self.shape
        if self._circulant_spectrum is None:
            iy = torch.arange(h, device=self.device)
            ix = torch.arange(w, device=self.device)
            wy, wx = iy[:, None].to(self.real_dtype) / h, ix[None, :].to(self.real_dtype) / w
            jy, jx = (iy - h) % self.pad[0], (ix - w) % self.pad[1]
            averaged = (self.kernel[iy[:, None], ix[None, :]] * (1 - wy) * (1 - wx)
                        + self.kernel[jy[:, None], ix[None, :]] * wy * (1 - wx)
                        + self.kernel[iy[:, None], jx[None, :]] * (1 - wy) * wx
                        + self.kernel[jy[:, None], jx[None, :]] * wy * wx)
            self._circulant_spectrum = torch.fft.fftn(averaged)
            self.counts["circulant_preconditioner_setup"] += 1
            self.counts["circulant_preconditioner_setup_2D_transforms"] += 1
        spectrum = self._circulant_spectrum.conj() if adjoint else self._circulant_spectrum
        denominator = 1 - material.mean() * spectrum
        stable = denominator.abs() > math.sqrt(torch.finfo(self.real_dtype).eps)
        inverse = torch.where(stable, denominator, 1).reciprocal()

        def apply(field):
            batch = field.T.reshape((field.shape[1], h, w))
            coeff = torch.fft.fftn(batch, dim=(-2, -1))
            array = torch.fft.ifftn(coeff * inverse, dim=(-2, -1))
            self.counts["circulant_preconditioner_FFT_2D_transforms"] += field.shape[1]
            self.counts["circulant_preconditioner_IFFT_2D_transforms"] += field.shape[1]
            return array.reshape(field.shape[1], self.n).T

        return apply


class TorchPorts:
    """Apply a shared receiver matrix with a separate observation mask per source."""

    def __init__(self, S, Y, mask=None, counts=None, *, device="cpu",
                 dtype=torch.complex128, chunk_size=256):
        self.device, self.dtype = torch.device(device), dtype
        self.counts = Counter() if counts is None else counts
        self.matrix = as_tensor(S, device=self.device, dtype=dtype).contiguous()
        self.Y = as_tensor(Y, device=self.device, dtype=dtype)
        if (self.matrix.ndim != 2 or self.Y.ndim != 2 or self.matrix.shape[0] != self.Y.shape[0]
                or min(self.Y.shape) < 1):
            raise ValueError("Receiver matrix and observations need matching receiver rows")
        self.mask = None if mask is None else as_tensor(mask, device=self.device, dtype=torch.bool)
        if self.mask is not None:
            if self.mask.shape != self.Y.shape:
                raise ValueError("The channel mask must match the observations")
            self.Y = self._mask(self.Y, self.mask)
        if chunk_size < 1:
            raise ValueError("Receiver chunk size must be positive")
        self.chunks = tuple(slice(i, i + chunk_size)
                            for i in range(0, self.matrix.shape[0], chunk_size))
        source_energy = norm2(self.Y, dim=0)
        floor = max(1e-300, torch.finfo(_real_dtype(dtype)).tiny)
        self.wd = source_energy.clamp_min(floor).reciprocal()
        self.y2 = source_energy.sum()

    @staticmethod
    def _mask(data, mask):
        return data if mask is None else torch.where(mask, data, 0)

    def apply(self, current):
        if current.ndim != 2 or current.shape != (self.matrix.shape[1], self.Y.shape[1]):
            raise ValueError("Expected pixel-by-source current for the frozen ports")
        self.counts["receiver_forward_RHS"] += current.shape[1]
        self.counts["receiver_forward_chunks"] += len(self.chunks)
        data = [self._mask(self.matrix[rows] @ current, None if self.mask is None else self.mask[rows])
                for rows in self.chunks]
        return data[0] if len(data) == 1 else torch.cat(data, dim=0)

    def residual(self, current):
        return self.apply(current) - self.Y

    def adjoint(self, data):
        if data.shape != self.Y.shape:
            raise ValueError("Expected receiver-by-source data for the frozen ports")
        self.counts["receiver_adjoint_RHS"] += data.shape[1]
        self.counts["receiver_adjoint_chunks"] += len(self.chunks)
        result = None
        for rows in self.chunks:
            weighted = self._mask(data[rows], None if self.mask is None else self.mask[rows])
            part = self.matrix[rows].mH @ weighted
            result = part if result is None else result + part
        return result


class TorchRegularizer:
    """Historical mean nearest-neighbor squared differences and smoothed TV."""

    def __init__(self, shape, smooth=1e-4, tv=1e-4, epsilon=.01, width=19.5):
        self.shape = tuple(int(s) for s in shape)
        h, w = self.shape
        self.edges = (h - 1) * w + h * (w - 1)
        self.smooth, self.tv, self.epsilon = float(smooth), float(tv), float(epsilon)
        if h < 1 or w < 1 or min(self.smooth, self.tv) < 0 or self.epsilon <= 0 or width <= 0:
            raise ValueError("Expected a nonempty grid, nonnegative weights and positive smoothing/width")
        self.edge_scale = 1 / float(width)
        self.curvature_bound = (8 * self.edge_scale**2 * (2 * self.smooth + self.tv / self.epsilon)
                                / max(1, self.edges))

    def _evaluate(self, m, gradient):
        grid = m.reshape(m.shape[:-1] + self.shape)
        dy = self.edge_scale * (grid[..., 1:, :] - grid[..., :-1, :])
        dx = self.edge_scale * (grid[..., :, 1:] - grid[..., :, :-1])
        sy, sx = dy.square(), dx.square()
        ay, ax = (sy + self.epsilon**2).sqrt(), (sx + self.epsilon**2).sqrt()
        total = self.smooth * (sy.sum(dim=(-2, -1)) + sx.sum(dim=(-2, -1)))
        total += self.tv * ((ay - self.epsilon).sum(dim=(-2, -1)) + (ax - self.epsilon).sum(dim=(-2, -1)))
        divisor = max(self.edges, 1)
        if not gradient:
            return total / divisor
        gy = (2 * self.smooth + self.tv / ay) * dy
        gx = (2 * self.smooth + self.tv / ax) * dx
        out = torch.zeros_like(grid)
        out[..., 1:, :] += gy
        out[..., :-1, :] -= gy
        out[..., :, 1:] += gx
        out[..., :, :-1] -= gx
        return total / divisor, out.reshape(m.shape) * (self.edge_scale / divisor)

    def value(self, m):
        return self._evaluate(m, False)

    def value_grad(self, m):
        return self._evaluate(m, True)


def _factor(material, beta):
    if beta is None:
        return torch.ones_like(material)
    if isinstance(beta, complex):
        return beta / (1 + beta * material.to(
            torch.complex128 if material.dtype == torch.float64 else torch.complex64))
    return beta / (1 + beta * material)


def current_value_grad(J, E, m, beta, weights, green, ports):
    """Return weighted joint value, complex current gradient, and state value at fixed m."""
    material = m[:, None]
    p = _factor(material, beta)
    weighted_factor = (p.conj() * p).real * weights
    unscaled = J - material * E
    q = weighted_factor * unscaled
    residual = ports.residual(J)
    state_value = .5 * (q.conj() * unscaled).real.sum()
    value = .5 * (ports.wd * norm2(residual, dim=0)).sum() + state_value
    gradient = ports.adjoint(ports.wd * residual) + q - green.adjoint(material * q)
    return value, gradient, state_value


def material_value_grad(J, E, m, beta, weights, reg=None):
    """Unfrozen CIE factor derivative for the fixed-current real-material block."""
    material = m[:, None]
    p = _factor(material, beta)
    residual = J - material * E
    energy = (weights * (residual.conj() * residual).real).sum(dim=1)
    overlap = (weights * (residual.conj() * E).real).sum(dim=1)
    weighted = (p.conj() * p).real[:, 0]
    log_slope = 0 if beta is None else p.real[:, 0]
    value = .5 * (weighted * energy).sum()
    gradient = -weighted * (overlap + log_slope * energy)
    if reg is not None:
        prior, gprior = reg.value_grad(m)
        value, gradient = value + prior, gradient + gprior
    return value, gradient


class _MaterialQuadratic:
    """Represent the exact state term around its box-constrained affine minimizer."""

    def __init__(self, J, E, old, beta, weights, lower, upper, *, evaluate=True):
        if beta is not None and (isinstance(beta, complex) or beta < 0):
            raise ValueError("The real modified-contrast seed requires real nonnegative beta")
        self.beta = beta
        if isinstance(lower, Real) and isinstance(upper, Real):
            self.lower, self.upper = float(lower), float(upper)
        else:
            self.lower = as_tensor(lower, device=old.device, dtype=old.dtype)
            self.upper = as_tensor(upper, device=old.device, dtype=old.dtype)
        slope = E if beta is None else E + beta * J
        target = J if beta is None else beta * J
        self.norm = (weights * (slope.conj() * slope).real).sum(dim=1)
        projection = (weights * (slope.conj() * target).real).sum(dim=1)
        scale_floor = torch.finfo(old.dtype).tiny
        self.anchor = torch.where(self.norm > scale_floor, projection / self.norm.clamp_min(scale_floor),
                                  self.coordinate(old)).clamp(self.coordinate(self.lower), self.coordinate(self.upper))
        if beta is None:
            self.seed = self.anchor
        elif beta == 0:
            self.seed = old.clamp(self.lower, self.upper)
        else:
            inverse = self.anchor / (beta * (1 - self.anchor))
            self.seed = inverse.clamp(self.lower, self.upper)
        if evaluate:
            residual = target - self.anchor[:, None] * slope
            self.energy = (weights * (residual.conj() * residual).real).sum(dim=1)
            self.overlap = (weights * (slope.conj() * residual).real).sum(dim=1)

    def coordinate(self, m):
        return m if self.beta is None else (self.beta * m) / (1 + self.beta * m)

    def value(self, m):
        d = self.coordinate(m) - self.anchor
        return .5 * (self.energy + d * (d * self.norm - 2 * self.overlap)).sum(dim=-1)

    def gradient_curvature(self, m):
        d = self.coordinate(m) - self.anchor
        derivative = 1.0 if self.beta is None else self.beta / (1 + self.beta * m).square()
        gradient = (self.norm * d - self.overlap) * derivative
        curvature = self.norm * derivative**2
        if self.beta is not None:
            curvature = curvature + 2 * self.beta / (1 + self.beta * m) * gradient.abs()
        return gradient, curvature


def material_seed(J, E, m, beta, weights, lower, upper):
    """Closed-form real-box seed shared with the positive-real historical readout."""
    return _MaterialQuadratic(J, E, m, beta, weights, lower, upper, evaluate=False).seed


@lru_cache(maxsize=16)
def _trial_scales(device, dtype):
    return torch.tensor([1., .5, .25, .125], device=device, dtype=dtype)


@torch.no_grad()
def material_update(J, E, m, beta, weights, lower, upper, reg=None, counts=None, *,
                    steps=3, return_value=False):
    """Diagonal-curvature projected acceleration with device-side monotone selection."""
    counts = Counter() if counts is None else counts
    model = _MaterialQuadratic(J, E, m, beta, weights, lower, upper)
    current = m.clamp(model.lower, model.upper)
    pair = torch.stack((current, model.seed))
    values = model.value(pair)
    if reg is not None:
        values = values + reg.value(pair)
    use_seed = torch.isfinite(values[1]) & (values[1] < values[0])
    current = torch.where(use_seed, model.seed, current)
    current_value = torch.where(use_seed, values[1], values[0])
    counts["material_readouts"] += 1
    counts["material_value_evaluations"] += 2
    if reg is None or steps <= 0:
        return (current, current_value) if return_value else current

    step_sizes = _trial_scales(m.device, m.dtype)
    previous, accel = current, 1.
    for _ in range(steps):
        next_accel = .5 * (1 + math.sqrt(1 + 4 * accel**2))
        extrapolated = (current + (accel - 1) / next_accel * (current - previous)).clamp(
            model.lower, model.upper)
        gradient, curvature = model.gradient_curvature(extrapolated)
        _, prior_grad = reg.value_grad(extrapolated)
        metric = (curvature + reg.curvature_bound).clamp_min(torch.finfo(m.dtype).tiny)
        direction = -(gradient + prior_grad) / metric
        trials = (extrapolated + step_sizes[:, None] * direction).clamp(model.lower, model.upper)
        trial_values = model.value(trials) + reg.value(trials)
        trial_values = torch.where(torch.isfinite(trial_values), trial_values, torch.inf)
        winner = torch.argmin(trial_values).reshape(1)
        next_value = trial_values.index_select(0, winner)[0]
        next_material = trials.index_select(0, winner)[0]
        take = next_value < current_value
        previous, current = current, torch.where(take, next_material, current)
        current_value = torch.where(take, next_value, current_value)
        accel = next_accel
    counts["material_fista_steps"] += steps
    counts["material_gradient_evaluations"] += steps
    counts["material_value_evaluations"] += steps * len(step_sizes)
    return (current, current_value) if return_value else current


@dataclass(frozen=True)
class SolveResult:
    current: torch.Tensor
    source_relative_residual: torch.Tensor
    source_absolute_residual: torch.Tensor
    source_converged: torch.Tensor
    converged: bool
    iterations: int
    method: str

    @property
    def max_relative_residual(self):
        return self.source_relative_residual.max()


class PhysicalSolveError(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(f"Original Maxwell solve failed using {result.method}: "
                         f"maximum relative state residual {float(result.max_relative_residual):.3g}")


def _arnoldi_fit(hessenberg, initial_norm, counts):
    """Batched small least squares with a rank-safe fallback for breakdown."""
    hessenberg = torch.where(torch.isfinite(hessenberg), hessenberg, 0)
    q, r = torch.linalg.qr(hessenberg, mode="reduced")
    target = q[:, 0, :].conj() * initial_norm[:, None]
    eps = torch.finfo(initial_norm.dtype).eps
    regular = r.diagonal(dim1=-2, dim2=-1).abs().amin(dim=-1) > (
        eps * r.shape[-1] * r.abs().amax(dim=(-2, -1)))
    safe_r = torch.where(regular[:, None, None], r, torch.eye(
        r.shape[-1], device=r.device, dtype=r.dtype))
    weights = torch.linalg.solve_triangular(safe_r, target[:, :, None], upper=True)
    singular = (~regular).nonzero().flatten()
    if singular.numel():
        local_h = hessenberg.index_select(0, singular)
        scale = initial_norm.index_select(0, singular)[:, None]
        weights[singular, :, 0] = torch.linalg.pinv(local_h)[:, :, 0] * scale
        counts["GMRES_small_rank_fallback_RHS"] += singular.numel()
    counts["GMRES_small_least_squares_RHS"] += hessenberg.shape[0]
    return weights


def _batched_gmres(action, rhs, initial, precondition, tolerance, counts,
                   restart, cycles, check_every, *, right=False):
    """Independent per-source GMRES, vectorized over unfinished sources."""
    n, nrhs = rhs.shape
    eps = torch.finfo(rhs.real.dtype).eps
    tiny = torch.finfo(rhs.real.dtype).tiny
    if initial is None:
        best = torch.zeros_like(rhs)
        residual = rhs.clone()
    else:
        best = initial.clone()
        residual = rhs - action(best)
    best_error = torch.linalg.vector_norm(residual, dim=0)
    steps = 0

    for _ in range(cycles):
        active = (~torch.isfinite(best_error) | (best_error > tolerance)).nonzero().flatten()
        if not active.numel():
            break
        counts["GMRES_restart_cycles"] += 1
        na = active.numel()
        x0, target = best.index_select(1, active), rhs.index_select(1, active)
        seed=residual.index_select(1,active)
        arnoldi_residual=(seed if right else precondition(seed)).T.contiguous()
        initial_norm = torch.linalg.vector_norm(arnoldi_residual, dim=1)
        limit = tolerance.index_select(0, active)
        local_best, local_residual = x0, residual.index_select(1, active)
        local_error = best_error.index_select(0, active)
        basis = rhs.new_zeros((na, n, restart + 1))
        hess = rhs.new_zeros((na, restart + 1, restart))
        basis[:, :, 0] = arnoldi_residual / initial_norm.clamp_min(tiny)[:, None]

        for j in range(restart):
            count = j + 1
            source_vectors = basis[:, :, :count]
            direction=basis[:,:,j].T
            applied=action(precondition(direction)) if right else precondition(action(direction))
            candidate=applied.T[:,:,None]
            prior_norm = torch.linalg.vector_norm(candidate[:, :, 0], dim=1)
            # Twice-projected classical Gram-Schmidt is stable and uses two batched GEMMs.
            product = source_vectors.mH @ candidate
            candidate = candidate - source_vectors @ product
            second = source_vectors.mH @ candidate
            candidate = candidate - source_vectors @ second
            remainder = torch.linalg.vector_norm(candidate[:, :, 0], dim=1)
            good = remainder > 32 * eps * prior_norm
            hess[:, :count, j] = (product + second)[:, :, 0]
            hess[:, count, j] = torch.where(good, remainder, 0)
            basis[:, :, count] = torch.where(
                good[:, None], candidate[:, :, 0] / remainder.clamp_min(tiny)[:, None], 0)
            steps += 1
            counts["GMRES_Arnoldi_iterations"] += 1
            counts["GMRES_Arnoldi_RHS"] += na
            if count % check_every != 0 and count != restart:
                continue
            fit = _arnoldi_fit(hess[:, :count + 1, :count].contiguous(), initial_norm, counts)
            change=(source_vectors@fit)[:,:,0].T
            trial=x0+(precondition(change) if right else change)
            trial_residual = target - action(trial)
            error = torch.linalg.vector_norm(trial_residual, dim=0)
            take = torch.isfinite(error) & ((error < local_error) | ~torch.isfinite(local_error))
            local_best = torch.where(take, trial, local_best)
            local_residual = torch.where(take, trial_residual, local_residual)
            local_error = torch.where(take, error, local_error)
            counts["GMRES_true_residual_checks"] += 1
            if bool((local_error <= limit).all()):
                break
        best[:, active], residual[:, active], best_error[active] = local_best, local_residual, local_error
    return best, steps


class TorchPhysicalAudit:
    """All-source solves for the original Green operator and the exact reduced objective."""

    def __init__(self, green, ports, B, counts=None, *, rtol=1e-8, atol=0.0, restart=36,
                 max_restarts=5, check_every=6, recovery_restarts=3, recovery_restart=60,
                 lu_fallback_max=1024, dense_max=0, active_dense_max=0,
                 basis_budget_bytes=256 * 1024**2, helmholtz_parameters=None):
        self.green, self.ports = green, ports
        self.counts = green.counts if counts is None else counts
        self.B = as_tensor(B, device=green.device, dtype=green.dtype)
        if self.B.shape != (green.n, ports.Y.shape[1]) or ports.matrix.shape[1] != green.n:
            raise ValueError("Incompatible incident field, grid or ports")
        if min(restart, max_restarts, check_every, recovery_restart) < 1 or recovery_restarts < 0:
            raise ValueError("Require positive Krylov budgets and nonnegative recovery budget")
        if min(rtol, atol, lu_fallback_max, dense_max, active_dense_max) < 0 or rtol == atol == 0:
            raise ValueError("Invalid solve tolerance or dense threshold")
        if basis_budget_bytes < 1:
            raise ValueError("The Krylov basis budget must be positive")
        self.rtol, self.atol = rtol, atol
        self.restart, self.max_restarts = min(restart, green.n), max_restarts
        self.check_every, self.recovery_restarts = check_every, recovery_restarts
        self.recovery_restart = min(recovery_restart, green.n)
        self.lu_fallback_max, self.dense_max = lu_fallback_max, dense_max
        self.active_dense_max = active_dense_max
        self.basis_budget_bytes = basis_budget_bytes
        self.previous = None
        self._dense = None
        self._halo = None
        self._halo_material = None
        self._helmholtz=None
        self._helmholtz_material=None
        self.helmholtz_parameters=helmholtz_parameters

    def _action(self, material, adjoint):
        x = material[:, None]
        if adjoint:
            return lambda field: field - self.green.adjoint(x * field)
        return lambda current: current - x * self.green.apply(current)

    def _material(self, material):
        if isinstance(material, torch.Tensor) and material.is_complex():
            raise ValueError("The original-physics material must be real")
        m = as_tensor(material, device=self.green.device, dtype=self.green.real_dtype)
        if m.shape != (self.green.n,):
            raise ValueError("Expected one real material value per pixel")
        return m

    def _lu(self, material, rhs, *, adjoint=False, active=None):
        if active is None:
            if self.green.n <= 1500:
                if self._dense is None:
                    self._dense = self.green.dense()
                matrix = -material[:, None] * self._dense
            else:
                matrix = self.green.dense()
                matrix.mul_(-material[:, None])
            target = rhs
        else:
            matrix = self.green.dense(indices=active)
            matrix.mul_(-material[active, None])
            target = rhs.index_select(0, active)
            self.counts["LU_active_support"] += 1
            self.counts["LU_active_support_cells"] += active.numel()
        matrix.diagonal().add_(1)
        factors, pivots, info = torch.linalg.lu_factor_ex(matrix)
        self.counts["LU"] += 1
        self.counts["LU_RHS"] += rhs.shape[1]
        self.counts["LU_matrix_entries"] += matrix.numel()
        if bool((info != 0).any()):
            self.counts["LU_failed"] += 1
            return torch.full_like(rhs, torch.nan)
        solved = torch.linalg.lu_solve(factors, pivots, target, adjoint=adjoint)
        if active is None:
            return solved
        full = torch.zeros_like(rhs)
        full[active] = solved
        return full

    def _receipt(self, action, rhs, solution, iterations, method, rhs_norm, *, zero_rhs=False):
        self.counts["physical_state_residual_checks"] += rhs.shape[1]
        error = (rhs_norm if zero_rhs else
                 torch.linalg.vector_norm(rhs - action(solution), dim=0))
        error = torch.where(torch.isfinite(error), error, torch.inf)
        normalizer = torch.where(rhs_norm > 0, rhs_norm, 1)
        converged = (error <= (self.rtol * rhs_norm).clamp_min(self.atol)) & torch.isfinite(error)
        return SolveResult(solution, error / normalizer, error, converged,
                           bool(converged.all()), iterations, method)

    @torch.no_grad()
    def solve(self, material, *, adjoint=False, rhs=None, initial=None, force_dense=False):
        m = self._material(material)
        if force_dense and self.green.n > 3600:
            raise ValueError("Dense Maxwell audit is capped at 3,600 cells")
        default_forward = rhs is None and not adjoint
        if rhs is None:
            if adjoint:
                raise ValueError("An adjoint solve requires an explicit right-hand side")
            rhs = m[:, None] * self.B
        else:
            rhs = as_tensor(rhs, device=self.green.device, dtype=self.green.dtype)
        if rhs.ndim != 2 or rhs.shape[0] != self.green.n or rhs.shape[1] < 1:
            raise ValueError("Expected one or more right-hand sides on the full grid")
        if initial is None and default_forward:
            initial = self.previous
        if initial is not None:
            initial = as_tensor(initial, device=self.green.device, dtype=self.green.dtype)
            if initial.shape != rhs.shape:
                raise ValueError("Initial currents must match the right-hand sides")
        count = rhs.shape[1]
        self.counts["physical_adjoint_RHS" if adjoint else "physical_forward_RHS"] += count
        rhs_norm = torch.linalg.vector_norm(rhs, dim=0)
        tolerance = (self.rtol * rhs_norm).clamp_min(self.atol)
        action = self._action(m, adjoint)
        direct = force_dense or self.green.n <= min(3600, self.dense_max)
        active = None
        sparse_adjoint=(adjoint and self.active_dense_max>0 and
                        (self.green.n>3600 or force_dense))
        if (default_forward or sparse_adjoint) and (direct or self.active_dense_max>0):
            support = m.ne(0).nonzero().flatten()
            if support.numel()!=self.green.n and (self.green.n<=3600 or support.numel()<=self.active_dense_max):
                active = support
            direct = direct or support.numel() <= self.active_dense_max
        if not bool(torch.isfinite(m).all() & torch.isfinite(rhs_norm).all()):
            missing = torch.full_like(rhs_norm, torch.inf)
            result = SolveResult(torch.zeros_like(rhs), missing, missing, torch.zeros_like(rhs_norm, dtype=torch.bool),
                                 False, 0, "invalid_input")
        elif bool((rhs_norm == 0).all()):
            result = self._receipt(action, rhs, torch.zeros_like(rhs), 0, "zero", rhs_norm, zero_rhs=True)
        elif direct:
            if active is not None and not active.numel():
                solution=rhs
                method="identity_material"
            else:
                solution=self._lu(m,rhs,adjoint=adjoint,active=active)
                method="lu_active" if active is not None else "lu"
                if sparse_adjoint and active is not None:
                    recovered=rhs+self.green.adjoint(m[:,None]*solution)
                    recovered.index_copy_(0,active,solution.index_select(0,active))
                    solution=recovered
                    self.counts["support_adjoint_halo_RHS"]+=count
            result = self._receipt(action, rhs, solution, 0, method, rhs_norm)
        else:
            basis_limit = max(1, self.basis_budget_bytes // (rhs.element_size() * rhs.numel()) - 1)
            restart = min(self.restart, basis_limit)
            if initial is not None:
                initial = torch.where(rhs_norm > 0, initial, 0)
            diag = 1 - m[:, None] * self.green.diagonal
            if adjoint:
                diag = diag.conj()
            valid = (diag.abs() > torch.finfo(m.dtype).eps) & torch.isfinite(diag)
            diag = torch.where(valid, diag, 1).reciprocal()
            large=self.helmholtz_parameters is not None and self.green.n>3600
            first_restarts=min(2,self.max_restarts) if large else self.max_restarts
            solution, steps = _batched_gmres(action, rhs, initial, lambda x: diag * x, tolerance,
                                             self.counts,restart,first_restarts,self.check_every)
            result = self._receipt(action, rhs, solution, steps, "gmres", rhs_norm)
            if not result.converged and large and self.recovery_restarts:
                from helmholtz_pc import make_preconditioner
                if self._helmholtz_material is None or not torch.equal(self._helmholtz_material,m):
                    self._helmholtz=None
                    self._helmholtz=make_preconditioner(self.green,m,self.helmholtz_parameters)
                    self._helmholtz_material=m.clone()
                if self._helmholtz is not None:
                    for failed in (~result.source_converged).nonzero().flatten().split(4):
                        recovery=self._recover(
                            action,rhs,rhs_norm,tolerance,result,failed,
                            lambda v:self._helmholtz.apply(v,adjoint=adjoint),
                            72,"shifted_helmholtz_gmres",right=True)
                        result=recovery
            if not result.converged and self.recovery_restarts:
                failed = (~result.source_converged).nonzero().flatten()
                precondition = self.green.circulant_preconditioner(m, adjoint=adjoint)
                if large:
                    result=self._recover(action,rhs,rhs_norm,tolerance,result,failed,precondition,
                                         self.recovery_restart,"circulant_gmres")
                else:
                    reduced_bytes=rhs.element_size()*self.green.n*failed.numel()
                    limit=max(1,self.basis_budget_bytes//reduced_bytes-1)
                    retry=min(self.recovery_restart,limit)
                    x,extra=_batched_gmres(action,rhs[:,failed],solution[:,failed],precondition,
                                          tolerance[failed],self.counts,retry,self.recovery_restarts,
                                          self.check_every)
                    solution[:,failed]=x
                    result=self._receipt(action,rhs,solution,steps+extra,"gmres+circulant_gmres",rhs_norm)
            if not result.converged and self.green.n>3600 and self.recovery_restarts:
                from halo_lu import core_preconditioner
                if self._halo_material is None or not torch.equal(self._halo_material,m):
                    self._halo=None
                    self._halo=core_preconditioner(self.green,m)
                    self._halo_material=m.clone()
                if self._halo is not None:
                    failed=(~result.source_converged).nonzero().flatten()
                    result=self._recover(action,rhs,rhs_norm,tolerance,result,failed,
                                         lambda v:self._halo.apply(v,adjoint=adjoint),80,"core_lu_gmres")
            if not result.converged and self.green.n <= min(3600, self.lu_fallback_max):
                failed = (~result.source_converged).nonzero().flatten()
                if default_forward and active is None:
                    support = m.ne(0).nonzero().flatten()
                    if support.numel() != self.green.n:
                        active = support
                method = "lu_active" if active is not None else "lu"
                x = self._lu(m, rhs[:, failed], adjoint=adjoint, active=active)
                fallback = self._receipt(action, rhs[:, failed], x, result.iterations, method, rhs_norm[failed])
                take = fallback.source_absolute_residual < result.source_absolute_residual[failed]
                solution[:, failed] = torch.where(take, x, solution[:, failed])
                result = self._receipt(action, rhs, solution, result.iterations,
                                       result.method + "+" + method, rhs_norm)
        if default_forward and result.converged:
            self.previous = result.current
        if not result.converged:
            self.counts["physical_failed_solves"] += 1
        return result

    def _recover(self,action,rhs,norm,tolerance,previous,failed,precondition,restart,method,*,right=False):
        solution=previous.current
        reduced_bytes=rhs.element_size()*self.green.n*failed.numel()
        limit=max(1,self.basis_budget_bytes//reduced_bytes-1)
        indices=failed
        x,steps=_batched_gmres(action,rhs[:,indices],solution[:,indices],precondition,tolerance[indices],
                              self.counts,min(restart,limit),self.recovery_restarts,self.check_every,right=right)
        proof=self._receipt(action,rhs[:,indices],x,steps,method,norm[indices])
        improved=proof.source_absolute_residual<previous.source_absolute_residual[indices]
        solution[:,indices]=torch.where(improved,x,solution[:,indices])
        return self._receipt(action,rhs,solution,previous.iterations+steps,
                             previous.method+"+"+method,norm)

    def dense_solve(self, material, *, adjoint=False, rhs=None):
        return self.solve(material, adjoint=adjoint, rhs=rhs, force_dense=True)

    def state(self, material):
        self.counts["physical_audits"] += 1
        result = self.solve(material)
        if not result.converged:
            raise PhysicalSolveError(result)
        return result.current, float(result.max_relative_residual)

    @torch.no_grad()
    def evaluate(self, material, reg=None, *, gradient=False, force_dense=False):
        """Original all-source Maxwell prediction and normalized physical loss."""
        self.counts["physical_audits"] += 1
        m = self._material(material)
        forward = self.solve(m, force_dense=force_dense)
        if not forward.converged:
            raise PhysicalSolveError(forward)
        pred = self.ports.apply(forward.current)
        residual = pred - self.ports.Y
        y2 = torch.where(self.ports.y2 > 0, self.ports.y2, 1)
        relative_squared = norm2(residual) / y2
        objective = .5 * relative_squared
        if reg is not None:
            if gradient:
                prior, prior_grad = reg.value_grad(m)
            else:
                prior = reg.value(m)
            objective = objective + prior
        out = {"objective": objective, "relative_data_residual": relative_squared.sqrt(),
               "pred": pred, "current": forward.current, "solve": forward}
        if gradient:
            adjoint = self.solve(m, adjoint=True, rhs=self.ports.adjoint(residual) / y2,
                                 force_dense=force_dense)
            if not adjoint.converged:
                raise PhysicalSolveError(adjoint)
            field = self.B + self.green.apply(forward.current)
            grad = (adjoint.current.conj() * field).real.sum(dim=1)
            out["gradient"] = grad if reg is None else grad + prior_grad
            out["adjoint_solve"] = adjoint
        return out
