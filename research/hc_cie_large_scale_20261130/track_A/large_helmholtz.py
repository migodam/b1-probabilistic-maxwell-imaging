"""Original scalar-TM current equation with reusable right preconditioners."""
from __future__ import annotations

import importlib.util
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import jv
import torch


def _historical_green():
    root = Path(__file__).resolve().parent
    override = os.environ.get("INV_SLAM_TAP_SOURCE")
    candidates = [root / "vendor", root.parent / "vendor",
                  root.parent.parent / "hc_cie_tap_campaign_20261130"]
    if override:
        candidates.insert(0, Path(override))
    for directory in candidates:
        path = directory / "gpu_solver.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("tap_historical_gpu_solver", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise ImportError("Stage the historical gpu_solver.py in track_A/vendor or set INV_SLAM_TAP_SOURCE")


_tap = _historical_green()
TorchGreen, _arnoldi_fit = _tap.TorchGreen, _tap._arnoldi_fit


class BackendUnavailable(RuntimeError):
    """A benchmark arm was unavailable, with measured or estimated setup costs."""

    def __init__(self, message, ledger):
        super().__init__(message)
        self.ledger = ledger


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device, *, start=False):
    if device.type != "cuda":
        return {}
    if start:
        torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "device_available_bytes": free,
        "device_total_bytes": total,
        "torch_allocated_bytes": torch.cuda.memory_allocated(device),
        "torch_reserved_bytes": torch.cuda.memory_reserved(device),
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def _components(shape, material, k, side_length, radius, order):
    """Assemble the same Neumann-based axial stencils as the TAP experiment."""
    ny, nx = shape
    dx, dy = side_length / nx, side_length / ny

    def stencil(n, h):
        if n == 1:
            return sparse.csc_matrix((1, 1))
        diagonal = -2 * np.ones(n)
        diagonal[[0, -1]] = -1
        second = sparse.diags((np.ones(n - 1), diagonal, np.ones(n - 1)),
                              (-1, 0, 1), format="csc") / h**2
        return second - (h**2 / 12) * (second @ second) if order == 4 else second

    laplacian = sparse.kronsum(stencil(nx, dx), stencil(ny, dy), format="csc")
    impedance = np.zeros(shape)
    # Separate adds retain the two opposing faces of a one-cell-wide grid.
    impedance[0, :] += k / dy
    impedance[-1, :] += k / dy
    impedance[:, 0] += k / dx
    impedance[:, -1] += k / dx
    shift = (k + 1j / side_length)**2 + 1j * impedance.reshape(-1)
    background = (laplacian + sparse.diags(shift, format="csc")).tocsc()
    ka = k * radius
    cell_factor = np.pi * radius**2 / (dx * dy) * (2 * jv(1, ka) / ka if ka else 1)
    operator = (background + sparse.diags(cell_factor * k**2 * material, format="csc")).tocsc()
    return background, operator


class ScipyHelmholtz:
    """One SuperLU factor, reused for every column and both solve orientations."""

    def __init__(self, background, operator, device, counts, setup):
        self.background = background.tocsr()
        self.background_adjoint = self.background.getH().tocsr()
        self.device = device
        self.counts = counts
        start = perf_counter()
        self.factor = splu(operator)
        setup["numerical_factor_wall_seconds"] = perf_counter() - start
        setup["factor_nonzeros"] = int(self.factor.nnz)
        setup["factor_nonzeros_count_basis"] = "SuperLU reported stored entries"
        setup["factor_location"] = "cpu"
        setup["preconditioner_location"] = "cpu"
        counts["LU"] += 1
        counts["sparse_LU"] += 1

    def apply(self, value, *, adjoint):
        start = perf_counter()
        host = value.detach().resolve_conj().cpu().numpy().astype(np.complex128, copy=False)
        if self.device.type == "cuda":
            self.counts["preconditioner_D2H_bytes"] += value.numel() * value.element_size()
            self.counts["preconditioner_D2H_wall_seconds"] += perf_counter() - start
        start = perf_counter()
        if adjoint:
            result = self.factor.solve(self.background_adjoint @ host, trans="H")
        else:
            result = self.background @ self.factor.solve(host)
        self.counts["preconditioner_cpu_wall_seconds"] += perf_counter() - start
        self.counts["sparse_LU_adjoint_RHS" if adjoint else "sparse_LU_forward_RHS"] += value.shape[1]
        start = perf_counter()
        output = torch.as_tensor(result, device=value.device, dtype=value.dtype)
        if self.device.type == "cuda":
            self.counts["preconditioner_H2D_bytes"] += value.numel() * value.element_size()
            self.counts["preconditioner_H2D_wall_seconds"] += perf_counter() - start
        return output


def _norm(x):
    return torch.linalg.vector_norm(x, dim=0)


def _inner(x, y):
    return (x.conj() * y).sum(dim=0)


def _gmres(action, precondition, rhs, initial, limit, maxiter, restart, check_every, counts, deadline,
           *, right_preconditioning):
    """Independent preconditioned GMRES using batched CGS2 and true residual checks."""
    best = torch.zeros_like(rhs) if initial is None else initial.clone()
    residual = rhs.clone() if initial is None else rhs - action(best)
    error = _norm(residual)
    steps = torch.zeros(rhs.shape[1], device=rhs.device, dtype=torch.long)
    eps = torch.finfo(rhs.real.dtype).eps
    tiny = torch.finfo(rhs.real.dtype).tiny

    for used in range(0, maxiter, restart):
        if deadline is not None and perf_counter() >= deadline:
            break
        active = (~torch.isfinite(error) | (error > limit)).nonzero().flatten()
        if active.numel() == 0:
            break
        length = min(restart, maxiter - used)
        counts["GMRES_restart_cycles"] += 1
        x0, target = best[:, active], rhs[:, active]
        local_best, local_residual, local_error = x0, residual[:, active], error[active]
        local_limit = limit[active]
        seed = local_residual if right_preconditioning else precondition(local_residual)
        initial_norm = _norm(seed)
        basis = rhs.new_empty((active.numel(), length + 1, rhs.shape[0]))
        hessenberg = rhs.new_zeros((active.numel(), length + 1, length))
        basis[:, 0, :] = seed.T / initial_norm.clamp_min(tiny)[:, None]

        count = 0
        for j in range(length):
            if deadline is not None and perf_counter() >= deadline:
                break
            count = j + 1
            direction = basis[:, j, :].T
            applied = (action(precondition(direction)) if right_preconditioning
                       else precondition(action(direction)))
            candidate = applied.T.unsqueeze(-1)
            prior = torch.linalg.vector_norm(candidate[:, :, 0], dim=-1)
            vectors = basis[:, :count, :].transpose(1, 2)
            product = vectors.mH @ candidate
            candidate -= vectors @ product
            second = vectors.mH @ candidate
            candidate -= vectors @ second
            remainder = torch.linalg.vector_norm(candidate[:, :, 0], dim=-1)
            good = remainder > 32 * eps * prior
            hessenberg[:, :count, j] = (product + second)[:, :, 0]
            hessenberg[:, count, j] = torch.where(good, remainder, 0)
            basis[:, count, :] = torch.where(
                good[:, None], candidate[:, :, 0] / remainder.clamp_min(tiny)[:, None], 0)
            counts["GMRES_Arnoldi_iterations"] += 1
            counts["GMRES_Arnoldi_RHS"] += active.numel()
            if deadline is not None and perf_counter() >= deadline:
                break
            if count % check_every and count != length:
                continue
            fit = _arnoldi_fit(hessenberg[:, :count + 1, :count].contiguous(), initial_norm, counts)
            change = (vectors @ fit)[:, :, 0].T
            trial = x0 + (precondition(change) if right_preconditioning else change)
            trial_residual = target - action(trial)
            trial_error = _norm(trial_residual)
            take = torch.isfinite(trial_error) & ((trial_error < local_error) | ~torch.isfinite(local_error))
            local_best = torch.where(take, trial, local_best)
            local_residual = torch.where(take, trial_residual, local_residual)
            local_error = torch.where(take, trial_error, local_error)
            counts["GMRES_true_residual_check_RHS"] += active.numel()
            if bool((local_error <= local_limit).all()):
                break
        steps[active] += count
        best[:, active], residual[:, active], error[active] = local_best, local_residual, local_error

    return best, steps


def _bicgstab(action, rhs, initial, limit, maxiter, check_every, counts, deadline):
    """The unpreconditioned control, adapted from TAP's per-source recurrence."""
    best = torch.zeros_like(rhs) if initial is None else initial.clone()
    residual = rhs if initial is None else rhs - action(best)
    best_error = _norm(residual)
    steps = torch.zeros(rhs.shape[1], device=rhs.device, dtype=torch.long)
    sources = (best_error > limit).nonzero().flatten()
    if sources.numel() == 0:
        return best, steps
    target, threshold = rhs[:, sources], limit[sources]
    r = residual[:, sources]
    x, shadow = best[:, sources], r
    shadow_norm = _norm(shadow)
    p, v = torch.zeros_like(r), torch.zeros_like(r)
    rho_prior = torch.ones_like(threshold, dtype=rhs.dtype)
    alpha, omega = rho_prior, rho_prior
    alive = torch.ones_like(threshold, dtype=torch.bool)
    eps = 16 * torch.finfo(rhs.real.dtype).eps
    tiny = torch.finfo(rhs.real.dtype).tiny

    for step in range(1, maxiter + 1):
        if deadline is not None and perf_counter() >= deadline:
            break
        width = sources.numel()
        counts["BiCGSTAB_iterations"] += 1
        counts["BiCGSTAB_iteration_RHS"] += width
        rho = _inner(shadow, r)
        r_norm = _norm(r)
        valid = alive & (r_norm > threshold) & torch.isfinite(rho) & (rho.abs() > eps * shadow_norm * r_norm)
        beta = (rho / torch.where(valid, rho_prior, 1)) * (alpha / torch.where(valid, omega, 1))
        p = torch.where(valid, r + beta * (p - omega * v), 0)
        v = action(p)
        denominator = _inner(shadow, v)
        first = valid & torch.isfinite(denominator) & (denominator.abs() > eps * shadow_norm * _norm(v))
        alpha = torch.where(first, rho, 0) / torch.where(first, denominator, 1)
        s = torch.where(first, r - alpha * v, 0)
        s_norm = _norm(s)
        remaining = first & (s_norm > threshold)
        y = torch.where(remaining, s, 0)
        t = action(y)
        t_norm = _norm(t)
        projection = _inner(t, s)
        second = (remaining & torch.isfinite(projection) & (t_norm.square() > tiny)
                  & (projection.abs() > eps * t_norm * s_norm))
        omega = torch.where(second, projection, 0) / torch.where(second, t_norm.square(), 1)
        x = torch.where(first, x + alpha * p + omega * y, x)
        r = torch.where(second, s - omega * t, 0)
        rho_prior, alive = rho, second
        steps[sources] += 1
        if deadline is not None and perf_counter() >= deadline:
            break
        if step != 1 and step % check_every and step != maxiter:
            continue
        error = _norm(target - action(x))
        take = torch.isfinite(error) & (error < best_error[sources])
        best[:, sources] = torch.where(take, x, best[:, sources])
        best_error[sources] = torch.where(take, error, best_error[sources])
        counts["BiCGSTAB_true_residual_check_RHS"] += width
        keep = (alive & (best_error[sources] > threshold)).nonzero().flatten()
        if keep.numel() == 0:
            break
        if keep.numel() == width:
            continue
        sources, target, threshold = sources[keep], target[:, keep], threshold[keep]
        x, r, p, v, shadow = x[:, keep], r[:, keep], p[:, keep], v[:, keep], shadow[:, keep]
        shadow_norm, rho_prior = shadow_norm[keep], rho_prior[keep]
        alpha, omega, alive = alpha[keep], omega[keep], alive[keep]
    return best, steps


@dataclass(frozen=True)
class WaveResult:
    solution: torch.Tensor
    source_relative_residual: torch.Tensor
    source_absolute_residual: torch.Tensor
    source_converged: torch.Tensor
    source_iterations: torch.Tensor
    converged: bool
    method: str
    ledger: dict

    @property
    def current(self):
        return self.solution

    @property
    def iterations(self):
        return int(self.source_iterations.max())

    @property
    def max_relative_residual(self):
        return self.source_relative_residual.max()


class FullWaveSolver:
    """A fixed material and original disk-cell Green; all solves reuse setup."""

    methods = ("helmholtz9", "helmholtz5", "periodic_gmres", "fft_bicgstab", "dense_lu")

    @torch.no_grad()
    def __init__(self, kernel, shape, material, *, k=None, side_length=None, radius=None,
                 method="helmholtz9", device="cpu", dtype=torch.complex128, backend="auto",
                 basis_budget_bytes=384 * 1024**2, dense_budget_bytes=None, reduce_to_support=False):
        if method not in self.methods or backend not in ("auto", "scipy", "cudss"):
            raise ValueError("Unknown full-wave method or sparse factor backend")
        if basis_budget_bytes <= 0:
            raise ValueError("The basis budget must be positive")
        if reduce_to_support and not method.startswith("helmholtz"):
            raise ValueError("Support reduction is available with the shifted Helmholtz factor")
        self.method, self.device, self.dtype = method, torch.device(device), dtype
        self.counts = Counter()
        self.basis_budget_bytes = basis_budget_bytes
        self.backend = "torch_cuda" if self.device.type == "cuda" else "torch_cpu"
        self.factor = None
        self._support, self._exterior = None, None
        self._preconditioners = {}
        self.solve_calls = 0
        _sync(self.device)
        setup = {"method": method, "backend": self.backend, "device": str(self.device),
                 "dtype": str(dtype), "status": "ready", "memory_start": _memory(self.device, start=True)}
        if method.startswith("helmholtz"):
            setup["preconditioner_side"] = "right"
        elif method == "periodic_gmres":
            setup["preconditioner_side"] = "left"
        start, cpu_start = perf_counter(), process_time()
        try:
            self.green = TorchGreen(kernel, shape, self.counts, device=self.device, dtype=dtype)
            self._charge_input(kernel, self.green.kernel)
            is_complex = torch.is_complex(material) if isinstance(material, torch.Tensor) else np.iscomplexobj(material)
            if is_complex:
                raise ValueError("The scalar-TM material must be real")
            self.material = self._tensor(material, self.green.real_dtype).reshape(-1).clone()
            if self.material.numel() != self.green.n or not bool(torch.isfinite(self.material).all()):
                raise ValueError("Expected one finite real material value per pixel")
            if reduce_to_support:
                active = self.material != 0
                support = active.nonzero().flatten()
                if 0 < support.numel() < self.green.n:
                    self._support = support
                    self._exterior = (~active).nonzero().flatten()
                setup.update(support_reduction=bool(self._support is not None), support_cells=support.numel())
            if method.startswith("helmholtz"):
                self._setup_sparse(k, side_length, radius, backend, setup)
            if method == "periodic_gmres":
                self._preconditioners[False] = self.green.circulant_preconditioner(self.material)
                self._preconditioners[True] = self.green.circulant_preconditioner(self.material, adjoint=True)
            if method == "dense_lu":
                self._setup_dense(dense_budget_bytes, setup)
        except BackendUnavailable:
            setup["status"] = "unavailable"
            raise
        except (MemoryError, torch.OutOfMemoryError) as exc:
            setup["status"] = "unavailable"
            raise BackendUnavailable(str(exc), setup) from exc
        finally:
            _sync(self.device)
            setup.update(backend=self.backend, wall_seconds=perf_counter() - start,
                         cpu_seconds=process_time() - cpu_start, counts=dict(self.counts),
                         memory_end=_memory(self.device))
            self.setup_ledger = setup

    def _charge_input(self, source, target):
        if self.device.type == "cuda":
            if not isinstance(source, torch.Tensor) or source.device.type == "cpu":
                self.counts["input_H2D_bytes"] += target.numel() * target.element_size()

    def _tensor(self, value, dtype):
        output = _tap.as_tensor(value, device=self.device, dtype=dtype)
        self._charge_input(value, output)
        return output

    def _setup_sparse(self, k, side_length, radius, backend, setup):
        if any(value is None or not math.isfinite(value) or value <= 0 for value in (k, side_length, radius)):
            raise ValueError("A shifted Helmholtz factor requires positive k, side_length and radius")
        order = 4 if self.method == "helmholtz9" else 2
        start = perf_counter()
        material = self.material.cpu().double().numpy()
        if self.device.type == "cuda":
            self.counts["setup_material_D2H_bytes"] += self.material.numel() * self.material.element_size()
        background, operator = _components(self.green.shape, material, k, side_length, radius, order)
        setup.update(stencil_order=order, operator_nonzeros=operator.nnz,
                     sparse_assembly_wall_seconds=perf_counter() - start)
        if self.device.type == "cuda" and backend in ("auto", "cudss"):
            try:
                from cudss_factor import CudaHelmholtz

                self.factor = CudaHelmholtz(background, operator, self.device, self.dtype, self.counts, setup)
                self.backend = "cuda_cudss_gpu_factor_solve"
                return
            except (ImportError, OSError, RuntimeError) as exc:
                setup["cudss_unavailable_reason"] = str(exc)
                if backend == "cudss":
                    self.backend = "cuda_cudss_unavailable"
                    raise BackendUnavailable(str(exc), setup) from exc
        elif backend == "cudss":
            raise BackendUnavailable("cuDSS requires a CUDA device", setup)
        self.backend = "cuda_fft_scipy_sparse_lu_hybrid" if self.device.type == "cuda" else "cpu_scipy_sparse_lu"
        self.counts["sparse_LU_attempts"] += 1
        self.factor = ScipyHelmholtz(background, operator, self.device, self.counts, setup)

    def _setup_dense(self, requested_budget, setup):
        free = torch.cuda.mem_get_info(self.device)[0] if self.device.type == "cuda" else None
        budget = int(0.75 * free) if free is not None else 2 * 1024**3
        budget = budget if requested_budget is None else min(budget, int(requested_budget))
        element = self.green.kernel.element_size()
        rows = min(128, self.green.n)
        matrix_bytes = self.green.n**2 * element
        estimated = 2 * matrix_bytes + rows * self.green.n * (16 + element)
        setup.update(dense_one_matrix_bytes=matrix_bytes, dense_estimated_peak_bytes=estimated,
                     dense_budget_bytes=budget)
        if estimated > budget:
            raise BackendUnavailable("Dense LU exceeds the recorded matrix and factor memory budget", setup)
        start = perf_counter()
        matrix = self.green.dense(row_chunk=rows)
        matrix.mul_(-self.material[:, None])
        matrix.diagonal().add_(1)
        self.lu, self.pivots, info = torch.linalg.lu_factor_ex(matrix)
        status = int(info)
        setup["numerical_factor_wall_seconds"] = perf_counter() - start
        self.counts["LU"] += 1
        self.counts["dense_LU"] += 1
        if status:
            raise BackendUnavailable(f"Dense LU factorization returned info={status}", setup)

    def action(self, value, *, adjoint=False):
        """Unshifted finite-grid A or A^H, in the current variable."""
        if value.ndim not in (1, 2) or value.shape[0] != self.green.n:
            raise ValueError("Original scalar-TM action expects pixels by RHS")
        was_vector = value.ndim == 1
        block = value[:, None] if was_vector else value
        self.counts["original_adjoint_RHS" if adjoint else "original_forward_RHS"] += block.shape[1]
        weighted = self.material[:, None]
        result = block - (self.green.adjoint(weighted * block) if adjoint else weighted * self.green.apply(block))
        return result[:, 0] if was_vector else result

    def precondition(self, value, *, adjoint=False):
        if self.factor is not None:
            return self.factor.apply(value, adjoint=adjoint)
        if self.method == "periodic_gmres":
            return self._preconditioners[adjoint](value)
        return value

    def _chunk_width(self, rhs_width, restart, rhs_chunk):
        element = self.green.kernel.element_size()
        padded = math.prod(self.green.pad)
        basis_rows = self.green.n if self._support is None else self._support.numel()
        basis = (restart + 1) * basis_rows * element if self.method != "fft_bicgstab" else 0
        if self.method == "dense_lu":
            basis = 0
        # The allocation model reserves room for FFT work and vectors alongside the basis.
        per_rhs = basis + (4 * padded + 14 * self.green.n) * element
        budget = self.basis_budget_bytes
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            cached = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            budget = min(budget, max(0, (free + cached) // 2))
        return min(rhs_width, rhs_chunk or rhs_width, max(1, budget // per_rhs))

    def _restricted_gmres(self, rhs, initial, limit, maxiter, restart, check_every,
                          deadline, *, adjoint, from_incident):
        support, exterior = self._support, self._exterior

        def on_grid(interior):
            return rhs.new_zeros((rhs.shape[0], interior.shape[1])).index_copy_(0, support, interior)

        def action(interior):
            return self.action(on_grid(interior), adjoint=adjoint).index_select(0, support)

        def precondition(interior):
            return self.precondition(on_grid(interior), adjoint=adjoint).index_select(0, support)

        # A maps exterior current to itself while A^H couples outward from the support.
        target = rhs.index_select(0, support)
        if not adjoint and not from_incident:
            known = rhs.clone().index_fill_(0, support, 0)
            target = target-self.action(known).index_select(0, support)
        seed = None if initial is None else initial.index_select(0, support)
        reduced, iterations = _gmres(action, precondition, target, seed, limit,
                                     maxiter, restart, check_every, self.counts, deadline,
                                     right_preconditioning=True)
        full = on_grid(reduced)
        boundary = rhs.index_select(0, exterior)
        if adjoint:
            boundary = boundary-self.action(full, adjoint=True).index_select(0, exterior)
        full.index_copy_(0, exterior, boundary)
        self.counts["support_reduced_RHS"] += rhs.shape[1]
        return full, iterations

    def solve_forward(self, incident, **options):
        """Solve against X B for the original volume-current equation."""
        return self._solve(incident, from_incident=True, **options)

    def solve(self, rhs, **options):
        """Solve against an arbitrary RHS on the original full grid."""
        return self._solve(rhs, **options)

    @torch.no_grad()
    def _solve(self, rhs, *, adjoint=False, from_incident=False, initial=None, rtol=1e-8,
               atol=0., maxiter=192, restart=48, check_every=4, rhs_chunk=None, deadline=None):
        if (not math.isfinite(rtol) or not math.isfinite(atol) or min(rtol, atol) < 0
                or rtol == atol == 0 or min(restart, check_every) < 1 or maxiter < 0
                or (rhs_chunk is not None and rhs_chunk < 1)
                or (deadline is not None and not math.isfinite(deadline))):
            raise ValueError("Invalid residual tolerances or Krylov budget")
        if adjoint and from_incident:
            raise ValueError("Use an explicit arbitrary RHS for an adjoint solve")
        _sync(self.device)
        memory_start = _memory(self.device, start=True)
        start, cpu_start = perf_counter(), process_time()
        prior = self.counts.copy()
        self.solve_calls += 1
        cuda_start = cuda_end = None
        if self.device.type == "cuda":
            cuda_start, cuda_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            cuda_start.record(torch.cuda.current_stream(self.device))
        b = self._tensor(rhs, self.dtype)
        if b.ndim != 2 or b.shape[0] != self.green.n or b.shape[1] == 0 or not bool(torch.isfinite(b).all()):
            raise ValueError("Expected a finite, nonempty pixels-by-RHS block")
        if from_incident:
            b = self.material[:, None] * b
        if initial is not None:
            initial = self._tensor(initial, self.dtype)
            if initial.shape != b.shape or not bool(torch.isfinite(initial).all()):
                raise ValueError("Initial solution must be finite and match the RHS")
        rhs_norm = _norm(b)
        threshold = (rtol * rhs_norm).clamp_min(atol)
        krylov_rows = self.green.n if self._support is None else self._support.numel()
        restart = min(restart, krylov_rows, max(1, maxiter))
        chunk = self._chunk_width(b.shape[1], restart, rhs_chunk)
        solution = torch.empty_like(b)
        absolute = torch.empty_like(rhs_norm)
        iterations = torch.empty(b.shape[1], device=self.device, dtype=torch.long)

        def action(value):
            return self.action(value, adjoint=adjoint)

        def precondition(value):
            return self.precondition(value, adjoint=adjoint)

        for offset in range(0, b.shape[1], chunk):
            columns = slice(offset, offset + chunk)
            target = b[:, columns]
            seed = None if initial is None else initial[:, columns]
            if deadline is not None and perf_counter() >= deadline:
                solved = torch.zeros_like(target) if seed is None else seed
                iterations[columns] = 0
                self.counts["deadline_unstarted_RHS"] += target.shape[1]
            elif self.method == "dense_lu":
                solved = torch.linalg.lu_solve(self.lu, self.pivots, target, adjoint=adjoint)
                self.counts["dense_LU_adjoint_RHS" if adjoint else "dense_LU_forward_RHS"] += target.shape[1]
                iterations[columns] = 0
            elif self.method == "fft_bicgstab":
                solved, iterations[columns] = _bicgstab(
                    action, target, seed, threshold[columns], maxiter, check_every, self.counts, deadline)
            elif self._support is not None:
                solved, iterations[columns] = self._restricted_gmres(
                    target, seed, threshold[columns], maxiter, restart, check_every, deadline,
                    adjoint=adjoint, from_incident=from_incident)
            else:
                solved, iterations[columns] = _gmres(
                    action, precondition, target, seed, threshold[columns], maxiter, restart, check_every,
                    self.counts, deadline, right_preconditioning=self.factor is not None)
            solution[:, columns] = solved
            absolute[columns] = _norm(target - action(solved))
            self.counts["final_original_residual_RHS"] += target.shape[1]

        relative = absolute / torch.where(rhs_norm > 0, rhs_norm, 1)
        qualified = torch.isfinite(absolute) & (absolute <= threshold)
        converged = bool(qualified.all())
        if cuda_end is not None:
            cuda_end.record(torch.cuda.current_stream(self.device))
        _sync(self.device)
        finished = perf_counter()
        counts = {name: value - prior[name] for name, value in self.counts.items() if value != prior[name]}
        ledger = {
            "method": self.method, "backend": self.backend, "device": str(self.device),
            "dtype": str(self.dtype), "adjoint": adjoint, "rhs_count": b.shape[1],
            "rhs_chunk": chunk, "rtol": rtol, "atol": atol, "maxiter": maxiter, "restart": restart,
            "krylov_grid_rows": krylov_rows,
            "solve_index": self.solve_calls, "initial_supplied": initial is not None,
            "wall_seconds": finished - start, "cpu_seconds": process_time() - cpu_start,
            "counts": counts,
            "deadline_exceeded": deadline is not None and finished >= deadline,
            "cuda_stream_elapsed_seconds": None if cuda_end is None else cuda_start.elapsed_time(cuda_end) / 1000,
            "memory_start": memory_start, "memory_end": _memory(self.device),
        }
        return WaveResult(solution, relative, absolute, qualified, iterations, converged, self.method, ledger)
