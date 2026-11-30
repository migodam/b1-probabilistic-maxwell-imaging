"""Matrix-free scalar-TM forward solves on the exact nonzero material support."""

import math

from scipy.fft import next_fast_len
import torch

from gpu_solver import SolveResult, TorchGreen, _batched_gmres, as_tensor


def _norm(x):
    return torch.linalg.vector_norm(x, dim=0)


def _inner(left, right):
    return (left.conj() * right).sum(dim=0)


def _support_operator(green, active, values):
    """Re-embed the exact Toeplitz lags on the bounding box of the support."""
    h, w = green.shape
    iy, ix = active // w, active % w
    bounds = torch.stack((iy.amin(), iy.amax(), ix.amin(), ix.amax())).tolist()
    y0, y1, x0, x1 = bounds
    shape = y1 - y0 + 1, x1 - x0 + 1
    crop_n = math.prod(shape)
    if shape == (h, w):
        quadrant, local = green, active
    else:
        local = (iy - y0) * shape[1] + ix - x0
        dy = torch.arange(1 - shape[0], shape[0], device=green.device)
        dx = torch.arange(1 - shape[1], shape[1], device=green.device)
        pad = tuple(next_fast_len(2 * size - 1) for size in shape)
        kernel = green.kernel.new_zeros(pad)
        kernel[dy[:, None] % pad[0], dx[None, :] % pad[1]] = green.kernel[
            dy[:, None] % green.pad[0], dx[None, :] % green.pad[1]]
        quadrant = TorchGreen(kernel, shape, green.counts, device=green.device, dtype=green.dtype)
        green.counts["pressure_crop_kernel_builds"] += 1
    green.counts["pressure_fft_grid_cells"] += crop_n
    green.counts["pressure_fft_padded_cells"] += math.prod(quadrant.pad)

    def embed(compact):
        if active.numel() == crop_n:
            return compact
        grid = compact.new_zeros((crop_n,) + compact.shape[1:])
        grid.index_copy_(0, local, compact)
        return grid

    def restrict(grid):
        return grid if active.numel() == crop_n else grid.index_select(0, local)

    def action(compact):
        green.counts["pressure_compact_operator_RHS"] += compact.shape[1]
        return compact - values[:, None] * restrict(quadrant.apply(embed(compact)))

    def periodic_preconditioner():
        apply = quadrant.circulant_preconditioner(embed(values))
        return lambda residual: restrict(apply(embed(residual)))

    return action, periodic_preconditioner


def _bicgstab(action, rhs, guess, jacobi, threshold, iterations, check_every, counts):
    """Independent right-preconditioned BiCGSTAB recurrences batched by source."""
    best = torch.zeros_like(rhs) if guess is None else guess.clone()
    residual = rhs if guess is None else rhs - action(best)
    best_error = _norm(residual)
    source = (best_error > threshold).nonzero().flatten()
    if source.numel() == 0 or iterations == 0:
        return best, best_error, 0

    target, limit = rhs[:, source], threshold[source]
    r = residual[:, source]
    x, shadow = best[:, source], r
    shadow_norm = _norm(shadow)
    p, v = torch.zeros_like(r), torch.zeros_like(r)
    rho_prior = torch.ones_like(limit, dtype=rhs.dtype)
    alpha, omega = rho_prior, rho_prior
    alive = torch.ones_like(limit, dtype=torch.bool)
    eps = 16 * torch.finfo(rhs.real.dtype).eps
    tiny = torch.finfo(rhs.real.dtype).tiny

    for step in range(1, iterations + 1):
        width = source.numel()
        counts["pressure_bicgstab_batch_iterations"] += 1
        counts["pressure_bicgstab_iteration_RHS"] += width
        rho = _inner(shadow, r)
        r_norm = _norm(r)
        valid_rho = (alive & (r_norm > limit) & torch.isfinite(rho)
                     & (rho.abs() > eps * shadow_norm * r_norm))
        beta = (rho / torch.where(valid_rho, rho_prior, 1)) * (
            alpha / torch.where(valid_rho, omega, 1))
        p = torch.where(valid_rho, r + beta * (p - omega * v), 0)
        z = jacobi * p
        v = action(z)
        denominator = _inner(shadow, v)
        valid_first = valid_rho & torch.isfinite(denominator) & (
            denominator.abs() > eps * shadow_norm * _norm(v))
        alpha = torch.where(valid_first, rho, 0) / torch.where(valid_first, denominator, 1)
        trial = x + alpha * z
        s = torch.where(valid_first, r - alpha * v, 0)
        s_norm = _norm(s)
        remaining = valid_first & (s_norm > limit)
        y = jacobi * torch.where(remaining, s, 0)
        t = action(y)
        t_norm = _norm(t)
        projection = _inner(t, s)
        valid_second = (remaining & torch.isfinite(projection) & (t_norm.square() > tiny)
                        & (projection.abs() > eps * t_norm * s_norm))
        omega = torch.where(valid_second, projection, 0) / torch.where(valid_second, t_norm.square(), 1)
        x = torch.where(valid_first, trial + omega * y, x)
        r = torch.where(valid_second, s - omega * t, 0)
        rho_prior, alive = rho, valid_second

        if step != 1 and step % check_every != 0 and step != iterations:
            continue
        exact = target - action(x)
        error = _norm(exact)
        paid = torch.isfinite(error) & (error < best_error[source])
        best[:, source] = torch.where(paid, x, best[:, source])
        best_error[source] = torch.where(paid, error, best_error[source])
        counts["pressure_bicgstab_true_residual_checks"] += width
        keep = (alive & (best_error[source] > limit)).nonzero().flatten()
        if keep.numel() == width:
            continue
        counts["pressure_bicgstab_removed_RHS"] += width - keep.numel()
        if keep.numel() == 0:
            return best, best_error, step
        source = source[keep]
        target, limit = target[:, keep], limit[keep]
        x, r, p, v, shadow = x[:, keep], r[:, keep], p[:, keep], v[:, keep], shadow[:, keep]
        shadow_norm, rho_prior = shadow_norm[keep], rho_prior[keep]
        alpha, omega, alive = alpha[keep], omega[keep], alive[keep]
    return best, best_error, iterations


@torch.no_grad()
def solve_supported(material, B, green, rtol=1e-8, *, atol=0., initial=None,
                    bicgstab_maxiter=256, gmres_restart=64, gmres_restarts=5, check_every=8,
                    basis_budget_bytes=192 * 1024**2):
    """Solve (I - X G) J = X B and certify each source on the original full grid.

    B and the optional initial current have shape (n, n_src). Material support
    is the set of exactly nonzero values and excludes no nonzero material.
    Each Green instance determines the equation solved by this call.
    """
    if (not math.isfinite(rtol) or not math.isfinite(atol) or min(rtol, atol) < 0
            or rtol == atol == 0 or min(gmres_restart, check_every, basis_budget_bytes) < 1
            or min(gmres_restarts, bicgstab_maxiter) < 0):
        raise ValueError("Invalid pressure-solver tolerances or iteration budgets")
    if isinstance(material, torch.Tensor) and material.is_complex():
        raise ValueError("Expected a real scalar material")
    m = as_tensor(material, device=green.device, dtype=green.real_dtype)
    field = as_tensor(B, device=green.device, dtype=green.dtype)
    if m.shape != (green.n,) or field.ndim != 2 or field.shape[0] != green.n or field.shape[1] < 1:
        raise ValueError("Expected one material per cell and an incident field per source")
    if not bool(torch.isfinite(m).all() & torch.isfinite(field).all()):
        raise ValueError("The material and incident field must be finite")
    if initial is not None:
        initial = as_tensor(initial, device=green.device, dtype=green.dtype)
        if initial.shape != field.shape or not bool(torch.isfinite(initial).all()):
            raise ValueError("Initial currents must be finite and match the incident field")

    counts = green.counts
    counts["physical_forward_RHS"] += field.shape[1]
    active = m.ne(0).nonzero().flatten()
    values = m.index_select(0, active)
    rhs = values[:, None] * field.index_select(0, active)
    rhs_norm = _norm(rhs)
    limit = (rtol * rhs_norm).clamp_min(atol)
    normalizer = torch.where(rhs_norm > 0, rhs_norm, 1)
    current = torch.zeros_like(field)
    counts["pressure_active_cells"] += active.numel()
    if not bool((rhs_norm > 0).any()):
        return SolveResult(current, rhs_norm, rhs_norm, torch.ones_like(limit, dtype=torch.bool),
                           True, 0, "zero")

    action, periodic_preconditioner = _support_operator(green, active, values)
    diagonal = 1 - values[:, None] * green.diagonal
    valid = torch.isfinite(diagonal) & (diagonal.abs() > torch.finfo(m.dtype).eps)
    jacobi = torch.where(valid, diagonal, 1).reciprocal()
    compact_initial = None if initial is None else torch.where(rhs_norm > 0, initial[active], 0)
    solution, error, steps = _bicgstab(action, rhs, compact_initial, jacobi, limit,
                                       bicgstab_maxiter, check_every, counts)
    method = "bicgstab_supported" if bicgstab_maxiter else "initial_supported"
    unresolved = (~torch.isfinite(error) | (error > limit)).nonzero().flatten()
    if unresolved.numel() and gmres_restarts:
        sub_rhs = rhs[:, unresolved]
        vectors = max(1, basis_budget_bytes // (sub_rhs.numel() * sub_rhs.element_size()) - 1)
        restart = min(gmres_restart, active.numel(), vectors)
        # The preconditioner acts and projects only on this exact support.
        recovered, extra = _batched_gmres(action, sub_rhs, solution[:, unresolved],
                                          periodic_preconditioner(), limit[unresolved], counts,
                                          restart, gmres_restarts, check_every)
        solution[:, unresolved] = recovered
        steps += extra
        method = (method + "+circulant_gmres" if bicgstab_maxiter else "circulant_gmres_supported")

    current.index_copy_(0, active, solution)
    nonzero_rhs = (rhs_norm > 0).nonzero().flatten()
    auditing_current = current.index_select(1, nonzero_rhs)
    incident = field.index_select(1, nonzero_rhs)
    residual = auditing_current - m[:, None] * (incident + green.apply(auditing_current))
    error = torch.zeros_like(rhs_norm)
    error[nonzero_rhs] = _norm(residual)
    error = torch.where(torch.isfinite(error), error, torch.inf)
    qualified = torch.isfinite(error) & (error <= limit)
    converged = bool(qualified.all())
    counts["physical_state_residual_checks"] += field.shape[1]
    if not converged:
        counts["physical_failed_solves"] += 1
    return SolveResult(current, error / normalizer, error, qualified, converged, steps, method)
