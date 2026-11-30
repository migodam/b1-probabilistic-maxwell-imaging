"""Differentiable original-frequency Maxwell solve for held-out-source supervision.

The primal and adjoint solves run matrix-free. Autograd uses the implicit
state derivative, so iterations and recovery choices are not differentiated.
"""
from __future__ import annotations

import torch

from vl_current import square


def _safe_div(a, b, active):
    valid = active & (b.abs() > 1e-28) & torch.isfinite(b) & torch.isfinite(a)
    return torch.where(valid, a / torch.where(valid, b, 1), 0)


def _dot(a, b):
    return (a.conj() * b).sum(dim=1, keepdim=True)


def _norm2(x):
    return square(x).sum(dim=1, keepdim=True)


def solve_state(green, chi, rhs, *, adjoint=False, tol=2e-5, iters=36, initial=None):
    x = chi[:, :, None]

    def action(v):
        if adjoint:
            return v - green.apply(x * v, adjoint=True)
        return v - x * green.apply(v)

    shape = rhs.shape
    counts = green.counts
    name = "adjoint" if adjoint else "forward"
    counts[f"training_Maxwell_{name}_RHS"] += shape[0] * shape[-1]

    if initial is None:
        sol = torch.zeros_like(rhs)
        r = rhs
    else:
        sol = initial
        r = rhs - action(initial)
    normalizer = _norm2(rhs)
    threshold = tol * tol * normalizer.clamp_min(1e-28)
    diag = 1. - x * green.kernel[:, 0, 0][:, None, None]
    invdiag = (diag.conj() if adjoint else diag).reciprocal()
    active = (_norm2(r) > threshold) & (normalizer > 0)
    for cycle_start in range(0, iters, 8):
        if not bool(active.any()):
            break
        shadow = r
        prior = torch.ones_like(r[:, :1, :])
        alpha = prior
        omega = prior
        direction = torch.zeros_like(r)
        applied = torch.zeros_like(r)
        for _ in range(min(8, iters - cycle_start)):
            rho = _dot(shadow, r)
            beta = _safe_div(rho * alpha, prior * omega, active)
            direction = r + beta * (direction - omega * applied)
            step = torch.where(active, invdiag * direction, 0)
            applied = action(step)
            alpha = _safe_div(rho, _dot(shadow, applied), active)
            rest = r - alpha * applied
            alpha_sol = sol + alpha * step
            shorter = (_norm2(rest) <= threshold) & active
            step_n = torch.where(active & ~shorter, invdiag * rest, 0)
            wt = action(step_n)
            omega = _safe_div(_dot(wt, rest), _norm2(wt), active & ~shorter)
            trial = alpha_sol + omega * step_n
            r_next = rest - omega * wt
            keep = torch.isfinite(r_next).all(dim=1, keepdim=True) & torch.isfinite(trial).all(dim=1, keepdim=True)
            sol = torch.where(keep, trial, sol)
            r = torch.where(keep, r_next, r)
            active = (_norm2(r) > threshold) & (normalizer > 0)
            prior = rho
            counts[f"training_BiCGSTAB_{name}_steps"] += 1
        r = rhs - action(sol)
        active = (_norm2(r) > threshold) & (normalizer > 0)

    err = _norm2(rhs - action(sol))
    failed = (~torch.isfinite(err) | (err > threshold)).squeeze(dim=1)
    if bool(failed.any()):
        # Rare near-resonant cases use the same physical matrix in dense form.
        sol = sol.clone()
        for sample in failed.any(dim=1).nonzero().flatten().tolist():
            failed_source = failed[sample].nonzero().flatten()
            matrix = -x[sample] * green.dense(sample)
            matrix.diagonal().add_(1)
            target = rhs[sample].index_select(1, failed_source)
            solved = torch.linalg.solve(matrix.mH if adjoint else matrix, target)
            sol[sample, :, failed_source] = solved
            counts[f"training_dense_LU_{name}"] += 1
            counts[f"training_dense_RHS_{name}"] += failed_source.numel()
        err = _norm2(rhs - action(sol))
    errors = (err / normalizer.clamp_min(1e-28)).sqrt().squeeze(dim=1)
    if not bool((errors <= 3. * tol).all()):
        worst = float(errors.max().detach().cpu())
        raise RuntimeError(f"Original {name} state solve failed, max relative residual {worst:.4g}")
    if initial is not None:
        counts[f"training_maxwell_{name}_warm_starts"] += shape[0]
    return sol, errors


class ImplicitCurrent(torch.autograd.Function):
    @staticmethod
    def forward(ctx, chi, B, green):
        ctx.green = green
        ctx.tol = 3e-10 if B.dtype == torch.complex128 else 2e-5
        rhs = chi[:, :, None] * B
        solved = support_factor(green, chi, rhs, ctx.tol) if rhs.device.type == "cuda" else None
        if solved is None:
            J, residual = solve_state(green, chi, rhs, tol=ctx.tol)
            ctx.factor = None
        else:
            J, residual, ctx.factor = solved
        total = B + green.apply(J)
        ctx.save_for_backward(chi, total)
        ctx.mark_non_differentiable(residual)
        return J, residual

    @staticmethod
    def backward(ctx, upstream, _):
        chi, total = ctx.saved_tensors
        x = support_adjoint(ctx.green, chi, upstream, ctx.factor, ctx.tol)
        if x is None:
            x, _ = solve_state(ctx.green, chi, upstream, adjoint=True, tol=ctx.tol)
        return (total.conj() * x).real.sum(dim=-1), None, None


def _relative_residual(rhs, defect):
    return (_norm2(defect) / _norm2(rhs).clamp_min(1e-28)).sqrt().squeeze(dim=1)


def _put_supported(values, ids, rhs):
    target = torch.zeros_like(rhs)
    return target.scatter(1, ids[:, :, None].expand_as(values), values)


def support_factor(green, chi, rhs, tol):
    # Exactly eliminate the zero-contrast rows. The same LU factors can
    # backpropagate any masked port loss by solving the Hermitian system.
    support = chi.ne(0)
    side = max(1, int(support.sum(dim=1).max()))
    if side > 1050:
        return None
    indices = support.to(torch.int32).argsort(dim=1, descending=True, stable=True)[:, :side]
    active = support.gather(1, indices)
    row, col = indices // green.shape[1], indices % green.shape[1]
    i = (row[:, :, None] - row[:, None, :]) % green.pad[0]
    j = (col[:, :, None] - col[:, None, :]) % green.pad[1]
    sample = torch.arange(chi.shape[0], device=chi.device)[:, None, None]
    local = green.kernel[sample, i, j]
    matrix = torch.where(active[:, :, None] & active[:, None, :],
                         -chi.gather(1, indices)[:, :, None] * local, 0)
    matrix.diagonal(dim1=1, dim2=2).add_(1)
    factor, pivots, statuses = torch.linalg.lu_factor_ex(matrix)
    green.counts["training_support_LU"] += chi.shape[0]
    green.counts["training_support_LU_padded_entries"] += matrix.numel()
    if bool(statuses.ne(0).any()):
        return None
    target = indices[:, :, None].expand(-1, -1, rhs.shape[-1])
    solved = torch.linalg.lu_solve(factor, pivots, rhs.gather(1, target))
    current = _put_supported(torch.where(active[:, :, None], solved, 0), indices, rhs)
    error = _relative_residual(rhs, current - chi[:, :, None] * green.apply(current) - rhs)
    green.counts["training_support_LU_forward_RHS"] += rhs.shape[0] * rhs.shape[-1]
    if not bool((error <= tol).all()):
        return None
    return current, error, (factor, pivots, indices, active)


def support_adjoint(green, chi, rhs, cache, tol):
    if cache is None:
        return None
    factor, pivots, indices, active = cache
    target = indices[:, :, None].expand(-1, -1, rhs.shape[-1])
    solved = torch.linalg.lu_solve(factor, pivots, rhs.gather(1, target), adjoint=True)
    within = _put_supported(torch.where(active[:, :, None], solved, 0), indices, rhs)
    x = chi[:, :, None]
    halo = rhs + green.apply(x * within, adjoint=True)
    adjoint = torch.where(chi[:, :, None] != 0, within, halo)
    residual = adjoint - green.apply(x * adjoint, adjoint=True) - rhs
    error = _relative_residual(rhs, residual)
    green.counts["training_support_LU_adjoint_RHS"] += rhs.shape[0] * rhs.shape[-1]
    return adjoint if bool((error <= tol).all()) else None


def predict_all(chi, B, S, green):
    J, residual = ImplicitCurrent.apply(chi, B, green)
    green.counts["training_all_port_RHS"] += J.shape[0] * J.shape[-1]
    return S @ J, residual
