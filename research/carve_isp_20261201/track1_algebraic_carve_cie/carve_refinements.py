"""Self-term cancellation and public algebraic diagnostics for signed Carve."""
from time import perf_counter

import torch

from carve_physics import UnqualifiedSolve
from gpu_solver import _trial_scales


def distorted_diagonal(context, resolver, deadline, *, chunk=32):
    """Exact diagonal of G_b = G_0 + G_0 A_b^-1 X_b G_0 using the one factor."""
    green = context.green0
    n = green.n
    if resolver.engine is None:
        return green.diagonal.repeat(n)
    indices = torch.arange(n, device=context.device)
    y, x = indices.div(green.shape[1], rounding_mode="floor"), indices.remainder(green.shape[1])
    diagonal = green.diagonal.repeat(n)
    for start in range(0, n, chunk):
        columns = slice(start, start+chunk)
        col_y, col_x = y[columns], x[columns]
        dy = (y[:, None]-col_y).remainder(green.pad[0])
        dx = (x[:, None]-col_x).remainder(green.pad[1])
        g_columns = green.kernel[dy, dx]
        result = resolver.solve(g_columns, deadline, label="distorted_diagonal", incident=True)
        # The discrete scalar kernel is complex symmetric. Reciprocity here uses transpose.
        diagonal[columns] += (g_columns*result.solution).sum(0)
    return diagonal


def self_term_shift(context, resolver, deadline, *, max_cells):
    """Return a candidate complex shift, or an explicit bounded-cost fallback reason."""
    if resolver.engine is not None and context.case.n > max_cells:
        return None, "self_term_exact_cell_cap"
    if perf_counter() >= deadline:
        return None, "self_term_unstarted_deadline"
    try:
        shift = -distorted_diagonal(context, resolver, deadline)
    except UnqualifiedSolve as exc:
        return None, str(exc)
    return shift, None


def denominator_min(shift, lower, upper):
    """Minimum of |1+t d| over a real interval, independently at each pixel."""
    if not shift.is_complex():
        return torch.minimum(1+shift*lower, 1+shift*upper)
    square = shift.abs().square().clamp_min(torch.finfo(shift.real.dtype).tiny)
    d = (-shift.real/square).clamp(lower, upper)
    return (1+shift*d).abs()


def complex_readout(q, field, previous, background, lower, upper, shift, scale, ctx):
    """Exact stationary candidates of the real rational state objective, plus weak prior descent."""
    weights = ctx.ws*scale**2
    a = (weights*field.abs().square()).sum(1)
    b = (weights*(field.conj()*q).real).sum(1)
    c = (weights*q.abs().square()).sum(1)
    p, t = shift.abs().square(), shift.real

    def value(d):
        num = (c+d*(a*d-2*b)).clamp_min(0)
        den = 1+d*(2*t+p*d)
        return .5*(num/den).sum(-1)+ctx.reg.value(background+d)

    # N'D-ND' = 2*(A d²+B d+C).
    A, B, C = a*t+b*p, a-c*p, -b-c*t
    epsilon = torch.finfo(previous.dtype).eps
    tiny = torch.finfo(previous.dtype).tiny
    threshold = epsilon*torch.maximum(torch.maximum(A.abs(), B.abs()), C.abs()).clamp_min(tiny)
    quad, linear = A.abs() > threshold, B.abs() > threshold
    discr = B.square()-4*A*C
    root = discr.clamp_min(0).sqrt()
    qfit = -.5*(B+torch.copysign(root,B))
    root1 = torch.where(quad, qfit/torch.where(quad,A,1), -C/torch.where(linear,B,1))
    good = qfit.abs() > threshold
    root2 = C/torch.where(good,qfit,1)
    root1 = torch.where(torch.where(quad, discr >= 0, linear), root1, previous).clamp(lower, upper)
    root2 = torch.where(quad & (discr >= 0) & good, root2, previous).clamp(lower, upper)
    # The state term is separable, so choose the best candidate at each pixel.
    choices = torch.stack((previous,lower,upper,root1,root2))
    separable = (c+choices*(a*choices-2*b)).clamp_min(0)/(1+choices*(2*t+p*choices))
    state_best = choices.gather(0, separable.argmin(dim=0, keepdim=True))[0]
    pair = torch.stack((previous,state_best))
    vals = value(pair)
    take = torch.isfinite(vals[1]) & (vals[1] < vals[0])
    current = torch.where(take,state_best,previous)
    current_value = torch.where(take,vals[1],vals[0])
    older, accel = current, 1.
    for _ in range(3):
        next_accel = .5*(1+(1+4*accel**2)**.5)
        d = (current+(accel-1)/next_accel*(current-older)).clamp(lower, upper)
        den = 1+d*(2*t+p*d)
        gradient = (d*(A*d+B)+C)/den.square()
        derivative = (2*A*d+B)/den.square()-4*(t+p*d)*gradient/den
        _, prior_grad = ctx.reg.value_grad(background+d)
        metric = derivative.abs()+ctx.reg.curvature_bound
        trials = (d-_trial_scales(d.device,d.dtype)[:,None]
                  *(gradient+prior_grad)/metric.clamp_min(tiny)).clamp(lower,upper)
        values = value(trials)
        values = torch.where(torch.isfinite(values),values,torch.inf)
        winner = values.argmin().reshape(1)
        v, m = values.index_select(0,winner)[0],trials.index_select(0,winner)[0]
        take = v < current_value
        older,current = current,torch.where(take,m,current)
        current_value,accel = torch.where(take,v,current_value),next_accel
    ctx.counts["complex_material_readouts"] += 1
    ctx.counts["material_readouts"] += 1
    ctx.counts["material_fista_steps"] += 3
    ctx.counts["material_gradient_evaluations"] += 3
    ctx.counts["material_value_evaluations"] += 14
    return current
