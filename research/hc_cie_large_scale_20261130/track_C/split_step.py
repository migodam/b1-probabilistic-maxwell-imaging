"""Independent development probe for resolving visible/dark CIE stiffness."""
from __future__ import annotations

import torch

from vl_current import TINY, square


def shared_born_initializer(p):
    """Fit one real Born material across illuminations, then retain its dark current."""
    chi = p.start
    residual = p.receive(chi[:, :, None] * p.B) - p.Y
    for _ in range(10):
        state = p.backproject(residual)
        gradient = (p.B.conj() * state).real.sum(dim=-1)
        change = p.receive(gradient[:, :, None] * p.B)
        slope = gradient.square().sum(dim=1)
        size = slope / square(change).sum(dim=(1, 2)).clamp_min(TINY)
        direction = p.box(chi - size[:, None] * gradient) - chi
        field = p.receive(direction[:, :, None] * p.B)
        step = (-(residual.conj() * field).real.sum(dim=(1, 2))
                / square(field).sum(dim=(1, 2)).clamp_min(TINY)).clamp(0., 1.)
        residual = residual + step[:, None, None] * field
        chi = chi + step[:, None] * direction
    proposed = chi[:, :, None] * p.B
    return chi, p.visibility.current + proposed - p.visibility.project(proposed)


def preconditioned_current_step(p, current, material, wave, beta, mix):
    """Solve the receive-normal part analytically before the original CIE line step."""
    field, data, state = wave
    x = material[:, :, None]
    factor = (1. + beta[:, :, None] * x).reciprocal()
    raw = p.backproject(data)
    weighted = state * factor.square()
    g0, ga = p.lossless.adjoint_pair(p.lossy, x * weighted)
    g = raw / p.y2[:, None, None] + (weighted - g0) / p.b2[:, None, None]
    proposal = g + mix * (g0 - ga) / p.b2[:, None, None]
    diagonal = (1. - p.lossless.kernel[:, 0, 0][:, None, None] * x) * factor
    shift = square(diagonal).mean(dim=1) / p.b2[:, None]
    shift = shift[:, None, :].clamp_min(TINY)
    spectrum = p.visibility.squared_singular_values / p.y2[:, None, None]
    basis = p.visibility.right

    def precondition(direction):
        coefficients = basis.mH @ direction.transpose(1, 2).unsqueeze(-1)
        gain = -spectrum / (shift * (spectrum + shift))
        shifted = (basis @ (coefficients * gain[:, :, :, None])).squeeze(-1).transpose(1, 2)
        return direction / shift + shifted

    d = precondition(proposal)
    exact = precondition(g)
    alignment = (g.conj() * d).real.sum(dim=(1, 2))
    reference_alignment = (g.conj() * exact).real.sum(dim=(1, 2))
    d = torch.where((alignment > .2 * reference_alignment)[:, None, None], d, exact)
    dp = p.receive(d)
    de = p.lossless.apply(d)
    ds = factor * (d - x * de)
    curvature = square(dp).sum(dim=(1, 2)) / p.y2 + square(ds).sum(dim=(1, 2)) / p.b2
    slope = (g.conj() * d).real.sum(dim=(1, 2))
    step = (slope.clamp_min(0.) / curvature.clamp_min(TINY))[:, None, None]
    update = step * d
    moved = current - update
    data = data - step * dp
    field = field - step * de
    return moved, update, raw, (field, data, moved - x * field)


def split_current_step(p, current, material, wave, beta, mix):
    """Minimize the original CIE quadratic on one visible and one dark line."""
    field, data, state = wave
    x = material[:, :, None]
    factor = (1. + beta[:, :, None] * x).reciprocal()
    raw = p.backproject(data)
    weighted = state * factor.square()
    g0, ga = p.lossless.adjoint_pair(p.lossy, x * weighted)
    g = raw / p.y2[:, None, None] + (weighted - g0) / p.b2[:, None, None]
    virtual = g + mix * (g0 - ga) / p.b2[:, None, None]
    visible = p.visibility.project(g)
    dark = virtual - p.visibility.project(virtual)
    true_dark = g - visible
    slope = (g.conj() * dark).real.sum(dim=(1, 2))
    stable = slope > .2 * square(true_dark).sum(dim=(1, 2))
    dark = torch.where(stable[:, None, None], dark, true_dark)

    def actions(direction):
        port = p.receive(direction)
        wave = p.lossless.apply(direction)
        return port, wave, factor * (direction - x * wave)

    pv, ev, sv = actions(visible)
    pd, ed, sd = actions(dark)

    def weighted_inner(p1, q1, p2, q2):
        return ((p1.conj() * q1).real.sum(dim=(1, 2)) / p.y2
                + (p2.conj() * q2).real.sum(dim=(1, 2)) / p.b2)

    a = weighted_inner(pv, pv, sv, sv).clamp_min(TINY).sqrt()
    b = weighted_inner(pd, pd, sd, sd).clamp_min(TINY).sqrt()
    cross = (weighted_inner(pv, pd, sv, sd) / (a * b)).clamp(-1., 1.)
    gv = (g.conj() * visible).real.sum(dim=(1, 2)) / a
    gd = (g.conj() * dark).real.sum(dim=(1, 2)) / b
    denom = 1. - cross.square()
    regular = denom > 1e-4
    safe = denom.clamp_min(1e-4)
    use_v = gv.abs() >= gd.abs()
    av = torch.where(regular, (gv - cross * gd) / safe, torch.where(use_v, gv, 0.)) / a
    ad = torch.where(regular, (gd - cross * gv) / safe, torch.where(use_v, 0., gd)) / b
    av, ad = av[:, None, None], ad[:, None, None]
    update = av * visible + ad * dark
    current = current - update
    field = field - av * ev - ad * ed
    data = data - av * pv - ad * pd
    return current, update, raw, (field, data, current - x * field)
