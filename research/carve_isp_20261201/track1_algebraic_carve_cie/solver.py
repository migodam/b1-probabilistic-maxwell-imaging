"""Signed nonlinear Differential-CIE with public stone construction and original-model audits."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter, process_time

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from carve_physics import Budget, DistortedGreen, OriginalContext, OriginalLedger, UnqualifiedSolve
from carve_refinements import complex_readout, denominator_min, self_term_shift
from carve_policy import (BAND_ENERGY_SHARE, STALL_RELATIVE_GAIN, assess_update,
                          dark_next_band_share)
from engine.shared import host
from engine.va_cie import VisibleCurrentSpace, coefficient_delta
from gpu_solver import TorchPorts, _trial_scales, as_tensor
from physics_avl_cie import _inner, _norm2, _sync, receiver_modes


ARMS = ("carve", "carve_air", "carve_affine", "carve_linear", "carve_no_refresh", "carve_adaptive", "carve_dnie_weight", "carve_common_origin")
STAGE_THRESHOLD = 1e-3
SHIFT_MARGIN = .25
SELF_TERM_MAX_CELLS = 1024
SELF_TERM_MAX_TIME_FRACTION = .12


def signed_shift(lower, upper, cap, margin=SHIFT_MARGIN):
    """Unique bounded minimax of the local real modified contrast over [lower, upper]."""
    a, c = -lower, upper
    tiny = torch.finfo(a.dtype).tiny
    safe_lower = (-(1-margin) / c.clamp_min(tiny)).clamp_min(-cap)
    safe_upper = ((1-margin) / a.clamp_min(tiny)).clamp_max(cap)
    balance = (c-a) / (2*a*c).clamp_min(tiny)
    return balance.clamp(safe_lower, safe_upper)


def _small_stones(ctx, fit):
    """Shapes and amplitudes derived only from training ports and public grid coordinates."""
    observed = torch.where(fit, ctx.ports.Y, 0)
    adjoint = ctx.ports.adjoint(observed)
    cells = host((ctx.B.conj()*adjoint).sum(1).abs()).reshape(ctx.case.shape)
    h, w = ctx.case.shape
    blob = gaussian_filter(cells, sigma=max(1., min(h, w)/24.), mode="nearest")
    peak = np.asarray(np.unravel_index(blob.argmax(), blob.shape))
    yy, xx = np.indices(blob.shape, dtype=np.float64)
    radial = ((yy-peak[0])/h)**2+((xx-peak[1])/w)**2
    secondary_image = np.where(radial >= .12**2, blob, -np.inf)
    secondary = np.asarray(np.unravel_index(secondary_image.argmax(), blob.shape))
    second_radial = ((yy-secondary[0])/h)**2+((xx-secondary[1])/w)**2
    total = blob.sum()
    center = np.asarray([(yy*blob).sum(), (xx*blob).sum()])/max(total, np.finfo(float).tiny)
    dx, dy = (xx-center[1])/w, (yy-center[0])/h
    cloud = np.stack((dy.ravel(), dx.ravel()), axis=1)
    covariance = (cloud.T*blob.ravel())@cloud/max(total, np.finfo(float).tiny)
    eig, directions = np.linalg.eigh(covariance)
    distance = ((cloud@directions)**2/np.maximum(2.0*eig, .09**2)).sum(1)
    ellipse = (distance.reshape(h, w) < 1).astype(np.float64)
    double = ((radial <= .14**2) | (second_radial <= .12**2)).astype(np.float64)
    normalized = blob/max(float(blob.max()), np.finfo(float).tiny)
    envelope = (gaussian_filter(blob, sigma=min(h,w)/12.) >= .36*blob.max()).astype(float)
    block = np.zeros_like(blob)
    for ys in np.array_split(np.arange(h), 4):
        for xs in np.array_split(np.arange(w), 4):
            if ys.size and xs.size:
                subgrid = np.ix_(ys, xs)
                block[subgrid] = normalized[subgrid].mean()
    gaussian = np.exp(-.5*(radial/.18**2))
    for label, shape in (("dual_disk", double), ("single_ellipse", ellipse), ("envelope", envelope),
                         ("piecewise_constant", block), ("gaussian", gaussian)):
        amp = as_tensor(shape.flatten(), device=ctx.device, dtype=ctx.real_dtype)*ctx.roi
        born = ctx.ports.apply(ctx.B*amp[:, None])
        column, target = born[fit], ctx.ports.Y[fit]
        normal = (column.conj()*column).real.sum()
        estimate = _inner(column, target)/normal.clamp_min(torch.finfo(ctx.real_dtype).tiny)
        amplitude = float(estimate.clamp(.5, min(6., ctx.case.upper)))
        yield label, amplitude, ctx.project(amp*amplitude)


def _public_validation(ctx):
    valid_columns = np.flatnonzero(np.any(ctx.case.mask, axis=0))
    if len(valid_columns) >= 5:
        inner = np.zeros(ctx.case.ns, dtype=bool)
        inner[valid_columns[2::4]] = True
        validation = ctx.ports.mask & as_tensor(inner, device=ctx.device, dtype=torch.bool)
        return ctx.ports.mask & ~validation, validation, "internal_source_groups"
    return ctx.ports.mask, ctx.ports.mask, "training_only_fallback_too_few_sources"


def _initial_stone(ctx, ledger, air, revision, events):
    air_index = air["candidate_index"]
    if air_index not in ledger.retained:
        return None
    cutoff = ctx.deadline
    if np.isfinite(cutoff):
        cutoff = ledger.started+(cutoff-ledger.started)*ctx.budget.background_fraction
    fit, validation, mode = _public_validation(ctx)
    denom = float(ctx.ports.Y[validation].abs().square().sum())
    if denom <= 0:
        return air_index
    score = 0.5
    picked = air_index
    for label, amplitude, material in _small_stones(ctx, fit):
        if perf_counter() >= cutoff:
            break
        row = ledger(material, len(ledger.rows), -1, retain=True, deadline=cutoff,
                     proposal="stone", family=label, amplitude=amplitude, eligible=revision == "r0")
        index = row["candidate_index"]
        item = ledger.retained.get(index)
        if item is not None:
            residual = item["pred"][validation]-ctx.ports.Y[validation]
            loss = float(.5*residual.abs().square().sum()/denom+ctx.reg.value(material))
            row["stone_validation_objective"] = loss
            # Require improvement on the full training objective and on inner validation.
            if row["phi"] < air["phi"] and loss < score:
                picked, score = index, loss
            ledger.discard_except({air_index, picked})
    if revision != "r0" and picked != air_index and not ledger.admit(picked, cutoff):
        picked = air_index
    row = ledger.rows[picked]
    events.append(dict(kind="stone_selection", policy=mode, revision=revision,
                       validation_channels=int(validation.sum()),
                       winner=picked, family=row.get("family", "air"),
                       cutoff_wall_s=cutoff-ledger.started if np.isfinite(cutoff) else None))
    ledger.discard_except({picked})
    return picked


def _current_signed(q, e, d, shift, scale, gradient_before, direction_before, *,
                    green, ports, weights, space, background=None, background_field=None):
    p = (scale/(1+shift*d))[:, None]
    state_material = d if background is None else d+background
    relative_current = q if background is None else q-background[:, None]*(e-background_field)
    state = relative_current-d[:, None]*e
    data = ports.residual(q)
    weighted = p.abs().square()*state*weights
    grad = space.adjoint(ports.adjoint(data*ports.wd)+weighted-green.adjoint(state_material[:, None]*weighted))
    tiny = torch.finfo(d.dtype).tiny
    direction = -grad
    if gradient_before is not None:
        pr = (_inner(grad, grad-gradient_before, 0)/_norm2(gradient_before, 0).clamp_min(tiny)).clamp_min(0)
        direction = direction+direction_before*pr
        direction = torch.where(_inner(grad, direction, 0) < 0, direction, -grad)
    dq = space.apply(direction)
    de = green.apply(dq)
    dz = dq-state_material[:, None]*de
    hessian = ports.wd*_norm2(ports.apply(dq), 0)+weights*_norm2(p*dz, 0)
    alpha = -_inner(grad, direction, 0)/hessian.clamp_min(tiny)
    return q+dq*alpha, e+de*alpha, grad, direction, direction*alpha


def signed_readout(q, field, previous, background, lower, upper, shift, scale, ctx):
    """Exact pixelwise modified-contrast seed and common weak prior descent."""
    slope = field+shift[:, None]*q
    weights = (ctx.ws[None,:]*scale[:,None].square()
               if isinstance(scale,torch.Tensor) else ctx.ws*scale**2)
    norm = (weights*slope.abs().square()).sum(1)
    projection = (weights*(slope.conj()*q).real).sum(1)
    tiny = torch.finfo(previous.dtype).tiny

    def coordinate(d):
        return d/(1+shift*d)

    modified = torch.where(norm > tiny, projection/norm.clamp_min(tiny), coordinate(previous))
    modified = modified.clamp(coordinate(lower), coordinate(upper))
    seed = (modified/(1-shift*modified)).clamp(lower, upper)
    residual = q-modified[:, None]*slope
    energy = (weights*residual.abs().square()).sum(1)
    overlap = (weights*(slope.conj()*residual).real).sum(1)

    def value(d):
        delta = coordinate(d)-modified
        return .5*(energy+delta*(delta*norm-2*overlap)).sum(-1)+ctx.reg.value(background+d)

    pair = torch.stack((previous, seed))
    values = value(pair)
    select = torch.isfinite(values[1]) & (values[1] < values[0])
    current = torch.where(select, seed, previous)
    current_value = torch.where(select, values[1], values[0])
    older, accel = current, 1.
    for _ in range(3):
        next_accel = .5*(1+np.sqrt(1+4*accel**2))
        base = (current+(accel-1)/next_accel*(current-older)).clamp(lower, upper)
        denom = 1+shift*base
        derivative = denom.reciprocal().square()
        gradient = (norm*(coordinate(base)-modified)-overlap)*derivative
        curvature = norm*derivative.square()+2*(shift/denom*gradient).abs()
        _, prior_gradient = ctx.reg.value_grad(background+base)
        direction = -(gradient+prior_gradient)/(curvature+ctx.reg.curvature_bound).clamp_min(tiny)
        trials = (base+_trial_scales(base.device, base.dtype)[:, None]*direction).clamp(lower, upper)
        trial_values = value(trials)
        trial_values = torch.where(torch.isfinite(trial_values), trial_values, torch.inf)
        winner = torch.argmin(trial_values).reshape(1)
        trial_value, trial = trial_values.index_select(0, winner), trials.index_select(0, winner)[0]
        take = trial_value < current_value
        older, current = current, torch.where(take, trial, current)
        current_value, accel = torch.where(take, trial_value, current_value), next_accel
    ctx.counts["material_readouts"] += 1
    ctx.counts["material_fista_steps"] += 3
    ctx.counts["material_gradient_evaluations"] += 3
    ctx.counts["material_value_evaluations"] += 14
    return current


class ZeroGreen:
    """Control with the same background derivatives and no differential multiple scattering."""

    def apply(self, rhs):
        return torch.zeros_like(rhs)

    adjoint = apply


class Chart:
    """A source-mask respecting Part 1 coordinate chart rebuilt on the distorted receiver."""

    def __init__(self, ctx, item, deadline, *, linear):
        self.ctx = ctx
        self.background = item["resolver"].material
        self.original_current = item["solve"].solution
        self.field = ctx.B+ctx.green0.apply(self.original_current)
        self.distorted_green = DistortedGreen(item["resolver"], deadline)
        self.green = ZeroGreen() if linear else self.distorted_green
        self.pr_background = None
        self.transported = False
        S = ctx.ports.matrix
        if item["resolver"].engine is not None:
            rows = torch.any(ctx.ports.mask, dim=1)
            S = torch.zeros_like(S)
            if bool(rows.any()):
                rhs = ctx.ports.matrix[rows].mH.contiguous()
                SbH = item["resolver"].solve(rhs, deadline, label="distorted_receiver", adjoint=True)
                S[rows] = SbH.solution.mH
        residual = ctx.ports.Y-item["pred"]
        self.ports = TorchPorts(S, residual, ctx.case.mask, ctx.counts, device=ctx.device, dtype=ctx.dtype)
        # The same measured-data weights as the air arm, independent of residual source energies.
        self.ports.wd = ctx.wd
        small = replace(ctx.case, S=host(S), Y=host(residual))
        determ, self.groups = receiver_modes(small, ctx.rank, ctx.counts)
        self.determ = as_tensor(determ, device=ctx.device, dtype=ctx.dtype)

    def differential_current(self, coordinates_current, e):
        return coordinates_current

    def make_space(self, modes):
        ctx = self.ctx
        return VisibleCurrentSpace(ctx.case.shape, modes, self.groups, device=ctx.device,
                                   dtype=ctx.dtype, counts=ctx.counts)

    def initialize(self, modes):
        space = self.make_space(modes)
        coefficients = space.adjoint(-self.determ)
        # The DPCS offset is canceled via the visible coordinates. Dark zero is exact.
        coefficients[:space.n_gamma].zero_()
        return space, coefficients, torch.zeros_like(self.determ), self.field


class TransportedChart(Chart):
    """Free-space FFT-TSOM increments w with q=(I-X_b G_0)w in the signed model."""

    def __init__(self, ctx, item):
        self.ctx = ctx
        self.background = item["resolver"].material
        self.original_current = item["solve"].solution
        self.field = ctx.B+ctx.green0.apply(self.original_current)
        self.green = ctx.green0
        self.pr_background = self.background
        self.transported = True
        residual = ctx.ports.Y-item["pred"]
        self.ports = TorchPorts(ctx.ports.matrix, residual, ctx.case.mask, ctx.counts,
                                device=ctx.device, dtype=ctx.dtype)
        self.ports.wd = ctx.wd
        _, self.groups = ctx._fresh_basis()
        self.determ = torch.zeros_like(self.original_current)

    def differential_current(self, coordinates_current, e):
        return coordinates_current-self.background[:, None]*(e-self.field)


def project_total_current(space, target):
    """Least-squares projection onto the native projected-IDFT plus DPCS range."""
    coordinates = space.adjoint(target)
    cutoff = 256*torch.finfo(target.real.dtype).eps
    for columns, basis, _ in space.groups:
        modes = space._fft(basis).reshape(basis.shape[1],-1)
        coupling = modes.index_select(1,space.frequencies).T
        left,singular,_ = torch.linalg.svd(coupling,full_matrices=False)
        eigen = 1-singular.square()
        adjusted = torch.where(eigen > cutoff,eigen.clamp_min(cutoff).reciprocal()-1,-1)
        dark = coordinates[:space.n_gamma].index_select(1,columns)
        dark = dark+left@(adjusted[:,None]*(left.mH@dark))
        coordinates[:space.n_gamma].index_copy_(1,columns,dark)
        space.counts["warm_coefficient_Gram_SVD"] += 1
    return coordinates


class CommonOriginChart(TransportedChart):
    """Total J stays in J_d+T_air, while w uses the offset J_d-J_b."""

    def __init__(self, ctx, item):
        super().__init__(ctx,item)
        self.determ,_ = ctx._fresh_basis()
        self.current_origin = self.determ-self.original_current
        self.warm_offspan = None

    def initialize(self, modes):
        space = self.make_space(modes)
        coeff = project_total_current(space,-self.current_origin)
        w = self.current_origin+space.apply(coeff)
        e = self.field+self.green.apply(w)
        active_error = float(torch.linalg.vector_norm(w))
        physical_norm = float(torch.linalg.vector_norm(self.original_current))
        self.warm_offspan = dict(absolute=active_error,
                                 relative=active_error/physical_norm if physical_norm>0 else None)
        return space,coeff,w,e


def _noise_certificate(ctx, origin, candidate):
    measured_residual = ctx.ports.Y-origin["pred"]
    change = candidate["pred"]-origin["pred"]
    change_norm = float(torch.linalg.vector_norm(change))
    gain = float(2*_inner(measured_residual, change)-change_norm**2)
    noise = ctx.case.delta
    noise = None if noise is None or not np.isfinite(noise) else float(noise)
    margin = None if noise is None else gain-2*noise*change_norm
    return dict(observed_port_squared_gain=gain, port_step_norm=change_norm,
                declared_noise_bound_margin=margin, declared_noise_bound=noise)


def _diagnose(checkpoint, ctx, chart, q, e, delta, shift, lower, upper):
    residual = chart.ports.residual(q)
    data = float((residual.abs().square().sum()/ctx.ports.y2.clamp_min(1e-30)).sqrt())
    state = float((ctx.ws*_norm2(chart.differential_current(q,e)-delta[:, None]*e, 0)).mean().sqrt())
    diagnostics = dict(auxiliary_data_relres=data, auxiliary_state_relres=state,
                       denominator_min=float((1+shift*delta).abs().min()),
                       box_denominator_min=float(denominator_min(shift, lower, upper).min()),
                       signed_cells_decrease=int((delta < -1e-6).sum()),
                       signed_cells_increase=int((delta > 1e-6).sum()))
    return {key: val if np.isfinite(val) else None for key, val in (checkpoint|diagnostics).items()}


def _stages(ctx, ledger, stone, arm, revision, events):
    step = 0
    background_steps = ledger.rows[-1]["step"]
    trace = []
    auxiliary_current, auxiliary_field, auxiliary_step = [], [], []
    final = as_tensor(ledger.material[stone], device=ctx.device, dtype=ctx.real_dtype)
    chart = None
    self_shift, self_reason = None, None
    prior_state = None
    adaptive = arm == "carve_adaptive"
    update_quota = ctx.budget.per_stage*len(ctx.modes)
    stage_record = []
    for stage, (modes, cap) in enumerate(zip(ctx.modes, ctx.betas, strict=True)):
        if ledger.wall_exhausted:
            break
        stage_started = perf_counter()
        entry = ledger.retained[stone]
        try:
            if chart is None:
                if arm == "carve_common_origin":
                    chart = CommonOriginChart(ctx, entry)
                elif revision == "r2" and arm != "carve_linear":
                    chart = TransportedChart(ctx, entry)
                else:
                    chart = Chart(ctx, entry, ctx.deadline, linear=arm == "carve_linear")
                if revision == "r1" and arm != "carve_affine":
                    now = perf_counter()
                    cutoff = now+(ctx.deadline-now)*SELF_TERM_MAX_TIME_FRACTION
                    self_shift, self_reason = self_term_shift(
                        ctx, entry["resolver"], cutoff, max_cells=SELF_TERM_MAX_CELLS)
            if revision == "r2" and prior_state is not None:
                old_space, prev_coeff, q, e, d = prior_state
                space = chart.make_space(modes)
                coeff = space.transport(prev_coeff,old_space)
            else:
                space, coeff, q, e = chart.initialize(modes)
                d = torch.zeros_like(chart.background)
        except UnqualifiedSolve as exc:
            events.append(dict(kind="chart_failure", stage=stage, stone=stone, reason=str(exc)))
            break
        lower, upper = ctx.lower-chart.background, ctx.upper-chart.background
        affine = arm == "carve_affine"
        shift_current = torch.zeros_like(d) if affine else signed_shift(lower, upper, ctx.betas[0])
        shift_material = torch.zeros_like(d) if affine else signed_shift(lower, upper, cap)
        current_scale, material_scale = ctx.betas[0], cap
        if arm == "carve_dnie_weight":
            # gamma/(1+gamma*b) divided by 1+shift*d equals gamma/(1+gamma*(b+d)).
            # Keep the same R2 current/material schedules and fix the physical background.
            shift_current = current_scale/(1+current_scale*chart.background)
            shift_material = material_scale/(1+material_scale*chart.background)
            current_scale, material_scale = shift_current, shift_material
        self_term_guarded_cells = None
        readout = signed_readout
        if self_shift is not None:
            guarded = denominator_min(self_shift, lower, upper) < SHIFT_MARGIN
            self_term_guarded_cells = int(guarded.sum())
            shift_current = torch.where(guarded, shift_current, self_shift)
            shift_material = torch.where(guarded, shift_material, self_shift)
            readout = complex_readout
        old_g = old_d = None
        local_best = stone
        local_best_refresh = False
        first = step+1
        reason = "update_ceiling"
        cap_steps = update_quota-step if adaptive and stage+1 == len(ctx.modes) else ctx.budget.per_stage
        next_modes = ctx.modes[stage+1] if adaptive and stage+1 < len(ctx.modes) else None
        last_paid_res = ledger.rows[stone]["train_res"]
        for inner in range(cap_steps):
            if ledger.wall_exhausted:
                reason = "wall_limit"
                break
            try:
                q, e, old_g, old_d, move = _current_signed(
                    q, e, d, shift_current, current_scale, old_g, old_d, green=chart.green,
                    ports=chart.ports, weights=ctx.ws, space=space,
                    background=chart.pr_background, background_field=chart.field)
            except UnqualifiedSolve as exc:
                events.append(dict(kind="differential_solve_failure", stage=stage, step=step,
                                   reason=str(exc), stone=stone))
                reason = "unqualified_distorted_solve"
                break
            change = float(coefficient_delta(move, coeff))
            dark_change = float(coefficient_delta(move[:space.n_gamma], coeff[:space.n_gamma]))
            visible_change = float(coefficient_delta(move[space.n_gamma:], coeff[space.n_gamma:]))
            trace.append((change, dark_change, visible_change))
            coeff = coeff+move
            d = readout(chart.differential_current(q,e), e, d, chart.background,
                        lower, upper, shift_material, material_scale, ctx)
            final = chart.background+d
            step += 1
            ctx.counts["current_PR_steps"] += 1
            stop = inner > 0 and change < STAGE_THRESHOLD
            if stop or (step % ctx.budget.audit_stride == 0) or inner+1 == cap_steps:
                if ledger.wall_exhausted:
                    reason = "wall_limit"
                    break
                metrics = _diagnose(dict(coeff_delta=change, dark_delta=dark_change, visible_delta=visible_change),
                                    ctx, chart, q, e, d, shift_material, lower, upper)
                if ctx.budget.save_auxiliary_state:
                    auxiliary_current.append(host(chart.differential_current(q,e)))
                    auxiliary_field.append(host(e))
                    auxiliary_step.append(step)
                row = ledger(final, background_steps+step, stage, retain=True, eligible=not adaptive, proposal="carving",
                             background_index=stone, auxiliary_step=step, **metrics)
                idx = row["candidate_index"]
                if revision != "r0" and idx in ledger.retained:
                    candidate = ledger.retained[idx]
                    row.update(_noise_certificate(ctx, entry, candidate))
                if revision == "r1" and idx in ledger.retained:
                    actual = candidate["pred"]-entry["pred"]
                    predicted = chart.ports.apply(d[:, None]*chart.field)
                    norm = predicted.abs().square().sum().sqrt()
                    if float(norm) > 0:
                        row["born_secant_relative_error"] = float((actual-predicted).abs().square().sum().sqrt()/norm)
                can_refresh = True
                promote = False
                if adaptive and idx in ledger.retained:
                    candidate_material = ledger.retained[idx]["resolver"].material
                    origin = ledger.rows[stone]
                    diagnostic, allowed, can_refresh = assess_update(ctx, chart.background,
                                                                     candidate_material, origin, row)
                    row.update(diagnostic)
                    if allowed:
                        ledger.admit(idx, ctx.deadline)
                    if next_modes is not None and not ledger.wall_exhausted:
                        share = dark_next_band_share(space, chart, q, next_modes)
                        progress = (last_paid_res-row["train_res"])/max(last_paid_res,1e-30)
                        row.update(next_dark_band_energy_share=share, recent_original_port_gain=progress)
                        promote = (share is not None and share >= BAND_ENERGY_SHARE
                                   and progress < STALL_RELATIVE_GAIN and inner+1 >= min(4,cap_steps))
                    last_paid_res = min(last_paid_res,row["train_res"])
                if idx in ledger.retained and row["selection_eligible"] and row["phi"] < ledger.rows[local_best]["phi"]:
                    local_best, local_best_refresh = idx, can_refresh
                ledger.discard_except({stone, local_best})
                if promote and not stop and inner+1 < cap_steps:
                    reason = "adaptive_next_band"
                    break
            if stop:
                reason = "e01"
                break
        refreshed = (local_best != stone and arm not in ("carve_no_refresh", "carve_dnie_weight") and stage < len(ctx.modes)-1
                     and (not adaptive or local_best_refresh))
        stage_record.append(dict(
            stage=stage, modes=modes, beta_material=cap, beta_current=ctx.betas[0],
            update_cap=cap_steps, adaptive_policy=adaptive,
            start_step=first, end_step=step, stop_reason=reason,
            started_wall_s=stage_started-ledger.started, elapsed_wall_s=perf_counter()-ledger.started,
            background_index=stone, local_candidate_best=local_best, refresh=refreshed,
            Fourier_rows=space.n_gamma, visible_rows=space.n_eta,
            denominator_min=float(denominator_min(shift_material, lower, upper).min()),
            shifted=not affine, transported_exact_current=chart.transported,
            common_origin_warm_projection=getattr(chart,"warm_offspan",None),
            previous_layer_auxiliary_reused=prior_state is not None and revision == "r2",
            self_term_used=self_shift is not None,
            self_term_guarded_cells=self_term_guarded_cells, self_term_fallback_reason=self_reason,
        ))
        if refreshed:
            stone = local_best
            chart = None
            prior_state = None
        else:
            prior_state = (space, coeff, q, e, d)
        ledger.discard_except({stone})
        if reason == "unqualified_distorted_solve":
            break
    trace_array = np.asarray(trace).reshape(-1, 3)
    extra = dict(update_step=np.arange(1, step+1), coeff_delta=trace_array[:, 0],
                 dark_delta=trace_array[:, 1], visible_delta=trace_array[:, 2])
    if auxiliary_step:
        extra.update(auxiliary_candidate_step=np.asarray(auxiliary_step),
                     candidate_auxiliary_delta_current=np.stack(auxiliary_current),
                     candidate_auxiliary_e=np.stack(auxiliary_field))
    return final, extra, stage_record


@torch.no_grad()
def run(case, arm="carve", *, budget=Budget(), device="cpu", dtype=torch.complex128,
        revision="r0", alpha0=None):
    """Return the selected material, public-only receipt, and paid candidate arrays."""
    if arm not in ARMS:
        raise ValueError(f"Unknown Carve route {arm!r}")
    if arm in ("carve_adaptive", "carve_dnie_weight", "carve_common_origin") and revision != "r2":
        raise ValueError("This intervention requires the transported R2 solver")
    if revision not in ("r0", "r1", "r2"):
        raise ValueError(f"Unknown Carve revision {revision!r}")
    device = torch.device(device)
    _sync(device)
    started, cpu_started = perf_counter(), process_time()
    ctx = OriginalContext(case, device=device, dtype=dtype, budget=budget)
    ledger = OriginalLedger(ctx, started, cpu_started)
    events = []
    initial = as_tensor(case.historical_start, device=device, dtype=ctx.real_dtype)
    air = ledger(initial, 0, -1, retain=True, proposal="air")
    extra, stages, final = {}, [], initial
    try:
        stone = air["candidate_index"] if arm == "carve_air" else _initial_stone(ctx, ledger, air, revision, events)
        if stone is not None and stone in ledger.retained and not ledger.wall_exhausted:
            final, extra, stages = _stages(ctx, ledger, stone, arm, revision, events)
    finally:
        ledger.discard_except()
    arrays = ledger.arrays()
    arrays["material_final"] = host(final)
    arrays.update(extra)
    winner = None if ledger.best_index is None else ledger.rows[ledger.best_index]
    material = None if winner is None else arrays["candidate_chi"][ledger.best_index].copy()
    receipt = dict(
        observation_id=case.id, arm=arm, revision=revision, device=str(device),
        dtype=str(dtype).removeprefix("torch."), audits=ledger.rows, best_index=ledger.best_index,
        best_step=None if winner is None else winner["step"],
        phi=None if winner is None else winner["phi"],
        train_res=None if winner is None else winner["train_res"],
        wall_s=perf_counter()-started, CPU_s=process_time()-cpu_started,
        wall_limit_s=budget.wall_limit_s, updates=len(arrays.get("update_step", ())),
        stop_reason="wall_limit" if ledger.wall_exhausted else (stages[-1]["stop_reason"] if stages else "no_carving_stage"),
        stages=stages, events=events, operator_events=ctx.events,
        counts=dict(ctx.counts), LU=ctx.counts.get("LU", 0),
        FFT_2D=sum(v for key,v in ctx.counts.items() if key.endswith("_2D_transforms")),
        state_model="linearized_background_current" if arm == "carve_linear" else "exact_distorted_wave",
        constitutive_weight=("fixed_gamma_DNIE_equivalent" if arm == "carve_dnie_weight"
                             else "affine" if arm == "carve_affine" else "signed_carve"),
        current_space=(
            "free_space_Soft_CIE_total_affine_Jd_plus_projected_IDFT_and_DPCS"
            if arm == "carve_common_origin" else
            "free_space_FFT_TSOM_tangent_translated_to_original_background_current"
            if revision == "r2" and arm != "carve_linear" else "part1_FFT_TSOM_chart_on_Sb"),
        coefficient_stop_applied=True,
        coefficient_threshold=STAGE_THRESHOLD, sourcewise_PR=True,
        material_box=[case.lower, case.upper], background_families=["air","dual_disk","single_ellipse",
                              "envelope","piecewise_constant","gaussian"], shift_pole_margin=SHIFT_MARGIN,
    )
    return material, receipt, arrays
