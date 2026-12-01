"""Six matched scalar-TM controls, driven only by public training data and paid audits."""

from math import isfinite
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import torch

from carve_physics import Budget, OriginalContext, OriginalLedger, UnqualifiedSolve
from dose import dose
from engine.va_cie import VisibleCurrentSpace, coefficient_delta, source_ranks, stage_green
from gpu_solver import current_value_grad, material_update
from inverse_physics import gauss_newton_step
from physics_avl_cie import CurrentSpace, _inner, _norm2, _sync, current_step


ARMS = ("hard_cie", "nie", "soft_cie", "vl_soft_cie", "som", "dbim")
COEFFICIENT_STOP = 1e-3


def _uncontracted_step(current, field, material, old_gradient, old_direction, ctx, space):
    """Full LSIE state residual restricted to the common SOM Fourier coordinates."""
    _, gradient, _ = current_value_grad(current, field, material, None, ctx.ws, ctx.green0, ctx.ports)
    gradient = space.adjoint(gradient)
    direction = -gradient
    tiny = torch.finfo(material.dtype).tiny
    if old_gradient is not None:
        pr = _inner(gradient, gradient - old_gradient, 0) / _norm2(old_gradient, 0).clamp_min(tiny)
        direction = direction + old_direction * pr.clamp_min(0)
        direction = torch.where(_inner(gradient, direction, 0) < 0, direction, -gradient)
    dj = space.apply(direction)
    de = ctx.green0.apply(dj)
    dp = ctx.ports.apply(dj)
    ds = dj - material[:, None] * de
    curvature = ctx.wd * _norm2(dp, 0) + ctx.ws * _norm2(ds, 0)
    length = -_inner(gradient, direction, 0) / curvature.clamp_min(tiny)
    return current + dj * length, field + de * length, gradient, direction, length


def _delta_float(increment, previous):
    value = float(coefficient_delta(increment, previous))
    return value if isfinite(value) else None


def _alternating(ctx, ledger, arm, material, alpha0):
    soft = arm in ("soft_cie", "vl_soft_cie")
    uncontracted = arm == "som"
    beta_m = (None,) * 3 if uncontracted else ctx.betas
    beta_j = beta_m if arm in ("nie", "som") else (ctx.betas[0],) * 3
    alpha = (alpha0, .25 * alpha0, 0.)
    delta, gamma_delta, eta_delta, stages = [], [], [], []
    space = None
    if ledger.wall_exhausted:
        return material, {"updates": 0, "stages": [], "stop_reason": "wall_limit"}, {}
    determined, groups = ctx._fresh_basis()
    coefficients = determined.new_zeros((0, ctx.case.ns))
    for stage, (mf, bj, bm, absorption) in enumerate(zip(ctx.modes, beta_j, beta_m, alpha, strict=True)):
        if ledger.wall_exhausted:
            break
        first_step = len(delta) + 1
        stage_started = perf_counter()
        previous = space
        options = dict(device=ctx.device, dtype=ctx.dtype, counts=ctx.counts)
        if soft:
            space = VisibleCurrentSpace(ctx.case.shape, mf, groups, **options)
        else:
            space = CurrentSpace(ctx.case.shape, mf, groups, coefficient=True, **options)
        coefficients = space.transport(coefficients, previous)
        greens = stage_green(ctx, absorption)
        current = determined + space.apply(coefficients)
        field = ctx.B + greens.apply(current)
        old_gradient = old_direction = None
        stop = "update_limit"
        for inner in range(ctx.budget.per_stage):
            if ledger.wall_exhausted:
                stop = "wall_limit"
                break
            if uncontracted:
                current, field, old_gradient, old_direction, length = _uncontracted_step(
                    current, field, material, old_gradient, old_direction, ctx, space)
            else:
                current, field, old_gradient, old_direction, length = current_step(
                    current, field, material, old_gradient, old_direction, beta=bj, greens=greens,
                    ports=ctx.ports, weights=ctx.ws, space=space, wd=ctx.wd, sourcewise=True)
            material = material_update(current, field, material, bm, ctx.ws, ctx.lower, ctx.upper,
                                       ctx.reg, ctx.counts, steps=3)
            increment = length * old_direction
            change = _delta_float(increment, coefficients)
            n_gamma = len(space.frequencies)
            delta.append(np.inf if change is None else change)
            if soft:
                gamma_change = _delta_float(increment[:n_gamma], coefficients[:n_gamma])
                eta_change = _delta_float(increment[n_gamma:], coefficients[n_gamma:])
                gamma_delta.append(np.inf if gamma_change is None else gamma_change)
                eta_delta.append(np.inf if eta_change is None else eta_change)
            coefficients = coefficients + increment
            ctx.counts["current_PR_steps"] += 1
            crossed = inner > 0 and change is not None and change < COEFFICIENT_STOP
            if crossed:
                stop = "coefficient_gate"
            if ledger.wall_exhausted:
                stop = "wall_limit"
            step = len(delta)
            if crossed or inner + 1 == ctx.budget.per_stage or step % ctx.budget.audit_stride == 0:
                ledger(material, step, stage, coefficient_delta=change)
            if crossed or ledger.wall_exhausted:
                if ledger.wall_exhausted:
                    stop = "wall_limit"
                break
        stages.append(dict(stage=stage, mf=mf, coefficient_rows=int(coefficients.shape[0]),
                           beta_current=bj, beta_material=bm, alpha=absorption,
                           start_step=first_step, end_step=len(delta), stop_reason=stop,
                           started_wall_s=stage_started - ledger.started,
                           completed_wall_s=perf_counter() - ledger.started))
    details = dict(
        updates=len(delta), planned_updates=3 * ctx.budget.per_stage, stages=stages,
        stop_reason="wall_limit" if ledger.wall_exhausted else "full_schedule",
        coefficient_stop_policy="active_stage_delta_l2_root",
        coefficient_threshold=COEFFICIENT_STOP,
        current_space="visible_eta_plus_projected_native_idft" if soft else "projected_native_idft",
        receiver_rank_cap=ctx.rank, receiver_rank_by_source=source_ranks(ctx.case, groups),
        current_PR="sourcewise", alpha0=alpha0,
    )
    arrays = dict(coeff_delta=np.asarray(delta), update_step=np.arange(1, len(delta) + 1))
    if soft:
        arrays.update(gamma_delta=np.asarray(gamma_delta), eta_delta=np.asarray(eta_delta))
    return material, details, arrays


class _DBIM:
    """Bind the inherited inexact-GN step to the same resolver, prior and ledger."""

    def __init__(self, ctx, ledger):
        self.ctx, self.ledger = ctx, ledger
        self.b, self.green, self.ports, self.reg = ctx.B, ctx.green0, ctx.ports, ctx.reg
        self.roi, self.upper = ctx.roi, ctx.upper
        self.receiver_energy = self.ports.matrix.abs().square().T @ self.ports.mask.to(ctx.real_dtype)
        self.settings = {"max_contrast_change": 1.25}

    def candidate(self, index):
        result = self.ledger.retained[index]
        resolver = result["resolver"]
        return SimpleNamespace(material=resolver.material, current=result["solve"].solution,
                               prediction=result["pred"], resolver=resolver,
                               row=self.ledger.rows[index], index=index)

    def tangent(self, candidate, field, direction, deadline):
        rhs = field * direction[:, None]
        try:
            result = candidate.resolver.solve(rhs, deadline, label="dbim_tangent")
        except UnqualifiedSolve:
            return None
        return self.ports.apply(result.solution)

    def adjoint(self, candidate, field, residual, deadline):
        rhs = self.ports.adjoint(residual) / self.ports.y2.clamp_min(1e-300)
        try:
            result = candidate.resolver.solve(rhs, deadline, adjoint=True, label="dbim_adjoint")
        except UnqualifiedSolve:
            return None
        return (result.solution.conj() * field).real.sum(1)

    def typical_audit(self):
        recent = [row["audit_wall_s"] for row in self.ledger.rows[-5:] if row["step"] and row["qualified"]]
        return float(np.median(recent)) if recent else .05

    def audit(self, material, deadline, *, stage, initial):
        row = self.ledger(self.ctx.project(material), len(self.ledger.rows), stage,
                          retain=True, deadline=deadline)
        index = row["candidate_index"]
        if index not in self.ledger.retained:
            return None
        item = self.candidate(index)
        item.close = lambda: self.ledger.retained.pop(index)["resolver"].close()
        return item

    @property
    def best(self):
        # The inherited line search returns an improving trial before reaching its cleanup branch.
        return None


def _dbim(ctx, ledger, material, cg_iterations):
    model = _DBIM(ctx, ledger)
    updates = 0
    stop = "update_limit"
    if ledger.best_index is not None:
        current = model.candidate(ledger.best_index)
        for step in range(3 * ctx.budget.per_stage):
            if ledger.wall_exhausted:
                stop = "wall_limit"
                break
            trial = gauss_newton_step(model, current, ctx.deadline, iterations=cg_iterations, stage=step)
            if trial is None:
                stop = "wall_limit" if ledger.wall_exhausted else "no_qualified_improving_step"
                break
            current = trial
            ledger.discard_except((current.index,))
            updates += 1
        material = current.material
    else:
        stop = "no_initial_audit"
    return material, dict(updates=updates, stop_reason=stop, current_space="exact_physical_state",
                          linear_iterations_cap=cg_iterations,
                          max_contrast_change=model.settings["max_contrast_change"],
                          coefficient_stop_policy="not_applicable"), {}


@torch.no_grad()
def run(case, arm, *, budget=Budget(), device="cpu", revision="r0", alpha0=None,
        dbim_cg_iterations=2):
    """Return the selected flat material, JSON-ready receipt and paid candidate arrays."""
    if arm not in ARMS and arm != "som_native":
        raise ValueError(f"Unknown baseline: {arm}")
    if type(dbim_cg_iterations) is not int or dbim_cg_iterations < 1:
        raise ValueError("DBIM requires a positive integral inner iteration limit")
    if arm == "som_native" and "public_roi_mask" in case.metadata:
        raise ValueError("The archived native SOM auxiliary update expects a full public ROI")
    if budget.use_graph:
        raise ValueError("The active-stage baseline does not implement graph replay")
    device = torch.device(device)
    _sync(device)
    started, cpu_started = perf_counter(), process_time()
    ctx = OriginalContext(case, device=device, dtype=torch.complex128, budget=budget)
    ledger = OriginalLedger(ctx, started, cpu_started)
    material = torch.zeros_like(ctx.lower).clamp(ctx.lower, ctx.upper)
    if arm != "som_native":
        ledger(material, 0, -1, retain=arm == "dbim")
    dose_info = None
    try:
        if arm == "dbim":
            material, details, extra = _dbim(ctx, ledger, material, dbim_cg_iterations)
        elif arm == "som_native":
            from dataclasses import replace

            from baselines.classical import _updates

            # The native code reads the same public m_init and maintains its delta-record-only policy.
            ctx.case = replace(case, m_init=material.cpu().numpy().copy())
            material, details, extra = _updates(ctx, ledger, arm="som")
        else:
            absorption = 0.
            if arm == "vl_soft_cie" and not ledger.wall_exhausted:
                if alpha0 is None:
                    dose_info = dose(case)
                    ctx.counts["dose_receiver_gram_solves"] += dose_info["receiver_gram_solves"]
                    ctx.counts["dose_Green_forward_RHS"] += case.ns
                    ctx.counts["dose_Green_kernel_FFT_2D_transforms"] += 1
                    ctx.counts["dose_Green_FFT_2D_transforms"] += case.ns
                    ctx.counts["dose_Green_IFFT_2D_transforms"] += case.ns
                    absorption = dose_info["alpha0"]
                else:
                    absorption = float(alpha0)
                if not isfinite(absorption) or absorption < 0:
                    raise ValueError("VL absorption must be finite and nonnegative")
            material, details, extra = _alternating(ctx, ledger, arm, material, absorption)
        arrays = ledger.arrays()
        arrays["material_final"] = material.detach().cpu().numpy().copy()
        arrays.update(extra)
        best = ledger.best_index
        selected = arrays["candidate_chi"][best].copy() if best is not None else None
        winner = ledger.rows[best] if best is not None else {}
    finally:
        ledger.discard_except()
    _sync(device)
    receipt = dict(
        **details, arm=arm, observation_id=case.id, revision=revision, device=str(device),
        dtype="complex128", wall_limit_s=budget.wall_limit_s, wall_s=perf_counter() - started,
        CPU_s=process_time() - cpu_started, counts=dict(ctx.counts), events=ctx.events,
        audit_stride=budget.audit_stride, dose=dose_info, material_bounds=[case.lower, case.upper],
        public_roi_cells=int(ctx.roi.sum()), initial_material="air_clipped_to_box",
        audits=ledger.rows, best_index=best, best_step=winner.get("step"), phi=winner.get("phi"),
        train_res=winner.get("train_res"), shared_prior=dict(smooth=ctx.reg.smooth, tv=ctx.reg.tv,
            epsilon=ctx.reg.epsilon, edge_scale=ctx.reg.edge_scale),
    )
    return selected, receipt, arrays
