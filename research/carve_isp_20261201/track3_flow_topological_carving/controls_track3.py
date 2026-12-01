"""Observed-contract Hard-CIE, Soft-CIE, NIE, SOM and DBIM/GN controls.

Entry point: run_control(case, arm, seed=audited_initial_state, audit=ExactTM).
Only the shared lossless audit may promote a candidate. All cost is charged
against that audit's single-thread process clock, including rejected proposals.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

_ARTIFACTS = Path(__file__).resolve().parents[2]
_PART1 = _ARTIFACTS / "va_cie_tap_20261201" / "part1_current_space"
_CAMPAIGN = _ARTIFACTS / "hc_cie_tap_campaign_20261130"
for _directory in (_PART1, _CAMPAIGN):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from campaign_inputs import Case
from gpu_solver import TorchGreen, TorchPorts, TorchRegularizer, material_update
from physics_avl_cie import CurrentSpace, current_step, receiver_modes, schedule
from engine.va_cie import VisibleCurrentSpace, coefficient_delta, source_ranks
from baselines.classical import _current_step as som_current_step

ARMS = ("hard_cie", "soft_cie", "nie", "som", "dbim")


@dataclass(frozen=True)
class ControlConfig:
    per_stage: int = 300
    audit_stride: int = 10
    gn_cg_iterations: int = 6
    gn_outer_max: int = 300
    max_contrast_change: float = 0.75

    def __post_init__(self):
        controls = (self.per_stage, self.audit_stride, self.gn_cg_iterations, self.gn_outer_max)
        if min(controls) < 1 or not np.isfinite(self.max_contrast_change) or self.max_contrast_change <= 0:
            raise ValueError("Iteration counts and material step cap must be positive")


def _public_schedule(case: Case):
    # Never dispatch a schedule from an ID encoding Austria's contrast.
    safe_case = replace(case, case_id="public_acquisition")
    modes, betas, cap = schedule(safe_case)
    if case.measured:
        cap = 5
    return tuple(min(value, min(case.shape) // 2) for value in modes), betas, cap


def _public_roi(case):
    return np.asarray(case.metadata.get("public_roi_mask", np.ones(case.n)), dtype=bool).reshape(case.n)


class _ROISpace:
    """Apply the public support to synthesis and its adjoint to analysis."""

    def __init__(self, space, roi):
        self.space = space
        self.roi = roi
        self.frequencies = space.frequencies

    def apply(self, coefficients):
        return self.roi * self.space.apply(coefficients)

    def adjoint(self, current):
        return self.space.adjoint(self.roi * current)

    def transport(self, previous, previous_space):
        return self.space.transport(previous, None if previous_space is None else previous_space.space)


class _Auxiliary:
    def __init__(self, case, audit):
        self.device = torch.device("cpu")
        self.dtype = torch.complex128
        self.real_dtype = torch.float64
        self.case = case
        self.counts = audit.counts
        self.B = torch.tensor(case.B, dtype=self.dtype, device=self.device)
        self.green0 = TorchGreen(case._kernel0, case.shape, self.counts, device=self.device, dtype=self.dtype)
        self.ports = TorchPorts(case.S, case.Y, case.mask, self.counts, device=self.device, dtype=self.dtype)
        self.reg = TorchRegularizer(case.shape, smooth=case.reg.smooth, tv=case.reg.tv,
                                    epsilon=case.reg.epsilon)
        self.ws = self.B.abs().square().sum(0).clamp_min(1e-300).reciprocal()
        self.wd = self.ports.wd
        self.modes, self.betas, self.rank = _public_schedule(case)
        roi = _public_roi(case)
        self.roi = torch.from_numpy(roi[:, None].copy())
        self.has_roi = not roi.all()
        receiver_case = replace(case, S=case.S * roi[None, :]) if self.has_roi else case
        determined, self.groups = receiver_modes(receiver_case, self.rank, self.counts)
        self.determined = torch.from_numpy(determined.copy())
        self.ranks = source_ranks(case, self.groups)
        basis_digest = hashlib.sha256()
        for columns, basis in self.groups:
            basis_digest.update(np.asarray(columns, dtype="<i8").tobytes())
            basis_digest.update(np.asarray(basis, dtype="<c16").tobytes())
        self.basis_digest = basis_digest.hexdigest()

    def space(self, stage, soft):
        options = dict(device=self.device, dtype=self.dtype, counts=self.counts)
        if soft:
            space = VisibleCurrentSpace(self.case.shape, self.modes[stage], self.groups, **options)
        else:
            space = CurrentSpace(self.case.shape, self.modes[stage], self.groups, coefficient=True, **options)
        return _ROISpace(space, self.roi) if self.has_roi else space

    def complement(self, gradient):
        dark = self.roi * gradient
        for columns, array in self.projectors:
            block = dark.index_select(1, columns)
            dark.index_copy_(1, columns, block - array @ (array.mH @ block))
        return dark

    def readout(self, current, field, material, beta):
        upper = self.roi[:, 0] * self.case.upper if self.has_roi else self.case.upper
        lower = self.roi[:, 0] * self.case.lower if self.has_roi else self.case.lower
        return material_update(current, field, material, beta, self.ws, lower, upper,
                               self.reg, self.counts, steps=3)


def _run_auxiliary(case, arm, seed, audit, config):
    ctx = _Auxiliary(case, audit)
    is_som = arm == "som"
    soft = arm == "soft_cie"
    material = torch.tensor(seed.material, dtype=ctx.real_dtype)
    current = ctx.determined
    gradient = direction = space = None
    coefficients = current.new_empty((0, case.ns))
    records = []
    steps = 0

    if is_som:
        ctx.projectors = [
            (torch.from_numpy(columns), torch.from_numpy(array.copy()))
            for columns, array in ctx.groups if array.shape[1]
        ]
        gamma = torch.zeros_like(current)
        field = ctx.B + ctx.green0.apply(current)
        update = partial(som_current_step, context=ctx, deterministic=ctx.determined,
                         complement=ctx.complement)

    for stage, beta in enumerate(ctx.betas):
        if audit.left <= 0:
            break
        start_step = steps
        start_cpu = audit.elapsed
        # Divide the remaining arm time among the remaining stages. Early completion
        # gives later stages the unused time; only audit.try_material can promote.
        stage_seconds = audit.left / (len(ctx.betas) - stage)
        beta_current = beta if arm == "nie" else ctx.betas[0]
        if not is_som:
            previous_space, space = space, ctx.space(stage, soft)
            coefficients = space.transport(coefficients, previous_space)
            current = ctx.determined + space.apply(coefficients)
            field = ctx.B + ctx.green0.apply(current)
            gradient = direction = None
            update = partial(current_step, beta=beta_current, greens=ctx.green0,
                             ports=ctx.ports, weights=ctx.ws, space=space, wd=ctx.wd, sourcewise=True)

        last_delta = None
        last_audit_step = steps
        first_paper_crossing = None
        for _ in range(config.per_stage):
            if audit.left <= 0 or (steps > start_step and audit.elapsed - start_cpu >= stage_seconds):
                break
            if is_som:
                gamma, field, gradient, direction, delta = update(gamma, field, material, gradient, direction)
                current = ctx.determined + gamma
                material = ctx.readout(current, field, material, None)
            else:
                current, field, gradient, direction, length = update(current, field, material,
                                                                     gradient, direction)
                increment = direction * length
                dark_rows = len(space.frequencies)
                delta = coefficient_delta(increment[:dark_rows], coefficients[:dark_rows])
                coefficients = coefficients + increment
                material = ctx.readout(current, field, material, beta)
            steps += 1
            audit.counts[f"{arm}_sourcewise_PR_updates"] += 1
            last_delta = float(delta)
            threshold = 0.01 if arm == "nie" and stage == 0 else 0.001
            if first_paper_crossing is None and steps > start_step + 1 and last_delta < threshold:
                first_paper_crossing = steps
            if steps % config.audit_stride == 0 and audit.left > 0:
                audit.try_material(material.numpy(), f"{arm}/s{stage}/u{steps}")
                last_audit_step = steps
        if last_audit_step < steps and audit.left > 0:
            audit.try_material(material.numpy(), f"{arm}/s{stage}/u{steps}")

        records.append(dict(stage=stage, updates=steps - start_step, cpu_s=audit.elapsed - start_cpu,
                            nominal_cpu_window_s=stage_seconds,
                            mode_halfwidth=None if is_som else ctx.modes[stage],
                            dark_coefficient_rows=None if is_som else len(space.frequencies),
                            beta_current=None if is_som else beta_current,
                            beta_material=None if is_som else beta,
                            last_coefficient_delta=last_delta if last_delta is not None and np.isfinite(last_delta) else None,
                            first_reference_delta_crossing=first_paper_crossing))

    if is_som:
        space_label = "common fixed visible DPCS plus full orthogonal complement"
        dark_rows_by_source = [int(ctx.roi.sum()) - rank for rank in ctx.ranks]
    elif soft:
        space_label = "common fixed visible DPCS plus projected Fourier and free visible eta"
        dark_rows_by_source = None
    else:
        space_label = "common fixed visible DPCS plus projected Fourier"
        dark_rows_by_source = None
    return dict(updates=steps, stages=records, current_space=space_label, sourcewise_PR=True,
                receiver_rank_cap=ctx.rank, receiver_rank_by_source=ctx.ranks,
                receiver_basis_sha256=ctx.basis_digest,
                free_visible_rows_by_source=ctx.ranks if soft else [0] * case.ns,
                dark_rows_by_source=dark_rows_by_source, null_basis_initial="zero",
                auxiliary_public_roi_cells=int(ctx.roi.sum()),
                coefficient_stop_policy="record_only", audit_stride=config.audit_stride,
                stop_reason="cpu_budget" if audit.left <= 0 else "common_stage_schedule")


def _run_dbim(case, seed, audit, config):
    """Part 2's bounded truncated Gauss–Newton with the common Track 3 solver."""
    y2 = audit.normalizer
    receiver_energy = np.abs(case.S).T ** 2 @ case.mask
    curvature_bound = TorchRegularizer(case.shape, smooth=case.reg.smooth, tv=case.reg.tv,
                                      epsilon=case.reg.epsilon).curvature_bound
    candidate = seed
    roi = _public_roi(case)
    history = []
    reason = "outer_iteration_limit"
    solve_pair_cost = 0.

    for iteration in range(config.gn_outer_max):
        if audit.left <= 0:
            reason = "cpu_budget"
            break
        audit.counts["dbim_outer_iterations"] += 1
        material, field = candidate.material, candidate.field
        gradient = audit.gradient(candidate)
        if gradient is None or audit.left <= 0:
            reason = "cpu_budget" if audit.left <= 0 else "adjoint_unqualified"
            break
        free = roi & ~(((material <= case.lower) & (gradient > 0)) |
                       ((material >= case.upper) & (gradient < 0)))
        rhs = -np.where(free, gradient, 0.0)
        if not np.any(rhs):
            reason = "projected_stationary"
            break
        born_diagonal = (np.abs(field) ** 2 * receiver_energy).sum(1) / y2
        damping = 0.05 * np.maximum(born_diagonal, born_diagonal[roi].mean() * 0.05) + curvature_bound
        inverse = 1.0 / np.maximum(born_diagonal + damping, 1e-30)
        step = np.zeros_like(material)
        direction = inverse * rhs
        energy = np.dot(rhs, direction)
        inner = 0
        for _ in range(config.gn_cg_iterations):
            if audit.left <= 0:
                break
            if inner > 0 and audit.left < 1.75 * solve_pair_cost:
                break
            pair_started = audit.elapsed
            audit.counts["dbim_tangent_attempts"] += 1
            tangent = audit.solve(candidate, field * direction[:, None])
            if tangent is None or audit.left <= 0:
                break
            linear = audit.apply_ports(tangent)
            audit.counts["dbim_gauss_newton_adjoint_attempts"] += 1
            adjoint = audit.adjoint(candidate, residual=linear)
            if adjoint is None or audit.left <= 0:
                break
            solve_pair_cost = audit.elapsed - pair_started
            hessian_vector = np.sum((adjoint.conj() * field).real, axis=1)
            product = np.where(free, hessian_vector + damping * direction, 0.0)
            curvature = np.dot(direction, product)
            if not np.isfinite(curvature) or curvature <= 0:
                break
            rate = energy / curvature
            step += rate * direction
            rhs -= rate * product
            scaled = inverse * rhs
            next_energy = np.dot(rhs, scaled)
            inner += 1
            audit.counts["dbim_gauss_newton_cg_steps"] += 1
            if not np.isfinite(next_energy) or next_energy <= 0:
                break
            direction = scaled + (next_energy / energy) * direction
            energy = next_energy

        peak = np.max(np.abs(step))
        if not np.isfinite(peak) or peak == 0:
            reason = "cpu_budget" if audit.left <= 0 else "no_qualified_gn_direction"
            break
        step *= min(1., config.max_contrast_change / peak)
        previous_loss = candidate.loss
        accepted = False
        trial_count = 0
        for rate in (1., .5, .25, .125):
            if audit.left <= 0:
                break
            proposed = np.clip(material + rate * step, case.lower, case.upper)
            proposed[~roi] = 0.
            trial_count += 1
            audit.counts["dbim_linesearch_trials"] += 1
            trial = audit.try_material(proposed, f"dbim/u{iteration + 1}/t{trial_count}",
                                       initial=candidate.current)
            if trial is not None and trial.loss < previous_loss - 1.e-13:
                candidate, accepted = trial, True
                break
        history.append(dict(update=iteration+1, inner_cg=inner, line_search_trials=trial_count,
                            accepted=accepted, prior_loss=previous_loss, candidate_loss=candidate.loss,
                            completed_CPU_s=audit.elapsed))
        if not accepted:
            reason = "cpu_budget" if audit.left <= 0 else "no_loss_decrease"
            break

    return dict(updates=sum(item["accepted"] for item in history), history=history,
                current_space="physical state solved from material on entire grid",
                linearization="full distorted-wave tangent with adjoint, damped truncated GN",
                gn_cg_iterations=config.gn_cg_iterations, max_contrast_change=config.max_contrast_change,
                stop_reason=reason)


@torch.no_grad()
def run_control(case, arm, *, seed, audit, config=ControlConfig()):
    """Generate control candidates and return method diagnostics for the shared ledger."""
    if arm not in ARMS:
        raise ValueError(f"Unknown control arm: {arm}")
    if seed is None or audit.best is None:
        return dict(arm=arm, updates=0, stop_reason="initial_material_unqualified")

    start_wall, start_cpu = perf_counter(), audit.elapsed
    if audit.left <= 0:
        details = dict(updates=0, stop_reason="cpu_budget")
    elif arm == "dbim":
        details = _run_dbim(case, seed, audit, config)
    else:
        details = _run_auxiliary(case, arm, seed, audit, config)
    return dict(arm=arm, **details, control_CPU_s=audit.elapsed - start_cpu,
                control_wall_s=perf_counter() - start_wall)
