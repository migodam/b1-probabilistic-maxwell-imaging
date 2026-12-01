"""Matched hard and soft virtual-absorption experiments on the archived engine."""
from __future__ import annotations

from functools import partial
from time import perf_counter

import numpy as np
import torch

from .shared import Budget, host, run_budgeted

from campaign_inputs import _kernel
from cuda_loop import StageGraph, StageGraphUnavailable
from gpu_solver import TorchGreen, material_update
from physics_avl_cie import CurrentSpace, _host_to_device, _norm2, current_step


ARMS = ("hard_cie", "vl_hard_cie", "soft_cie", "vl_soft_cie", "nie_common", "nie_native")
VL_ARMS = ("vl_hard_cie", "vl_soft_cie")
SOFT_ARMS = ("soft_cie", "vl_soft_cie")
NIE_ARMS = ("nie_common", "nie_native")
PAPER_NIE_REFERENCE_BETA = (6.0, 2.0, 0.5)
PAPER_NIE_REPORTED_BETA = {
    "austria_eps3p5_400MHz": (6.0, 2.0, 0.5),
    "austria_eps4_400MHz": (8.0, 2.0, 0.5),
    "austria_eps2_750MHz": (8.0, 2.0, 0.5),
}


class VisibleCurrentSpace(CurrentSpace):
    """Original projected IDFT, extended by each source's orthonormal DPCS."""

    def __init__(self, shape, mf, groups, *, device, dtype, counts):
        super().__init__(shape, mf, groups, coefficient=True, device=device, dtype=dtype,
                         counts=counts)
        self.n_gamma = len(self.frequencies)
        self.n_eta = max((basis.shape[1] for _, basis, _ in self.groups), default=0)

    def apply(self, coefficients):
        dark = super().apply(coefficients[:self.n_gamma])
        if self.n_eta == 0:
            return dark
        eta = coefficients[self.n_gamma:]
        visible = torch.zeros_like(dark)
        for cols, basis, _ in self.groups:
            source_eta = eta[:basis.shape[1]].index_select(1, cols)
            visible.index_copy_(1, cols, basis @ source_eta)
        self.counts["soft_eta_forward"] += coefficients.shape[1]
        return dark + visible

    def adjoint(self, current):
        gamma = super().adjoint(current)
        if self.n_eta == 0:
            return gamma
        eta = current.new_zeros((self.n_eta, current.shape[1]))
        for cols, basis, basis_h in self.groups:
            eta[:basis.shape[1]].index_copy_(1, cols, basis_h @ current.index_select(1, cols))
        self.counts["soft_eta_adjoint"] += current.shape[1]
        return torch.cat((gamma, eta), dim=0)

    def transport(self, previous, previous_space):
        if previous_space is None:
            return previous.new_zeros((self.n_gamma + self.n_eta, previous.shape[1]))
        gamma = super().transport(previous[:previous_space.n_gamma], previous_space)
        eta = previous[previous_space.n_gamma:]
        return torch.cat((gamma, eta), dim=0)


def stage_green(context, strength):
    """Replace only the internal disk-cell Green, including its analytic self term."""
    if strength == 0:
        return context.green0
    case = context.case
    kernel = _kernel(case.centers, case.shape, case.radius, case.k0 + 1j * strength)
    return TorchGreen(kernel, case.shape, context.counts, device=context.device, dtype=context.dtype)


def coefficient_delta(increment, previous):
    """Equation (15/16), with 0/0 sources counted as zero and x/0 as +inf."""
    numerator = _norm2(increment, 0)
    denominator = _norm2(previous, 0)
    return torch.where(numerator == 0, 0, numerator / denominator).mean().sqrt()


def run_timed(case, arm, *, alpha0=0.0, device="cuda", dtype=torch.complex64, budget=Budget()):
    """Return the selected material, the cost receipt and all candidate arrays."""
    if arm not in ARMS:
        raise ValueError(f"Unknown matched engine arm {arm}")
    alpha0 = float(alpha0)
    if not np.isfinite(alpha0) or alpha0 < 0:
        raise ValueError("alpha0 must be a finite, nonnegative native inverse length")
    effective_alpha = alpha0 if arm in VL_ARMS else 0.0

    def updates(context, record):
        return _run(context, record, arm, effective_alpha)

    return run_budgeted(case, arm, updates, device=device, dtype=dtype, budget=budget)


def _run(context, record, arm, alpha0, *, historical_soft=False):
    case, budget = context.case, context.budget
    soft = arm in SOFT_ARMS
    native_nie = arm == "nie_native"
    betas = (
        PAPER_NIE_REPORTED_BETA.get(case.case_id, PAPER_NIE_REFERENCE_BETA)
        if native_nie else context.betas
    )
    current_betas = betas if arm in NIE_ARMS else (betas[0],) * len(betas)
    alpha = (alpha0, alpha0 * 0.25, 0.0)
    native_gates = (0.01, 0.001, 0.001) if native_nie else (0.001,) * len(alpha)
    prior = context.reg
    m = _host_to_device(case.m_init, context.device, context.real_dtype).reshape(-1)
    m = m.clamp(case.lower, case.upper)
    initial = record(m, 0, -1)
    if not initial["qualified"]:
        raise RuntimeError("Initial material did not qualify at the original Maxwell audit")
    determ, groups = context._fresh_basis()
    ranks = source_ranks(case, groups)
    j = determ.clone()
    previous_space = None
    coefficients = j.new_zeros((0, j.shape[1]))
    max_steps = budget.per_stage * len(alpha)
    gamma_delta = m.new_empty(max_steps)
    eta_delta = m.new_empty(max_steps)
    stages, graph_errors = [], []
    aux_steps, aux_current, aux_field = [], [], []
    step = 0

    for stage, (mf, bm, bj, strength) in enumerate(zip(context.modes, betas, current_betas, alpha)):
        if record.wall_exhausted:
            break
        stage_started = perf_counter()
        start_step = step
        greens = stage_green(context, strength)
        if soft and not historical_soft:
            space = VisibleCurrentSpace(case.shape, mf, groups, device=context.device,
                                        dtype=context.dtype, counts=context.counts)
        else:
            space = CurrentSpace(case.shape, mf, groups, coefficient=not historical_soft,
                                 device=context.device, dtype=context.dtype, counts=context.counts)
        if historical_soft:
            j = space.project(j)
            coefficients = j - determ
            n_gamma = case.n
        else:
            coefficients = space.transport(coefficients, previous_space)
            j = determ + space.apply(coefficients)
            n_gamma = len(space.frequencies)
        previous_space = space
        e = context.B + greens.apply(j)
        old_gradient = old_direction = graph = None
        step_current = partial(current_step, beta=bj, greens=greens, ports=context.ports,
                               weights=context.ws, space=space, wd=context.wd,
                               sourcewise=not historical_soft)

        def step_material(current, field, material):
            return material_update(current, field, material, bm, context.ws, case.lower, case.upper,
                                   prior, context.counts, steps=3)

        for inner in range(budget.per_stage):
            if inner == 1 and budget.per_stage >= 12 and budget.use_graph and context.device.type == "cuda":
                try:
                    graph = StageGraph(step_current, step_material, (j, e, m, old_gradient, old_direction),
                                       counts=context.counts)
                except StageGraphUnavailable as error:
                    graph_errors.append(str(error))
            if graph is None:
                j, e, old_gradient, old_direction, length = step_current(
                    j, e, m, old_gradient, old_direction)
                m = step_material(j, e, m)
            else:
                j, e, m, old_gradient, old_direction, length = graph.replay()
            increment = length * old_direction
            gamma_delta[step] = coefficient_delta(increment[:n_gamma], coefficients[:n_gamma])
            if soft and not historical_soft:
                eta_delta[step] = coefficient_delta(increment[n_gamma:], coefficients[n_gamma:])
            coefficients = coefficients + increment
            context.counts["current_PR_steps"] += 1
            step += 1
            stage_end = inner == budget.per_stage - 1
            if stage_end or step % budget.audit_stride == 0 or record.wall_exhausted:
                metrics = checkpoint_diagnostics(context, j, e, m)
                if budget.save_auxiliary_state:
                    aux_steps.append(step)
                    aux_current.append(host(j))
                    aux_field.append(host(e))
                record(m, step, stage, **metrics)
            if record.wall_exhausted:
                break
        del graph
        stages.append(dict(
            stage=stage, mf=mf, beta_current=bj, beta_material=bm, alpha=strength,
            green_diagonal_real=float(greens.kernel[0, 0].real),
            green_diagonal_imag=float(greens.kernel[0, 0].imag),
            gamma_rows=n_gamma,
            eta_rows_by_source=ranks if soft and not historical_soft else None,
            start_step=start_step + 1, end_step=step,
            started_wall_s=stage_started - record.started,
            elapsed_wall_s=perf_counter() - record.started,
            paper_delta_threshold=native_gates[stage],
        ))

    gamma = host(gamma_delta[:step])
    for row in stages:
        start, end = row["start_step"], row["end_step"]
        row["first_delta_below_1e3"] = first_crossing(gamma, start, end, 0.001)
        row["first_paper_delta_crossing"] = first_crossing(gamma, start, end, row["paper_delta_threshold"])
    details = dict(
        updates=step,
        planned_updates=max_steps,
        audit_stride=budget.audit_stride,
        stop_reason="full_schedule" if step == max_steps else "wall_limit",
        coefficient_stop_policy="record_only",
        alpha0=alpha0,
        planned_alpha=list(alpha),
        stages=stages,
        receiver_rank_cap=context.rank,
        receiver_rank_by_source=ranks,
        current_space="archived_soft_range_reference" if historical_soft else (
            "visible_eta_plus_projected_native_idft" if soft else "projected_native_idft"
        ),
        current_PR="global" if historical_soft else "sourcewise",
        prior_in_material_updates=prior is not None,
        prior_in_original_frequency_selection=True,
        material_bounds=[case.lower, case.upper],
        initial_material="public_case_m_init_clipped_to_box",
        planned_beta_current=list(current_betas),
        planned_beta_material=list(betas),
        planned_mf=list(context.modes),
        common_schedule_inputs="grid_shape_electrical_width_and_measured_acquisition",
        first_delta_below_1e3=next((row["first_delta_below_1e3"] for row in stages
                                   if row["first_delta_below_1e3"] is not None), None),
        graph_errors=graph_errors,
    )
    trace = dict(update_step=np.arange(1, step + 1, dtype=np.int32), coeff_delta=gamma)
    if soft and not historical_soft:
        trace["eta_delta"] = host(eta_delta[:step])
    if aux_steps:
        trace["auxiliary_candidate_step"] = np.asarray(aux_steps, dtype=np.int32)
        trace["candidate_auxiliary_j"] = np.stack(aux_current)
        trace["candidate_auxiliary_e"] = np.stack(aux_field)
    return m, details, trace


def source_ranks(case, groups):
    ranks = np.zeros(case.ns, dtype=int)
    for columns, basis in groups:
        ranks[columns] = basis.shape[1]
    return ranks.tolist()


def first_crossing(delta, start, end, threshold):
    # The first per-stage update has no established PR history.
    crossings = np.flatnonzero(delta[start:end] < threshold)
    return None if len(crossings) == 0 else int(start + 1 + crossings[0])


def checkpoint_diagnostics(context, j, e, material):
    """Auxiliary currents on the training ports and both internal equations."""
    true_e = context.B + context.green0.apply(j)
    data_residual = context.ports.apply(j) - context.ports.Y
    y2 = torch.where(context.ports.y2 > 0, context.ports.y2, 1)
    values = torch.stack((
        (_norm2(data_residual) / y2).sqrt(),
        (_norm2(j - material[:, None] * e, 0) * context.ws).mean().sqrt(),
        (_norm2(j - material[:, None] * true_e, 0) * context.ws).mean().sqrt(),
    ))
    data, state, original_state = (float(x) if np.isfinite(x) else None for x in host(values))
    return dict(auxiliary_data_relres=data, auxiliary_state_relres=state,
                auxiliary_original_state_relres=original_state)
