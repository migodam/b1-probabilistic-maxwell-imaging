"""GPU ports of the observed-contract SOM and CSI controls."""
from __future__ import annotations

from functools import partial

import numpy as np
from scipy.linalg import eigh
import torch

from engine.shared import Budget, host, run_budgeted
from cuda_loop import StageGraph, StageGraphUnavailable
from gpu_solver import as_tensor, material_update, norm2


ARMS = ("som", "csi")
SOM_RANK = 5


def _som_deterministic(context):
    """D2 single-fold SOM DPCS, sharing a basis only between identical masks."""
    case = context.case
    groups = {}
    for source, mask in enumerate(case.mask.T):
        groups.setdefault(mask.tobytes(), []).append(source)

    deterministic = np.zeros(case.B.shape, dtype=np.complex128)
    bases = np.zeros((case.ns, case.n, SOM_RANK), dtype=np.complex128)
    ranks = np.zeros(case.ns, dtype=np.int32)
    for sources in groups.values():
        rows = np.flatnonzero(case.mask[:, sources[0]])
        if not rows.size:
            continue
        receiver = np.asarray(case.S[rows], dtype=np.complex128)
        gram = receiver @ receiver.conj().T
        eigenvalues, left = eigh(gram, subset_by_index=(max(0, len(rows) - SOM_RANK), len(rows) - 1),
                                 check_finite=False)
        context.counts["receiver_Gram_eigh"] += 1
        keep = eigenvalues > 1e-12 * max(float(eigenvalues[-1]), 1e-30)
        singular = np.sqrt(eigenvalues[keep][::-1])
        left = left[:, keep][:, ::-1]
        right = (receiver.conj().T @ left) / singular
        observed = case.Y[np.ix_(rows, sources)]
        deterministic[:, sources] = right @ ((left.conj().T @ observed) / singular[:, None])
        bases[sources, :, :len(singular)] = right
        ranks[sources] = len(singular)

    options = dict(device=context.device, dtype=context.dtype)
    determ = as_tensor(deterministic, **options)
    if len(groups) == 1:
        basis = as_tensor(bases[0, :, :ranks[0]], **options)
        adjoint = basis.mH.contiguous()

        def complement(gradient):
            return gradient - basis @ (adjoint @ gradient)
    else:
        basis = as_tensor(bases, **options)
        adjoint = basis.mH.contiguous()

        def complement(gradient):
            columns = gradient.T.unsqueeze(-1).contiguous()
            visible = basis.bmm(adjoint.bmm(columns))
            return gradient - visible.squeeze(-1).T

    return determ, complement, ranks, len(groups)


def _column_inner(a, b):
    return (a.conj() * b).real.sum(dim=0)


def _current_step(gamma, field, material, last_grad, last_dir, *,
                  context, deterministic, complement):
    """One source-wise PR+ step with the exact fixed-material LSIE line length."""
    tiny = torch.finfo(material.dtype).tiny
    current = deterministic + gamma
    data_residual = context.ports.residual(current)
    state_weighted = (current - material[:, None] * field) * context.ws
    gradient = context.ports.adjoint(data_residual * context.wd) + state_weighted
    gradient = gradient - context.green0.adjoint(material[:, None] * state_weighted)
    if complement is not None:
        gradient = complement(gradient)
        context.counts["som_dark_projection_RHS"] += gamma.shape[1]

    direction = -gradient
    if last_grad is not None:
        pr = _column_inner(gradient, gradient - last_grad) / norm2(last_grad, 0).clamp_min(tiny)
        direction = direction + last_dir * pr.clamp_min(0.)
        direction = torch.where(_column_inner(gradient, direction) >= 0., -gradient, direction)

    field_direction = context.green0.apply(direction)
    data_direction = context.ports.apply(direction)
    state_direction = direction - material[:, None] * field_direction
    curvature = context.wd * norm2(data_direction, 0) + context.ws * norm2(state_direction, 0)
    length = -_column_inner(gradient, direction) / curvature.clamp_min(tiny)
    move = direction * length
    # An orthonormal dark basis has the same coefficient norm as its pixel image.
    # The first step may divide by the zero-start floor from the original code.
    delta = (norm2(move, 0).double() / norm2(gamma, 0).double().clamp_min(1e-300)).mean().sqrt()
    return gamma + move, field + field_direction * length, gradient, direction, delta


def _updates(context, record, *, arm):
    case, budget = context.case, context.budget
    material = as_tensor(case.m_init, device=context.device, dtype=context.real_dtype).reshape(-1)
    material = material.clamp(case.lower, case.upper)
    record(material, 0, -1)
    total_updates = 3 * budget.per_stage
    delta_trace = torch.empty(total_updates, device=context.device, dtype=torch.float64)
    step = 0
    graph = None
    graph_errors = []
    mask_groups = ranks = None
    auxiliary_final = None

    if not record.wall_exhausted:
        if arm == "som":
            deterministic, complement, ranks, mask_groups = _som_deterministic(context)
        else:
            deterministic, complement = torch.zeros_like(context.B), None
        gamma = torch.zeros_like(context.B)
        field = context.B + context.green0.apply(deterministic)
        last_grad = last_dir = None
        current_step = partial(_current_step, context=context, deterministic=deterministic, complement=complement)

        def readout(dark, field, old):
            return material_update(deterministic + dark, field, old, None, context.ws,
                                   case.lower, case.upper, context.reg, context.counts, steps=3)

        for stage in range(3):
            if arm == "csi":
                # R6 clears the PR direction when a nominal comparison stage ends.
                last_grad = last_dir = None
                if stage > 0 and not record.wall_exhausted:
                    field = context.B + context.green0.apply(gamma)
            for inner in range(budget.per_stage):
                if record.wall_exhausted:
                    break
                if (graph is None and not graph_errors and last_grad is not None
                        and budget.use_graph and context.device.type == "cuda" and total_updates >= 12):
                    try:
                        graph = StageGraph(current_step, readout, (gamma, field, material, last_grad, last_dir),
                                           counts=context.counts)
                    except StageGraphUnavailable as error:
                        graph_errors.append(str(error))
                if graph is not None and last_grad is not None:
                    gamma, field, material, last_grad, last_dir, delta = graph.replay()
                else:
                    gamma, field, last_grad, last_dir, delta = current_step(gamma, field, material, last_grad, last_dir)
                    material = readout(gamma, field, material)
                    if graph is not None:
                        graph.reset((gamma, field, material, last_grad, last_dir))
                delta_trace[step].copy_(delta)
                step += 1
                context.counts["PR_CG_steps"] += 1
                if step % budget.audit_stride == 0 or inner + 1 == budget.per_stage:
                    if not record.wall_exhausted:
                        change = float(delta)
                        record(material, step, stage, delta=change if np.isfinite(change) else None)
            if record.wall_exhausted:
                break
        if budget.save_auxiliary_state:
            auxiliary_final = host(deterministic + gamma)

    delta = host(delta_trace[:step])
    update_step = np.arange(1, step + 1, dtype=np.int32)
    tested_step = update_step > 1
    if arm == "csi":
        tested_step &= (update_step - 1) % budget.per_stage != 0
    passing = update_step[tested_step & np.isfinite(delta) & (delta < 1e-3)]
    first_by_stage = []
    for stage in range(3):
        stage_passing = passing[(passing - 1) // budget.per_stage == stage]
        first_by_stage.append(int(stage_passing[0]) if len(stage_passing) else None)
    details = dict(
        updates=step,
        scheduled_updates=total_updates,
        stop_reason="SCHEDULE_COMPLETE" if step == total_updates else "WALL_BUDGET",
        first_delta_below_1e3=int(passing[0]) if len(passing) else None,
        first_delta_below_1e3_by_stage=first_by_stage,
        coefficient_threshold=1e-3,
        coefficient_denominator_floor=1e-300,
        coefficient_stop_applied=False,
        current_space="rank-5 DPCS + full orthogonal complement" if arm == "som" else "full pixel current",
        receiver_rank_cap=SOM_RANK if arm == "som" else 0,
        receiver_rank_by_source=None if ranks is None else ranks.tolist(),
        receiver_mask_groups=mask_groups,
        sourcewise_cg=True,
        reset_pr_at_stage_boundaries=arm == "csi",
        prior_in_material_updates=True,
        prior_in_original_frequency_selection=True,
        prior=dict(smooth=context.reg.smooth, tv=context.reg.tv, epsilon=context.reg.epsilon,
                   edge_scale=context.reg.edge_scale, material_steps=3),
        material_box=[case.lower, case.upper],
        graph_errors=graph_errors,
    )
    extra = dict(update_step=update_step, coeff_delta=delta)
    if auxiliary_final is not None:
        extra["auxiliary_current_final"] = auxiliary_final
    return material, details, extra


def run_timed(case, arm, *, device="cuda", dtype=torch.complex64, budget=Budget()):
    """Return the original-frequency winning chi, receipt, and all paid arrays."""
    arm = arm.lower()
    if arm not in ARMS:
        raise ValueError(f"Unknown classical arm: {arm}")
    return run_budgeted(case, arm, partial(_updates, arm=arm), device=device, dtype=dtype, budget=budget)
