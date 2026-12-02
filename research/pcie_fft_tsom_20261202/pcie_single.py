"""Paired single-frequency CIE on sealed observations and public original-VIE audits."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
import os
from time import perf_counter

import numpy as np
import torch

from pcie_core import CurrentStep, HERE, PART1, MetricSettings, coeff_delta, step_material
from pcie_data import list_cases, load_case as blind_case
from campaign_inputs import Case, Regularizer, load_case as archived_case
from engine.shared import Budget, run_budgeted, host
from engine.va_cie import VisibleCurrentSpace, checkpoint_diagnostics
from physics_avl_cie import CurrentSpace
from part1_io import read_json, write_json, save_npz


IDENTITY = MetricSettings()
METRICS = {
    "hard": IDENTITY, "soft": IDENTITY, "nie": IDENTITY, "nie_native": IDENTITY,
    "r0_state_hard": MetricSettings("state", max_age=12),
    "r0_state_soft": MetricSettings("state", max_age=12),
    "r0_wood_hard": MetricSettings("woodbury", max_age=12),
    "r0_wood_soft": MetricSettings("woodbury", max_age=12),
}
BASELINES = ("som", "dbim")
GATE = 1e-3


def geometry(case):
    return {"kernel": case._kernel0, "shape": case.shape, "k": case.k0,
            "length": case.roi_L, "radius": case.radius}


def load_original(case_id):
    if case_id.startswith("va1_dev_"):
        return archived_case(case_id, PART1 / "inputs/development")
    case = blind_case(case_id)
    return Case(
        id=case.id, case_id=case.id, cohort=case.queue, suite=case.queue,
        B=case.B, S=case.S, Y=case.Y, mask=case.M, shape=case.shape, centers=case.centers,
        dx=case.dx, radius=case.radius, k0=case.k, lower=case.lower, upper=case.upper,
        m_init=case.initial, delta=case.delta, source_ids=case.source_ids, receiver_ids=case.receiver_ids,
        reg=Regularizer(case.shape), metadata=case.metadata, _kernel0=case.G.kernel, measured=case.measured,
    )


def _matched(context, ledger, *, arm, setting, policy):
    case = context.case
    m = torch.as_tensor(case.m_init.copy(), device=context.device, dtype=context.real_dtype).reshape(-1)
    m = m.clamp(case.lower, case.upper)
    ledger(m, 0, -1)
    determined, groups = context._fresh_basis()
    j = determined.clone()
    previous_space = None
    coefficients = j.new_empty((0, j.shape[1]))
    mode = arm.split("_")[-1]
    is_nie = arm in ("nie", "nie_native")
    beta_values = context.betas
    native_paper = arm == "nie_native"
    current_beta = beta_values if is_nie else (beta_values[0],)*len(beta_values)
    prior = None if native_paper else context.reg
    material_steps = 0 if native_paper else 3
    total = context.budget.per_stage*len(beta_values)
    delta_trace = m.new_empty(total)
    eta_trace = m.new_zeros(total)
    iteration_end = []
    stage_rows = []
    step = 0
    optimization = CurrentStep(
        context.green0, context.ports, context.ws, geometry(case), context.counts, setting)
    try:
        for stage, (mf, beta, bj) in enumerate(zip(context.modes, beta_values, current_beta)):
            if ledger.wall_exhausted:
                break
            stage_start = perf_counter()
            space_class = VisibleCurrentSpace if mode == "soft" else CurrentSpace
            kwargs = dict(device=context.device, dtype=context.dtype, counts=context.counts)
            if space_class is CurrentSpace:
                kwargs["coefficient"] = True
            space = space_class(case.shape, mf, groups, **kwargs)
            coefficients = space.transport(coefficients, previous_space)
            j = determined + space.apply(coefficients)
            e = context.B+context.green0.apply(j)
            optimization.reset()
            previous_space = space
            n_gamma = len(space.frequencies)
            stage_reason = "update_ceiling"
            gate_here = (0.01 if stage == 0 else GATE) if policy == "native" and native_paper else GATE
            gate_step = None
            first_step = step+1
            inner = 0
            for inner in range(1, context.budget.per_stage+1):
                if ledger.wall_exhausted:
                    stage_reason = "wall_ceiling"
                    break
                j, e, increment = optimization.step(j, e, m, bj, space)
                m = (step_material(j, e, m, beta, context.ws, case.lower, case.upper, prior, context.counts)
                     if material_steps else
                     material_update_native(j, e, m, beta, context))
                delta = coeff_delta(increment[:n_gamma], coefficients[:n_gamma])
                if mode == "soft" and coefficients.shape[0] > n_gamma:
                    eta_trace[step] = coeff_delta(increment[n_gamma:], coefficients[n_gamma:])
                delta_trace[step] = delta
                coefficients = coefficients + increment
                step += 1
                # A stage declared stopped at the first actual opening of the coefficient gate.
                crossed = bool(delta < gate_here)
                if crossed and gate_step is None:
                    gate_step = step
                gate_exit = crossed and policy != "fixed"
                if gate_exit:
                    stage_reason = "delta_sqrt_gate"
                periodic = step % context.budget.audit_stride == 0
                if periodic or gate_exit or inner == context.budget.per_stage:
                    report = checkpoint_diagnostics(context, j, e, m)
                    ledger(m, step, stage, **report)
                iteration_end.append(perf_counter()-ledger.started)
                if gate_exit:
                    break
            stage_rows.append(dict(stage=stage, mf=mf, beta_current=bj, beta_material=beta,
                                   first_step=first_step, last_step=step, stop=stage_reason,
                                   gate=gate_here, first_gate_step=gate_step,
                                   wall_s=perf_counter()-stage_start, gamma_rows=n_gamma))
    finally:
        optimization.close()
    details = dict(
        updates=step, planned_updates=total, stop_reason=(
            "wall_ceiling" if ledger.wall_exhausted else "schedule_finished"),
        coefficient_stop_policy=policy, stages=stage_rows, sourcewise_PR=True,
        current_space="visible_eta_plus_projected_native_idft" if mode == "soft" else "projected_native_idft",
        factor_refresh=[] if optimization.metric is None else optimization.metric.refresh,
        metric=setting.__dict__, current_and_material_beta_shared=is_nie,
        prior_in_material_step=prior is not None)
    arrays = dict(update_step=np.arange(1, step+1, dtype=np.int32),
                  coeff_delta=host(delta_trace[:step]), eta_delta=host(eta_trace[:step]),
                  update_wall_s=np.asarray(iteration_end))
    return m, details, arrays


def material_update_native(j, e, m, beta, context):
    from gpu_solver import material_update
    return material_update(j, e, m, beta, context.ws, context.case.lower,
                           context.case.upper, None, context.counts, steps=0)


def _run_case(case_id, arm, *, out, stage_steps, stride, wall, policy, device, settings_path, force_dense):
    target = out/case_id/arm
    receipt_path = target.with_suffix(".json")
    npz_path = target.with_suffix(".npz")
    if receipt_path.is_file() and npz_path.is_file():
        return case_id, arm, read_json(receipt_path).get("wall_s")
    started = perf_counter()
    case = load_original(case_id)
    startup = perf_counter()-started
    budget = Budget(per_stage=stage_steps, audit_stride=stride,
                    wall_limit_s=None if wall is None else max(.001, wall-startup),
                    dense_original_audit=force_dense)
    if arm == "som":
        from baselines.classical import run_timed as run_classical
        _, receipt, arrays = run_classical(case, arm, device=device, dtype=torch.complex128, budget=budget)
    elif arm == "dbim":
        from pcie_dbim import run_dbim
        receipt, arrays = run_dbim(case, device, budget)
    else:
        settings = METRICS
        if settings_path is not None:
            settings = settings | {key: MetricSettings(**value) for key, value in read_json(settings_path).items()}
        function = partial(_matched, arm=arm, setting=settings[arm], policy=policy)
        _, receipt, arrays = run_budgeted(case, arm, function, device=device, dtype=torch.complex128, budget=budget)
    receipt["observation_load_s"] = startup
    receipt["end_to_end_wall_s"] = receipt["wall_s"]+startup
    receipt["requested_wall_s"] = wall
    receipt["cohort"] = case.cohort
    receipt["operator_side"] = case.shape[0]
    receipt["metadata"] = case.metadata
    save_npz(npz_path, **arrays)
    write_json(receipt_path, receipt)
    return case_id, arm, receipt["end_to_end_wall_s"]


def _set_threads():
    torch.set_num_threads(1)


def _group(cases, arms):
    for i, case in enumerate(cases):
        # Rotate arm order within material blocks to reduce drift from cache and heating.
        shift = i % len(arms)
        for arm in arms[shift:]+arms[:shift]:
            yield case, arm


def _run_group(jobs, output, **kwargs):
    for case_id, arm in jobs:
        try:
            row = _run_case(case_id, arm, out=output, **kwargs)
        except Exception as error:
            target = output/case_id/f"{arm}.error.json"
            write_json(target, dict(observation=case_id, arm=arm, failure=repr(error)))
            print(f"FAILED {case_id} {arm} {error!r}", flush=True)
            if kwargs["device"] == "cuda":
                raise
        else:
            print(f"PAID {row[0]} {row[1]} {row[2]:.4f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+")
    group.add_argument("--queue", nargs="+")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--wall", type=float)
    parser.add_argument("--policy", choices=("fixed", "gate", "native"), default="fixed")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--force-dense", action="store_true")
    args = parser.parse_args()
    ids = args.ids or list(dict.fromkeys(row["case_id"] for q in args.queue for row in list_cases(q)))
    options = dict(stage_steps=args.steps, stride=args.stride, wall=args.wall, policy=args.policy,
                   device=args.device, settings_path=args.settings, force_dense=args.force_dense)
    _set_threads()
    if args.workers == 1:
        _run_group(_group(ids, args.arms), args.out, **options)
    else:
        if args.device == "cuda":
            parser.error("CUDA timed runs require a single worker")
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_set_threads) as pool:
            # Assign each object and all of its pairings to the same worker.
            futures = [pool.submit(_run_group, list(_group(block, args.arms)), args.out, **options)
                       for block in (ids[index::args.workers] for index in range(args.workers)) if block]
            for future in futures:
                future.result()


if __name__ == "__main__":
    main()
