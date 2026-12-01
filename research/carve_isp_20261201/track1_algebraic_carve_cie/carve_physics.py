"""Original-frequency audits and reusable exact distorted-wave actions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
import torch

_PREVIOUS = Path(__file__).resolve().parents[1].parent / "va_cie_tap_20261201"
for _path in (_PREVIOUS / "part1_current_space", _PREVIOUS / "part2_large_scale_engine"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import assets  # Loads the frozen Part 2 propagation dependencies.
from engine.shared import Budget as Part1Budget, host
from gpu_solver import TorchGreen, TorchPorts, TorchRegularizer, as_tensor
from large_helmholtz import BackendUnavailable, WaveResult
from physics_avl_cie import _sync, receiver_modes, schedule
from volume_engine import VolumeEngine


@dataclass(frozen=True)
class Budget(Part1Budget):
    dense_max_cells: int = 3600
    background_fraction: float = .25

    def __post_init__(self):
        super().__post_init__()
        if self.dense_max_cells < 0 or not 0 < self.background_fraction < 1:
            raise ValueError("Require a nonnegative dense cap and background budget fraction in (0, 1)")


class UnqualifiedSolve(RuntimeError):
    def __init__(self, label, result=None):
        super().__init__(label)
        self.result = result


class OriginalContext:
    """The public original model, with a factor reused for arbitrarily many right-hand sides."""

    def __init__(self, case, *, device="cpu", dtype=torch.complex128, budget=Budget()):
        self.case, self.budget = case, budget
        self.device, self.dtype = torch.device(device), dtype
        self.real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        self.counts = Counter()
        self.events = []
        self.B = as_tensor(case.B, device=self.device, dtype=dtype)
        self.ports = TorchPorts(case.S, case.Y, case.mask, self.counts, device=self.device, dtype=dtype)
        self.green0 = TorchGreen(case._kernel0, case.shape, self.counts, device=self.device, dtype=dtype)
        self.reg = TorchRegularizer(case.shape)
        self.ws = self.B.abs().square().sum(0).clamp_min(torch.finfo(self.real_dtype).tiny).reciprocal()
        self.wd = self.ports.wd
        self.modes, self.betas, self.rank = schedule(replace(case, case_id="public_acquisition"))
        self.deadline = float("inf")
        self.lower = self.B.real.new_full((case.n,), case.lower)
        self.upper = self.B.real.new_full((case.n,), case.upper)
        roi = case.metadata.get("public_roi_mask")
        self.roi = (self.lower < self.upper) if roi is None else as_tensor(
            roi, device=self.device, dtype=torch.bool).reshape(-1)
        self.lower = torch.where(self.roi, self.lower, 0)
        self.upper = torch.where(self.roi, self.upper, 0)
        self._basis = None

    def _fresh_basis(self):
        if self._basis is None:
            determ, groups = receiver_modes(self.case, self.rank, self.counts)
            self._basis = as_tensor(determ, device=self.device, dtype=self.dtype), groups
        return self._basis

    def project(self, material):
        return material.to(device=self.device, dtype=self.real_dtype).reshape(-1).clamp(
            self.lower, self.upper)

    def resolver(self, material, *, force_dense=False):
        return Resolver(self, material, force_dense=force_dense)

    def lossless_audit(self, material, *, force_dense=False, retain=False, deadline=None):
        deadline = self.deadline if deadline is None else deadline
        resolver = self.resolver(self.project(material), force_dense=force_dense)
        try:
            result = resolver.solve(self.B, deadline, label="original_forward", incident=True)
            pred = self.ports.apply(result.solution)
            residual = (pred-self.ports.Y).abs().square().sum()
            squared = residual/self.ports.y2.clamp_min(torch.finfo(self.real_dtype).tiny)
            record = dict(solve=result, pred=pred, relative_data_residual=squared.sqrt(),
                          objective=.5*squared+self.reg.value(resolver.material),
                          audit_precision="fp64" if self.dtype == torch.complex128 else "fp32",
                          setup=resolver.setup)
            if retain:
                record["resolver"] = resolver
                resolver = None
            return record
        finally:
            if resolver is not None:
                resolver.close()


class Resolver:
    """Solve (I-X_b G_0) with the original equation as a residual check."""

    def __init__(self, ctx, material, *, force_dense=False):
        self.ctx, self.material = ctx, material
        self.engine = None
        self.setup = None
        if bool(torch.count_nonzero(material)):
            begin = perf_counter()
            try:
                options = dict(k=ctx.case.k0, side_length=ctx.case.roi_L, radius=ctx.case.radius,
                               device=ctx.device, dtype=ctx.dtype)
                if ctx.case.n <= ctx.budget.dense_max_cells or (force_dense and ctx.case.n <= 3600):
                    self.engine = VolumeEngine(ctx.case._kernel0, ctx.case.shape, material,
                                               method="dense_lu", **options)
                else:
                    self.engine = VolumeEngine(ctx.case._kernel0, ctx.case.shape, material,
                                               method="helmholtz9", reduce_to_support=True, **options)
            except BackendUnavailable as exc:
                ctx.counts.update(exc.ledger.get("counts", {}))
                ctx.events.append(dict(kind="factor_failure", reason=str(exc), setup=exc.ledger,
                                       wall_s=perf_counter()-begin))
                raise UnqualifiedSolve(str(exc)) from exc
            self.setup = self.engine.setup_ledger
            ctx.counts.update(self.setup["counts"])

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def solve(self, rhs, deadline, *, label, adjoint=False, incident=False):
        if perf_counter() >= deadline:
            raise UnqualifiedSolve(label + "_unstarted_deadline")
        begin = perf_counter()
        if self.engine is None:
            solution = torch.zeros_like(rhs) if incident else rhs
            count = rhs.shape[1]
            zero = rhs.real.new_zeros(count)
            result = WaveResult(solution, zero, zero, zero == 0, zero.to(torch.long),
                                True, "exact_air", dict(counts={}))
        else:
            options = dict(rtol=1e-8 if rhs.dtype == torch.complex128 else 5e-6,
                           restart=self.ctx.budget.audit_restart,
                           maxiter=self.ctx.budget.audit_restart*self.ctx.budget.audit_restarts,
                           deadline=deadline if np.isfinite(deadline) else None)
            result = (self.engine.solve_forward(rhs, **options) if incident else
                      self.engine.solve(rhs, adjoint=adjoint, **options))
            self.ctx.counts.update(result.ledger["counts"])
        self.ctx.counts[label+"_RHS"] += rhs.shape[1]
        residual = float(result.max_relative_residual)
        done = perf_counter()
        self.ctx.events.append(dict(kind=label, converged=result.converged, method=result.method,
                                    max_original_residual=residual if np.isfinite(residual) else None,
                                    iterations=result.iterations, wall_s=done-begin,
                                    by_deadline=done <= deadline))
        if not result.converged or done > deadline:
            raise UnqualifiedSolve(label + "_unqualified_or_late", result)
        return result


class DistortedGreen:
    """G_b = G_0 R_b with R_b=(I-X_b G_0)^-1, transmitted to a fixed background."""

    def __init__(self, resolver, deadline):
        self.resolver, self.deadline = resolver, deadline
        self.green0 = resolver.ctx.green0

    def apply(self, q):
        result = self.resolver.solve(q, self.deadline, label="distorted_green")
        return self.green0.apply(result.solution)

    def adjoint(self, field):
        rhs = self.green0.adjoint(field)
        result = self.resolver.solve(rhs, self.deadline, label="distorted_green_adjoint", adjoint=True)
        return result.solution


class OriginalLedger:
    """Store every attempted candidate and select by a completed original-grid audit."""

    def __init__(self, context, started, cpu_started):
        self.context, self.started, self.cpu_started = context, started, cpu_started
        self.rows = []
        self.material = []
        self.predictions = []
        self.relative = []
        self.absolute = []
        self.physical_current = []
        self.best_index = None
        self.retained = {}
        cutoff = context.budget.wall_limit_s
        context.deadline = float("inf") if cutoff is None else started+cutoff

    @property
    def wall_exhausted(self):
        return perf_counter() >= self.context.deadline

    def __call__(self, material, step, stage, *, retain=False, deadline=None, eligible=True, **metrics):
        ctx = self.context
        deadline = ctx.deadline if deadline is None else min(deadline, ctx.deadline)
        begin = perf_counter()
        material = ctx.project(material)
        material_host = host(material)
        result = failure = None
        try:
            result = ctx.lossless_audit(material, retain=retain,
                                        force_dense=ctx.budget.dense_original_audit, deadline=deadline)
            solve = result["solve"]
        except UnqualifiedSolve as exc:
            failure = str(exc)
            solve = exc.result
        pred = host(result["pred"]) if result is not None else np.full_like(ctx.case.Y, np.nan)
        phi = float(result["objective"]) if result is not None else None
        train_res = float(result["relative_data_residual"]) if result is not None else None
        if phi is not None and not np.isfinite(phi+train_res):
            phi = train_res = None
            failure = "nonfinite_original_objective"
        rel = host(solve.source_relative_residual) if solve is not None else np.full(ctx.case.ns, np.inf)
        ab = host(solve.source_absolute_residual) if solve is not None else np.full(ctx.case.ns, np.inf)
        if ctx.budget.save_physical_state:
            current = host(solve.solution) if solve is not None else np.full_like(ctx.case.B, np.nan)
            self.physical_current.append(current)
        _sync(ctx.device)
        done = perf_counter()
        index = len(self.rows)
        qualified = failure is None
        within = done <= deadline
        take = qualified and within and eligible and (self.best_index is None or phi < self.rows[self.best_index]["phi"])
        row = dict(**metrics, candidate_index=index, step=int(step), stage=int(stage),
                   qualified=qualified, within_wall_budget=within, incumbent=take, phi=phi,
                   selection_eligible=eligible, selection_ready_wall_s=done-self.started if eligible else None,
                   train_res=train_res, reason=failure, solve_method=None if solve is None else solve.method,
                   solve_iterations=None if solve is None else solve.iterations,
                   max_state_relres=float(rel.max()) if np.isfinite(rel).all() else None,
                   audit_precision="fp64" if ctx.dtype == torch.complex128 else "fp32",
                   setup=None if result is None else result["setup"],
                   audit_started_wall_s=begin-self.started, audit_wall_s=done-begin,
                   elapsed_wall_s=done-self.started, elapsed_CPU_s=process_time()-self.cpu_started,
                   cumulative_counts=dict(ctx.counts))
        if result is not None and "resolver" in result:
            if qualified and within and retain:
                self.retained[index] = result
            else:
                result["resolver"].close()
        if take:
            self.best_index = index
        self.rows.append(row)
        self.material.append(material_host)
        self.predictions.append(pred)
        self.relative.append(rel)
        self.absolute.append(ab)
        return row

    def admit(self, index, deadline):
        """Allow a qualified audit to enter the selection pool when a policy finishes."""
        row = self.rows[index]
        when = perf_counter()
        if not row["qualified"] or not row["within_wall_budget"] or when > deadline:
            return False
        row["selection_eligible"] = True
        row["selection_ready_wall_s"] = when-self.started
        row["selection_ready_counts"] = dict(self.context.counts)
        if self.best_index is None or row["phi"] < self.rows[self.best_index]["phi"]:
            self.best_index = index
            row["incumbent"] = True
        return True

    def discard_except(self, candidates=()):
        for index in list(self.retained):
            if index not in candidates:
                self.retained.pop(index)["resolver"].close()

    def arrays(self):
        arrays = dict(
            candidate_chi=np.stack(self.material),
            candidate_step=np.asarray([row["step"] for row in self.rows], dtype=np.int32),
            candidate_stage=np.asarray([row["stage"] for row in self.rows], dtype=np.int16),
            candidate_wall_s=np.asarray([row["elapsed_wall_s"] for row in self.rows]),
            candidate_state_source_absolute=np.stack(self.absolute),
            candidate_state_source_relative=np.stack(self.relative),
            candidate_training_prediction=np.stack(self.predictions),
            candidate_policy_eligible=np.asarray([row["selection_eligible"] for row in self.rows]),
            candidate_selection_ready_wall_s=np.asarray([
                np.nan if row["selection_ready_wall_s"] is None else row["selection_ready_wall_s"]
                for row in self.rows]),
            candidate_qualified=np.asarray([row["qualified"] for row in self.rows]),
            candidate_within_wall_budget=np.asarray([row["within_wall_budget"] for row in self.rows]),
        )
        if self.physical_current:
            arrays["candidate_physical_current"] = np.stack(self.physical_current)
        return arrays
