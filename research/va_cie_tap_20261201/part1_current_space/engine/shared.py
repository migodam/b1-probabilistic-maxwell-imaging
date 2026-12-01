"""Original GPU operators, wall-clock accounting, and paid candidate ledger."""
from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter, process_time

import numpy as np
import torch


# Resolve the captured original campaign modules for both worktree and portable runs.
from part1_io import PARENT as ARCHIVE

from gpu_solver import PhysicalSolveError
from physics_avl_cie import PhysicalContext as ArchivePhysicalContext, _sync


@dataclass(frozen=True)
class Budget:
    """Three stages, with optional wall cutoff at paid audit boundaries."""

    per_stage: int = 300
    audit_stride: int = 50
    audit_restart: int = 40
    audit_restarts: int = 5
    use_graph: bool = False
    wall_limit_s: float | None = None
    save_auxiliary_state: bool = False
    save_physical_state: bool = False
    dense_original_audit: bool = False

    def __post_init__(self):
        if min(self.per_stage, self.audit_stride, self.audit_restart, self.audit_restarts) < 1:
            raise ValueError("Positive stage, audit-stride and audit-solve budgets required")
        if self.wall_limit_s is not None and (
            not np.isfinite(self.wall_limit_s) or self.wall_limit_s <= 0
        ):
            raise ValueError("The optional wall cutoff must be finite and positive")


class PhysicalContext(ArchivePhysicalContext):
    """Use the archived numerical inputs and its acquisition-based schedule."""

    def __init__(self, case, **kwargs):
        # An archived Austria selector keys off IDs that encode known contrast.
        # Only acquisition parameters enter the matched schedule.
        super().__init__(replace(case, case_id="public_acquisition"), **kwargs)
        self.case = case


def host(tensor):
    return tensor.detach().cpu().numpy().copy()


class CandidateLedger:
    """Save all attempts and select only among completed qualified audits."""

    def __init__(self, context, started, cpu_started):
        self.context = context
        self.started = started
        self.cpu_started = cpu_started
        self.rows = []
        self.material = []
        self.source_absolute = []
        self.source_relative = []
        self.training_prediction = []
        self.physical_current = []
        self.best_index = None

    def __call__(self, material, step, stage, **metrics):
        context = self.context
        if self.rows and step <= self.rows[-1]["step"]:
            raise ValueError("Original-physics audit steps must be strictly increasing")
        material_host = host(material)
        audit_started = perf_counter()
        precision = "fp32" if context.dtype == torch.complex64 else "fp64"
        try:
            result = context.lossless_audit(material, force_dense=context.budget.dense_original_audit)
        except PhysicalSolveError as error:
            solve = error.result
            if context.dtype == torch.complex64:
                precision = "fp64_retry"
            phi = residual = None
            reason = str(error)
            prediction = np.full(context.ports.Y.shape, np.nan + 1j * np.nan,
                                 dtype=np.complex128 if context.dtype == torch.complex128 else np.complex64)
        else:
            solve = result["solve"]
            precision = result["audit_precision"]
            phi = float(result["objective"])
            residual = float(result["relative_data_residual"])
            prediction = host(result["pred"])
            reason = None
            if not np.isfinite(phi) or not np.isfinite(residual):
                phi = residual = None
                reason = "nonfinite_original_frequency_objective"
        absolute = host(solve.source_absolute_residual)
        relative = host(solve.source_relative_residual)
        if context.budget.save_physical_state:
            self.physical_current.append(host(solve.current))
        max_relative = float(np.max(relative))
        _sync(context.device)
        finished = perf_counter()
        elapsed = finished - self.started
        cutoff = context.budget.wall_limit_s
        available = cutoff is None or elapsed <= cutoff
        qualified = reason is None
        incumbent = qualified and available and (
            self.best_index is None or phi < self.rows[self.best_index]["phi"]
        )
        row = dict(
            **metrics,
            candidate_index=len(self.rows),
            step=int(step),
            stage=int(stage),
            qualified=qualified,
            within_wall_budget=available,
            incumbent=incumbent,
            phi=phi,
            train_res=residual,
            reason=reason,
            solve_method=solve.method,
            solve_iterations=solve.iterations,
            max_state_relres=max_relative if np.isfinite(max_relative) else None,
            audit_precision=precision,
            audit_started_wall_s=audit_started - self.started,
            audit_wall_s=finished - audit_started,
            elapsed_wall_s=elapsed,
            elapsed_CPU_s=process_time() - self.cpu_started,
        )
        if incumbent:
            self.best_index = len(self.rows)
        self.rows.append(row)
        self.material.append(material_host)
        self.source_absolute.append(absolute)
        self.source_relative.append(relative)
        self.training_prediction.append(prediction)
        return row

    @property
    def wall_exhausted(self):
        cutoff = self.context.budget.wall_limit_s
        return cutoff is not None and perf_counter() - self.started >= cutoff

    def arrays(self):
        arrays = dict(
            candidate_chi=np.stack(self.material),
            candidate_step=np.asarray([row["step"] for row in self.rows], dtype=np.int32),
            candidate_stage=np.asarray([row["stage"] for row in self.rows], dtype=np.int16),
            candidate_wall_s=np.asarray([row["elapsed_wall_s"] for row in self.rows]),
            candidate_state_source_absolute=np.stack(self.source_absolute),
            candidate_state_source_relative=np.stack(self.source_relative),
            candidate_training_prediction=np.stack(self.training_prediction),
            candidate_qualified=np.asarray([row["qualified"] for row in self.rows]),
            candidate_within_wall_budget=np.asarray([row["within_wall_budget"] for row in self.rows]),
        )
        if self.physical_current:
            arrays["candidate_physical_current"] = np.stack(self.physical_current)
        return arrays


@torch.no_grad()
def run_budgeted(case, arm, updates, *, device="cuda", dtype=torch.complex64, budget=Budget()):
    """Time context setup, actual updates, checkpoint audits and host readback."""
    device = torch.device(device)
    _sync(device)
    started, cpu_started = perf_counter(), process_time()
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.reset_peak_memory_stats(device)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
    context = PhysicalContext(case, device=device, dtype=dtype, budget=budget)
    record = CandidateLedger(context, started, cpu_started)
    material_final, details, additional_arrays = updates(context, record)
    if not record.rows or record.rows[0]["step"] != 0:
        raise RuntimeError("The observation's shared step-0 candidate was not audited")
    trace = record.arrays()
    trace["material_final"] = host(material_final)
    trace.update(additional_arrays)
    winner = record.rows[record.best_index] if record.best_index is not None else None
    prediction = None if winner is None else trace["candidate_chi"][record.best_index].copy()
    if device.type == "cuda":
        with torch.cuda.device(device):
            end.record()
    _sync(device)
    wall_s = perf_counter() - started
    cpu_s = process_time() - cpu_started
    counts = dict(context.counts)
    receipt = dict(
        **details,
        observation_id=case.id,
        arm=arm,
        audits=record.rows,
        best_index=record.best_index,
        best_step=None if winner is None else winner["step"],
        phi=None if winner is None else winner["phi"],
        train_res=None if winner is None else winner["train_res"],
        wall_s=wall_s,
        CPU_s=cpu_s,
        device_interval_s=begin.elapsed_time(end) / 1000.0 if device.type == "cuda" else None,
        gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        device=str(device),
        dtype=str(dtype).removeprefix("torch."),
        counts=counts,
        FFT_2D=sum(value for key, value in counts.items() if key.endswith("_2D_transforms")),
        LU=counts.get("LU", 0),
        wall_limit_s=budget.wall_limit_s,
    )
    return prediction, receipt, trace
