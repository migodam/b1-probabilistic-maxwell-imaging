"""Original-Maxwell timed Soft-CIE and anchored sparse frequency hopping."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from math import ceil, pi, sqrt
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace
import os
import sys

import numpy as np
import torch
import torch.nn.functional as functional

HERE = Path(__file__).resolve().parent
TAP = Path(os.environ.get("INV_SLAM_TAP_SOURCE", HERE / "vendor"))
if not (TAP / "gpu_solver.py").is_file():
    TAP = HERE.parents[1] / "hc_cie_tap_campaign_20261130"
if not (TAP / "gpu_solver.py").is_file():
    raise ImportError("Stage the original TAP physics sources or set INV_SLAM_TAP_SOURCE")
sys.path.insert(0, str(TAP))

from cuda_loop import StageGraph, StageGraphUnavailable
from gpu_solver import TorchGreen, TorchPorts, TorchRegularizer, material_update, norm2
from physics_avl_cie import CurrentSpace, current_step, receiver_modes
from large_data import ROI_RADIUS, band_plan, coords, make_kernel, pixel_average
from large_helmholtz import BackendUnavailable, FullWaveSolver


ARMS = {
    "soft_cie": (False, False),
    "vl_cie": (False, True),
    "fh_cie": (True, False),
    "fh_vl_cie": (True, True),
}


@dataclass(frozen=True)
class Settings:
    seconds: float
    backend: str = "auto"
    audit_rtol: float = 1e-7
    audit_maxiter: int = 144
    audit_restart: int = 32
    audit_stride: int = 48
    max_stage_updates: int = 750
    checkpoint_every: int = 8
    low_points_per_wavelength: int = 20
    low_recheck: bool = False
    upper: float = 20.0
    graph: bool = True


def numpy_tensor(value, device, dtype):
    return torch.as_tensor(np.array(value, copy=True), device=device, dtype=dtype)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def max_norm(x):
    return float(torch.linalg.vector_norm(x, dim=0).max())


def phase_statistics(prediction, observation):
    p, y = prediction, observation
    weight = y.abs().square()
    denominator = weight.sum().clamp_min(1e-300)
    cross = (p * y.conj()).real
    magnitude = p.abs() * y.abs()
    both = (y.abs() > 0.1 * y.abs().max()) & (p.abs() > 0.1 * y.abs().max())
    strong_weight = (weight * both).sum()
    bad_weight = (weight * both * (cross < 0)).sum()
    return {
        "amplitude_energy": float((p.abs()-y.abs()).square().sum()/denominator),
        "phase_energy": float((2 * (magnitude-cross)).clamp_min(0).sum()/denominator),
        "strong_phase_coverage": float(strong_weight/denominator),
        "over_pi_over_two_given_coverage": float(bad_weight/strong_weight) if strong_weight > 0 else None,
    }


@dataclass
class Candidate:
    material: torch.Tensor
    current: torch.Tensor
    row: dict
    wave: FullWaveSolver | None = None


class DiskCurrentSpace(CurrentSpace):
    """A coefficient in the Soft-CIE span produces a current restricted to the known disk."""

    def __init__(self, shape, modes, groups, roi, **kwargs):
        super().__init__(shape, modes, groups, coefficient=False, **kwargs)
        self.roi = roi.reshape(-1,1)

    def apply(self, coefficient):
        # The optimization coefficient and its direction stay in the common Soft-CIE span.
        return self.roi*coefficient

    def adjoint(self, current):
        return self.project(self.roi*current)


class LowBandCompatibility:
    """Separate, optional constraint from a measured band already used in the hop."""

    def __init__(self, low, high_side, reference, deadline, master_channels):
        self.low, self.high_side = low, high_side
        self.reference = reference.detach().cpu().numpy().copy()
        self.low_guess = None
        self.reference_audit = self.solve(self.reference, deadline)
        denominator = max(float(torch.sqrt(low.exact_ports.y2)), 1e-300)
        self.nominal_noise = float(low.band.noise_sigma*np.sqrt(np.count_nonzero(low.band.mask))/denominator)
        self.noise = float(low.band.noise_sigma*np.sqrt(master_channels)/denominator)
        self.ceiling = (self.reference_audit["relative_residual"]+2*self.noise
                        if self.reference_audit["qualified"] else None)

    def solve(self, high_material, deadline):
        started = perf_counter()
        low = self.low
        reduced = pixel_average(high_material, self.high_side, low.shape[0])
        material = numpy_tensor(reduced, low.device, torch.float32).clamp(low.lower, low.upper)
        row = {"qualified": False}
        if not bool(torch.count_nonzero(material)):
            row.update(qualified=True, relative_residual=1., solve_method="exact_air")
        elif deadline is None or started < deadline:
            try:
                solver = low.wave(material)
                row["setup"] = solver.setup_ledger
                result = solver.solve_forward(low.exact_B, initial=self.low_guess,
                                              **low.solve_options(deadline))
                row["solve"] = low.solve_summary(result)
                if result.converged:
                    self.low_guess = result.solution
                    normalized = norm2(low.exact_ports.apply(result.solution)-low.exact_ports.Y)
                    row.update(qualified=True, relative_residual=float(torch.sqrt(normalized/low.exact_ports.y2)))
            except (BackendUnavailable, torch.OutOfMemoryError) as error:
                row["reason"] = str(error)
        row["wall_s"] = perf_counter()-started
        return row

    def test(self, material, deadline):
        identical = np.array_equal(material, self.reference)
        result = {"qualified": True, "relative_residual": self.reference_audit["relative_residual"],
                  "cached_reference": True, "wall_s": 0.} if identical else self.solve(material, deadline)
        result["pass"] = bool(result["qualified"] and result["relative_residual"] <= self.ceiling)
        return result


class InversionBand:
    """One band with a common qualified-candidate pool for the original operator."""

    def __init__(self, scan, band, device, settings, started, cpu_started):
        self.band, self.device, self.settings = band, device, settings
        self.started, self.cpu_started = started, cpu_started
        self.shape, self.radius = (scan.side, scan.side), scan.radius
        self.counts = Counter()
        self.events, self.checkpoint_materials, self.checkpoint_ports = [], [], []
        self.unaudited_stage_materials = []
        self.auxiliary_port_checkpoints = []
        self.kernel = make_kernel(scan.side, band.electrical)
        self.green = TorchGreen(self.kernel, self.shape, self.counts, device=device, dtype=torch.complex64)
        self.B = numpy_tensor(band.B, device, torch.complex64)
        self.ports = TorchPorts(band.S, band.Y, band.mask, self.counts, device=device, dtype=torch.complex64)
        self.exact_ports = TorchPorts(band.S, band.Y, band.mask, self.counts, device=device, dtype=torch.complex128)
        self.exact_B = numpy_tensor(band.B, device, torch.complex128)
        self.ws = norm2(self.B, dim=0).clamp_min(1e-30).reciprocal()
        self.reg = TorchRegularizer(self.shape, width=19.5*32/scan.side)
        self.upper = numpy_tensor(scan.roi_mask, device, torch.float32) * settings.upper
        self.lower = torch.zeros_like(self.upper)
        case = SimpleNamespace(B=band.B, S=band.S*scan.roi_mask[None,:], Y=band.Y, mask=band.mask,
                               measured=False, delta=None, metadata={})
        # At a=L/2 on a unit box, 2ka is the radian wavenumber.
        rank_cap = min(band.nr, max(15, ceil(band.k)))
        jd, self.groups = receiver_modes(case, rank_cap, self.counts)
        self.determined = numpy_tensor(jd, device, torch.complex64)
        self.visible_rank = sum(v.shape[1] for _, v in self.groups)
        self.compatibility = None
        self.last_current = None
        self.best = None
        self.updates = 0
        self.audit_duration = []
        self.peak_allocated_bytes = 0
        self.transferred_material_bytes = 0

    def time_left(self, deadline):
        return deadline-perf_counter()

    def wave(self, material):
        return FullWaveSolver(self.kernel, self.shape, material, k=self.band.k,
                              side_length=1.0, radius=self.radius, method="helmholtz9",
                              device=self.device, dtype=torch.complex128, backend=self.settings.backend)

    def solve_options(self, deadline):
        return dict(rtol=self.settings.audit_rtol, maxiter=self.settings.audit_maxiter,
                    restart=self.settings.audit_restart, deadline=deadline)

    @staticmethod
    def solve_summary(result):
        return dict(ledger=result.ledger, converged=result.converged,
                    max_original_residual=float(result.source_relative_residual.max()),
                    source_relative_residual=result.source_relative_residual.cpu().tolist(),
                    source_inner_iterations=result.source_iterations.cpu().tolist())

    def record_memory(self):
        if self.device.type == "cuda":
            self.peak_allocated_bytes = max(self.peak_allocated_bytes,
                                            int(torch.cuda.max_memory_allocated(self.device)))

    def capture(self, material, current, row, deadline, solver):
        pred = self.exact_ports.apply(current)
        residual = pred-self.exact_ports.Y
        ms = material.to(torch.float64)
        normalized = norm2(residual)/self.exact_ports.y2.clamp_min(1e-300)
        row.update(phi=float(.5*normalized+self.reg.value(ms)), train_res=float(normalized.sqrt()),
                   phase=phase_statistics(pred, self.exact_ports.Y))
        # CUDA readback and the sealed copies are part of the selection clock.
        array = material.detach().cpu().numpy().copy()
        port_array = pred.detach().cpu().numpy().copy()
        self.transferred_material_bytes += array.nbytes + port_array.nbytes
        if self.compatibility is not None:
            row["low_recheck"] = self.compatibility.test(array, deadline)
        sync(self.device)
        done = perf_counter()
        row.update(paid_wall=done-self.started, paid_cpu=process_time()-self.cpu_started,
                   accepted_time=done <= deadline)
        if row["accepted_time"] and np.isfinite(row["phi"]):
            row["array_index"] = len(self.checkpoint_materials)
            self.checkpoint_materials.append(array)
            self.checkpoint_ports.append(port_array)
            eligible = row.get("low_recheck", {}).get("pass", True)
            row["incumbent"] = eligible and (self.best is None or row["phi"] < self.best.row["phi"])
            candidate = Candidate(material.clone(), current, row, solver if row["incumbent"] else None)
            if row["incumbent"]:
                self.best = candidate
            self.last_current = current
            return candidate
        return None

    def audit(self, material, stage, deadline):
        now = perf_counter()
        if now >= deadline:
            return None
        self.record_memory()
        row = dict(stage=stage, updates=self.updates, electrical=self.band.electrical,
                   started_wall=now-self.started, qualified=False)
        self.events.append(row)
        solver = None
        if not bool(torch.count_nonzero(material)):
            current = torch.zeros_like(self.exact_B)
            row.update(qualified=True, solve_method="exact_air", max_original_residual=0.)
        else:
            try:
                solver = self.wave(material)
                row["setup"] = solver.setup_ledger
                result = solver.solve_forward(self.exact_B, initial=self.last_current, **self.solve_options(deadline))
            except (BackendUnavailable, torch.OutOfMemoryError) as error:
                row.update(stop_reason=str(error), setup=getattr(error, "ledger", None),
                           paid_wall=perf_counter()-self.started)
                self.audit_duration.append(perf_counter()-now)
                return None
            row.update(solve_method=solver.backend, solve=self.solve_summary(result),
                       qualified=result.converged)
            self.record_memory()
            if not result.converged:
                row["paid_wall"] = perf_counter()-self.started
                self.audit_duration.append(perf_counter()-now)
                return None
            current = result.solution
        candidate = self.capture(material, current, row, deadline, solver)
        self.audit_duration.append(perf_counter()-now)
        return candidate

    def estimated_audit(self):
        values = [c for c in self.audit_duration[-4:] if c > .03]
        scale = (self.shape[0]/96)**1.5 * self.band.nt/48
        base = (3.0 if self.device.type == "cuda" else 8.0)*scale
        return max(.35, base, np.median(values)*1.15) if values else max(.35, base)

    def draft_material_update(self, current, field, material, beta):
        return material_update(current, field, material, beta, self.ws,
                               self.lower, self.upper, self.reg, self.counts, steps=3)

    def alternating(self, entry, deadline, *, lossy=False, warm=None, trace_auxiliary=False):
        m = entry.clone()
        anchor = None if warm is None else warm.current.to(torch.complex64)
        J = self.determined.clone() if anchor is None else anchor.clone()

        def audit_current(material, stage, stage_deadline):
            paid = self.audit(material, stage, stage_deadline)
            if trace_auxiliary and paid is not None:
                start_trace = perf_counter()
                auxiliary = self.exact_ports.apply(J.to(torch.complex128)).cpu().numpy().copy()
                sync(self.device)
                self.auxiliary_port_checkpoints.append((paid.row["array_index"], auxiliary))
                paid.row["auxiliary_trace_wall_s"] = perf_counter()-start_trace

        depths = (1., .25, 0.) if lossy else (0., 0., 0.)
        fractions = (.20, .40, 1.)
        start = perf_counter()
        interval = max(0., deadline-start)
        for index, (beta, scale, fraction, depth) in enumerate(zip(
                (6., 2., .5), (1., 2., sqrt(1+self.settings.upper)), fractions, depths, strict=True)):
            stage_deadline = start + fraction*interval
            if perf_counter() >= stage_deadline:
                continue
            stage = f"cie_{index}"
            waves = self.band.electrical
            modes = min(min(self.shape)//2, max(5, ceil(scale*waves)+1))
            space = DiskCurrentSpace(self.shape, modes, self.groups, self.upper > 0, device=self.device,
                                     dtype=torch.complex64, counts=self.counts)
            if index == 0 and anchor is not None:
                projected = space.apply(space.adjoint(anchor))
                delta = torch.linalg.vector_norm(projected-anchor)/torch.linalg.vector_norm(anchor).clamp_min(1e-30)
                field = self.B+self.green.apply(J)
                defect = J-m[:, None]*field
                projected_defect = projected-m[:, None]*(self.B+self.green.apply(projected))
                rhs_norm = torch.linalg.vector_norm(m[:, None]*self.B).clamp_min(1e-30)
                port_norm = torch.linalg.vector_norm(self.ports.apply(anchor)).clamp_min(1e-30)
                port_change = torch.linalg.vector_norm(self.ports.apply(projected-anchor))/port_norm
                self.events.append(dict(stage="hop_affine_current", updates=self.updates,
                                        projected_counterfactual_current_relative_error=float(delta),
                                        projected_counterfactual_state_defect=float(torch.linalg.vector_norm(projected_defect)/rhs_norm),
                                        projected_counterfactual_port_relative_error=float(port_change),
                                        original_affine_state_defect=float(torch.linalg.vector_norm(defect)/rhs_norm),
                                        paid_wall=perf_counter()-self.started))
            if depth > 0:
                kernel = make_kernel(self.shape[0], waves, alpha=depth)
                active_green = TorchGreen(kernel, self.shape, self.counts, device=self.device, dtype=torch.complex64)
                if anchor is not None:
                    E = self.B + self.green.apply(anchor) + active_green.apply(J-anchor)
                else:
                    E = self.B + active_green.apply(J)
            else:
                active_green = self.green
                E = self.B + active_green.apply(J)
            grad = direction = graph = None
            update_current = partial(current_step, beta=6., greens=active_green, ports=self.ports, weights=self.ws,
                                     space=space, wd=self.ports.wd, sourcewise=False)

            def update_material(current, field, material):
                return self.draft_material_update(current, field, material, beta)

            local_steps, latest_audit, last_check = 0, self.updates, self.updates
            while local_steps < self.settings.max_stage_updates:
                if self.updates == last_check:
                    sync(self.device)
                    remaining = self.time_left(stage_deadline)
                    if remaining <= .02:
                        break
                    estimate = self.estimated_audit()
                    since_audit = self.updates-latest_audit
                    periodic = since_audit >= self.settings.audit_stride and remaining > estimate
                    reserve = index == 2 and since_audit > 0 and .6*estimate < remaining <= 1.4*estimate
                    need_checkpoint = periodic or reserve
                    if need_checkpoint:
                        audit_current(m, stage, stage_deadline)
                        latest_audit = self.updates
                        if reserve:
                            break
                    last_check += self.settings.checkpoint_every
                if graph is not None:
                    J, E, m, grad, direction, _ = graph.replay()
                else:
                    J, E, grad, direction, _ = update_current(J, E, m, grad, direction)
                    m = update_material(J, E, m)
                    if (local_steps == 0 and self.settings.graph and self.device.type == "cuda"
                            and self.time_left(stage_deadline) > .6):
                        try:
                            graph = StageGraph(update_current, update_material, (J, E, m, grad, direction),
                                               counts=self.counts)
                        except StageGraphUnavailable as error:
                            self.events.append(dict(stage=stage, graph_error=str(error), updates=self.updates))
                self.updates += 1
                local_steps += 1
            sync(self.device)
            self.record_memory()
            if self.updates != latest_audit and self.time_left(stage_deadline) > .6*self.estimated_audit():
                audit_current(m, stage, stage_deadline)
            self.unaudited_stage_materials.append(m.detach().cpu().numpy().copy())
            self.events.append(dict(stage=f"{stage}_exit", optical_depth=depth, updates=self.updates,
                                    stage_updates=local_steps, modes=modes, paid_wall=perf_counter()-self.started))
            # Graph replay storage will be released before the next graph is built.
            J, m = J.clone(), m.clone()
            del graph
        return self.best

    def polish(self, deadline):
        while self.best is not None:
            original = self.best
            solver = original.wave
            # At zero material the adjoint is the port backprojection, with no linear solve.
            reserve = .7 if solver is None else 1.8
            if self.time_left(deadline) <= max(.7, reserve*self.estimated_audit()):
                return
            m, current = original.material, original.current
            self.record_memory()
            row = dict(stage="maxwell_adjoint", updates=self.updates, qualified=False,
                       started_wall=perf_counter()-self.started)
            self.events.append(row)
            try:
                residual = self.exact_ports.apply(current)-self.exact_ports.Y
                rhs = self.exact_ports.adjoint(residual)/self.exact_ports.y2.clamp_min(1e-300)
                result = None if solver is None else solver.solve(rhs, adjoint=True, **self.solve_options(deadline))
            except (BackendUnavailable, torch.OutOfMemoryError) as error:
                row.update(stop_reason=str(error), paid_wall=perf_counter()-self.started)
                return
            qualified = result is None or result.converged
            row.update(factor_reused=solver is not None,
                       solve=self.solve_summary(result) if result is not None else None, qualified=qualified,
                       paid_wall=perf_counter()-self.started)
            self.record_memory()
            if not qualified or perf_counter() >= deadline:
                return
            adjoint = rhs if result is None else result.solution
            if solver is None:
                field = self.exact_B
            else:
                counts_before_field = solver.counts.copy()
                field = self.exact_B + solver.green.apply(current)
                self.counts.update(solver.counts-counts_before_field)
            _, gprior = self.reg.value_grad(m.to(torch.float64))
            gradient = ((adjoint.conj()*field).real.sum(dim=1) + gprior).to(m.dtype)
            gradient = torch.where(self.upper > 0, gradient, 0)
            max_grad = gradient.abs().quantile(.985).clamp_min(1e-12)
            direction = -gradient / max_grad
            del solver, result, field
            for step_size in (.4, .2, .1, .05):
                if self.time_left(deadline) <= max(.15, .7*self.estimated_audit()):
                    return
                trial = (m + step_size*direction).clamp(self.lower, self.upper)
                trial_record = self.audit(trial, "maxwell_trial", deadline)
                if trial_record is not None and self.best is trial_record:
                    break
            if self.best is original:
                return

    def export(self):
        return dict(events=self.events, counters=dict(self.counts), updates=self.updates,
                    visible_rank=self.visible_rank, peak_torch_allocated_bytes=self.peak_allocated_bytes,
                    candidate_readback_bytes=self.transferred_material_bytes)


@torch.no_grad()
def reconstruct(scan, arm, device, settings, *, started=None, cpu_started=None):
    """Choose one paid high-band candidate while preserving all original audit evidence."""
    if arm not in ARMS or not np.isfinite(settings.seconds) or settings.seconds <= 0:
        raise ValueError("Unknown arm or invalid elapsed budget")
    device = torch.device(device)
    started = perf_counter() if started is None else started
    cpu_started = process_time() if cpu_started is None else cpu_started
    deadline = started + settings.seconds
    hop, lossy = ARMS[arm]
    if hop and scan.low is None:
        raise ValueError("Frequency hopping requires the independent low-band observation")
    material, low_export, low = None, None, None
    if hop:
        side = scan.low_side or scan.side
        low_centers = coords(side)
        low_scan = replace(scan, side=side, centers=low_centers, radius=1/(side*sqrt(pi)),
                           roi_mask=np.sum(low_centers**2, axis=1) <= ROI_RADIUS**2)
        low = InversionBand(low_scan, scan.low, device, settings, started, cpu_started)
        zero = torch.zeros_like(low.upper)
        low_limit = started + .30*settings.seconds
        low.audit(zero, "air", low_limit)
        low.alternating(zero, started + .235*settings.seconds)
        low.polish(low_limit)
        if low.best is not None and bool(torch.count_nonzero(low.best.material)):
            warm_grid = low.best.material.reshape(1,1,side,side)
            material = functional.interpolate(warm_grid, (scan.side,scan.side), mode="bilinear",
                                               align_corners=False).reshape(-1)
        low_export = low.export()
        low_export["low_side"] = side
        low_export["selected"] = low.best.row if low.best is not None else None
        if not settings.low_recheck:
            low = None
    high = InversionBand(scan, scan.high, device, settings, started, cpu_started)
    air = torch.zeros_like(high.upper)
    compatibility = None
    if settings.low_recheck and material is not None:
        material = material.clamp(high.lower, high.upper)
        plan = band_plan(scan.scale, scan.low.electrical)
        master_channels = len(plan["master_tx"])*len(plan["master_rx"])
        compatibility = LowBandCompatibility(low, scan.side, material, deadline, master_channels)
        if compatibility.ceiling is not None:
            high.compatibility = compatibility
    high.audit(air, "air", deadline)
    warm = None if material is None else high.audit(material.clamp(high.lower, high.upper),
                                                    "hop_warm_material", deadline)
    entry = air if warm is None else warm.material
    cie_cut = started + .77*settings.seconds
    high.alternating(entry, cie_cut, lossy=lossy, warm=warm)
    raw = high.best.row if high.best is not None else None
    high.polish(deadline)
    sync(device)
    final = high.best
    high_export = high.export()
    high_export["selected"] = final.row if final is not None else None
    high_export["before_polish"] = raw
    if compatibility is not None:
        high_export["low_recheck_setup"] = dict(reference=compatibility.reference_audit,
                                                nominal_noise_relative=compatibility.nominal_noise,
                                                noise_bound_relative=compatibility.noise,
                                                residual_ceiling=compatibility.ceiling)
    actual_wall = perf_counter()-started
    result = dict(case_id=scan.id, side=scan.side, scale=scan.scale, arm=arm, sampling=scan.arm,
                  nt=scan.high.nt, nr=scan.high.nr, low_nt=scan.low.nt if hop else None,
                  low_sampling=scan.metadata.get("low_layout"),
                  budget_s=settings.seconds, wall_s=actual_wall, CPU_s=process_time()-cpu_started,
                  device=str(device), low=low_export, high=high_export,
                  accepted=final is not None,
                  stop_reason="deadline" if actual_wall >= settings.seconds else "schedule_or_stationary")
    arrays = dict(
        material=air.cpu().numpy() if final is None else high.checkpoint_materials[final.row["array_index"]],
        material_before_polish=air.cpu().numpy() if raw is None else high.checkpoint_materials[raw["array_index"]],
        high_candidates=np.asarray(high.checkpoint_materials),
        high_prediction=np.asarray(high.checkpoint_ports),
        high_unaudited_stage_materials=np.asarray(high.unaudited_stage_materials),
        material_after_hop=entry.cpu().numpy())
    return arrays, result
