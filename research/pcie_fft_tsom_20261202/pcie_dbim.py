"""Single-frequency DBIM driven by the same nine-point original-VIE solver."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from time import perf_counter, process_time

import numpy as np
import torch

from pcie_core import synchronise
from volume_engine import VolumeEngine
from inverse_physics import BandModel, gauss_newton_step
from benchmark_engine import DevicePeak
from gpu_solver import TorchGreen, TorchRegularizer, TorchPorts


class SingleBandModel(BandModel):
    def __init__(self, case, device, start):
        self.case = case
        self.shape, self.device, self.started = case.shape, device, start
        self.counts = Counter()
        self.settings = {"backend": "cudss" if device.type == "cuda" else "scipy", "restart": 48,
                         "maxiter": 192, "max_contrast_change": 1.25}
        self.band = SimpleNamespace(nt=case.ns, nr=case.nr)
        self.kernel = case._kernel0
        self.b = torch.as_tensor(case.B.copy(), dtype=torch.complex128, device=device)
        self.ports = TorchPorts(case.S, case.Y, case.mask, self.counts, dtype=torch.complex128, device=device)
        self.green = TorchGreen(self.kernel, self.shape, self.counts, dtype=torch.complex128, device=device)
        self.upper = torch.full_like(self.b.real[:, 0], case.upper)
        self.lower = float(case.lower)
        self.roi = torch.ones_like(self.upper, dtype=torch.bool)
        self.reg = TorchRegularizer(self.shape)
        self.receiver_energy = self.ports.matrix.abs().square().T @ self.ports.mask.to(torch.float64)
        self.receipts, self.materials, self.predictions = [], [], []
        self.audit_time = []
        self.best = self.on_first_solve = None

    def engine(self, material):
        case = self.case
        return VolumeEngine(self.kernel, self.shape, material, k=case.k0, side_length=case.roi_L,
                            radius=case.radius, device=self.device, backend=self.settings["backend"],
                            method="helmholtz9", reduce_to_support=True)

    def typical_audit(self):
        from statistics import median
        recent = [t for t in self.audit_time[-8:] if t > .005]
        return max(.004, median(recent)) if recent else .05

    def audit(self, material, deadline, **options):
        return super().audit(material.clamp_min(self.lower), deadline, **options)


def _projected_gn_step(model, candidate, deadline, *, iterations, stage):
    """Use the inherited GN action in the actual public material box."""
    if model.lower == 0.:
        return gauss_newton_step(model, candidate, deadline, iterations=iterations, stage=stage)
    material = candidate.material
    field = model.b+model.green.apply(candidate.current)
    residual = candidate.prediction-model.ports.Y
    data_gradient = model.adjoint(candidate, field, residual, deadline)
    if data_gradient is None:
        return None
    _, prior_gradient = model.reg.value_grad(material)
    gradient = data_gradient+prior_gradient
    free = ~((material<=model.lower)&(gradient>0) | (material>=model.upper)&(gradient<0))
    gradient = torch.where(free,gradient,0.)
    if not bool(torch.count_nonzero(gradient)):
        return None
    born = (field.abs().square()*model.receiver_energy).sum(1)/model.ports.y2.clamp_min(1e-300)
    damping = .05*born.clamp_min(.05*born.mean())+model.reg.curvature_bound
    inverse = (born+damping).clamp_min(1e-30).reciprocal()
    step = torch.zeros_like(material)
    residual = -gradient
    direction = inverse*residual
    energy = torch.dot(residual,direction)
    for _ in range(iterations):
        if deadline-perf_counter() <= 2.2*model.typical_audit():
            break
        linear = model.tangent(candidate,field,direction,deadline)
        if linear is None:
            break
        dual = model.adjoint(candidate,field,linear,deadline)
        if dual is None:
            break
        action = torch.where(free,dual+damping*direction,0.)
        curvature = torch.dot(direction,action)
        if not bool(torch.isfinite(curvature)&(curvature>0)):
            break
        length = energy/curvature
        step = step+length*direction
        residual = residual-length*action
        scaled = inverse*residual
        next_energy = torch.dot(residual,scaled)
        if not bool(torch.isfinite(next_energy)&(next_energy>0)):
            break
        direction = scaled+(next_energy/energy)*direction
        energy = next_energy
    if not bool(torch.count_nonzero(step)):
        return None
    step *= (model.settings["max_contrast_change"]/step.abs().amax().clamp_min(1e-30)).clamp_max(1)
    for scale in (1.,.5,.25,.125):
        if deadline-perf_counter() <= .65*model.typical_audit():
            break
        proposal = (material+scale*step).clamp_min(model.lower).minimum(model.upper)
        trial = model.audit(proposal,deadline,stage=stage,initial=candidate.current)
        if trial is not None and trial.row["phi"]<candidate.row["phi"]:
            return trial
        if trial is not None and trial is not model.best:
            trial.close()
    return None


def _paid_counts(model):
    counts = Counter(model.counts)
    for row in model.receipts:
        counts.update(row.get("setup", {}).get("counts", {}) if row.get("setup") else {})
        counts.update(row.get("solve", {}).get("cost", {}).get("counts", {}))
    return dict(counts)


@torch.no_grad()
def run_dbim(case, device, budget):
    device = torch.device(device)
    synchronise(device)
    start, cpu_start = perf_counter(), process_time()
    peak = DevicePeak(device)
    model = SingleBandModel(case, device, start)
    wall = budget.wall_limit_s or 60.
    until = start+wall
    m = torch.as_tensor(case.m_init.copy(), dtype=torch.float64, device=device).clamp(case.lower, case.upper)
    initial = model.audit(m, until, stage="initial")
    status = "gauss_newton_ceiling"
    steps = 0
    if initial is None:
        status = "initial_audit_unqualified"
    else:
        current = initial
        for step in range(1, min(budget.per_stage*3, 48)+1):
            if perf_counter() > until-2.5*model.typical_audit():
                status = "wall_ceiling"
                break
            steps = step
            old_best = model.best
            attempts = len(model.receipts)
            next_step = _projected_gn_step(model, current, until, iterations=2, stage=f"update_{step}")
            for event in model.receipts[attempts:]:
                if event["kind"] == "audit":
                    event["inverse_step"] = step
            if next_step is None:
                status = "no_accepted_gauss_newton_step"
                break
            if current is not old_best and current is not model.best:
                current.close()
            current = next_step
    best = model.best
    if best is not None:
        best.close()
    if initial is not None and initial is not best:
        initial.close()
    audits = []
    paid = [v for v in model.receipts if v["kind"] == "audit" and "array_index" in v]
    for event in paid:
        audits.append(dict(candidate_index=event["array_index"], step=event.get("inverse_step", 0),
                           stage=0, qualified=event["qualified"], within_wall_budget=event["selected_in_time"],
                           incumbent=event.get("became_incumbent", False), phi=event.get("phi"),
                           train_res=event.get("train_residual"), elapsed_wall_s=event["completed_wall"],
                           audit_wall_s=event["completed_wall"]-event["begun_wall"],
                           max_state_relres=event.get("max_original_residual"),
                           audit_precision="fp64", solve_method="helmholtz9_original"))
    synchronise(device)
    record = dict(observation_id=case.id, arm="dbim", stop_reason=status, updates=steps,
                  audits=audits, events=model.receipts, device=str(device), dtype="complex128",
                  wall_s=perf_counter()-start, CPU_s=process_time()-cpu_start,
                  wall_limit_s=wall, device_peak=peak.finish(), counts=_paid_counts(model),
                  counts_include_wave_solves=True, material_box=[case.lower,case.upper],
                  dbim_box_revision="public_lower_bound",
                  coefficient_stop_policy="not_applicable_dbim")
    record["FFT_2D"] = sum(v for k, v in record["counts"].items() if k.endswith("_2D_transforms"))
    record["LU"] = record["counts"].get("LU", 0)
    index = None if best is None else best.row["array_index"]
    record.update(best_index=index, best_step=None if index is None else audits[index]["step"],
                  phi=None if index is None else audits[index]["phi"],
                  train_res=None if index is None else audits[index]["train_res"])
    arrays = dict(candidate_chi=np.asarray(model.materials).reshape(-1, case.n),
                  candidate_training_prediction=np.asarray(model.predictions).reshape(-1, case.nr, case.ns),
                  candidate_step=np.asarray([p["step"] for p in audits], dtype=np.int32),
                  candidate_stage=np.zeros(len(audits), dtype=np.int16),
                  candidate_wall_s=np.asarray([p["elapsed_wall_s"] for p in audits]),
                  candidate_qualified=np.asarray([p["qualified"] for p in audits], dtype=bool),
                  candidate_within_wall_budget=np.asarray([p["within_wall_budget"] for p in audits], dtype=bool))
    arrays["material_final"] = (model.materials[index] if index is not None else case.m_init).copy()
    return record, arrays
