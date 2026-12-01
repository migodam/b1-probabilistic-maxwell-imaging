"""Public original-VIE candidate audit and matrix-free projected Gauss–Newton."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import pi
from time import perf_counter
import torch

import assets
from benchmark_a2 import _result
from gpu_solver import TorchGreen, TorchPorts, TorchRegularizer
from large_data import DOMAIN_SIZE, make_kernel
from large_helmholtz import BackendUnavailable
from volume_engine import VolumeEngine


@dataclass
class Audited:
    material: torch.Tensor
    current: torch.Tensor
    prediction: torch.Tensor
    row: dict
    engine: VolumeEngine | None = None

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None


class BandModel:
    def __init__(self, band, shape, roi, device, settings, started, *, on_first_solve=None):
        self.band, self.shape = band, shape
        self.device, self.settings, self.started = device, settings, started
        self.counts = Counter()
        self.kernel = make_kernel(shape[0], band.electrical)
        self.b = torch.as_tensor(band.B, dtype=torch.complex128, device=device)
        self.ports = self.make_ports(torch.complex128)
        self.green = TorchGreen(self.kernel, shape, self.counts, device=device, dtype=torch.complex128)
        self.roi = torch.as_tensor(roi, device=device, dtype=torch.bool)
        self.upper_scalar = settings["upper"]
        self.upper = self.roi.to(self.b.real.dtype)*self.upper_scalar
        self.reg = TorchRegularizer(shape, width=19.5*32/shape[0])
        self.receiver_energy = self.ports.matrix.abs().square().T @ self.ports.mask.to(torch.float64)
        self.receipts, self.materials, self.predictions = [], [], []
        self.audit_time = []
        self.best = None
        self.on_first_solve = on_first_solve

    def make_ports(self, dtype):
        return TorchPorts(self.band.S, self.band.Y, self.band.mask, self.counts, device=self.device, dtype=dtype)

    def engine(self, material):
        return VolumeEngine(self.kernel, self.shape, material, k=self.band.k, side_length=DOMAIN_SIZE,
                            radius=DOMAIN_SIZE/(self.shape[0]*pi**.5), device=self.device,
                            backend=self.settings["backend"], method="helmholtz9",
                            basis_budget_bytes=self.settings.get("basis_budget_bytes", 384*2**20),
                            stream_local=self.settings.get("stream_local", False),
                            reduce_to_support=True)

    def solve(self, engine, rhs, deadline, *, kind, incident=False, adjoint=False, initial=None):
        if engine is None:
            return rhs
        if self.on_first_solve is not None:
            release, self.on_first_solve = self.on_first_solve, None
            release()
        try:
            options = dict(deadline=deadline, initial=initial, rtol=self.settings.get("audit_rtol", 1e-8),
                           restart=self.settings["restart"], maxiter=self.settings["maxiter"])
            result = (engine.solve_forward(rhs, **options) if incident
                      else engine.solve(rhs, adjoint=adjoint, **options))
        except (BackendUnavailable, torch.OutOfMemoryError) as error:
            self.receipts.append(dict(kind=kind, qualified=False, failure=str(error),
                                      completed_wall=perf_counter()-self.started))
            return None
        summary = _result(result)
        self.receipts.append(dict(kind=kind, qualified=result.converged, solve=summary,
                                  completed_wall=perf_counter()-self.started))
        return result.solution if result.converged and perf_counter() <= deadline else None

    def audit(self, material, deadline, *, stage, initial=None, select=True):
        begin = perf_counter()
        if begin >= deadline:
            return None
        material = material.to(torch.float64).clamp_min(0).minimum(self.upper)
        row = dict(kind="audit", stage=stage, begun_wall=begin-self.started, qualified=False)
        self.receipts.append(row)
        engine = None
        try:
            if not bool(torch.count_nonzero(material)):
                current = torch.zeros_like(self.b)
                row["solve_method"] = "exact_air"
                row["max_original_residual"] = 0.
            else:
                engine = self.engine(material)
                row["setup"] = engine.setup_ledger
                current = self.solve(engine, self.b, deadline, kind="candidate_forward", incident=True,
                                     initial=initial)
            if current is None:
                row["failure"] = "no_original_full_grid_qualification_in_time"
                return None
            prediction = self.ports.apply(current)
            residual = prediction-self.ports.Y
            squared = residual.abs().square().sum()/self.ports.y2.clamp_min(1e-300)
            phi = float(.5*squared+self.reg.value(material))
            row.update(qualified=True, phi=phi, train_residual=float(squared.sqrt()))
            stored_material = material.detach().cpu().numpy().copy()
            stored_ports = prediction.detach().cpu().numpy().copy()
            done = perf_counter()
            row["selected_in_time"] = done <= deadline
            if done > deadline or not torch.isfinite(squared):
                row["failure"] = "candidate_copy_or_objective_outside_time"
                return None
            row["array_index"] = len(self.materials)
            self.materials.append(stored_material)
            self.predictions.append(stored_ports)
            item = Audited(material, current, prediction, row, engine)
            engine = None
            if select and (self.best is None or phi < self.best.row["phi"]):
                if self.best is not None:
                    self.best.close()
                self.best = item
                row["became_incumbent"] = True
            return item
        except (BackendUnavailable, torch.OutOfMemoryError) as error:
            row.update(failure=str(error), setup=getattr(error, "ledger", row.get("setup")))
            return None
        finally:
            if engine is not None:
                engine.close()
            done = perf_counter()
            row["completed_wall"] = done-self.started
            self.audit_time.append(done-begin)

    def typical_audit(self):
        from statistics import median
        nonzero = [t for t in self.audit_time[-8:] if t > .035]
        hint = .11+.60*(self.shape[0]/96)**1.5*(self.band.nt/48)
        return max(hint, median(nonzero)) if nonzero else hint

    def tangent(self, candidate, field, direction, deadline):
        rhs = field * direction[:, None]
        derivative = self.solve(candidate.engine, rhs, deadline, kind="dbim_tangent")
        return None if derivative is None else self.ports.apply(derivative)

    def adjoint(self, candidate, field, residual, deadline):
        rhs = self.ports.adjoint(residual)/self.ports.y2.clamp_min(1e-300)
        field_adjoint = self.solve(candidate.engine, rhs, deadline, kind="dbim_adjoint", adjoint=True)
        return None if field_adjoint is None else (field_adjoint.conj()*field).real.sum(1)


def gauss_newton_step(model, candidate, deadline, *, iterations, stage):
    material = candidate.material
    field = model.b+model.green.apply(candidate.current)
    residual = candidate.prediction-model.ports.Y
    data_gradient = model.adjoint(candidate, field, residual, deadline)
    if data_gradient is None:
        return None
    _, prior_gradient = model.reg.value_grad(material)
    gradient = data_gradient + prior_gradient
    free = model.roi & ~((material <= 0) & (gradient > 0) |
                         (material >= model.upper) & (gradient < 0))
    gradient = torch.where(free, gradient, 0)
    if not bool(torch.count_nonzero(gradient)):
        return None
    born_diag = (field.abs().square()*model.receiver_energy).sum(1)/model.ports.y2.clamp_min(1e-300)
    damping = .05*born_diag.clamp_min(born_diag[model.roi].mean()*.05) + model.reg.curvature_bound
    inverse = (born_diag+damping).clamp_min(1e-30).reciprocal()
    step = torch.zeros_like(material)
    residual_cg = -gradient
    direction = inverse*residual_cg
    energy = torch.dot(residual_cg, direction)
    for i in range(iterations):
        if deadline-perf_counter() <= 2.2*model.typical_audit():
            break
        linear = model.tangent(candidate, field, direction, deadline)
        if linear is None:
            break
        dual = model.adjoint(candidate, field, linear, deadline)
        if dual is None:
            break
        hd = torch.where(free, dual+damping*direction, 0)
        curvature = torch.dot(direction, hd)
        if not bool(torch.isfinite(curvature) & (curvature > 0)):
            break
        length = energy/curvature
        step = step+length*direction
        residual_cg = residual_cg-length*hd
        scaled = inverse*residual_cg
        next_energy = torch.dot(residual_cg, scaled)
        if not bool(torch.isfinite(next_energy) & (next_energy > 0)):
            break
        direction = scaled+(next_energy/energy)*direction
        energy = next_energy
    if not bool(torch.count_nonzero(step)):
        return None
    step = step * (model.settings["max_contrast_change"]/step.abs().amax().clamp_min(1e-30)).clamp_max(1)
    for scale in (1., .5, .25, .125):
        if deadline-perf_counter() <= .65*model.typical_audit():
            break
        proposal = (material+scale*step).clamp_min(0).minimum(model.upper)
        trial = model.audit(proposal, deadline, stage=stage, initial=candidate.current)
        if trial is not None and trial.row["phi"] < candidate.row["phi"]:
            return trial
        if trial is not None and trial is not model.best:
            trial.close()
    return None
