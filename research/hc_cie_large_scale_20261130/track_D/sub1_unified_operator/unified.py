"""Continuous fixed-dose field/current Douglas–Rachford with soft data prox."""
from __future__ import annotations

from collections import Counter
from math import pi
from time import perf_counter, process_time

import numpy as np
from scipy import linalg
import torch

from gpu_solver import PhysicalSolveError, TorchGreen
from physics_avl_cie import Budget, PhysicalContext
from repair_dr import FieldCurrentProjection, source_groups
from repair_physics import attenuate_lags

SCALE = 6.
DOSES = (1., .25, 0.)
ARMS = {"continuous": 1., "zero": 0.}


def modes(shape, width=5):
    columns = []
    for n in shape:
        p = (np.arange(n) + .5) / n
        v = np.cos(pi * p[:, None] * np.arange(width))
        v[:, 1:] *= np.sqrt(2)
        columns.append(v)
    return np.kron(*columns)


def dose(case, counts):
    basis = modes(case.shape)
    m = int(case.mask.sum())
    sigma = np.hypot(float(case.delta or 0.), .01 * np.sqrt(case.y2)) / np.sqrt(m)
    sigma = max(sigma, np.finfo(float).tiny)
    weight = np.sqrt(2) / sigma
    directions = basis.shape[1]
    lean = np.empty((m, directions), dtype=np.complex128)
    for j in range(directions):
        lean[:,j] = (case.S @ (basis[:,j,None] * case.B))[case.mask] * weight
    a = np.vstack((lean.real, lean.imag))
    y = case.Y[case.mask] * weight
    data = np.r_[y.real, y.imag]
    u, s, vt = linalg.svd(a, full_matrices=False, check_finite=False)
    fractions = s * s / (1 + s * s)
    visibility = float(np.prod(np.pad(fractions, (0, directions - len(s)))))
    coefficients = vt.T @ ((s / (1 + s * s)) * (u.T @ data))
    born_material = basis @ coefficients
    green = case.green(counts=counts)
    perturbation = green.apply(born_material[:,None] * case.B)
    power = np.linalg.norm(perturbation)**2 / np.linalg.norm(case.B)**2
    kL = case.k0 * case.roi_L
    size = kL**2 / (kL**2 + (2*pi)**2) / (1 + (kL/17.)**10)
    depth = visibility * power / (1 + power) * size
    counts["dose_born_matrix_products"]+=directions
    counts["dose_real_SVD"]+=1
    return float(depth), dict(k0L=kL, visibility=visibility, born_field_power_ratio=power,
                              size_factor=size, sigma_work=sigma, minor_singular=float(s[-1]),
                              born_direction_count=directions, born_channels=m,
                              born_residual=float(np.linalg.norm(a@coefficients-data)/np.linalg.norm(data)))


class SoftProjection(FieldCurrentProjection):
    """Same real-box projection. Replace the affine ball by its quadratic prox."""
    def __init__(self, context, kernel, sigma_work):
        self.counts = context.counts
        self.scale = SCALE
        self.lower = context.case.lower
        self.upper = context.case.upper
        self.incident = torch.as_tensor(context.case.B.copy(),device=context.device,dtype=torch.complex128)
        propagation = SCALE * TorchGreen(kernel, context.case.shape, self.counts,
                                          dtype=torch.complex128, device=context.device).dense()
        h = propagation.mH @ propagation
        h.diagonal().add_(1.)
        reference_factor = torch.linalg.cholesky(h)
        self.factor = reference_factor
        self.propagation = propagation
        self.propagation_h = self.propagation.mH.contiguous()
        del h, propagation
        self.counts["DR_field_fp64_Cholesky"] += 1
        self.blocks = []
        case = context.case
        weight = np.sqrt(2*np.linalg.norm(case.B)**2/int(case.mask.sum())) / sigma_work
        for rows, sources in source_groups(case):
            cols = torch.as_tensor(sources, device=context.device)
            s = torch.as_tensor(case.S[rows] * (weight * SCALE), device=context.device, dtype=torch.complex128)
            y = torch.as_tensor(case.Y[np.ix_(rows, sources)] * weight, device=context.device, dtype=torch.complex128)
            base = torch.linalg.solve_triangular(reference_factor, s.mH.contiguous(), upper=False)
            left, singular, right_h = torch.linalg.svd(base, full_matrices=False)
            fitted = (singular/(1 + singular.square()))[:,None] * (right_h @ y)
            fraction = singular.square() / (1 + singular.square())
            # Apply the residual in whitened coordinates, before restoring J.
            # This avoids subtracting large Sx and Y in the nearly null directions.
            self.blocks.append((cols, left, fitted,fraction))
            self.counts["DR_receiver_fp64_SVD"] += 1
            self.counts["DR_setup_triangular_RHS"] += len(rows)

    def affine(self, x, q):
        dtype=x.dtype
        r = x.to(torch.complex128) + self.propagation_h @ (q.to(torch.complex128)-self.incident)
        free = torch.linalg.solve_triangular(self.factor, r, upper=False)
        for cols, left, fitted, fraction in self.blocks:
            rotating = left.mH @ free.index_select(1, cols)
            free.index_add_(1, cols, left @ (fitted-fraction[:,None]*rotating))
        j = torch.linalg.solve_triangular(self.factor.mH, free, upper=True)
        self.counts["DR_affine_projections"] += 1
        self.counts["DR_field_triangular_RHS"] += 2*x.shape[1]
        self.counts["DR_receiver_filtered_RHS"] += x.shape[1]
        self.counts["DR_doubled_green_RHS"] += 2*x.shape[1]
        return j.to(dtype), (self.incident + self.propagation @ j).to(dtype)


@torch.no_grad()
def solve(case, arm, device, steps=100, stride=50, dtype=torch.complex64):
    device = torch.device(device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start_event, stop_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start_event.record()
    wall, cpu = perf_counter(), process_time()
    context = PhysicalContext(case, device=device, dtype=dtype, budget=Budget(audit_stride=stride))
    nominal, features = dose(case, context.counts)
    depth = ARMS[arm] * nominal
    material = torch.as_tensor(case.m_init.copy(),device=device,dtype=context.real_dtype)
    history, candidates, checkpoints = [], [], []
    best_m = None
    best_phi, best_step, best_res = float("inf"), None, None
    update = 0

    def audit(stage):
        nonlocal best_phi, best_m, best_step, best_res
        row = dict(step=update, stage=stage)
        try:
            result = context.lossless_audit(material)
        except PhysicalSolveError as error:
            history.append(row | dict(qualified=False, reason=str(error)))
            return None
        phi = float(result["objective"])
        residual = float(result["relative_data_residual"])
        if np.isfinite(phi) and phi < best_phi:
            best_phi, best_m, best_step, best_res = phi, material.clone(), update, residual
        history.append(row | dict(qualified=True, phi=phi, train_res=residual,
                                  state_residual=float(result["solve"].max_relative_residual),
                                  audit_precision=result["audit_precision"],
                                  wall_s=perf_counter()-wall, CPU_s=process_time()-cpu))
        return result["current"].to(dtype)

    current = audit(-1)
    if current is None:
        raise RuntimeError("original-frequency initial audit failed")
    x, q = current/SCALE, context.B + context.green0.apply(current)
    stage_receipts = []
    for stage, relative in enumerate(DOSES):
        tick, tock = perf_counter(), process_time()
        kernel = attenuate_lags(case, relative * depth / case.roi_L)
        projection = SoftProjection(context, kernel, features["sigma_work"])
        if cuda:
            torch.cuda.synchronize(device)
        setup = perf_counter()-tick
        for iteration in range(steps):
            xc, qc, material = projection.material(x, q)
            xa, qa = projection.affine(2*xc-x, 2*qc-q)
            x, q = x + xa - xc, q + qa - qc
            update += 1
            if (iteration+1)%stride == 0 or iteration+1 == steps:
                audit(stage)
                checkpoints.append(material.cpu().numpy())
                candidates.append(update)
        del projection
        stage_receipts.append(dict(stage=stage, alpha_L=relative*depth, first=update-steps+1, last=update,
                                   setup_wall_s=setup, wall_s=perf_counter()-tick, CPU_s=process_time()-tock))
    if best_m is None:
        raise RuntimeError("no qualified audited original-frequency candidate")
    out = dict(material=best_m.cpu().numpy(), material_final=material.cpu().numpy(),
               checkpoints=np.asarray(checkpoints), checkpoint_steps=np.asarray(candidates))
    if cuda:
        stop_event.record()
        torch.cuda.synchronize(device)
    receipt = dict(phi=best_phi, train_res=best_res, best_step=best_step, updates=update, audits=history,
                   stages=stage_receipts, nominal_optical_depth=nominal, applied_optical_depth=depth,
                   dose=features, counts=dict(context.counts), dtype=str(dtype), device=str(device),
                   gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                   device_interval_s=start_event.elapsed_time(stop_event)/1000 if cuda else None,
                   wall_s=perf_counter()-wall, CPU_s=process_time()-cpu)
    return out, receipt
