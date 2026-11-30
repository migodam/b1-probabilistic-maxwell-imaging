"""Physical AVL-CIE, with zero-truth Stage 0 rollback and lossless checkpoint selection."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import partial
from math import ceil, pi
from time import perf_counter, process_time

import numpy as np
from scipy import fft, linalg
import torch

from campaign_inputs import _kernel
from gpu_solver import PhysicalSolveError, TorchGreen, TorchPhysicalAudit, TorchPorts, TorchRegularizer, material_update
from repair_physics import INTERVENTIONS, attenuate_lags, coherent_current, limit_material, reciprocity_coverage


DEVICE_ARMS = (
    "bp", "nie", "hard_cie", "soft_cie", "vl_03", "vl_10",
    "adaptive_open", "fixed_guard", "avl_cie",
) + tuple(INTERVENTIONS)


@dataclass(frozen=True)
class Budget:
    per_stage: int = 300
    audit_stride: int = 50
    guard_ratio: float = 1.25
    saturation_floor: float = 0.05
    saturation_at: float = 0.95
    gamma: float = 10.0
    audit_restart: int = 40
    audit_restarts: int = 5
    use_graph: bool = False


def optical_depth(kL: float, gamma: float = 10.0) -> float:
    """Fixed dimensionless alpha*L law; the reference electrical length is 17."""
    return min(1.0, (17.0 / kL) ** gamma)


def schedule(case):
    """Archived beta/rank; sizes beyond the archive use electrical Fourier bandwidth."""
    side = case.shape[0]
    if side > 60:
        wavelengths = case.k0 * case.roi_L / (2 * pi)
        modes = (
            max(5, ceil(wavelengths)),
            max(8, ceil(1.5 * wavelengths)),
            max(10, ceil(2 * wavelengths)),
        )
        return modes, (6.0, 2.0, 0.5), 15
    if case.measured and side >= 60:
        return (6, 10, 16), (6.0, 2.0, 0.5), 5
    if case.case_id in {"austria_eps4_400MHz", "austria_eps5p5_400MHz", "austria_eps7_400MHz"}:
        return (5, 8, 10), (8.0, 2.0, 0.5), 15
    if side <= 24:
        return (4, 6, 9), (6.0, 2.0, 0.5), 15
    return (5, 7, 10), (6.0, 2.0, 0.5), 5 if case.measured else 15


def receiver_modes(case, rank_cap, counts, *, noise_ball=False, stability_ratios=None,
                   common_stability=False):
    """Fixed public DPCS, grouped by actual per-source observed receivers."""
    columns_by_mask = {}
    for source, column in enumerate(case.mask.T):
        columns_by_mask.setdefault(column.tobytes(), []).append(source)
    determ = np.zeros_like(case.B)
    groups = []
    for columns in columns_by_mask.values():
        rows = np.flatnonzero(case.mask[:, columns[0]])
        matrix = case.S[rows]
        if len(rows) == 0:
            groups.append((np.asarray(columns), np.empty((len(case.B), 0), dtype=case.B.dtype)))
            continue
        if len(rows) <= 80:
            u, s, vh = linalg.svd(matrix, full_matrices=False, check_finite=False)
            v = vh.conj().T
            counts["receiver_SVD"] += 1
        else:
            cut = min(max(rank_cap,15) if common_stability else rank_cap,len(rows))
            ev, u = linalg.eigh(matrix @ matrix.conj().T,
                                subset_by_index=(len(rows)-cut, len(rows)-1), check_finite=False)
            s = np.sqrt(np.maximum(ev[::-1], 0))
            u = u[:, ::-1]
            good = s > 1e-12 * s[0]
            s, u = s[good], u[:, good]
            v = (matrix.conj().T @ u) / s
            counts["receiver_Gram_eigh"] += 1
        if not len(s) or s[0] <= 0:
            groups.append((np.asarray(columns), np.empty((len(case.B), 0), dtype=case.B.dtype)))
            continue
        threshold = (1e-12 if case.measured else 0.1) * s[0]
        rank = min(rank_cap, int(np.count_nonzero(s >= threshold)))
        if noise_ball and case.delta is not None and "sigma" in case.metadata and len(rows)<=80:
            coordinates=u.conj().T @ case.Y[np.ix_(rows, columns)]
            power=np.sum(np.abs(coordinates)**2,axis=1)
            tail=np.r_[np.cumsum(power[::-1])[::-1],0.]
            supported=int(np.count_nonzero(s>np.finfo(float).eps*max(matrix.shape)*s[0]))
            eligible=np.flatnonzero(tail[:supported+1]<=case.delta**2)
            rank=int(eligible[0]) if len(eligible) else supported
        if stability_ratios is not None:
            route_rank=min(15,int(np.count_nonzero(s>=.1*s[0]))) if common_stability else rank
            if route_rank:
                stability_ratios.append(float(s[route_rank-1]/s[0]))
        basis = np.ascontiguousarray(v[:, :rank])
        determ[:, columns] = basis @ ((u[:, :rank].conj().T @ case.Y[np.ix_(rows, columns)])
                                      / s[:rank, None])
        groups.append((np.asarray(columns), basis))
    return determ, groups


class CurrentSpace:
    def __init__(self, shape, mf, groups, *, coefficient, device, dtype, counts):
        self.shape = tuple(shape)
        self.coefficient = coefficient
        self.counts = counts
        self.n = int(np.prod(shape))
        self.modes = tuple(np.unique(np.r_[np.arange(mf), np.arange(n-mf, n)]) for n in shape)
        a, b = np.meshgrid(*self.modes, indexing="ij")
        self.frequencies_np = np.ravel_multi_index((a.ravel(), b.ravel()), shape)
        self.frequencies = torch.as_tensor(self.frequencies_np, device=device)
        mask = np.zeros(self.n, dtype=bool)
        mask[self.frequencies_np] = True
        self.mask = torch.as_tensor(mask.reshape(shape), device=device)
        self.groups = []
        for columns, basis in groups:
            if not coefficient and basis.shape[1]:
                spec = fft.fft2(basis.T.reshape((-1,) + shape), norm="ortho", axes=(-2, -1))
                spec *= mask.reshape(shape)
                rem = basis - fft.ifft2(spec, norm="ortho", axes=(-2, -1)).reshape(-1, self.n).T
                counts["setup_FFT_2D_transforms"] += basis.shape[1]
                counts["setup_IFFT_2D_transforms"] += basis.shape[1]
                u, s, _ = linalg.svd(rem, full_matrices=False, check_finite=False)
                basis = u[:, s > 1e-11]
                counts["soft_span_SVD"] += 1
            if basis.shape[1]:
                cols = torch.as_tensor(columns, device=device)
                u = torch.as_tensor(np.ascontiguousarray(basis), device=device, dtype=dtype)
                self.groups.append((cols, u, u.conj().T.contiguous()))

    def _visible(self, field):
        if len(self.groups) == 1 and len(self.groups[0][0]) == field.shape[1]:
            _, u, uh = self.groups[0]
            return u @ (uh @ field)
        projected = torch.zeros_like(field)
        for cols, u, uh in self.groups:
            projected.index_copy_(1, cols, u @ (uh @ field.index_select(1, cols)))
        return projected

    def _fft(self, x):
        self.counts["space_FFT_2D_transforms"] += x.shape[1]
        return torch.fft.fft2(x.T.reshape((-1,) + self.shape), norm="ortho")

    def _ifft(self, x):
        self.counts["space_IFFT_2D_transforms"] += x.shape[0]
        return torch.fft.ifft2(x, norm="ortho").reshape(-1, self.n).T

    def project(self, current):
        return self._ifft(self._fft(current) * self.mask) + self._visible(current)

    def apply(self, coefficients):
        if not self.coefficient:
            return coefficients
        packed = coefficients.new_zeros((coefficients.shape[1], self.n))
        packed.index_copy_(1, self.frequencies, coefficients.T)
        field = self._ifft(packed.reshape((-1,) + self.shape))
        return field - self._visible(field)

    def adjoint(self, current):
        if not self.coefficient:
            return self.project(current)
        ft = self._fft(current - self._visible(current)).reshape(-1, self.n)
        return ft.index_select(1, self.frequencies).T

    def transport(self, previous, previous_space):
        coef = previous.new_zeros((len(self.frequencies), previous.shape[1]))
        if previous_space is not None:
            ii = np.searchsorted(self.frequencies_np, previous_space.frequencies_np)
            coef.index_copy_(0, torch.as_tensor(ii, device=coef.device), previous)
        return coef


def _norm2(x, dim=None):
    return (x.real.square() + x.imag.square()).sum(dim=dim)


def _inner(x, y, dim=None):
    return (x.real*y.real + x.imag*y.imag).sum(dim=dim)


def current_step(J, E, m, old_g, old_d, *, beta, greens, ports, weights, space, wd, sourcewise):
    """PR+ with the fixed-material exact quadratic line minimizer."""
    data = ports.apply(J) - ports.Y
    p = (beta / (1.0 + beta * m))[:, None]
    state = J - m[:, None] * E
    q = p.square() * state * weights
    grad = space.adjoint(ports.adjoint(data * wd) + q - greens.adjoint(m[:, None] * q))
    axis = 0 if sourcewise else None
    tiny = torch.finfo(m.dtype).tiny
    direct = -grad
    if old_g is not None:
        pr = (_inner(grad, grad-old_g, axis) / _norm2(old_g, axis).clamp_min(tiny)).clamp_min(0)
        direct = -grad + old_d * pr
        direct = torch.where(_inner(grad, direct, axis) < 0, direct, -grad)
    dJ = space.apply(direct)
    dE = greens.apply(dJ)
    dD = ports.apply(dJ)
    dz = dJ - m[:, None] * dE
    denom = wd * _norm2(dD, 0) + weights * _norm2(p * dz, 0)
    if not sourcewise:
        denom = denom.sum()
    slope = _inner(grad, direct, axis)
    step = -slope / denom.clamp_min(tiny)
    return J + step*dJ, E + step*dE, grad, direct, step


def _host_to_device(value, device, dtype):
    return torch.as_tensor(np.array(value, copy=True), device=device, dtype=dtype)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _audit_receipt(result, m, case, step, trace):
    sat = torch.count_nonzero(m >= case.lower + trace["saturation_at"]*(case.upper-case.lower))
    solve = result["solve"]
    return dict(
        step=step,
        phi=float(result["objective"]),
        train_res=float(result["relative_data_residual"]),
        saturation_fraction=int(sat)/m.numel(),
        solve_method=solve.method,
        solve_iterations=solve.iterations,
        max_state_relres=float(solve.max_relative_residual),
    )


def guard_stage0(end, prior, budget):
    """Decide from paid public lossless forecasts and the fraction near the box top."""
    if not end.get("qualified", True):
        return "lossless_audit_unqualified"
    if end["saturation_fraction"] >= budget.saturation_floor:
        return "material_saturation"
    if end["train_res"] > budget.guard_ratio * prior["train_res"]:
        return "lossless_port_regression"
    return None


class PhysicalContext:
    """A single explicitly timed observation/device, reusable for the network cascade."""

    def __init__(self, case, *, device="cuda", dtype=torch.complex64, budget=Budget(), counters=None):
        self.device = torch.device(device)
        self.dtype = dtype
        self.real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        self.case = case
        self.budget = budget
        self.counts = Counter() if counters is None else counters
        self.B = _host_to_device(case.B, self.device, dtype)
        self.ports = TorchPorts(case.S, case.Y, case.mask, self.counts, device=self.device, dtype=dtype)
        self.green0 = TorchGreen(case._kernel0, case.shape, self.counts, device=self.device, dtype=dtype)
        self.reg = TorchRegularizer(case.shape)
        self.ws = _norm2(self.B, 0).clamp_min(torch.finfo(self.real_dtype).tiny).reciprocal()
        self.wd = self.ports.wd
        tol = 5e-6 if self.real_dtype == torch.float32 else 1e-8
        self.helmholtz_parameters=(case.k0,case.roi_L,case.radius) if case.n>3600 else None
        self.exact = TorchPhysicalAudit(
            self.green0, self.ports, self.B, self.counts, rtol=tol,
            restart=budget.audit_restart, max_restarts=budget.audit_restarts,
            active_dense_max=1500, lu_fallback_max=3600,helmholtz_parameters=self.helmholtz_parameters,
        )
        self._fp64_audit = None
        self.modes, self.betas, rank = schedule(case)
        self.rank = rank
        self.receiver_groups = {}
        self.basis_stability = {}

    def backproject(self):
        J = self.ports.adjoint(self.ports.Y)
        data = self.ports.apply(J)
        tiny = torch.finfo(self.real_dtype).tiny
        J = J * (_norm2(J, 0) / _norm2(data, 0).clamp_min(tiny))
        return (
            (_inner_pixels(self.B, J) * self.ws).sum(dim=1)
            / ((self.B.real.square() + self.B.imag.square()) * self.ws).sum(dim=1).clamp_min(tiny)
        ).clamp(self.case.lower, self.case.upper)

    def _fresh_basis(self, noise_ball=False, common_stability=False):
        key=(noise_ball,common_stability)
        if key not in self.receiver_groups:
            ratios=[]
            determ, groups = receiver_modes(self.case, self.rank, self.counts,
                                            noise_ball=noise_ball,stability_ratios=ratios,
                                            common_stability=common_stability)
            self.receiver_groups[key] = (_host_to_device(determ, self.device, self.dtype), groups)
            self.basis_stability[key] = min(ratios,default=0.)
        return self.receiver_groups[key]

    def lossless_audit(self, material, *, gradient=False, regularize=True, force_dense=False):
        prior = self.reg if regularize else None
        try:
            result = self.exact.evaluate(material, prior, gradient=gradient,force_dense=force_dense)
            result["audit_precision"] = "fp32" if self.dtype == torch.complex64 else "fp64"
        except PhysicalSolveError:
            if self.dtype != torch.complex64:
                raise
            self.counts["fp64_audit_retries"] += 1
            if self._fp64_audit is None:
                case, budget = self.case, self.budget
                green = TorchGreen(case._kernel0, case.shape, self.counts,
                                   device=self.device, dtype=torch.complex128)
                ports = TorchPorts(case.S, case.Y, case.mask, self.counts,
                                   device=self.device, dtype=torch.complex128)
                self._fp64_audit = TorchPhysicalAudit(
                    green, ports, case.B, self.counts, rtol=1e-8,
                    restart=budget.audit_restart, max_restarts=budget.audit_restarts,
                    active_dense_max=1500, lu_fallback_max=3600,helmholtz_parameters=self.helmholtz_parameters,
                )
            result = self._fp64_audit.evaluate(material, prior, gradient=gradient,force_dense=force_dense)
            result["audit_precision"] = "fp64_retry"
        return result

    def run(self, arm, *, initial=None, steps=None, polish=False):
        if arm not in DEVICE_ARMS:
            raise ValueError(f"Unknown arm {arm}")
        case, budget = self.case, self.budget
        repair=INTERVENTIONS.get(arm)
        coefficient = arm in {"hard_cie", "nie"}
        kL=case.k0*case.roi_L
        native=bool(repair and repair.native_small_domain and kL<=2*pi)
        modes, betas = self.modes, self.betas
        if repair and repair.native_beta:
            betas=(1.,.2,.2)
        if native:
            modes=(3,6,10,case.shape[0]//2)
            betas=(1.,.2,.2,.2)
            coefficient=True
        feedback=None
        material_scale=1.
        current_beta=betas[0]
        upper=None
        if repair and (repair.scaled_beta or repair.response_damping):
            upper=float(self.green0.spectrum.abs().max())
        if repair and repair.scaled_beta:
            feedback=dict(embedding_bound=upper,reference_beta=betas[0],scaled=False)
            if 0.<upper<betas[0]:
                incident_gain=float((_norm2(self.green0.apply(self.B),0)*self.ws).mean().sqrt())
                if incident_gain>0.:
                    material_scale=incident_gain/betas[0]
                    betas=tuple(beta*material_scale for beta in betas)
                    feedback.update(illumination_gain=incident_gain,scaled=True)
                    if not repair.original_current_beta:
                        current_beta=betas[0]
        visibility=None
        if repair and repair.masked_visibility:
            self._fresh_basis(native,True)
            coverage=reciprocity_coverage(case,self.counts)
            stability=self.basis_stability[native,True]
            score=(1.-coverage)*stability**2
            visibility=dict(illumination_coverage=coverage,stability_ratio=stability,
                            score=score,retained=score>=.5)
            coefficient=coefficient or visibility["retained"]
        if polish:
            if arm != "soft_cie":
                raise ValueError("Polishing must use lossless Soft-CIE")
            modes, betas = modes[-1:], betas[-1:]
        if steps is None:
            if native:
                short=max(1,budget.per_stage//2)
                steps=(short,short,short,max(1,3*(budget.per_stage-short)))
            elif repair and repair.reallocate_locked_steps and visibility and visibility["retained"]:
                short=max(1,budget.per_stage//2)
                steps=(short,budget.per_stage,2*budget.per_stage-short)
            else:
                steps = (budget.per_stage,) * len(modes)
        if len(steps) != len(modes) or min(steps) < 1:
            raise ValueError("Each active stage needs a positive step budget")
        if initial is None and native:
            m=_host_to_device(case.m_init,self.device,self.real_dtype)
        elif initial is None:
            m = torch.full((int(np.prod(case.shape)),), max(0.0, case.lower),
                           device=self.device, dtype=self.real_dtype)
        else:
            m = torch.as_tensor(initial, device=self.device, dtype=self.real_dtype).reshape(-1)
            m = m.clamp(case.lower, case.upper)

        depth = {
            "vl_03": .3, "vl_10": 1.0, "fixed_guard": 1.0,
            "adaptive_open": optical_depth(case.k0*case.roi_L, budget.gamma),
            "avl_cie": optical_depth(case.k0*case.roi_L, budget.gamma),
        }.get(arm, 0.0)
        if repair is not None:
            depth=repair.depth(kL,budget.gamma)
            if repair.weak_depth_if_scaled and material_scale<1.:
                depth=min(depth,kL*.05)
            if repair.zero_depth_if_scaled and material_scale<1.:
                depth=0.
            if (native and not repair.limit_phase_error) or (visibility and visibility["retained"]):
                depth=0.0
        optical_response=None
        if repair and repair.response_damping and depth>0.:
            determ,_=self._fresh_basis(native,repair.masked_visibility)
            field=self.B+self.green0.apply(determ)
            matproj=(_inner_pixels(field,determ)*self.ws).sum(dim=1)
            intensity=((field.real.square()+field.imag.square())*self.ws).sum(dim=1)
            positive=(matproj/intensity.clamp_min(torch.finfo(self.real_dtype).tiny)).clamp_min(0.)
            q90=float(torch.quantile(positive,.90))
            leverage=upper*q90
            depth=min(depth,1./max(1.,leverage)**2)
            optical_response=dict(dpcs_material_q90=q90,operator_bound=upper,multiple_scattering_proxy=leverage)
        alpha = ((depth/case.roi_L,.25*depth/case.roi_L)+(0.,)*(len(modes)-2)
                 if len(modes)>1 else (0.,))
        executed_alpha = list(alpha)
        audit_history = []
        graph_errors = []
        best = None
        best_m = None
        best_state = None
        last_state = None
        flags = dict(saturation_at=budget.saturation_at)
        stage0_m = None

        def checkpoint(material, step, stage):
            nonlocal best, best_m, best_state, last_state
            try:
                result = self.lossless_audit(material)
            except PhysicalSolveError as exc:
                last_state=None
                # A failed physical solve incurs cost and cannot enter the incumbent.
                row = dict(step=step, stage=stage, qualified=False, reason=str(exc))
                audit_history.append(row)
                return row
            row = _audit_receipt(result, material, case, step, flags)
            last_state=result["current"].to(self.dtype)
            row.update(stage=stage, qualified=True, audit_precision=result["audit_precision"])
            row["incumbent"] = best is None or row["phi"] < best["phi"]
            if row["incumbent"]:
                best, best_m, best_state = row, material.clone(), last_state
            audit_history.append(row)
            return row

        checkpoint(m, 0, -1)
        if best is None:
            raise RuntimeError("Initial material did not qualify at the original Maxwell audit")
        guard_reason = None
        if arm == "bp":
            m = self.backproject()
            checkpoint(m, 1, 0)
            step = 1
        else:
            JD, groups = self._fresh_basis(native,bool(repair and repair.masked_visibility))
            J = best_state if initial is not None else JD.clone()
            old_space = coeff = None
            step = 0
            for stage, (mf, bm, count) in enumerate(zip(modes, betas, steps)):
                bj = bm if arm == "nie" or polish else current_beta
                greens = self.green0
                if executed_alpha[stage] > 0:
                    strength=executed_alpha[stage]
                    kernel=(attenuate_lags(case,strength) if repair and repair.path_attenuation else
                            _kernel(case.centers,case.shape,case.radius,case.k0+1j*strength))
                    greens = TorchGreen(kernel, case.shape, self.counts,
                                        device=self.device, dtype=self.dtype)
                space = CurrentSpace(case.shape, mf, groups, coefficient=coefficient,
                                     device=self.device, dtype=self.dtype, counts=self.counts)
                if coefficient:
                    previous = coeff if coeff is not None else J.new_zeros((0, J.shape[1]))
                    coeff = space.transport(previous, old_space)
                    J = JD + space.apply(coeff)
                    old_space = space
                else:
                    J = space.project(J)
                feedback_modes=[]
                if (repair and repair.physical_feedback=="data" and not coefficient and
                        greens is self.green0):
                    for cols,v in groups:
                        cols=torch.as_tensor(cols,device=self.device)
                        v=_host_to_device(v,self.device,self.dtype)
                        if v.shape[1]:
                            feedback_modes.append((cols,v,v.mH.contiguous()))
                E = self.B + greens.apply(J)
                if greens is not self.green0 and repair and repair.anchor:
                    if repair.anchor=="visible":
                        E=E + self.green0.apply(JD)-greens.apply(JD)
                    else:
                        E=self.B+self.green0.apply(J)
                    self.counts["loss_anchors"]+=1
                old_g = old_dir = None
                graph = None
                step_current = partial(current_step, beta=bj, greens=greens, ports=self.ports,
                                       weights=self.ws, space=space, wd=self.wd, sourcewise=coefficient)
                enforce=repair and (repair.amplitude_limit=="all" or
                                    (repair.amplitude_limit=="early" and stage<2))
                coherent=repair and (repair.coherent_readout=="all" or
                                     (repair.coherent_readout in {"early","gentle"} and stage<2))
                def step_material(current, field, material):
                    if coherent:
                        current=coherent_current(current,field,self.ws,case.lower,
                                                 bm if repair.coherent_readout=="gentle" else None)
                        self.counts["coherence_material_steps"]+=1
                    proposal=material_update(current, field, material, bm, self.ws,
                                             case.lower, case.upper, self.reg, self.counts, steps=3)
                    if enforce:
                        proposal=limit_material(current,field,proposal,self.ws,case.lower,case.upper)
                        self.counts["coherence_material_steps"]+=1
                    return proposal
                for inner in range(count):
                    if inner == 1 and count >= 12 and budget.use_graph and self.device.type == "cuda":
                        from cuda_loop import StageGraph, StageGraphUnavailable
                        try:
                            graph = StageGraph(step_current, step_material, (J,E,m,old_g,old_dir),
                                               counts=self.counts)
                        except StageGraphUnavailable as error:
                            graph_errors.append(str(error))
                    if graph is None or old_g is None:
                        J, E, old_g, old_dir, length = step_current(J, E, m, old_g, old_dir)
                        m = step_material(J, E, m)
                        if graph is not None:
                            graph.reset((J,E,m,old_g,old_dir))
                    else:
                        J, E, m, old_g, old_dir, length = graph.replay()
                    stop = False
                    if coefficient:
                        increment = length * old_dir
                        coeff = coeff + increment
                        if arm == "nie" and inner >= 1:
                            ratio = (_norm2(increment, 0) / _norm2(coeff-increment, 0)
                                     .clamp_min(torch.finfo(self.real_dtype).tiny)).mean()
                            stop = float(ratio) < (1e-4 if stage == 0 else 1e-6)
                    step += 1
                    stage_end = stop or inner == count-1
                    if stage_end or step % budget.audit_stride == 0:
                        prior = best
                        prior_material, prior_current = best_m, best_state
                        row = checkpoint(m, step, stage)
                        if stage_end and stage == 0:
                            stage0_m = m.clone()
                        if (not stage_end and greens is not self.green0 and repair and
                                repair.anchor=="refresh"):
                            E=self.B+self.green0.apply(J)
                            old_g=old_dir=None
                            self.counts["loss_anchors"]+=1
                        if (not stage_end and greens is self.green0 and last_state is not None and
                                not coefficient and repair and repair.physical_feedback):
                            candidate=last_state
                            if repair.physical_feedback=="data":
                                candidate=last_state.clone()
                                for cols,v,vh in feedback_modes:
                                    correction=JD.index_select(1,cols)-v@(vh@last_state.index_select(1,cols))
                                    candidate.index_add_(1,cols,correction)
                                field=self.B+self.green0.apply(candidate)
                                weights=self.ws
                                estimate=(_inner_pixels(field,candidate)*weights).sum(dim=1)
                                power=((field.real.square()+field.imag.square())*weights).sum(dim=1)
                                m=torch.where(power>torch.finfo(m.dtype).tiny,
                                              estimate/power.clamp_min(torch.finfo(m.dtype).tiny),m)
                                m=m.clamp(case.lower,case.upper)
                            J=space.project(candidate)
                            E=self.B+self.green0.apply(J)
                            old_g=old_dir=None
                            self.counts["physical_current_feedbacks"]+=1
                        if (stage_end and stage==0 and depth and
                                (arm in {"fixed_guard","avl_cie"} or (repair and repair.guard))):
                            guard_reason = guard_stage0(row, prior, budget)
                            if guard_reason:
                                m, J = prior_material.clone(), prior_current
                                executed_alpha[1] = 0.0
                                self.counts["guard_triggered"] += 1
                    if stop:
                        break
        return dict(
            material=best_m, material_final=m, current=best_state, best_step=best["step"],
            phi=best["phi"], train_res=best["train_res"], audits=audit_history,
            initial_optical_depth=depth, planned_alpha=list(alpha), alpha=executed_alpha,
            guard_reason=guard_reason, updates=step, material_stage0=stage0_m, graph_errors=graph_errors,
            native_small=native, visibility=visibility, beta_feedback=feedback,optical_response=optical_response,
            planned_stage_updates=list(steps),
        )


def _inner_pixels(a, b):
    return a.real*b.real+a.imag*b.imag


def run_timed(case, arm, *, device="cuda", dtype=torch.complex64, budget=Budget(), initial=None):
    """Include host/device copies, precomputation, original lossless audits and readback."""
    device = torch.device(device)
    _sync(device)
    started, cpu_started = perf_counter(), process_time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
    with torch.no_grad():
        context = PhysicalContext(case, device=device, dtype=dtype, budget=budget)
        result = context.run(arm, initial=initial)
        result["material"] = result["material"].detach().cpu().numpy()
        result["material_final"] = result["material_final"].detach().cpu().numpy()
        if result["material_stage0"] is not None:
            result["material_stage0"] = result["material_stage0"].detach().cpu().numpy()
        result.pop("current")
    if device.type == "cuda":
        end.record()
    _sync(device)
    result["wall_s"] = perf_counter() - started
    result["CPU_s"] = process_time() - cpu_started
    result["device_interval_s"] = begin.elapsed_time(end)/1000 if device.type == "cuda" else None
    result["gpu_peak_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    result["device"] = str(device)
    result["dtype"] = str(dtype).removeprefix("torch.")
    result["counts"] = dict(context.counts)
    result["FFT_2D"] = sum(v for k,v in context.counts.items() if k.endswith("_2D_transforms"))
    result["LU"] = context.counts["LU"]
    return result
