"""Matched online Route B and Fourier CIE on sealed training ports."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from routeb_operators import HERE, HelmholtzResponse, Receiver, build_basis, dominant, fourier, timed
from campaign_inputs import Case, Regularizer
from engine.shared import Budget, host, run_budgeted
from gpu_solver import material_update
from part1_io import read_json, save_npz, write_json
from pcie_core import coeff_delta, synchronise
from physics_avl_cie import _inner, _norm2

ARMS = ("fourier_hard", "pde_hard", "fourier_soft", "pde_soft",
        "classic_hard", "nie_native", "som", "dbim")
DEV_ARMS = ("explicit_fourier_hard", "implicit_pde_hard", "a_metric_hard",
            "explicit_fourier_soft", "implicit_pde_soft", "a_metric_soft",
            "rolling_fourier_hard", "rolling_fourier_soft")


def _tensor(data, device, dtype):
    return torch.as_tensor(np.array(data, copy=True), device=device, dtype=dtype)


def mask_groups(case, determination, raw_groups):
    output = []
    jd = host(determination)
    for sources, visible in raw_groups:
        sources = np.asarray(sources)
        one = np.asarray(case.mask[:, sources[0]], dtype=bool)
        if not np.all(case.mask[:, sources] == one[:, None]):
            raise ValueError("Grouped receiver views must share exactly the fit rows")
        output.append(Receiver(sources, case.S[one], visible, jd[:, sources]))
    return output


@dataclass(frozen=True)
class StageContract:
    ranks: tuple = (24, 48, 72)
    protected: tuple = (12, 24, 48)
    seed: str = "low"
    loss: float = 1.
    state_weight: float = 1.


class StageSpace:
    """Orthonormal per-mask increment maps with matched coordinate norms."""

    def __init__(self, case, groups, bank, rank, protected, *, material, current, field, arm,
                 settings, device, dtype, counts, roi=None):
        self.device, self.dtype, self.counts = device, dtype, counts
        self.dark, self.stage_groups = rank, []
        self.soft = arm.endswith("_soft")
        self.pde = "pde" in arm
        self.implicit = arm.startswith("implicit")
        self.metric = arm.startswith("a_metric")
        self.fft = not (self.pde or arm.startswith(("explicit","rolling")) or self.metric)
        self.n = current.shape[0]
        self.shape = tuple(case.shape)
        self.rows = rank + (max(g.visible.shape[1] for g in groups) if self.soft else 0)
        self.roi = None if roi is None else _tensor(roi, device, dtype)
        self.factor = None
        self.peak_basis_bytes = 0
        self.group_summaries = []
        started = perf_counter()
        if self.pde:
            if torch.count_nonzero(material) != 0:
                self.factor = HelmholtzResponse(case, host(material), counts, device=device, loss=settings.loss)
            else:
                counts["algebraic_air_identity_stages"] += 1
        base_seed = bank[:, :protected] if settings.seed == "low" else bank[:, protected:protected+max(24, rank-protected)]
        response = self.factor.apply if self.factor is not None else (lambda seed, adjoint=False: seed)
        # One multi-RHS solve can serve all source groups for a common Fourier bank.
        static = self.pde and settings.seed != "residual"
        static_response = response(base_seed) if static else None
        defect = host(material[:, None]*field-current) if self.pde and settings.seed=="residual" else None
        if self.fft:
            iy, ix = np.meshgrid(np.fft.fftfreq(self.shape[0])*self.shape[0],
                                 np.fft.fftfreq(self.shape[1])*self.shape[1], indexing="ij")
            indices = np.arange(self.n)
            self.indices = _tensor(np.lexsort((indices, ix.ravel()**2+iy.ravel()**2))[:rank],
                                   device, torch.long)
        for group in groups:
            vv = _tensor(group.visible, device, dtype)
            cols = _tensor(group.columns, device, torch.long)
            r_vis = vv.shape[1]
            record = dict(cols=cols, visible=vv, width=rank+(r_vis if self.soft else 0))
            if self.fft:
                with timed(counts, "receive_projection"):
                    raw = group.project(bank[:, :rank])
                    gram = raw.conj().T@raw
                counts["receiver_projection_RHS"] += rank
                with timed(counts, "fourier_orthonormal_Cholesky"):
                    triangle = np.linalg.cholesky((gram+gram.conj().T)*.5).conj().T
                counts["fourier_orthonormal_Cholesky_count"] += 1
                if np.min(np.abs(np.diag(triangle))) < 1e-7:
                    raise RuntimeError("Fourier increment span is numerically rank-deficient")
                record["triangle"] = _tensor(triangle, device, dtype)
                self.group_summaries.append(dict(effective_rank=rank, response=0, fallback=rank,
                                                 visible_rank=r_vis))
            else:
                seed = None
                raw = None
                if self.pde:
                    seed = base_seed
                    raw = static_response
                    if defect is not None:
                        packet = group.project(defect[:, group.columns])
                        seed, _, _ = dominant(packet, rank-protected, np.linalg.norm(defect), counts)
                        raw = response(seed)
                    if roi is not None:
                        # Incoming material support is already respected by P; also restrict the seed/adjoint.
                        raw = roi[:, None]*raw
                built = build_basis(group, bank, rank, protected, counts, response=response if self.pde else None,
                                    raw=raw, seed=seed)
                matrix = built.full(group, self.soft)
                self.group_summaries.append(
                    dict(effective_rank=rank, protected=built.protected, response=built.response,
                         fallback=built.fallback, visible_rank=r_vis,
                         orthogonality=float(np.linalg.norm(matrix.conj().T@matrix-np.eye(matrix.shape[1]))),
                         visible_leak=float(np.linalg.norm(group.visible.conj().T@built.dark))))
                if self.implicit and built.response and self.factor is not None:
                    # U_P c = (I-U_F U_F^H) Q P F_c V Sigma^{-1} c.
                    tail = built.protected+built.response
                    record.update(safe=_tensor(built.dark[:, :built.protected], device, dtype),
                                  rest=_tensor(matrix[:, tail:], device, dtype), tail=tail,
                                  seed=np.array(seed@built.transition, copy=True))
                else:
                    record["matrix"] = _tensor(matrix, device, dtype)
            self.peak_basis_bytes += sum(
                (value.numel()*value.element_size() if torch.is_tensor(value) else value.nbytes)
                for k, value in record.items() if k not in ("cols", "width", "tail"))
            self.stage_groups.append(record)
        if self.factor is not None and not self.implicit:
            self.factor.close()
        synchronise(device)
        self.factor_storage_bytes = None if self.factor is None else self.factor.storage_bytes
        counts["basis_setup_seconds"] += perf_counter()-started

    @staticmethod
    def _q(v, x):
        return x-v@(v.mH@x)

    def dark_component(self, x):
        out = torch.empty_like(x)
        with timed(self.counts, "gradient_receiving_projection"):
            for g in self.stage_groups:
                out.index_copy_(1, g["cols"], self._q(g["visible"], x.index_select(1, g["cols"])))
        self.counts["gradient_receiving_projection_RHS"] += x.shape[1]
        return out

    def split(self, value, *, adjoint=False):
        return value.reshape(*self.shape, -1)

    def _fourier_analysis(self, value):
        if self.roi is not None:
            value = value*self.roi[:, None]
        self.counts["basis_2D_transforms"] += value.shape[1]
        transformed = torch.fft.fft2(self.split(value), dim=(0, 1), norm="ortho").reshape(self.n, -1)
        return transformed.index_select(0, self.indices)

    def _fourier_synthesis(self, value):
        self.counts["basis_2D_transforms"] += value.shape[1]
        field = value.new_zeros(self.n, value.shape[1])
        field.index_copy_(0, self.indices, value)
        out = torch.fft.ifft2(self.split(field), dim=(0, 1), norm="ortho").reshape(self.n, -1)
        return out if self.roi is None else out*self.roi[:, None]

    def _implicit_synth(self, g, x):
        n_safe = g["safe"].shape[1]
        mixed = g["seed"]@host(x[n_safe:g["tail"]])
        rhs = _tensor(self.factor.apply(mixed), self.device, self.dtype)
        if self.roi is not None:
            rhs = rhs*self.roi[:, None]
        rhs = self._q(g["safe"], self._q(g["visible"], rhs))
        return g["safe"]@x[:n_safe]+rhs+g["rest"]@x[g["tail"]:]

    def _implicit_adjoint(self, g, x):
        removed = self._q(g["visible"], self._q(g["safe"], x))
        if self.roi is not None:
            removed = removed*self.roi[:, None]
        result = self.factor.apply(host(removed), adjoint=True)
        phase = _tensor(g["seed"].conj().T@result, self.device, self.dtype)
        return torch.cat((g["safe"].mH@x, phase, g["rest"].mH@x), dim=0)

    def apply(self, coefficient):
        stamp = perf_counter()
        if self.fft:
            native = coefficient.new_empty(self.dark, coefficient.shape[1])
            for g in self.stage_groups:
                rhs = coefficient[:self.dark].index_select(1, g["cols"])
                native.index_copy_(1, g["cols"], torch.linalg.solve_triangular(g["triangle"], rhs, upper=True))
            unprojected = self._fourier_synthesis(native)
            result = torch.empty_like(unprojected)
            for g in self.stage_groups:
                cols, v = g["cols"], g["visible"]
                out = self._q(v, unprojected.index_select(1, cols))
                if self.soft:
                    out += v@coefficient[self.dark:g["width"]].index_select(1, cols)
                result.index_copy_(1, cols, out)
        else:
            result = coefficient.new_empty(self.n, coefficient.shape[1])
            for g in self.stage_groups:
                c = coefficient[:g["width"]].index_select(1, g["cols"])
                self.counts["basis_dense_synthesis_RHS"] += c.shape[1]
                out = g["matrix"]@c if "matrix" in g else self._implicit_synth(g, c)
                result.index_copy_(1, g["cols"], out)
        self.counts["basis_synthesis_seconds"] += perf_counter()-stamp
        return result

    def adjoint(self, current):
        stamp = perf_counter()
        output = current.new_zeros(self.rows, current.shape[1])
        if self.fft:
            qg = torch.empty_like(current)
            for g in self.stage_groups:
                cols, v = g["cols"], g["visible"]
                vj = current.index_select(1, cols)
                eta = v.mH@vj
                qg.index_copy_(1, cols, vj-v@eta)
                if self.soft:
                    output[self.dark:g["width"]].index_copy_(1, cols, eta)
            native = self._fourier_analysis(qg)
            for g in self.stage_groups:
                cols = g["cols"]
                value = torch.linalg.solve_triangular(g["triangle"].mH, native.index_select(1, cols), upper=False)
                output[:self.dark].index_copy_(1, cols, value)
        else:
            for g in self.stage_groups:
                x = current.index_select(1, g["cols"])
                self.counts["basis_dense_analysis_RHS"] += x.shape[1]
                value = g["matrix"].mH@x if "matrix" in g else self._implicit_adjoint(g, x)
                output[:g["width"]].index_copy_(1, g["cols"], value)
        self.counts["basis_analysis_seconds"] += perf_counter()-stamp
        return output

    def close(self):
        if self.factor is not None:
            self.factor.close()


class MatchedCurrent:
    def __init__(self, space, green, ports, weights, *, sourcewise=True):
        self.space, self.green, self.ports, self.weights = space, green, ports, weights
        self.sourcewise = sourcewise
        self.previous = None
        self.metric = None

    def factor_metric(self, material, beta):
        """Route A control, actual Fourier subspace unchanged."""
        if not self.space.metric:
            return
        count = self.space.counts
        group = []
        start = perf_counter()
        for g in self.space.stage_groups:
            u = g["matrix"]
            res = (u - material[:, None]*self.green.apply(u))/(1+beta*material[:, None])
            s = self.ports.matrix @ u
            cols = g["cols"]
            wd = self.ports.wd.reshape(-1).index_select(0, cols)
            w = self.weights.reshape(-1).index_select(0, cols)
            masked = self.ports.mask.index_select(1, cols).mT[:, :, None] * s[None]
            h = w[:, None, None]*(res.mH@res)[None] + wd[:, None, None]*(masked.mH@masked)
            group.append(torch.linalg.cholesky((h+h.mH)*.5))
            count["A_gram_cholesky_count"] += cols.numel()
        synchronise(self.space.device)
        self.metric = group
        count["A_gram_setup_seconds"] += perf_counter()-start

    def precondition(self, gradient):
        if self.metric is None:
            return gradient
        z = torch.zeros_like(gradient)
        for g, metric in zip(self.space.stage_groups, self.metric):
            values = gradient[:g["width"]].index_select(1, g["cols"]).mT.contiguous()
            out = torch.cholesky_solve(values[..., None], metric).squeeze(-1).mT.contiguous()
            z[:g["width"]].index_copy_(1, g["cols"], out)
        self.space.counts["A_gram_solve_RHS"] += gradient.shape[1]
        return z

    def step(self, j, e, m, beta):
        material = m[:, None]
        weight = self.weights/(1+beta*material).square()
        data = self.ports.residual(j)
        r = j-material*e
        q = weight*r
        ambient = self.ports.adjoint(self.ports.wd*data)+q-self.green.adjoint(material*q)
        rank_gradient = self.space.adjoint(ambient)
        z = self.precondition(rank_gradient)
        direct = -z
        axis = 0 if self.sourcewise else None
        tiny = torch.finfo(m.dtype).tiny
        if self.previous is not None:
            old, old_z, old_d = self.previous
            gamma = (_inner(rank_gradient-old, z, axis)/_inner(old, old_z, axis).clamp_min(tiny)).clamp_min(0.)
            trial = direct+gamma*old_d
            direct = torch.where(_inner(rank_gradient, trial, axis)<0., trial, direct)
        direction = self.space.apply(direct)
        gd = self.green.apply(direction)
        sd = self.ports.apply(direction)
        ad = direction-material*gd
        den = (self.ports.wd*_norm2(sd, 0))+(weight*ad.abs().square()).sum(0)
        if axis is None:
            den = den.sum()
        slope = _inner(rank_gradient, direct, axis)
        alpha = torch.where((den > tiny) & (slope < 0), -slope/den.clamp_min(tiny), 0.)
        updated_j, updated_e = j+alpha*direction, e+alpha*gd
        self.previous = rank_gradient, z, direct
        projected = self.space.dark_component(ambient)
        capture = rank_gradient[:self.space.dark].norm()/projected.norm().clamp_min(tiny)
        full_capture = rank_gradient.norm()/ambient.norm().clamp_min(tiny)
        aux_data = .5*(self.ports.wd*_norm2(data+alpha*sd, 0)).sum()
        aux_state_before = .5*(weight*r.abs().square()).sum()
        aux_before = aux_state_before+.5*(self.ports.wd*_norm2(data, 0)).sum()
        aux_after = .5*(weight*(r+alpha*ad).abs().square()).sum()+aux_data
        return updated_j, updated_e, alpha*direct, capture, full_capture, aux_before, aux_after, aux_data


def stage_fourier_bank(bank, options, arm, stage):
    """Supplement nested low modes with disjoint, preassigned radial blocks for the control."""
    if stage == 0 or not arm.startswith("rolling"):
        return bank
    protected = options.protected[stage]
    first = options.ranks[-1]+sum(options.ranks[k]-options.protected[k] for k in range(1,stage))
    return np.column_stack((bank[:,:protected],bank[:,first:]))


def _route(context, ledger, *, arm, options, policy):
    counts, case = context.counts, context.case
    m = _tensor(case.m_init.reshape(-1), context.device, context.real_dtype).clamp(case.lower, case.upper)
    ledger(m, 0, -1)
    j, raw_groups = context._fresh_basis()
    groups = mask_groups(case, j, raw_groups)
    determined = j.clone()
    e = context.B+context.green0.apply(j)
    best_aux = j.clone()
    counts["routeb_save_auxiliary"] += 1
    with timed(counts, "fourier_bank"):
        bank = fourier(case.shape[0], min(case.n, max(options.ranks)*2+16))
    counts["fourier_bank_bytes"] += bank.nbytes
    steps, stages, step = [], [], 0
    maximum = context.budget.per_stage
    for stage, (rank, protected, beta) in enumerate(zip(options.ranks, options.protected, context.betas)):
        if ledger.wall_exhausted:
            break
        begin = perf_counter()
        anchor = j.clone()
        stage_bank = stage_fourier_bank(bank,options,arm,stage)
        space = StageSpace(case, groups, stage_bank, rank, protected, material=m, current=j, field=e,
                           arm=arm, settings=options, device=context.device, dtype=context.dtype,
                           counts=counts)
        anchor_jump = float((j-anchor).norm())
        optim = MatchedCurrent(space, context.green0, context.ports, context.ws*options.state_weight)
        optim.factor_metric(m, beta)
        coefficients = space.adjoint(j-determined)
        local_coeff = torch.zeros_like(coefficients)
        reason = "update_ceiling"
        opened = None
        begin_step = step+1
        try:
            for inner in range(1, maximum+1):
                if ledger.wall_exhausted:
                    reason = "wall_ceiling"
                    break
                j, e, inc, capture, all_capture, before, after, data_value = optim.step(j, e, m, beta)
                m, state_prior = material_update(j, e, m, beta, context.ws*options.state_weight/beta**2,
                                                 case.lower, case.upper, context.reg, counts,
                                                 steps=3, return_value=True)
                d = coeff_delta(inc[:rank], coefficients[:rank])
                local_d = coeff_delta(inc[:rank], local_coeff[:rank])
                coefficients += inc
                local_coeff += inc
                step += 1
                crossed = bool(d < .001)
                if crossed and opened is None:
                    opened = step
                gate = crossed and policy == "gate"
                if gate:
                    reason = "delta_sqrt_gate"
                auxiliary, g = float(state_prior+data_value), float(capture)
                if (step % context.budget.audit_stride == 0) or inner == maximum or gate:
                    aux_data = float(context.ports.relative(context.ports.apply(j))) if hasattr(context.ports, "relative") else (
                        float(context.ports.residual(j).norm()/context.ports.Y.norm().clamp_min(1e-30)))
                    row = ledger(m, step, stage, auxiliary_joint=auxiliary, auxiliary_relative_data=aux_data,
                                 gradient_capture=g, gradient_capture_all=float(all_capture))
                    if row["incumbent"]:
                        best_aux = j.clone()
                        counts["routeb_save_auxiliary"] += 1
                synchronise(context.device)
                steps.append((step, stage, perf_counter()-ledger.started, float(d), float(local_d), g,
                              float(all_capture), float(before), float(after), auxiliary))
                if gate:
                    break
        finally:
            space.close()
        hard_error = None
        if not space.soft:
            diff = j-determined
            hard_error = float((diff-space.dark_component(diff)).norm()/determined.norm().clamp_min(1e-30))
        stages.append(dict(stage=stage, rank=rank, protected=protected, beta_current=beta, beta_material=beta,
                           first_step=begin_step, last_step=step, stop=reason, first_gate_step=opened,
                           gate=.001, wall_s=perf_counter()-begin, group_diagnostics=space.group_summaries,
                           basis_storage_bytes=space.peak_basis_bytes, factor_storage_bytes=space.factor_storage_bytes,
                           anchor_zero_jump=anchor_jump,
                           hard_lock_relative_error=hard_error))
    trace = np.asarray(steps, dtype=np.float64).reshape(-1, 10)
    tags = ["update_step", "update_stage", "update_wall_s", "coeff_delta", "local_coeff_delta",
            "gradient_capture", "gradient_capture_all", "aux_before_current", "aux_after_current", "aux_joint"]
    arrays = {tag: trace[:, i].astype(np.int32) if i<2 else trace[:, i] for i,tag in enumerate(tags)}
    arrays["selected_auxiliary_current"] = host(best_aux)
    arrays["selected_auxiliary_step"] = np.array(ledger.rows[ledger.best_index]["step"] if ledger.best_index is not None else -1)
    details = dict(updates=step, planned_updates=maximum*len(options.ranks), stages=stages,
                   stop_reason="wall_ceiling" if ledger.wall_exhausted else "schedule_finished",
                   coefficient_stop_policy=policy, current_and_material_beta_shared=True, sourcewise_PR=True,
                   gate_reference="absolute_current_in_current_orthonormal_dark_increment_coordinates",
                   material_prior="archived_weak_smooth_TV",
                   current_space=("pde_response" if "pde" in arm else "fourier")+
                                 ("_explicit" if arm.startswith("explicit") else ""),
                   seed=settings_seed_for_arm(arm, options), affine_anchor=True, state_weight=options.state_weight)
    return m, details, arrays


def settings_seed_for_arm(arm, options):
    return options.seed if "pde" in arm else None


def benchmark_case(blind):
    return Case(
        id=blind.id, case_id=blind.id, cohort=blind.queue, suite=blind.queue,
        B=blind.B, S=blind.S, Y=blind.Y, mask=blind.M, shape=blind.shape, centers=blind.centers,
        dx=blind.dx, radius=blind.radius, k0=blind.k, lower=blind.lower, upper=blind.upper,
        m_init=blind.initial, delta=blind.delta, source_ids=blind.source_ids, receiver_ids=blind.receiver_ids,
        reg=Regularizer(blind.shape), metadata=blind.metadata, _kernel0=blind.G.kernel, measured=blind.measured,
    )


def run_one(queue, case_id, arm, *, out, options, steps, stride, wall, device, policy):
    from routeb_data import load_production_training

    target = out/case_id/arm
    if target.with_suffix(".json").is_file() and target.with_suffix(".npz").is_file():
        return
    started, cpu = perf_counter(), process_time()
    case = benchmark_case(load_production_training(queue, case_id))
    loading = perf_counter()-started
    budget = Budget(per_stage=steps, audit_stride=stride,
                    wall_limit_s=max(.001, wall-loading) if wall else None)
    if arm in ("classic_hard", "nie_native"):
        from pcie_single import IDENTITY, _matched
        fn = partial(_matched, arm="hard" if arm=="classic_hard" else arm, setting=IDENTITY, policy=policy)
        _, receipt, arrays = run_budgeted(case, arm, fn, device=device, dtype=torch.complex128, budget=budget)
    elif arm in ("som", "dbim"):
        if arm=="som":
            from baselines.classical import run_timed
            _, receipt, arrays = run_timed(case, arm, device=device, dtype=torch.complex128, budget=budget)
        else:
            from pcie_dbim import run_dbim
            receipt, arrays = run_dbim(case, device, budget)
    else:
        if arm not in ARMS+DEV_ARMS:
            raise ValueError(f"Unknown arm {arm!r}")
        fn = partial(_route, arm=arm, options=options, policy=policy)
        _, receipt, arrays = run_budgeted(case, arm, fn, device=device, dtype=torch.complex128, budget=budget)
    receipt.update(arm=arm, observation_id=case.id, operator_side=case.shape[0], cohort=case.cohort,
                   observation_load_s=loading, end_to_end_wall_s=perf_counter()-started,
                   end_to_end_CPU_s=process_time()-cpu, requested_wall_s=wall)
    write_started = perf_counter()
    save_npz(target.with_suffix(".npz"), **arrays)
    receipt["array_output_wall_s"] = perf_counter()-write_started
    write_json(target.with_suffix(".json"), receipt)
    print("PAID", case_id, arm, round(receipt["end_to_end_wall_s"], 3), flush=True)


def _case_task(queue, case_id, arms, *, out, options, steps, stride, wall, device, policy):
    torch.set_num_threads(1)
    for arm in arms:
        try:
            run_one(queue, case_id, arm, out=out, options=options, steps=steps, stride=stride,
                    wall=wall, device=device, policy=policy)
        except Exception as exc:
            write_json(out/case_id/f"{arm}.error.json", dict(observation_id=case_id, arm=arm, error=repr(exc)))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", required=True, choices=("austria", "part1", "historical", "fresnel"))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS+DEV_ARMS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--stride", type=int, default=40)
    parser.add_argument("--wall", type=float)
    parser.add_argument("--seed", default="low", choices=("low","annulus","residual"))
    parser.add_argument("--loss", type=float, default=1.)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--policy", choices=("fixed","gate"), default="fixed")
    args = parser.parse_args()
    from routeb_data import training_roster
    ids = args.ids or training_roster(args.queue)
    task = partial(_case_task, out=args.out, options=StageContract(seed=args.seed, loss=args.loss),
                   steps=args.steps, stride=args.stride, wall=args.wall, device=args.device, policy=args.policy)
    arms = list(args.arms)
    if args.workers==1:
        for i, name in enumerate(ids):
            shift = i%len(arms)
            task(args.queue, name, arms[shift:]+arms[:shift])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(task, args.queue, name, arms[i%len(arms):]+arms[:i%len(arms)])
                       for i, name in enumerate(ids)]
            for f in futures:
                f.result()


if __name__ == "__main__":
    main()
