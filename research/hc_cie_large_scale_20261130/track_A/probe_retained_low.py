"""Test retaining a measured low band during exact-Maxwell high-band correction."""
from __future__ import annotations

import argparse
from dataclasses import replace
from math import sqrt
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from fh_cie import InversionBand, Settings, numpy_tensor, sync
from large_data import ROI_RADIUS, _atomic_json, _atomic_npz, _json_ready, coords, load_offline, load_online
from score_a import Heldout, score_material


class AuditedBand(InversionBand):
    def capture(self, material, current, row, deadline, solver):
        candidate = super().capture(material, current, row, deadline, solver)
        if candidate is not None:
            candidate.wave = solver
        return candidate


def restriction(high, low, device):
    """Separable exact pixel averaging and its transpose on nonnested grids."""
    f = torch.arange(high+1, device=device)*low
    c = torch.arange(low+1, device=device)*high
    span = torch.minimum(c[1:, None], f[None, 1:])-torch.maximum(c[:-1, None], f[None, :-1])
    return span.clamp_min(0).to(torch.float64)/high


def state(band, material, label, deadline):
    candidate = band.audit(material, label, deadline)
    if candidate is None:
        return None
    return candidate, band.exact_ports.residual(candidate.current)


def derivatives(band, accepted, deadline, ledgers, *, summaries=None):
    candidate, residual = accepted
    wave = candidate.wave
    ports = band.exact_ports
    observation_energy = ports.y2.clamp_min(1e-300)
    rhs = ports.adjoint(residual)/observation_energy
    if wave is None:
        field, dual = band.exact_B, rhs
    else:
        before_field = wave.counts.copy()
        field = band.exact_B + wave.green.apply(candidate.current)
        band.counts.update(wave.counts-before_field)
        adjoint = wave.solve(rhs, adjoint=True, **band.solve_options(deadline))
        ledgers.append(adjoint.ledger)
        if summaries is not None:
            summaries.append(band.solve_summary(adjoint))
        if not adjoint.converged or perf_counter() >= deadline:
            return None
        dual = adjoint.solution
    gradient = (field.conj()*dual).real.sum(dim=1)
    receiver_energy = ports.matrix.abs().square().T @ ports.mask.to(field.real.dtype)
    diagonal = (field.abs().square()*receiver_energy).sum(dim=1)/observation_energy
    return wave, field, gradient, diagonal


def curvature(band, accepted, derivative, direction, deadline, ledgers):
    wave, field, gradient, _ = derivative
    incremental_current = direction[:, None]*field
    if wave is not None:
        delta = wave.solve(incremental_current, **band.solve_options(deadline))
        ledgers.append(delta.ledger)
        if not delta.converged or perf_counter() >= deadline:
            return None
        incremental_current = delta.solution
    port = band.exact_ports.apply(incremental_current)
    residual = accepted[1]
    denominator = band.exact_ports.y2.clamp_min(1e-300)
    slope = (port.conj()*residual).real.sum()/denominator
    quadratic = port.abs().square().sum()/denominator
    return float(quadratic), abs(float(slope-torch.dot(gradient, direction)))


def run(args, warm, weight):
    device = torch.device(args.device)
    sync(device)
    started, cpu_started = perf_counter(), process_time()
    deadline = started+args.seconds
    scan = load_online(args.data, args.case_id, args.side, low_points_per_wavelength=20)
    settings = Settings(args.seconds, backend=args.backend, audit_rtol=1e-9, audit_maxiter=200)
    low_side = scan.low_side
    low_grid = coords(low_side)
    low_scan = replace(scan, side=low_side, centers=low_grid, radius=1/(low_side*sqrt(np.pi)),
                       roi_mask=np.sum(low_grid**2, axis=1) <= ROI_RADIUS**2)
    high = AuditedBand(scan, scan.high, device, settings, started, cpu_started)
    low = AuditedBand(low_scan, scan.low, device, settings, started, cpu_started)
    averaging = restriction(args.side, low_side, device)
    roi_low = low.upper>0
    lower, upper = high.lower.double(), high.upper.double()

    def to_low(value):
        grid = value.reshape(args.side, args.side)
        return (averaging @ grid @ averaging.T).flatten()*roi_low

    def to_high(gradient):
        grid = (roi_low*gradient).reshape(low_side, low_side)
        return (averaging.T @ grid @ averaging).flatten()

    def compute(value, label):
        a = state(high, value, label, deadline)
        b = state(low, to_low(value), label, deadline)
        if a is not None and b is not None:
            return a, b
        return None

    def value_of(accepted):
        a, b = (item[0].row for item in accepted)
        return a["phi"] + .5*weight*b["train_res"]**2

    def point(value, accepted, **details):
        h, l = (item[0].row for item in accepted)
        return dict(wall_s=perf_counter()-started, high_residual=h["train_res"],
                    low_residual=l["train_res"], original_high_goal=h["phi"], objective=value_of(accepted),
                    high_phase=h["phase"], high_array_index=h["array_index"],
                    material_range=[float(value.min()),float(value.max())], **details)

    material = numpy_tensor(warm, device, torch.float64).clamp(lower, upper)
    accepted = compute(material, "shared_warm")
    if accepted is None:
        raise RuntimeError("The common warm material did not pass both paid original audits")
    path, ledgers = [point(material, accepted)], []
    while perf_counter() < deadline:
        derivatives_high = derivatives(high, accepted[0], deadline, ledgers)
        derivatives_low = derivatives(low, accepted[1], deadline, ledgers)
        if derivatives_high is None or derivatives_low is None:
            break
        prior_gradient = high.reg.value_grad(material)[1]
        gradient = derivatives_high[2]+weight*to_high(derivatives_low[2])+prior_gradient
        diagonal = derivatives_high[3]+weight*to_high(derivatives_low[3])
        floor = .05*diagonal[upper>0].median().clamp_min(1e-20)
        unscaled = -gradient/diagonal.clamp_min(floor)
        ray = unscaled/unscaled[upper>0].abs().quantile(.95).clamp_min(1e-20)
        direction = (material+ray).clamp(lower, upper)-material
        slope = float(torch.dot(direction, gradient))
        if slope >= 0:
            break
        k_high = curvature(high, accepted[0], derivatives_high, direction, deadline, ledgers)
        k_low = curvature(low, accepted[1], derivatives_low, to_low(direction), deadline, ledgers)
        if k_high is None or k_low is None:
            break
        step = min(1., -slope/max(k_high[0]+weight*k_low[0], 1e-20))
        current_objective = value_of(accepted)
        chosen = False
        for multiplier in (1., .5, .25):
            if perf_counter() >= deadline:
                break
            trial = material+step*multiplier*direction
            candidate = compute(trial, "true_nonlinear_trial")
            if candidate is not None and value_of(candidate) < current_objective:
                material, accepted, chosen = trial, candidate, True
                path.append(point(material, accepted, step=step*multiplier,
                                  directional_adjoint_defect=[k_high[1], k_low[1]], slope=slope,
                                  linearized_curvature=[k_high[0], k_low[0]]))
                break
        if not chosen:
            break
    sync(device)
    # Assess the original high objective using only candidates paid by this run.
    selected = min(path, key=lambda row: row["original_high_goal"])
    final = high.checkpoint_materials[path[-1]["high_array_index"]]
    candidate = high.checkpoint_materials[selected["high_array_index"]]
    record = dict(original_selection=selected, joint_selection=path[-1], accepted_path=path,
                  high=high.export(), low=low.export(), extra_linearized_and_adjoint=ledgers,
                  wall_s=perf_counter()-started, CPU_s=process_time()-cpu_started)
    return scan, candidate, final, record


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--paid-warm", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=110.)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", default="scipy")
    args = parser.parse_args()
    if not args.case_id.startswith("large_development_") or not 0 < args.seconds:
        parser.error("Use an independent development case and positive common wall duration")
    torch.set_num_threads(1)
    with np.load(args.paid_warm, allow_pickle=False) as archive:
        warm = archive["material_after_hop"].copy()
    if not np.any(warm):
        raise ValueError("The shared warm material must be nonzero")
    sealed = {}
    for arm, weight in (("high_only", 0.), ("retain_low", 1.)):
        scan, chosen, final, proof = run(args, warm, weight)
        _atomic_npz(args.out/(arm+".npz"), material=chosen, material_joint=final, warm=warm)
        _atomic_json(args.out/(arm+".json"), _json_ready(proof))
        sealed[arm] = (chosen, final, proof)
        print(f"PAID {arm} {len(proof['accepted_path'])-1} true descent updates "
              f"high={proof['original_selection']['high_residual']:.6f}", flush=True)
    offline = load_offline(args.data, args.case_id, args.side)
    held = Heldout(scan, offline, args.device, args.backend)
    scores = {}
    for arm, (chosen, final, proof) in sealed.items():
        scores[arm] = {}
        for label, material in (("original_selection", chosen), ("joint_selection", final)):
            _, audit = held.evaluate(material)
            scores[arm][label] = dict(**score_material(material, offline.material), audit=audit,
                                      **proof[label])
        selected = scores[arm]["original_selection"]
        print(f"SCORED {arm} L2={selected['rel_l2']:.6f} IoU={selected['iou']:.6f} "
              f"held={selected['audit'].get('held_source_common_rx_clean')}", flush=True)
    _atomic_json(args.out/"paired_scores.json", _json_ready(dict(
        cohort="development", paid_warm=str(args.paid_warm), wall_budget_s=args.seconds,
        warm=score_material(warm, offline.material), arms=scores)))


if __name__ == "__main__":
    main()
