"""Audit angular source compression of a fixed low-frequency Maxwell gradient."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from large_data import (DOMAIN_SIZE, ROI_RADIUS, SCALES, _atomic_json, _atomic_npz, _json_ready,
                        angles, band_plan, coords, load_online, make_kernel, source_matrix)
from large_helmholtz import BackendUnavailable, FullWaveSolver
from probe_retained_low import AuditedBand, curvature, derivatives


TOLERANCE = 1e-8


def angular_basis(angles):
    count = len(angles)
    spacing = np.diff(np.r_[angles, angles[0]+2*np.pi])
    if not np.allclose(spacing, 2*np.pi/count, rtol=0, atol=1e-12):
        raise ValueError("This control requires uniformly spaced transmitters")
    mode = np.rint(np.fft.fftfreq(count)*count).astype(np.int64)
    mode = mode[np.argsort(np.abs(mode), kind="stable")]
    basis = np.exp(2j*np.pi*np.outer(np.arange(count), mode)/count)/np.sqrt(count)
    orthogonality = np.linalg.norm(basis.conj().T@basis-np.eye(count))
    return torch.from_numpy(basis), mode.tolist(), float(orthogonality)


def choose_rank(modal_rhs, reference):
    n = modal_rhs.shape[1]
    norms = torch.linalg.vector_norm(modal_rhs, dim=0)
    tail = torch.cumsum(norms.flip(0), dim=0).flip(0)
    bounds = torch.cat((tail, norms.new_zeros(1)))/(np.sqrt(n)*reference.min().clamp_min(1e-300))
    index = torch.nonzero(bounds <= TOLERANCE/4, as_tuple=True)[0]
    return max(1, int(index[0])), bounds.tolist()


def measure(args, material, compressed):
    start, cpu = perf_counter(), process_time()
    scan = load_online(args.data, args.case_id, args.side)
    band = scan.low
    radius = DOMAIN_SIZE/(args.side*np.sqrt(np.pi))
    wave = FullWaveSolver(make_kernel(args.side, band.electrical), (args.side,)*2, material,
                          k=band.k, side_length=DOMAIN_SIZE, radius=radius, method="helmholtz9",
                          device="cpu", dtype=torch.complex128, backend="scipy")
    incident, receiver = (torch.from_numpy(x) for x in (band.B, band.S))
    y, mask = (torch.from_numpy(x) for x in (band.Y, band.mask))
    observation_energy = (y*mask).abs().square().sum()
    x = torch.as_tensor(material)
    bnorm = torch.linalg.vector_norm(x[:, None]*incident, dim=0)
    n = incident.shape[1]
    selected = dict(rank=n)
    modes = None
    if compressed:
        basis, angular_indices, defect = angular_basis(band.tx_angles)
        modal_incident = incident@basis
        rank, bounds = choose_rank(x[:, None]*modal_incident, bnorm)
        modes, basis_incident = basis[:, :rank], modal_incident[:, :rank]
        selected = dict(rank=rank, kept_angular_modes=angular_indices[:rank],
                        rhs_projection_bound=bounds[rank], orthogonality_defect=defect,
                        rhs_projection_bound_by_rank=bounds)
    else:
        basis_incident = incident
    setup_wall = perf_counter()-start
    options = dict(rtol=TOLERANCE/4 if compressed else TOLERANCE,
                   maxiter=192, restart=48)
    forward = wave.solve_forward(basis_incident, **options)
    current = forward.solution
    if compressed:
        replay = current@modes.mH
        rank_residual = wave.action(replay)-x[:, None]*incident
        residual = torch.linalg.vector_norm(rank_residual, dim=0)/bnorm.clamp_min(1e-300)
    else:
        replay = current
        residual = forward.source_relative_residual
    predicted = receiver@replay
    data_residual = mask*(predicted-y)
    forward_stop = perf_counter()

    adjoint_rhs = (receiver.mH@data_residual)/observation_energy
    if compressed:
        adjoint_rhs = adjoint_rhs@modes
    adjoint = wave.solve(adjoint_rhs, adjoint=True, **options)
    field = basis_incident+wave.green.apply(current)
    gradient = (field.conj()*adjoint.solution).real.sum(dim=1)
    adjoint_stop = perf_counter()
    audit_pass = bool(forward.converged and adjoint.converged and
                      torch.isfinite(residual).all() and (residual <= TOLERANCE).all())
    result = dict(grid=args.side, electrical=band.electrical, original_sources=n,
                  **selected, qualified=audit_pass, maximum_original_forward_residual=float(residual.max()),
                  original_forward_residual_by_source=residual.tolist(),
                  adjoint_scope="projected_onto_kept_modes" if compressed else "all_original_sources",
                  maximum_adjoint_residual=float(adjoint.source_relative_residual.max()),
                  receiver_objective=float(.5*data_residual.abs().square().sum()/observation_energy),
                  wall_s=adjoint_stop-start, cpu_s=process_time()-cpu, setup_wall_s=setup_wall,
                  forward_wall_s=forward_stop-start-setup_wall, adjoint_wall_s=adjoint_stop-forward_stop,
                  costs=dict(wave.counts), setup=wave.setup_ledger,
                  forward=forward.ledger, adjoint=adjoint.ledger)
    print("compressed" if compressed else "full", selected["rank"], audit_pass,
          result["maximum_original_forward_residual"], result["wall_s"], flush=True)
    return result, predicted.numpy(), (gradient*torch.from_numpy(scan.roi_mask)).numpy()


def source_residual(wave, values, rhs):
    numerator = torch.linalg.vector_norm(wave.action(values)-rhs, dim=0)
    reference = torch.linalg.vector_norm(rhs, dim=0)
    return numerator/reference.clamp_min(1e-300)


class AngularAuditBand(AuditedBand):
    """Original forward audits with a measured angular basis and full-source residual checks."""

    def __init__(self, *args):
        super().__init__(*args)
        self.angular_basis, self.angular_indices, self.angular_defect = angular_basis(self.band.tx_angles)
        self.angular_B = self.exact_B@self.angular_basis

    def modal_options(self, deadline):
        return dict(self.solve_options(deadline), rtol=TOLERANCE/4)

    def audit(self, material, stage, deadline):
        if not bool(torch.count_nonzero(material)):
            return super().audit(material, stage, deadline)
        begun = perf_counter()
        if begun >= deadline:
            return None
        row = dict(stage=stage, updates=self.updates, electrical=self.band.electrical,
                   started_wall=begun-self.started, qualified=False)
        self.events.append(row)
        try:
            wave = self.wave(material)
            row["setup"] = wave.setup_ledger
            rhs = material[:, None]*self.exact_B
            rank, bounds = choose_rank(material[:, None]*self.angular_B, torch.linalg.vector_norm(rhs, dim=0))
            basis, modal_incident = self.angular_basis[:, :rank], self.angular_B[:, :rank]
            warm = None if self.last_current is None else self.last_current@basis
            solved = wave.solve_forward(modal_incident, initial=warm, **self.modal_options(deadline))
            current = solved.solution@basis.mH
            before_check = wave.counts.copy()
            residual = source_residual(wave, current, rhs)
            self.counts.update(wave.counts-before_check)
            qualified = bool(solved.converged and torch.isfinite(residual).all() and (residual <= TOLERANCE).all())
            row.update(qualified=qualified, solve_method="angular_modes",
                       solve=dict(self.solve_summary(solved), max_original_residual=float(residual.max()),
                                  source_relative_residual=residual.tolist(), modal_rhs=rank,
                                  iteration_index_space="retained_fourier_modes",
                                  maximum_modal_residual=float(solved.source_relative_residual.max()),
                                  discarded_rhs_upper_bound=bounds[rank]))
        except (BackendUnavailable, torch.OutOfMemoryError) as error:
            row.update(stop_reason=str(error), paid_wall=perf_counter()-self.started)
            return None
        if not qualified:
            row["paid_wall"] = perf_counter()-self.started
            return None
        point = self.capture(material, current, row, deadline, wave)
        self.audit_duration.append(perf_counter()-begun)
        if point is not None:
            point.angular = basis, modal_incident, solved.solution
        return point


def angular_derivatives(band, accepted, deadline, ledgers):
    point, residual = accepted
    if point.wave is None:
        return derivatives(band, accepted, deadline, ledgers)
    basis, modal_incident, modal_current = point.angular
    wave, ports = point.wave, band.exact_ports
    normalization = ports.y2.clamp_min(1e-300)
    rhs = ports.adjoint(residual)@basis/normalization
    adjoint = wave.solve(rhs, adjoint=True, **band.modal_options(deadline))
    ledgers.append(dict(adjoint.ledger, derivative_role="projected_adjoint", retained_modes=basis.shape[1],
                        maximum_modal_residual=float(adjoint.source_relative_residual.max())))
    if not adjoint.converged or perf_counter() >= deadline:
        return None
    before_field = wave.counts.copy()
    green_modal = wave.green.apply(modal_current)
    band.counts.update(wave.counts-before_field)
    field = band.exact_B+green_modal@basis.mH
    modal_field = modal_incident+green_modal
    gradient = (modal_field.conj()*adjoint.solution).real.sum(dim=1)
    receiver_energy = ports.matrix.abs().square().T @ ports.mask.to(field.real.dtype)
    diagonal = (field.abs().square()*receiver_energy).sum(dim=1)/normalization
    return wave, field, gradient, diagonal


def angular_curvature(band, accepted, derivative, direction, deadline, ledgers):
    wave, field, gradient, _ = derivative
    if wave is None:
        return curvature(band, accepted, derivative, direction, deadline, ledgers)
    rhs = direction[:, None]*field
    modal_rhs = rhs@band.angular_basis
    rank, bounds = choose_rank(modal_rhs, torch.linalg.vector_norm(rhs, dim=0))
    basis = band.angular_basis[:, :rank]
    delta = wave.solve(modal_rhs[:, :rank], **band.modal_options(deadline))
    expanded = delta.solution@basis.mH
    before_check = wave.counts.copy()
    physical = source_residual(wave, expanded, rhs)
    band.counts.update(wave.counts-before_check)
    ledgers.append(dict(delta.ledger, derivative_role="linearized_forward", retained_modes=rank,
                        discarded_rhs_upper_bound=bounds[rank],
                        maximum_original_tangent_residual=float(physical.max()),
                        original_tangent_residual_by_source=physical.tolist()))
    if not delta.converged or not bool((physical <= TOLERANCE).all()) or perf_counter() >= deadline:
        return None
    port = band.exact_ports.apply(expanded)
    normalization = band.exact_ports.y2.clamp_min(1e-300)
    slope = (port.conj()*accepted[1]).real.sum()/normalization
    quadratic = port.abs().square().sum()/normalization
    return float(quadratic), abs(float(slope-torch.dot(gradient, direction)))


def disk_angle_ranks():
    results = []
    for scale, spec in SCALES.items():
        for side in spec["coarse"]:
            grid = coords(side)
            grid = grid[np.sum(grid**2, axis=1) <= ROI_RADIUS**2]
            for frequency in spec["electrical"]:
                plan = band_plan(scale, frequency)
                tx = plan["layouts"]["compliant"][0]
                basis, _, _ = angular_basis(angles(tx))
                incident = torch.from_numpy(source_matrix(grid, frequency, angles(tx)))
                rhs_modal = incident@basis
                norms = torch.linalg.vector_norm(rhs_modal, dim=0)
                power = torch.cat((torch.cumsum(norms.square().flip(0), dim=0).flip(0), norms.new_zeros(1)))
                relative_tail = torch.sqrt(power/power[0])
                necessary = int(torch.nonzero(relative_tail <= TOLERANCE, as_tuple=True)[0][0])
                qualified_rule, _ = choose_rank(rhs_modal, torch.linalg.vector_norm(incident, dim=0))
                results.append(dict(scale=scale, side=side, electrical=frequency, tx=len(tx),
                                    two_ka=plan["two_ka"], necessary_angular_modes_at_1e_8=necessary,
                                    modes_by_rhs_tail_rule=qualified_rule,
                                    rhs_relative_frobenius_tail=relative_tail.tolist()))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--case-id")
    parser.add_argument("--side", type=int)
    parser.add_argument("--material", type=Path)
    parser.add_argument("--key", default="fine")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--disk-ranks", action="store_true", help="Use unit contrast on the disclosed disk with all planned arrays")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.disk_ranks:
        _atomic_json(args.out, dict(contrast="one over the disclosed disk", rows=disk_angle_ranks()))
        return 0
    if not all((args.data, args.case_id, args.side, args.material)) or not args.case_id.startswith("large_development_"):
        parser.error("Provide the dataset, grid, paid material and an independently exposed development case")
    with np.load(args.material, allow_pickle=False) as f:
        material = np.asarray(f[args.key], dtype=np.float64)
    if material.shape != (args.side**2,):
        parser.error("Fixed material lies on a different propagation grid")
    copies, signatures = [], {}
    for order in (("full", "compressed"), ("compressed", "full")):
        results, waveforms, grads = {}, {}, {}
        for name in order:
            results[name], waveforms[name], grads[name] = measure(args, material, name == "compressed")
        norm_grad = np.linalg.norm(grads["full"])
        norm_wave = np.linalg.norm(waveforms["full"])
        gradient_relative = float(np.linalg.norm(grads["compressed"]-grads["full"])/max(1e-300, norm_grad))
        wave_relative = float(np.linalg.norm(waveforms["compressed"]-waveforms["full"])/max(1e-300, norm_wave))
        measured_ratio = results["full"]["wall_s"]/results["compressed"]["wall_s"]
        copies.append(dict(order=order, timings=results, relative_real_gradient_defect=gradient_relative,
                           relative_training_port_defect=wave_relative,
                           matched_wall_speedup=measured_ratio if all(r["qualified"] for r in results.values()) else None))
        for name in order:
            signatures[f"gradient_{len(copies)}_{name}"] = grads[name]
            signatures[f"ports_{len(copies)}_{name}"] = waveforms[name]
    _atomic_json(args.out/"SOURCE_COMPRESSION.json", _json_ready(dict(case=args.case_id, side=args.side, runs=copies)))
    _atomic_npz(args.out/"gradients_and_ports.npz", **signatures)
    return int(any(r["matched_wall_speedup"] is None for r in copies))


if __name__ == "__main__":
    raise SystemExit(main())
