"""Develop a low-band source restriction with full-source Maxwell selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import torch

from fh_cie import (
    DiskCurrentSpace, InversionBand, Settings, TorchGreen, TorchPorts,
    TorchRegularizer, current_step, material_update, norm2, receiver_modes,
)
from gpu_solver import material_value_grad
from large_data import _atomic_json, _atomic_npz, _json_ready, load_online, make_kernel
from probe_low_reranking import assess_warm, lifted, low_band
from probe_source_compression import angular_basis


def public_rank(band, roi):
    """Keep complete angular pairs up to the measured noise floor."""
    if not np.all(band.mask == band.mask[:, :1]) or not np.any(band.mask):
        raise ValueError("The angular draft requires a nonempty common receiver mask")
    basis, modes, orthogonality = angular_basis(band.tx_angles)
    modes = np.asarray(modes)
    observation = np.where(band.mask, band.Y, 0)
    data_energy = np.linalg.norm(observation)
    if data_energy == 0 or not np.isfinite(band.noise_sigma):
        raise ValueError("The public angular rank needs observed signal and a declared noise level")
    noise = band.noise_sigma * np.sqrt(np.count_nonzero(band.mask)) / data_energy
    U = basis.numpy()
    incident = np.abs(band.B[roi] @ U) ** 2
    incident_energy = incident.sum(axis=1)
    data = np.abs(observation @ U) ** 2
    for cutoff in range(int(np.abs(modes).max()) + 1):
        discarded = np.abs(modes) > cutoff
        incident_tail = np.sqrt(np.max(incident[:, discarded].sum(axis=1) / incident_energy))
        data_tail = np.sqrt(data[:, discarded].sum()) / data_energy
        if max(incident_tail, data_tail) <= noise:
            keep = ~discarded
            return basis[:, keep], dict(
                rank=int(keep.sum()), full_rank=len(modes), max_order=cutoff,
                max_roi_incident_tail=float(incident_tail), port_tail=float(data_tail),
                noise_relative=float(noise), orthogonality=orthogonality,
            )
    raise RuntimeError("Full angular rank should retain all incident and observed energy")


def projected_ports(ports, basis):
    """Diagonalize the restriction of the original inverse-energy data metric."""
    source_weight = ports.wd.to(torch.float64)
    gram = basis.mH @ (source_weight[:, None] * basis)
    weight, rotation = torch.linalg.eigh(gram)
    vectors = basis @ rotation
    target = ((ports.Y.to(torch.complex128) * source_weight) @ vectors) / weight
    mask = None if ports.mask is None else ports.mask[:, :1].expand_as(target)
    result = TorchPorts(ports.matrix, target, mask, ports.counts,
                        device=ports.device, dtype=ports.dtype, chunk_size=ports.chunks[0].stop)
    result.wd = weight.to(ports.wd.dtype)
    return result, vectors


def add_incident_tail(current, field, tail):
    """Complete the material quadratic with one zero-current incident column."""
    return (torch.cat((current, torch.zeros_like(tail)), dim=1),
            torch.cat((field, tail), dim=1))


class ModalDraftBand(InversionBand):
    def __init__(self, scan, band, device, settings, started, cpu_started):
        super().__init__(scan, band, device, settings, started, cpu_started)
        basis, self.rank_receipt = public_rank(band, scan.roi_mask)
        self.incident_tail = None
        source_weight = self.ws.mean()
        spread = (self.ws / source_weight - 1).abs().max()
        if spread > 8 * torch.finfo(self.ws.dtype).eps:
            raise ValueError("The angular draft requires equal physical incident state weights")
        self.rank_receipt["incident_state_weight_spread"] = float(spread)
        self.rank_receipt["receiver_weight_max_over_min"] = float(self.ports.wd.max()/self.ports.wd.min())
        if basis.shape[1] == band.nt:
            return

        self.ports, vectors = projected_ports(self.ports, basis.to(device))
        projected_incident = self.exact_B @ vectors
        missing_power = (norm2(self.exact_B, dim=1) - norm2(projected_incident, dim=1)).clamp_min(0)
        self.incident_tail = missing_power.sqrt()[:, None].to(self.B.dtype)
        self.B = projected_incident.to(self.B.dtype)
        self.ws = source_weight.expand(self.B.shape[1]).contiguous()
        self.material_ws = source_weight.expand(self.B.shape[1] + 1).contiguous()
        self.determined = (self.determined.to(vectors.dtype) @ vectors).to(self.B.dtype)
        self.groups = [(np.arange(self.B.shape[1]), self.groups[0][1])]

    def draft_material_update(self, current, field, material, beta):
        if self.incident_tail is None:
            return super().draft_material_update(current, field, material, beta)
        current, field = add_incident_tail(current, field, self.incident_tail)
        return material_update(current, field, material, beta, self.material_ws,
                               self.lower, self.upper, self.reg, self.counts, steps=3)


def relative_error(actual, expected):
    return float(torch.linalg.vector_norm(actual - expected)
                 / torch.linalg.vector_norm(expected).clamp_min(1e-300))


def verify_projection():
    """Check a nonuniform source metric, a common incomplete mask and the incident tail."""
    rng = torch.Generator().manual_seed(810)
    shape, nt, nr = (6, 6), 7, 9
    pixels = int(np.prod(shape))

    def complex_random(*dimensions):
        return torch.randn(dimensions, generator=rng, dtype=torch.complex128)

    B = torch.exp(1j * torch.randn((pixels, nt), generator=rng, dtype=torch.float64))
    S = complex_random(nr, pixels) / np.sqrt(pixels)
    Y = complex_random(nr, nt) * torch.arange(1, nt + 1, dtype=torch.float64)
    mask = torch.ones_like(Y, dtype=torch.bool)
    mask[[1, 5], :] = False
    roi = torch.arange(pixels) > 4
    upper = 3. * roi.to(torch.float64)
    m = .5 * upper
    weights = torch.full((nt,), 1 / pixels, dtype=torch.float64)
    ports = TorchPorts(S, Y, mask)
    green = TorchGreen(make_kernel(shape[0], .8), shape)
    B_angle, _, _ = angular_basis(2 * np.pi * np.arange(nt) / nt)
    detected, groups = receiver_modes(SimpleNamespace(
        B=B.numpy(), S=(S * roi[None, :]).numpy(), Y=Y.numpy(), mask=mask.numpy(),
        measured=False, delta=None, metadata={},
    ), 5, ports.counts)
    regularizer = TorchRegularizer(shape, width=19.5*32/shape[0])
    beta = 2.

    modal_ports, V = projected_ports(ports, B_angle[:, :5])
    modal_current = .02 * complex_random(pixels, V.shape[1]) * roi[:, None]
    original_current = modal_current @ V.mH
    d = .01 * complex_random(pixels, V.shape[1]) * roi[:, None]
    original_gradient = ports.adjoint(ports.residual(original_current) * ports.wd) @ V
    modal_gradient = modal_ports.adjoint(modal_ports.residual(modal_current) * modal_ports.wd)
    port_curvature = (norm2(ports.apply(d @ V.mH), dim=0) * ports.wd).sum()
    modal_curvature = (norm2(modal_ports.apply(d), dim=0) * modal_ports.wd).sum()
    original_field = B + green.apply(original_current)
    modal_field = B @ V + green.apply(modal_current)
    incident_tail = (norm2(B, dim=1) - norm2(B @ V, dim=1)).clamp_min(0).sqrt()[:, None].to(B.dtype)
    full_j, full_e = add_incident_tail(modal_current, modal_field, incident_tail)
    reduced_weights = weights[0].expand(full_j.shape[1])
    reduced_material, reduced_value = material_update(
        full_j, full_e, m, beta, reduced_weights, 0., upper, regularizer, return_value=True)
    original_material, original_value = material_update(
        original_current, original_field, m, beta, weights, 0., upper, regularizer, return_value=True)

    def functional(step):
        residue = ports.residual((modal_current + step * d) @ V.mH)
        return .5 * (norm2(residue, dim=0) * ports.wd).sum()

    h = .005
    delta = (functional(-2*h) - 8*functional(-h) + 8*functional(h) - functional(2*h))/(12*h)
    analytical = (modal_gradient.conj() * d).real.sum()
    dm = .05 * torch.randn(pixels, generator=rng, dtype=torch.float64) * roi

    def state_cost(step):
        return material_value_grad(original_current, original_field, m + step * dm,
                                   beta, weights, regularizer)[0]

    state_difference = (state_cost(-2*h) - 8*state_cost(-h)
                        + 8*state_cost(h) - state_cost(2*h)) / (12*h)
    _, state_gradient = material_value_grad(full_j, full_e, m, beta, reduced_weights, regularizer)
    error = dict(projected_data_gradient=relative_error(modal_gradient, original_gradient),
                 projected_line_curvature=relative_error(modal_curvature, port_curvature),
                 finite_difference_current=float(abs(delta - analytical)),
                 finite_difference_material=float(abs(state_difference - torch.dot(state_gradient, dm))),
                 full_state_material=relative_error(reduced_material, original_material),
                 full_state_value=relative_error(reduced_value, original_value))

    mode_ports, rotation = projected_ports(ports, B_angle)
    current = torch.as_tensor(detected)
    current_modes = current @ rotation
    field, field_modes = B + green.apply(current), B @ rotation + green.apply(current_modes)
    space_args = dict(device="cpu", dtype=torch.complex128, counts=ports.counts)
    space = DiskCurrentSpace(shape, 2, groups, roi, **space_args)
    mode_space = DiskCurrentSpace(shape, 2, [(np.arange(nt), groups[0][1])], roi, **space_args)
    raw_m = mode_m = m
    grad = grad_modes = direction = direction_modes = None
    max_pr_step_error = 0.
    for _ in range(4):
        current, field, grad, direction, step = current_step(
            current, field, raw_m, grad, direction, beta=6., greens=green,
            ports=ports, weights=weights, space=space, wd=ports.wd, sourcewise=False)
        current_modes, field_modes, grad_modes, direction_modes, step_modes = current_step(
            current_modes, field_modes, mode_m, grad_modes, direction_modes, beta=6.,
            greens=green, ports=mode_ports, weights=weights, space=mode_space,
            wd=mode_ports.wd, sourcewise=False)
        raw_m = material_update(current, field, raw_m, beta, weights, 0., upper, regularizer)
        mode_m = material_update(current_modes, field_modes, mode_m, beta, weights, 0., upper, regularizer)
        max_pr_step_error = max(max_pr_step_error, relative_error(step_modes, step))
    error.update(full_current_rel=relative_error(current_modes @ rotation.mH, current),
                 full_material_rel=relative_error(mode_m, raw_m), full_pr_step_rel=max_pr_step_error)
    if max(error.values()) >= 1e-9:
        raise RuntimeError(f"Angular source projection failed its numerical check {error}")
    return error


def verify_selections(dataset, side, output, receipt):
    checks = {}
    for name, row in receipt.items():
        scan = load_online(dataset, row["case_id"], side, low_arm="compliant",
                           low_points_per_wavelength=20 if name.startswith("coarse") else None)
        reg = TorchRegularizer((scan.low_side, scan.low_side), width=19.5*32/scan.low_side)
        with np.load(output/name/"LOW_ARRAYS.npz", allow_pickle=False) as stored:
            materials, predicted = stored["candidates"], stored["predicted"]
        if predicted.shape != (len(materials), scan.low.nr, scan.low.nt):
            raise ValueError("Each selected candidate needs every original port")
        observed = np.where(scan.low.mask, scan.low.Y, 0.)
        phi = .5 * np.sum(np.abs(predicted-observed)**2, axis=(1, 2)) / np.sum(np.abs(observed)**2)
        phi += reg.value(torch.tensor(materials, dtype=torch.float64)).numpy()
        paid = sorted((event for event in row["events"] if "array_index" in event),
                      key=lambda event: event["array_index"])
        error = float(np.max(np.abs(phi - np.array([event["phi"] for event in paid]))))
        winner = row["selected"]["array_index"]
        if (error >= 1e-12 or winner != int(np.argmin(phi))
                or any(not event["qualified"] or event["paid_wall"] > row["seconds"] for event in paid)):
            raise ValueError(f"Saved original selection does not close on {name}")
        residual = np.array([event["solve"]["max_original_residual"] if event.get("solve") else 0.
                             for event in paid])
        checks[name] = dict(checked_receipts=len(paid), audit_sources=scan.low.nt,
                            max_objective_absolute_error=error, selected_index=winner,
                            selected_max_residual=float(residual[winner]),
                            strict_nonzero=int(np.count_nonzero(residual[1:] <= 1e-8)),
                            original_nonzero=len(paid)-1)
    _atomic_json(output/"selection_verification.json", checks)


def render_high(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from large_data import load_offline
    from probe_port_support import support_score

    grids = ("fine", "coarse")
    arms = (("full", "fh_cie"), ("full", "fh_vl_cie"), ("modal", "fh_cie"), ("modal", "fh_vl_cie"))
    draft = json.loads((args.out/"LOW_RESULTS.json").read_text())
    scores = {
        f"{grid}_{label}": json.loads((args.out/f"{grid}_{label}"/"high"/"paired_scores.json").read_text())
        for grid in grids for label in ("full", "modal")
    }
    offline = load_offline(args.data, args.case_id, args.side)
    roi = load_online(args.data, args.case_id, args.side, include_low=False).roi_mask
    support = offline.material[roi] > .5 * np.max(offline.material)
    figure, axes = plt.subplots(2, 5, figsize=(12., 4.9), layout="constrained")
    summary = {}
    for row, grid in zip(axes, grids, strict=True):
        side = draft[f"{grid}_full"]["low_side"]
        row[0].imshow(offline.material.reshape(args.side, args.side),
                      origin="lower", cmap="viridis", vmin=0, vmax=20)
        row[0].set_title(f"{side}² low grid\nReference material", fontsize=9)
        for axis, (label, method) in zip(row[1:], arms, strict=True):
            bundle = args.out/f"{grid}_{label}"/"high"
            chosen = json.loads((bundle/f"{method}.json").read_text())["chosen"]
            with np.load(bundle/f"{method}.npz", allow_pickle=False) as saved:
                material = saved["candidates"][chosen["array_index"]]
            score = scores[f"{grid}_{label}"]["arms"][method]["chosen"]
            summary[f"{grid}_{label}_{method}"] = dict(
                **score, maximum_monotone_iou=support_score(material[roi], support)["maximum_monotone_iou"])
            chart = axis.imshow(material.reshape(args.side, args.side), origin="lower",
                                cmap="viridis", vmin=0, vmax=20)
            held = score["holdout"]["held_source_common_rx_clean"]
            dimension = draft[f"{grid}_{label}"]["draft_sources"]
            origin = f"{dimension} sources" if label == "full" else f"{dimension} modes"
            arm = "FH-CIE" if method == "fh_cie" else "FH-VL-CIE"
            axis.set_title(f"{origin} · {arm}\n"
                           f"L2 {score['rel_l2']:.3f}  IoU {score['iou']:.3f}\n"
                           f"Unseen fields {held:.3f}", fontsize=9)
        for axis in row:
            axis.set_axis_off()
    figure.colorbar(chart, ax=axes.ravel().tolist(), shrink=.82, label="Material contrast")
    for extension in ("png", "pdf"):
        figure.savefig(args.out/f"high_replay.{extension}", dpi=280)
    plt.close(figure)
    _atomic_json(args.out/"HIGH_COMPARISON.json", _json_ready(summary))
    return 0


@torch.no_grad()
def run(args):
    if not args.case_id.startswith("large_development_"):
        raise ValueError("The angular draft experiment is limited to independent development cases")
    check = verify_projection()
    print("FP64 PROJECTION", check, flush=True)
    _atomic_json(args.out/"projection_check.json", check)
    settings = Settings(args.seconds, backend="scipy", graph=False)
    device = torch.device("cpu")
    warm, receipt = {}, {}
    for grid in args.low_grid:
        for label, band_type in (("full", InversionBand), ("modal", ModalDraftBand)):
            name = f"{grid}_{label}"
            started, cpu_started = perf_counter(), process_time()
            scan = load_online(args.data, args.case_id, args.side, low_arm="compliant",
                               low_points_per_wavelength=None if grid == "fine" else 20)
            band = low_band(scan, settings, started, cpu_started, band_class=band_type)
            zero = torch.zeros_like(band.upper)
            limit = started + settings.seconds
            band.audit(zero, "air", limit)
            band.alternating(zero, started + (.235 / .3) * settings.seconds)
            band.polish(limit)
            selected = band.best.row
            warm[name] = lifted(band.best.material, scan.low_side, scan.side, scan.roi_mask).cpu().numpy()
            row = dict(case_id=scan.id, arm=name, selection="original full-source Maxwell objective",
                       seconds=settings.seconds, wall_s=perf_counter()-started,
                       cpu_s=process_time()-cpu_started, low_side=scan.low_side,
                       audit_sources=band.band.nt, draft_sources=band.B.shape[1],
                       rank=getattr(band, "rank_receipt", None), selected=selected, **band.export())
            receipt[name] = row
            _atomic_npz(args.out/name/"LOW_ARRAYS.npz", material_after_hop=warm[name],
                        candidates=np.asarray(band.checkpoint_materials),
                        predicted=np.asarray(band.checkpoint_ports),
                        unaudited_materials=np.asarray(band.unaudited_stage_materials))
            _atomic_json(args.out/name/"LOW_RECEIPT.json", _json_ready(row))
            print(name, "sources", row["draft_sources"], "updates", row["updates"],
                  "qualified", len(band.checkpoint_materials), "phi", selected["phi"],
                  "wall", row["wall_s"], flush=True)
            del band

    _atomic_json(args.out/"LOW_RESULTS.json", _json_ready(receipt))
    verify_selections(args.data, args.side, args.out, receipt)
    # Only open development labels and independent sources after low-band choices are sealed.
    scores = assess_warm(scan, args.data, warm, settings)
    _atomic_json(args.out/"WARM_SCORES.json", _json_ready(scores))
    for name, score in scores.items():
        print("WARM", name, "L2", score["rel_l2"], "IoU", score["iou"],
              "held", score["high_unseen_transmitters"].get("held_source_common_rx_clean"), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=45.)
    parser.add_argument("--low-grid", nargs="+", choices=("coarse", "fine"), default=["fine", "coarse"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--render-high", action="store_true", help="Read four closed high-frequency replays")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args = parser.parse_args()
    return render_high(args) if args.render_high else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
