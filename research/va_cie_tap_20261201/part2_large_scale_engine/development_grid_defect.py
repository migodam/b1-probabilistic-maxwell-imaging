"""Test an anchored propagation-grid defect using the same coarse material variables."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

import assets
from cpu_reference import score_material
from inverse_physics import BandModel
from large_data import _atomic_json, _atomic_npz, coords, port_model
from multiband_data import load_offline, load_online
from score_part2 import ScoreOptions, evaluate_holdout


def overlap_weights(side, refined_side):
    old = torch.arange(side+1)*refined_side
    new = torch.arange(refined_side+1)*side
    left = torch.maximum(new[:-1, None], old[None, :-1])
    right = torch.minimum(new[1:, None], old[None, 1:])
    return (right-left).clamp_min(0).to(torch.float64)/side


def transfer(value, weights):
    width = weights.shape[1]
    return (weights @ value.reshape(width, width).to(weights.dtype) @ weights.T).flatten()


def relative(value, reference):
    return float(torch.linalg.vector_norm(value)/torch.linalg.vector_norm(reference).clamp_min(1e-300))


def angle(a, b):
    denominator = float(a.norm()*b.norm())
    if denominator == 0:
        return None
    return float(np.degrees(np.arccos(np.clip(float(torch.dot(a, b))/denominator, -1, 1))))


def setup(data, source, refined_side):
    record = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    observation, side, f = record["observation"], record["side"], record["scale"]
    if record["method"] != "dbim" or not observation.startswith("part2_dev_"):
        raise ValueError("The development check uses the sealed DBIM endpoints")
    if refined_side is None:
        refined_side = 2*side
    if refined_side <= side:
        raise ValueError("The fine propagation grid must be larger than the material grid")
    device = torch.device("cpu")
    begin = perf_counter()
    band = load_online(data, observation, side, frequencies=(f,)).high
    fine_b, fine_s = port_model(refined_side, f, band.tx_angles, band.rx_angles)
    finer = replace(band, B=fine_b, S=fine_s)
    roi = (coords(side)**2).sum(axis=1) <= .25
    weights = overlap_weights(side, refined_side)
    fine_roi = transfer(torch.from_numpy(roi), weights).numpy() > 0
    native = dict(record["settings"], backend="scipy", maxiter=320, audit_rtol=1e-8)
    coarse_model = BandModel(band, (side, side), roi, device, native, begin)
    fine_model = BandModel(finer, (refined_side, refined_side), fine_roi, device, native, begin)
    return observation, f, weights, coarse_model, fine_model


@torch.no_grad()
def run(data, source, output, fractions, refined_side):
    begin, cpu = perf_counter(), process_time()
    observation, f, weights, coarse_model, fine_model = setup(data, source, refined_side)
    refined_side, side = weights.shape
    with np.load(source.with_suffix(".npz"), allow_pickle=False) as archive:
        initial = torch.from_numpy(archive[f"f{f}_material"].copy())
    warm_budget = 240.
    state0 = coarse_model.audit(initial, begin+warm_budget, stage="shared_original_coarse", select=False)
    statef = fine_model.audit(transfer(initial, weights), begin+warm_budget, stage="shared_original_refined", select=False)
    if state0 is None or statef is None:
        raise RuntimeError("The reference material did not qualify on both propagation grids")
    anchor_coarse = state0.prediction-coarse_model.ports.Y
    anchor_fine = statef.prediction-fine_model.ports.Y
    defect = statef.prediction-state0.prediction
    coarse_e = coarse_model.b+coarse_model.green.apply(state0.current)
    fine_e = fine_model.b+fine_model.green.apply(statef.current)
    base = state0.material
    _, regularizer = coarse_model.reg.value_grad(base)
    elapsed0 = perf_counter()
    g1 = coarse_model.adjoint(state0, coarse_e, anchor_coarse, begin+warm_budget)
    g2 = coarse_model.adjoint(state0, coarse_e, anchor_coarse+defect, begin+warm_budget)
    g3 = fine_model.adjoint(statef, fine_e, anchor_fine, begin+warm_budget)
    if any(g is None for g in (g1, g2, g3)):
        raise RuntimeError("An original gradient could not be audited")
    g3 = transfer(g3, weights.T)
    g = (g1+regularizer, g2+regularizer, g3+regularizer)
    sensitivity = (coarse_e.abs().square()*coarse_model.receiver_energy).sum(1)/coarse_model.ports.y2
    preconditioner = (sensitivity+.05*sensitivity[coarse_model.roi].mean()).clamp_min(1e-30)
    deviations = []
    for gradient in g:
        # Project each nominal material unit before comparing equal sizes.
        raw = -gradient/preconditioner
        scaled = .40*raw/raw.abs().amax().clamp_min(1e-30)
        proposed = (base+scaled).clamp_min(0).minimum(coarse_model.upper)
        deviations.append(proposed - base)
    radius = min(float(step.abs().amax()) for step in deviations)
    costs = dict(shared_warm_and_gradient_wall_seconds=perf_counter()-begin,
                 transformations_and_gradient_wall_seconds=perf_counter()-elapsed0,
                 shared_warm_and_gradient_cpu_seconds=process_time()-cpu)
    original = .5*float((anchor_fine.abs().square().sum()/fine_model.ports.y2)) + float(coarse_model.reg.value(base))
    paid_routes, outputs, arrays = {}, {"initial": initial.numpy()}, {}
    for method, vec in zip(("coarse", "constant_defect", "refined"), deviations, strict=True):
        if radius == 0:
            raise RuntimeError("A route produced the zero projected direction")
        hits = []
        accepted = original
        for step in fractions:
            started = perf_counter()
            proposal = base+(radius*step/float(vec.abs().amax()))*vec
            trial = fine_model.audit(transfer(proposal, weights), started+140., stage=method, select=False,
                                     initial=statef.current)
            row = dict(step=step, wall_seconds=perf_counter()-started, original_qualified=trial is not None)
            if trial is not None:
                value = .5*trial.row["train_residual"]**2 + float(coarse_model.reg.value(proposal))
                row.update(data_residual=trial.row["train_residual"], fine_shared_objective=value)
                key = f"{method}_{step:g}"
                arrays[key+"_coarse_material"] = proposal.cpu().numpy()
                arrays[key+"_refined_original_training"] = trial.prediction.cpu().numpy()
                if value < accepted:
                    accepted = value
                    outputs[method] = proposal.cpu().numpy()
                trial.close()
            hits.append(row)
        paid_routes[method] = dict(start=original, outcome=accepted, trials=hits)
        outputs.setdefault(method, outputs["initial"])
    for state in (state0, statef):
        state.close()
    _atomic_npz(output.with_suffix(".npz"), **outputs, **arrays,
                defect=defect.cpu().numpy(), coarse_gradient=g1.cpu().numpy(),
                constant_defect_gradient=g2.cpu().numpy(), refined_gradient=g3.cpu().numpy())
    interior = coarse_model.roi & (base > 0) & (base < coarse_model.upper)
    _atomic_json(output.with_suffix(".json"), dict(observation=observation, coarse_side=side,
                 refined_side=refined_side, scale=f, matched_radius=radius,
                 prolongation="separable_overlap_area",
                 original_coarse_train=relative(anchor_coarse, coarse_model.ports.Y),
                 original_fine_train=relative(anchor_fine, fine_model.ports.Y),
                 anchor_defect_norm_divided_by_train_norm=relative(defect, fine_model.ports.Y),
                 raw_coarse_to_refined_angle_deg=angle(g1, g3),
                 corrected_coarse_to_refined_angle_deg=angle(g2, g3),
                 interior_coarse_to_refined_angle_deg=angle(g1[interior], g3[interior]),
                 interior_corrected_to_refined_angle_deg=angle(g2[interior], g3[interior]),
                 freely_varying_interior_cells=int(interior.sum()),
                 actual_step_angles_deg=[angle(deviations[0], v) for v in deviations[1:]],
                 candidate_fractions=list(fractions),
                 true_refined_objective_slopes=[float(torch.dot(g[2], v)) for v in deviations],
                 paid_routes=paid_routes, cost=costs, fine_events=fine_model.receipts,
                 coarse_events=coarse_model.receipts))
    truth = load_offline(data, observation, side)
    scores = {}
    for method, material in outputs.items():
        options = ScoreOptions(data, source.parent, output.parent, "cpu", "scipy", False, 320, 48)
        lifted = transfer(torch.from_numpy(material), weights).numpy()
        blind, proof = evaluate_holdout(lifted, refined_side, truth.high, options)
        scores[method] = dict(score_material(material, truth.material), independent_refined_blind_field=proof)
        if blind is not None:
            _atomic_npz(output.parent/(output.name+"_"+method+"_blind.npz"), holdout=blind)
    _atomic_json(output.parent/(output.name+"_score.json"), scores)
    print(observation, {name: (row["rel_l2"], row["iou"]) for name, row in scores.items()}, flush=True)


def split_error(coarse, refined, observed):
    reference = np.linalg.norm(observed)
    grid_change, remainder = coarse-refined, refined-observed
    return dict(coarse_relative=float(np.linalg.norm(coarse-observed)/reference),
                coarse_to_refined_relative=float(np.linalg.norm(grid_change)/reference),
                refined_relative=float(np.linalg.norm(remainder)/reference),
                cross_term=float(2*np.vdot(grid_change, remainder).real/reference**2))


@torch.no_grad()
def reference_split(data, source, output, refined_side):
    observation, f, weights, coarse_model, fine_model = setup(data, source, refined_side)
    refined_side, side = weights.shape
    truth = load_offline(data, observation, side)
    coarse_truth = torch.from_numpy(truth.material.copy()).flatten()
    lifted = transfer(coarse_truth, weights)
    options = ScoreOptions(data, source.parent, output.parent, "cpu", "scipy", False, 320, 48)
    arrays, proofs = {}, {}
    for label, model, material in (("coarse", coarse_model, coarse_truth), ("refined", fine_model, lifted)):
        state = model.audit(material, perf_counter()+240, stage="offline_area_averaged_reference", select=False)
        if state is None:
            raise RuntimeError(f"Unqualified offline reference solve at {label} for {observation}")
        arrays[label+"_train"] = state.prediction.numpy()
        state.close()
        blind, proof = evaluate_holdout(material.numpy(), model.shape[0], truth.high, options)
        if not proof["qualified"]:
            raise RuntimeError(f"Unqualified offline reference holdout at {label} for {observation}")
        arrays[label+"_blind"] = blind
        proofs[label] = dict(train=model.receipts, holdout=proof)
    arrays.update(clean_train=truth.high.clean, clean_blind=truth.high.y_holdout_clean)
    metrics = {kind: split_error(arrays["coarse_"+kind], arrays["refined_"+kind], arrays["clean_"+kind])
               for kind in ("train", "blind")}
    _atomic_npz(output.with_suffix(".npz"), **arrays)
    _atomic_json(output.with_suffix(".json"), dict(observation=observation, scale=f, coarse_side=side,
                 refined_side=refined_side, model_transfer="separable_overlap_area",
                 metrics=metrics, proofs=proofs))
    print(observation, metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--refined-side", type=int, help="Fine propagation-grid width, with a default of twice the material width.")
    p.add_argument("--reference-only", action="store_true", help="Split the offline truth's coarse-grid complex error.")
    p.add_argument("--fractions", nargs="+", type=float, default=(1., .5))
    args = p.parse_args()
    torch.set_num_threads(1)
    if not all(0 < factor <= 1 for factor in args.fractions):
        p.error("Each fraction must be within (0, 1].")
    if args.reference_only:
        reference_split(args.data, args.source, args.out, args.refined_side)
    else:
        run(args.data, args.source, args.out, args.fractions, args.refined_side)
