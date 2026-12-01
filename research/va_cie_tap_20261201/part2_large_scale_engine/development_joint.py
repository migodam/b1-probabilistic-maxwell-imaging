"""Compare a one-band Newton correction with a paid previous-band retention term."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

import assets
from cpu_reference import score_material
from inverse_physics import BandModel
from large_data import _atomic_json, _atomic_npz, coords
from multiband_data import load_offline, load_online
from score_part2 import ScoreOptions, evaluate_holdout


def forward_pair(high, low, material, deadline, initial=None):
    a = high.audit(material, deadline, stage="high", select=False, initial=None if initial is None else initial[0])
    if a is None:
        return None
    b = low.audit(material, deadline, stage="previous", select=False, initial=None if initial is None else initial[1])
    if b is None:
        a.close()
        return None
    return a, b


def value(pair, weight):
    return pair[0].row["phi"] + .5*weight*pair[1].row["train_residual"]**2


def test_method(models, warm, seconds, *, retain):
    high, low = models
    begin, cpustart = perf_counter(), process_time()
    deadline = begin + seconds
    pair = forward_pair(high, low, warm, deadline)
    events = []
    if pair is None:
        return dict(qualified=False, reason="warm_pair_not_qualified"), None
    high_start, low_start = (s.row["train_residual"] for s in pair)
    gap = .5*(1.-low_start**2)
    ns = float(high.ports.mask.sum()*high.band.noise_sigma**2/(2*high.ports.y2))
    weight = max(1., (.5*high_start**2-.5+ns)/gap) if retain and gap > ns else 0.
    while deadline-perf_counter() > 2.5*(high.typical_audit()+low.typical_audit()):
        field = [model.b+model.green.apply(state.current) for model, state in zip(models, pair)]
        gains = (1., weight)
        g = torch.zeros_like(warm)
        diag = torch.zeros_like(warm)
        for model, state, electric, gain in zip(models, pair, field, gains):
            if gain == 0:
                continue
            grad = model.adjoint(state, electric, state.prediction-model.ports.Y, deadline)
            if grad is None:
                break
            g += gain*grad
            diag += gain*(electric.abs().square()*model.receiver_energy).sum(1)/model.ports.y2
        else:
            x = pair[0].material
            _, grad_reg = high.reg.value_grad(x)
            g += grad_reg
            # The preconditioner scales a simultaneous two-band material direction.
            direction = (x-g/(diag+.05*diag[high.roi].mean()).clamp_min(1e-30)).clamp_min(0)
            direction = direction.minimum(high.upper)-x
            slope = float(torch.dot(g, direction))
            if slope >= 0:
                break
            curvature = 0.
            for model, state, electric, gain in zip(models, pair, field, gains):
                if gain == 0:
                    continue
                tangent = model.tangent(state, electric, direction, deadline)
                if tangent is None:
                    break
                curvature += gain*float(tangent.abs().square().sum()/model.ports.y2)
            else:
                length = min(-slope/max(curvature, 1e-30), 1.25/float(direction.abs().amax()), 1.)
                accepted = None
                for step in (length, length/2, length/4, length/8):
                    trial = forward_pair(high, low, x+step*direction, deadline,
                                         initial=tuple(state.current for state in pair))
                    if trial is None:
                        break
                    is_accepted = value(trial, weight) < value(pair, weight)
                    events.append(dict(step=step, accepted=is_accepted,
                                       high_residual=trial[0].row["train_residual"],
                                       previous_residual=trial[1].row["train_residual"],
                                       joint=value(trial, weight),
                                       elapsed_seconds=perf_counter()-begin))
                    if is_accepted:
                        accepted = trial
                        break
                    for state in trial:
                        state.close()
                if accepted is not None:
                    for state in pair:
                        state.close()
                    pair = accepted
                    continue
        break
    output = pair[0].material.cpu().numpy().copy()
    result = dict(qualified=True, low_weight=weight, high_noise_margin=ns,
                  warm_high_residual=high_start, warm_previous_residual=low_start,
                  final_high_residual=pair[0].row["train_residual"],
                  final_previous_residual=pair[1].row["train_residual"],
                  final_joint=value(pair, weight), steps=events,
                  high_original_receipts=high.receipts, previous_original_receipts=low.receipts,
                  high_counts=dict(high.counts), previous_counts=dict(low.counts),
                  wall_seconds=perf_counter()-begin, cpu_seconds=process_time()-cpustart)
    for state in pair:
        state.close()
    return result, output


@torch.no_grad()
def run(data, prediction, output, seconds, device):
    row = json.loads(prediction.with_suffix(".json").read_text(encoding="utf-8"))
    case, side = row["observation"], row["side"]
    if not case.startswith("part2_dev_"):
        raise ValueError("Use the two frozen development cases")
    terminal = row["stages"][-1]
    frequency, previous = row["frequencies"][-1], row["frequencies"][-2]
    warm_key = next((e["array_index"] for e in terminal["events"]
                     if e.get("stage") == "frequency_handoff" and "array_index" in e), None)
    if warm_key is None:
        _atomic_json(output.with_suffix(".json"), dict(case=case, skipped="no_paid_warm"))
        return
    with np.load(prediction.with_suffix(".npz"), allow_pickle=False) as arrays:
        material = arrays[f"f{frequency}_candidate_materials"][warm_key]
        offline_high_winner = arrays[f"f{frequency}_material"]
    scan = load_online(data, case, side, frequencies=(frequency, previous))
    settings = dict(row["settings"], backend="cudss" if device.type == "cuda" else "scipy")
    roi = (coords(side)**2).sum(1) <= .25
    completed, images = {}, dict(warm=material, source_high_winner=offline_high_winner)
    for mode in ("high", "two_band"):
        since = perf_counter()
        models = tuple(BandModel(band, (side, side), roi, device, settings, since) for band in scan.bands)
        report, estimate = test_method(models, torch.as_tensor(material, device=device),
                                       seconds, retain=mode == "two_band")
        completed[mode] = report
        if estimate is not None:
            images[mode] = estimate
    _atomic_npz(output.with_suffix(".npz"), **images)
    record = dict(case=case, side=side, route=row["schedule"], source_method=row["method"],
                  high=frequency, previous=previous, shared_paid_warm_index=warm_key,
                  budget_seconds=seconds, device=str(device), online=completed)
    _atomic_json(output.with_suffix(".json"), record)
    truth = load_offline(data, case, side)
    offline = {}
    for name, estimate in images.items():
        row = score_material(estimate, truth.material)
        for band in truth.bands:
            if band.electrical in (frequency, previous):
                options = ScoreOptions(data, prediction.parent, output.parent,
                                       str(device), settings["backend"], False, 240, 48)
                _, receipt = evaluate_holdout(estimate, side, band, options)
                row[f"blind_{band.electrical}lambda"] = receipt
        offline[name] = row
    _atomic_json(output.parent/(output.name+"_score.json"), offline)
    print({name: (values["rel_l2"], values["iou"]) for name, values in offline.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=105)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.prediction, args.out, args.seconds, torch.device(args.device))


if __name__ == "__main__":
    main()
