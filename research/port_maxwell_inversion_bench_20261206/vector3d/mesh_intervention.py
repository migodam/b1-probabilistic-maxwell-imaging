"""Intervene on the inverse grid only, then replay common terminal-error gates."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import perf_counter, process_time

from run_vector3d import (
    DATA, LAYOUTS, OUT, direct_state, held_metrics, optimize_case,
    p, params_to_chi, relative, write_json,
)
import numpy as np
from scipy import linalg as la

FINE = 36
CASES = ("pmv26c__close_tuned__obs01", "pmv26c__mid_tuned__obs01")
FRONTS = ("full", "no_feedback")
BACKENDS = ("analytic_trf", "powell")
MARGINS = (0.0, .05, .10)
EPS = 1e-8


def fit_fine(directory):
    box = p.make_box(p.SpectralBox, FINE)
    source = np.load(DATA / "cavity_inputs.npz")
    contracts = json.loads((DATA / "cavity_contract.json").read_text())["records"]
    by_id = {key: i for i, key in enumerate(source["ids"])}
    result = {}
    for oid in CASES:
        index = by_id[oid]
        contract = contracts[index]
        assert contract["observation_id"] == oid
        begin = (perf_counter(), process_time())
        model = p.assemble(box, LAYOUTS[contract["layout"]])
        setup = dict(model.diagnostics, wall_s=perf_counter()-begin[0],
                     cpu_s=process_time()-begin[1], background_fft_G_rhs=6)
        arm_records = {}
        for arm in FRONTS:
            mask = source["fit_mask"]
            row, _ = optimize_case(model, contract, source["empty_z"][index],
                                   source["wave_observed"][index][mask], mask, arm, "analytic_trf")
            arm_records[arm] = row
            print(oid, FINE, arm, row["theta"], row["training_noise_rms"], row["wall_s"],
                  flush=True)
        result[oid] = dict(setup=setup, fronts=arm_records)
    write_json(directory / "sealed_mesh_intervention_fit.json", dict(fit_ppw=FINE, records=result))


def score_state(model, theta, bg, ref, clean, sigma, masks, counts):
    wave, closure, _ = direct_state(model, params_to_chi(theta), bg, ref, counts)
    return wave, closure, held_metrics(wave, clean, sigma, masks)


def error_terms(candidate, oracle, clean, mask):
    numerical = oracle[mask] - clean[mask]
    material = candidate[mask] - oracle[mask]
    ref_scale = la.norm(clean[mask])**2
    return {
        "oracle_error_squared": float(la.norm(numerical)**2 / ref_scale),
        "material_wave_shift_squared": float(la.norm(material)**2 / ref_scale),
        "twice_cross_term": float(2 * np.vdot(numerical, material).real / ref_scale),
        "candidate_error_squared": float(la.norm(numerical + material)**2 / ref_scale),
    }


def score(directory):
    base_scored = json.loads((directory / "results_vector3d.json").read_text())
    base_fitted = json.loads((directory / "sealed_fit.json").read_text())
    fine_fitted = json.loads((directory / "sealed_mesh_intervention_fit.json").read_text())
    source = np.load(DATA / "cavity_inputs.npz")
    data = np.load(DATA / "cavity_scoring.npz")
    assert np.array_equal(source["ids"], data["ids"])
    base_cases = {r["contract"]["observation_id"]: r for r in base_scored["records"]}
    base_fit = {r["contract"]["observation_id"]: r for r in base_fitted["records"]}
    coarse = base_fitted["ppw"]
    masks = dict(fit=source["fit_mask"], held=source["holdout_mask"],
                 held_both=source["double_holdout_mask"])
    boxes = {ppw: p.make_box(p.SpectralBox, ppw) for ppw in (coarse, FINE)}
    grids, gates, waves = {}, {}, {}
    wall, cpu = perf_counter(), process_time()
    for tag, layout in LAYOUTS.items():
        model = p.assemble(boxes[coarse], layout)
        active_cases = [oid for oid, r in base_cases.items() if r["contract"]["layout"] == tag]
        if any(oid in CASES for oid in active_cases):
            fine_model = p.assemble(boxes[FINE], layout)
        for oid in active_cases:
            base_row = base_cases[oid]
            idx = int(np.flatnonzero(source["ids"] == oid)[0])
            contract = base_row["contract"]
            ref, sigma = (contract[key] for key in ("reference_impedance", "sigma_complex"))
            bg, clean = source["empty_z"][idx], data["wave"][idx]
            true_theta = base_row["truth_theta"]
            truth = params_to_chi(true_theta)
            reference = base_row["arms"]["full__analytic_trf"]
            rmat = reference["material_relative_l2"]
            rwave = reference["exact_loaded_waves"]["held"]["relative_l2"]
            replay = {}
            for backend in BACKENDS:
                trace = base_fit[oid]["arms"][f"full__{backend}"]["trace"]
                counts = Counter()
                candidates = []
                for index, event in enumerate(trace):
                    if not event["best_so_far"]:
                        continue
                    _, closure, wave_score = score_state(model, event["theta"], bg, ref, clean,
                                                         sigma, masks, counts)
                    err = relative(params_to_chi(event["theta"]) - truth, truth)
                    candidates.append(dict(index=index, cost=event["cost"], wall_s=event["wall_s"],
                                           cpu_s=event["cpu_s"], training_noise_rms=event["training_noise_rms"],
                                           material_relative_l2=err,
                                           exact_held_relative_l2=wave_score["held"]["relative_l2"],
                                           physical_residual=closure))
                hit = {}
                for margin in MARGINS:
                    threshold = {"material": (1 + margin) * rmat + EPS,
                                 "held": (1 + margin) * rwave + EPS}
                    hit[str(margin)] = next((c for c in candidates
                                            if c["material_relative_l2"] <= threshold["material"]
                                            and c["exact_held_relative_l2"] <= threshold["held"]), None)
                replay[backend] = dict(first_hits=hit, scored_incumbents=candidates,
                                       offline_audit_cost=dict(counts))
            gates[oid] = dict(reference_endpoint="full__analytic_trf, 24 PPW",
                              reference_material_relative_l2=rmat, reference_held_relative_l2=rwave,
                              backends=replay)
            if oid not in CASES:
                continue
            coarse_fit = {name: base_fit[oid]["arms"][f"{name}__analytic_trf"] for name in FRONTS}
            fine_fit = fine_fitted["records"][oid]["fronts"]
            grids[oid] = dict(truth_theta=true_theta, coarse_ppw=coarse, fine_ppw=FINE,
                              fine_setup=fine_fitted["records"][oid]["setup"], comparison={})
            row = grids[oid]["comparison"]
            counts = Counter()
            waves[f"{oid}__clean_reference"] = clean
            for render_ppw, renderer in ((coarse, model), (FINE, fine_model)):
                oracle, oracle_closure, oracle_metrics = score_state(
                    renderer, true_theta, bg, ref, clean, sigma, masks, counts,
                )
                waves[f"{oid}__oracle_{render_ppw}ppw"] = oracle
                row[str(render_ppw)] = dict(oracle_metrics=oracle_metrics,
                                            oracle_closure=oracle_closure, estimates={})
                for fit_ppw, fitting in ((coarse, coarse_fit), (FINE, fine_fit)):
                    estimates = {}
                    for front, result in fitting.items():
                        x = result["theta"]
                        wave, closure, wave_score = score_state(renderer, x, bg, ref, clean,
                                                                sigma, masks, counts)
                        waves[f"{oid}__fit{fit_ppw}__render{render_ppw}__{front}"] = wave
                        estimates[front] = dict(
                            theta=x, training_noise_rms=result["training_noise_rms"],
                            material_relative_l2=relative(params_to_chi(x) - truth, truth),
                            native_fit_cost=result["cost"], native_fit_wall_s=result["wall_s"],
                            exact_loaded=wave_score, closure=closure,
                            held_squared_error_components=error_terms(wave, oracle, clean, masks["held"]),
                        )
                    row[str(render_ppw)]["estimates"][str(fit_ppw)] = estimates
            grids[oid]["audit_cost"] = dict(counts)
    write_json(directory / "mesh_intervention_and_backend_gates.json", dict(
        mesh_cases=grids, gate_cases=gates, joint_gate_margins=MARGINS, gate_absolute_slack=EPS,
        gate_policy="At each paid training incumbent, score with the original full 24 PPW voltage state against the archived clean, held-out 40 PPW Yee waves. The gate never changes the online search.",
        elapsed_s=perf_counter()-wall, cpu_s=process_time()-cpu,
    ))
    np.savez_compressed(directory / "mesh_intervention_waves.npz", **waves)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "fit":
        fit_fine(args.out)
    else:
        score(args.out)
