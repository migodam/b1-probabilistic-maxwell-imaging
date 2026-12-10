"""Acquire frozen V7 arms, run the V6.1 DBIM, and only then score sealed arrays."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import re
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V61 = HERE.parent / "port_maxwell_highq_parasitic_20261209"
V61_ART = ROOT / ".artifacts" / V61.name
ART = ROOT / ".artifacts" / HERE.name / "inverse"
EVIDENCE = HERE / "evidence"
FROZEN = EVIDENCE / "selected_candidates.json"
sys.path.append(str(V61))

# The archived entry point sets BLAS limits before importing numerical modules.
import window as v61

import numpy as np
from threadpoolctl import threadpool_limits

from acquire import rms, save_npz
from evaluate import MATERIAL_THRESHOLD
from network import cable, load, upper, z_to_s
import score_window as scorer


K = 20
RON = 2.0
LOSS = 1.0
FINE_GRID = 12
COARSE_GRID = 6
ACTIVE = v61.ACTIVE[4]
PHASE_SEED = v61.spec.SEED + 721001
CASES = ((70, 0), (80, 0), (75, 0), (75, 1), (75, -1), (75, 2), (75, -2))
FIT_POLICY = {
    "inverse_entry": "V6.1 window.initialize / window.fit_one(method=native)",
    "coarse_grid": COARSE_GRID,
    "fine_grid": FINE_GRID,
    "material_evaluations": v61.MAX_MATERIAL_EVALUATIONS,
    "solver_limit_seconds": v61.MAX_SECONDS,
    "threads_per_fit": 1,
    "x0": 0.12,
    "bounds": [0.0, 4.0],
    "ridge_sigma": 0.75,
    "neighbor_difference_sigma": 0.55,
}


def label(snr, phase):
    text = f"m{-phase}" if phase < 0 else f"p{phase}"
    return f"p4_k20_s{snr}_r2_l1_phase_{text}"


def selection(run, source, create=False):
    frozen = run / "selection_frozen.json"
    if create:
        document = v61.read_json(source)
        validate_selection(document)
        run.mkdir(parents=True, exist_ok=True)
        if frozen.exists() and v61.read_json(frozen) != document:
            raise ValueError(f"Frozen selection changed in {run}")
        if not frozen.exists():
            v61.write_json(frozen, document)
    document = v61.read_json(frozen)
    return document, validate_selection(document)


def validate_selection(document):
    if document.get("selection_version") != "closed_coverage_pre_target":
        raise ValueError("Expected the finalized empty-only selection with the closed coverage rule")
    baselines, candidates = document["baselines"], document["candidates"]
    if len(baselines) != 2 or not 1 <= len(candidates) <= 2:
        raise ValueError("Freeze two controls and one or two candidates before acquisition")
    designs = [*baselines, *candidates]
    if len({design["id"] for design in designs}) != len(designs):
        raise ValueError("Frozen design IDs must be unique")
    codebook = np.asarray(designs[0]["codes"])
    if codebook.shape != (K, 8) or np.any(~np.isin(codebook, [0, 1, 2])):
        raise ValueError("V7 requires twenty three-state codes for eight passive ports")
    for design in designs:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", design["id"]):
            raise ValueError(f"Invalid design ID {design['id']!r}")
        np.testing.assert_array_equal(design["active"], ACTIVE)
        np.testing.assert_array_equal(design["codes"], codebook)
        loads = design["load"]
        if loads["ron_ohm"] != RON or loads["one_way_loss_db"] != LOSS:
            raise ValueError("Frozen design changes the common switch hardware budget")
        reactance = np.asarray(loads["state_series_reactance_ohm_at_3ghz"])
        gamma = np.asarray(design["gamma_3ghz_real"]) + 1j * np.asarray(design["gamma_3ghz_imag"])
        if reactance.shape != (3,) or not np.all(np.isfinite(reactance)):
            raise ValueError("Frozen design must identify three finite physical state reactances")
        if gamma.shape != codebook.shape or not np.all(np.abs(gamma) < 1.0):
            raise ValueError("Frozen design must identify a strictly passive nominal reflection for every code")
    return designs


def shared_parent_inputs():
    directory = v61.PARENT / "evidence"
    public_keys = ("objects", "axes", "p4_code", "p4_k60_raw", "p4_code_blank", "p4_k60_blank", "z_empty_fine")
    sealed_keys = ("names", "truth", "truth_fine", "fine_axes", "p4_tolerance", "p4_cable", "p4_k60_before_noise",
                   "h1_clean", "h1_raw", "h2_clean", "h2_raw", "h2_gamma", "h2_code")
    with np.load(directory / "legal_3d.npz", allow_pickle=False) as public:
        legal = {key: public[key] for key in public_keys}
    with np.load(directory / "sealed_3d.npz", allow_pickle=False) as offline:
        sealed = {key: offline[key] for key in sealed_keys}
    if len(legal["objects"]) != 6:
        raise ValueError("Expected the six V6.1 parent specimens")
    calibrator = v61.spec.time_budget(4, 60, 65)
    thermal = (legal["p4_k60_raw"][:, :K] - sealed["p4_k60_before_noise"][:, :K]) / calibrator["thermal_sigma"]
    s_empty = z_to_s(legal["z_empty_fine"])[0]
    blank_before_noise = np.stack([
        cable(load(s_empty, ACTIVE, v61.spec.loads(legal["p4_code_blank"], tolerance=tolerance))[0], tracking)
        for tolerance, tracking in zip(sealed["p4_tolerance"], sealed["p4_cable"])
    ])
    blank_thermal = (legal["p4_k60_blank"] - blank_before_noise) / calibrator["blank_sigma"]
    holdout_noise = {tag: sealed[f"{tag}_raw"] - sealed[f"{tag}_clean"] for tag in ("h1", "h2")}
    rng = np.random.default_rng(PHASE_SEED)
    signs = rng.choice((-1, 1), size=(len(legal["objects"]), 8, 3))
    return legal, sealed, thermal, blank_thermal, holdout_noise, signs


def aperture_inputs(design, public, past):
    """Reuse matching saved clean Maxwell matrices; compute new cavity matrices."""
    from geometry import Geometry, selection_parameters

    settings = Geometry(**selection_parameters(design["geometry"]))
    for name in ("near_ref12", "closed_modal"):
        archive = V61_ART / name
        if not (archive / "contract.json").is_file():
            continue
        metadata = v61.read_json(archive / "contract.json")
        source_geometry = Geometry(**selection_parameters(metadata["geometry_config"]))
        if (replace(source_geometry, name=settings.name) == settings and metadata["coarse_n"] == COARSE_GRID
                and metadata["fine_n"] == FINE_GRID and metadata["observations"] == public["objects"].tolist()):
            with np.load(archive / "legal.npz", allow_pickle=False) as legal:
                spectra = {key: legal[key] for key in (
                    "axes", "z_empty_coarse", "z_empty_fine", "z_dev_coarse", "z_dev_fine")}
            with np.load(archive / "sealed.npz", allow_pickle=False) as sealed:
                spectra.update({key: sealed[key] for key in (
                    "truth", "truth_fine", "fine_axes", "z_train_clean", "z_h1_empty", "z_h2_empty",
                    "z_h1_clean", "z_h2_clean", "h1_obs_indices")})
            np.testing.assert_array_equal(spectra["truth"], past["truth"])
            spectra["forward_source"] = np.array(str(archive.relative_to(ROOT)))
            return spectra

    from v7_scan import load_variant

    inputs = {}
    setups, forwards = {}, {}
    jobs = (("coarse", COARSE_GRID, 1.0, False), ("fine", FINE_GRID, 1.0, False),
            ("h1", FINE_GRID, 1.0, True), ("h2", FINE_GRID, v61.spec.H2_FREQUENCY, False))
    for key, grid, frequency, holdout in jobs:
        model = load_variant(design, grid=grid, frequency=frequency, holdout=holdout)
        setups[key] = model.setup_seconds
        if key in ("coarse", "fine"):
            truth_key = "truth" if key == "coarse" else "truth_fine"
            truth = v61.anchor_material(model, {**past, "axes": public["axes"]}, truth_key)
            inputs[truth_key] = truth
            if key == "coarse":
                inputs["axes"] = np.stack(model.axes)
                np.testing.assert_array_equal(truth, past["truth"])
            else:
                inputs["fine_axes"] = np.stack(model.axes)
        else:
            np.testing.assert_array_equal(np.stack(model.axes), inputs["fine_axes"])
            truth = inputs["truth_fine"]
        started = perf_counter()
        z_empty = model.forward(np.zeros(model.shape))[0]
        if key in ("coarse", "fine"):
            inputs[f"z_empty_{key}"] = z_empty
            inputs[f"z_dev_{key}"] = model.forward(v61.spec.material(model, -1))[0]
        if key != "coarse":
            result = np.stack([model.forward(x)[0] for x in truth])
            if key == "fine":
                inputs["z_train_clean"] = result
            else:
                inputs[f"z_{key}_empty"] = z_empty
                inputs[f"z_{key}_clean"] = result
        forwards[key] = perf_counter() - started
        print(f"  {design['id']} {key}: setup {setups[key]:.2f}s, forward {forwards[key]:.2f}s", flush=True)
        del model
    inputs["h1_obs_indices"] = np.stack(np.broadcast_arrays(np.array([12, 13])[:, None], ACTIVE))
    inputs["forward_source"] = np.array("V6.1 full-wave Maxwell replay on 6³/12³")
    inputs["forward_timing"] = np.array(json.dumps({"setup_seconds": setups, "forward_seconds": forwards}))
    return inputs


def min_power_margin(scattering):
    port_count = scattering.shape[-1]
    defect = np.eye(port_count) - scattering.conj().swapaxes(-1, -2) @ scattering
    return float(np.min(np.linalg.eigvalsh(defect)[..., 0]))


def max_reciprocity_error(scattering):
    transpose = scattering.swapaxes(-1, -2)
    return float(np.max(np.linalg.norm(scattering - transpose, axis=(-1, -2)) /
                        np.maximum(np.linalg.norm(scattering, axis=(-1, -2)), 1e-30)))


def prepare_arm(run, design, shared, spectra):
    from v7_scan import switch_gamma

    started = perf_counter()
    public, past, thermal, blank_thermal, holdout_noise, signs = shared
    arm = run / design["id"]
    arm.mkdir(exist_ok=True)
    codes = np.asarray(design["codes"])
    blank_codes = public["p4_code_blank"]
    np.testing.assert_array_equal(codes, public["p4_code"][:K])
    reactance = design["load"]["state_series_reactance_ohm_at_3ghz"]
    gamma = switch_gamma(codes, state_series_reactance_ohm_at_3ghz=reactance)
    np.testing.assert_allclose(gamma, np.asarray(design["gamma_3ghz_real"]) +
                               1j * np.asarray(design["gamma_3ghz_imag"]), rtol=1e-12, atol=1e-13)
    if not any(reactance):
        np.testing.assert_allclose(gamma, v61.hardware_loads(codes, ron=RON, loss=LOSS), rtol=1e-13, atol=1e-14)
    gamma_true = np.stack([switch_gamma(codes, state_series_reactance_ohm_at_3ghz=reactance, tolerance=tolerance)
                           for tolerance in past["p4_tolerance"]])
    blank_gamma = switch_gamma(blank_codes, state_series_reactance_ohm_at_3ghz=reactance)
    blank_true = np.stack([switch_gamma(blank_codes, state_series_reactance_ohm_at_3ghz=reactance,
                                        tolerance=tolerance) for tolerance in past["p4_tolerance"]])
    if not any(reactance):
        np.testing.assert_allclose(gamma_true, np.stack([
            v61.hardware_loads(codes, ron=RON, loss=LOSS, tolerance=tolerance)
            for tolerance in past["p4_tolerance"]]), rtol=1e-13, atol=1e-14)
    true_s = z_to_s(spectra["z_train_clean"])[0]
    blank_s = z_to_s(spectra["z_empty_fine"])[0]
    s_dev = z_to_s(spectra["z_dev_fine"])[0]
    offset = spectra["z_empty_fine"] - spectra["z_empty_coarse"]
    coarse_dev = z_to_s(spectra["z_dev_coarse"] + offset)[0]
    model_sigma = v61.model_floor(s_dev, coarse_dev, ACTIVE, gamma)
    h1_idx = tuple(spectra["h1_obs_indices"])
    h1_s, h2_s = (z_to_s(np.concatenate((spectra[f"z_{key}_empty"][None], spectra[f"z_{key}_clean"])))[0]
                  for key in ("h1", "h2"))
    h1 = h1_s[:, h1_idx[0], h1_idx[1]]
    h2 = np.stack([load(s, ACTIVE, past["h2_gamma"])[0] for s in h2_s])
    wave_blocks = {"train_fine_bare": np.concatenate((blank_s[None], true_s)),
                   "h1_fine_bare": h1_s, "h2_fine_bare": h2_s, "h2_fine_loaded": h2}
    margins = {key: min_power_margin(waves) for key, waves in wave_blocks.items()}
    reciprocity = {key: max_reciprocity_error(waves) for key, waves in wave_blocks.items()}
    legal = {key: spectra[key] for key in ("axes", "z_empty_coarse", "z_empty_fine")}
    legal["objects"] = public["objects"]
    legal["p4_active"], legal["p4_code"] = ACTIVE, codes
    legal["p4_code_blank"] = blank_codes
    sealed = {key: spectra[key] for key in ("truth", "truth_fine", "fine_axes", "z_h1_empty", "z_h2_empty",
                                            "h1_obs_indices")}
    sealed.update(names=past["names"], h2_gamma=past["h2_gamma"], h2_code=past["h2_code"],
                  h2_active=ACTIVE, phase_signs=signs)
    for key, waves in (("h1", h1), ("h2", h2)):
        sealed[f"{key}_empty"] = waves[0]
        sealed[f"{key}_clean"] = waves[1:]
        sealed[f"{key}_raw"] = waves[1:] + holdout_noise[key]
    by_cell, loaded_margin, blank_margin, loaded_reciprocity, phase_rms = {}, {}, {}, {}, {}
    port = np.arange(codes.shape[1])[None, :]
    for snr, phase in CASES:
        cell = label(snr, phase)
        # The pattern is fixed per physical port and switch state over every code in one session.
        residual_phase = phase * signs[:, port, codes]
        true_loads = gamma_true * np.exp(1j * np.deg2rad(residual_phase))
        true_blanks = blank_true * np.exp(1j * np.deg2rad(phase * signs[:, port, blank_codes]))
        if max(np.max(np.abs(true_loads)), np.max(np.abs(true_blanks))) >= 1.0:
            raise ArithmeticError(f"Nonpassive true switch terminations in {design['id']}/{cell}")
        clean = np.stack([load(s, ACTIVE, g)[0] for s, g in zip(true_s, true_loads)])
        blank_clean = np.stack([load(blank_s, ACTIVE, g)[0] for g in true_blanks])
        timing = v61.spec.time_budget(4, K, snr)
        legal[f"{cell}_raw"] = clean + timing["thermal_sigma"] * thermal
        legal[f"{cell}_gamma"] = gamma
        legal[f"{cell}_blank"] = blank_clean + timing["blank_sigma"] * blank_thermal
        legal[f"{cell}_gamma_blank"] = blank_gamma
        sealed[f"{cell}_gamma"] = true_loads
        sealed[f"{cell}_wave_clean"] = clean
        nominal = np.stack([load(s, ACTIVE, gamma)[0] for s in true_s])
        phase_rms[cell] = [rms(a - b) for a, b in zip(clean, nominal)]
        loaded_margin[cell] = min_power_margin(clean)
        blank_margin[cell] = min_power_margin(blank_clean)
        loaded_reciprocity[cell] = max_reciprocity_error(clean)
        by_cell[cell] = dict(timing, method="switch", snr=snr, na=4, k=K, ron=RON, loss=LOSS,
                             phase_deg=phase, model_sigma=model_sigma)
    minimum_margin = min(*margins.values(), *loaded_margin.values(), *blank_margin.values())
    margins["train_fine_loaded_by_cell"] = loaded_margin
    margins["blank_fine_loaded_by_cell"] = blank_margin
    reciprocity["train_fine_loaded_by_cell"] = loaded_reciprocity
    if minimum_margin <= -1e-10:
        raise ArithmeticError(f"Full-wave passivity audit failed in {design['id']}: {margins}")
    save_npz(arm / "legal.npz", legal)
    save_npz(arm / "sealed.npz", sealed)
    contract = {
        "geometry": design["id"], "geometry_config": design["geometry"], "design": design,
        "coarse_n": COARSE_GRID, "fine_n": FINE_GRID, "conditions": by_cell,
        "observations": public["objects"].tolist(), "fit_policy": FIT_POLICY,
        "source_of_forward": spectra["forward_source"].item(),
        "phase_seed": PHASE_SEED,
        "phase_law": "fixed independent +/- signs per object, passive port and physical state; signed paired amplitude",
        "thermal_parent": "V6.1 parent archived p4_k60 first 20 unit thermal directions; shared across arms/cells",
        "h2_loads": "eight frozen V6.1 validation codes, common archived bank, independent from fitting",
        "blank_reference": "six captured and charged blank codes; V6.1 regime I fits with the empty impedance calibration",
    }
    record = {"power_margins": margins, "relative_reciprocity_error": reciprocity, "load_mismatch_rms": phase_rms,
              "acquisition_seconds": perf_counter() - started}
    if "forward_timing" in spectra:
        record["forward_timing"] = json.loads(spectra["forward_timing"].item())
    v61.write_json(arm / "acquisition.json", record)
    v61.write_json(arm / "contract.json", contract)
    print(f"Acquired {design['id']}: {contract['source_of_forward']}; model σ={model_sigma:.4g}", flush=True)


def acquire(run, designs):
    shared = shared_parent_inputs()
    cache = run / "forward"
    cache.mkdir(exist_ok=True)
    geometries = []
    for design in designs:
        geometry = {key: value for key, value in design["geometry"].items() if key != "name"}
        if geometry not in geometries:
            geometries.append(geometry)
        cache_path = cache / f"geometry_{geometries.index(geometry)}.npz"
        if (run / design["id"] / "contract.json").exists():
            continue
        spectra = v61.read_npz(cache_path) if cache_path.exists() else aperture_inputs(design, *shared[:2])
        if not cache_path.exists():
            save_npz(cache_path, spectra)
        prepare_arm(run, design, shared, spectra)


def arm_jobs(run, design):
    arm = run / design["id"]
    contract = v61.read_json(arm / "contract.json")
    if contract["fit_policy"] != FIT_POLICY or contract["design"] != design:
        raise ValueError(f"Frozen contract differs for {arm}")
    return arm, [(label(snr, phase), "native", index) for snr, phase in CASES
                 for index in range(len(contract["observations"]))]


def fit(run, designs, workers):
    for design in designs:
        arm, schedule = arm_jobs(run, design)
        (arm / "fits").mkdir(exist_ok=True)
        missing = [job for job in schedule if not v61.checkpoint(arm, *job).exists()]
        if not missing:
            continue
        start = perf_counter()
        with ProcessPoolExecutor(max_workers=workers, initializer=v61.initialize,
                                 initargs=(arm, FIT_POLICY["material_evaluations"], 48)) as pool:
            pending = {pool.submit(v61.fit_one, job): job for job in missing}
            for done, future in enumerate(as_completed(pending), 1):
                stop, seconds = future.result()
                if done % 6 == 0 or done == len(missing):
                    print(f"Fit {design['id']} {done}/{len(missing)} in {perf_counter() - start:.1f}s: "
                          f"{pending[future][0]} {seconds:.2f}s ({stop})", flush=True)


def add_metrics(arm, job, row, x, truth, holdout, sealed):
    receipt = json.loads(v61.read_npz(v61.checkpoint(arm, *job))["receipt"].item())
    row["fit_wall_seconds"] = receipt["actual_seconds"]
    row["shared_setup_seconds"] = receipt["shared_setup_seconds"]
    row["included_endpoint_seconds"] = receipt.get("prefix_time", receipt["solver_seconds"])
    row["fit_prefix_fallback"] = receipt["prefix_fallback"]
    row["fit_success"] = receipt["success"]
    row["train_fit_component_sigma"] = receipt["combined_component_sigma"]
    row["train_rms_over_thermal"] = row["train_rms"] / row["train_thermal_sigma_complex"]
    mask = truth >= MATERIAL_THRESHOLD
    row["inside_bias"] = float(np.mean(x[mask] - truth[mask]))
    row["inside_rms_error"] = rms(x[mask] - truth[mask])
    row["bg_rms_error"] = rms(x[~mask] - truth[~mask])
    centered = scorer.centered_modulation
    index = job[-1]
    signal = rms(upper(centered(sealed["h2_clean"][index] - sealed["h2_empty"])))
    row["h2_centered_contrast_rms"] = signal
    row["h2_noisy_modulated_rel_l2"] = rms(upper(centered(holdout - sealed["h2_raw"][index]))) / max(signal, 1e-30)


def score(run, designs, evidence):
    scheduled = [arm_jobs(run, design) for design in designs]
    missing = [v61.checkpoint(arm, *job) for arm, jobs in scheduled for job in jobs
               if not v61.checkpoint(arm, *job).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} fits missing; scoring archive remains unopened. First: {missing[0]}")
    seal = run / "fit_seal.json"
    manifest = {"fit_policy": FIT_POLICY, "checkpoints": [
        str(v61.checkpoint(arm, *job).relative_to(run)) for arm, jobs in scheduled for job in jobs]}
    if seal.exists() and v61.read_json(seal) != manifest:
        raise ValueError("Saved fit seal differs from the requested checkpoints")
    if not seal.exists():
        v61.write_json(seal, manifest)
    evidence.mkdir(parents=True, exist_ok=True)
    all_rows, predictions, h1_predictions, h2_predictions, raw_holdouts = [], [], [], [], []
    axes, truth, objects = None, None, None
    for design, (arm, jobs) in zip(designs, scheduled):
        scorer.initialize_score(arm)
        _, contract, legal, sealed, _, _ = scorer.SCORE_STATE
        if truth is None:
            axes, truth, objects = legal["axes"], sealed["truth"], legal["objects"]
        else:
            np.testing.assert_array_equal(axes, legal["axes"])
            np.testing.assert_array_equal(truth, sealed["truth"])
            np.testing.assert_array_equal(objects, legal["objects"])
        x_arm, h1_arm, h2_arm = [], [], []
        for job in jobs:
            row, arrays = scorer.score_job(job)
            condition, method, index = job
            key = f"{condition}__{method}__{index:02}"
            x, h1, h2 = (arrays[f"{key}_{name}"] for name in ("x", "h1", "h2"))
            cell = contract["conditions"][condition]
            row = {"design_id": design["id"], "snr_db": cell["snr"], "phase_deg": cell["phase_deg"],
                   "dwell_per_source_code_seconds": cell["dwell_s"],
                   "acquisition_budget_seconds": cell["time_s"], "nb": len(design["codes"][0]), **row}
            add_metrics(arm, job, row, x, truth[index], h2, sealed)
            all_rows.append(row)
            x_arm.append(x)
            h1_arm.append(h1)
            h2_arm.append(h2)
        predictions.append(np.stack(x_arm).reshape(len(CASES), len(objects), *truth.shape[1:]))
        h1_predictions.append(np.stack(h1_arm).reshape(len(CASES), *sealed["h1_clean"].shape))
        h2_predictions.append(np.stack(h2_arm).reshape(len(CASES), *sealed["h2_clean"].shape))
        raw_holdouts.append({key: sealed[key] for key in (
            "h1_clean", "h1_raw", "h1_empty", "h2_clean", "h2_raw", "h2_empty")})
        print(f"Scored {design['id']}: {len(jobs)} complete paired endpoints", flush=True)
    main = [row for row in all_rows if row["snr_db"] in (70, 80)]
    phase_rows = [row for row in all_rows if row["snr_db"] == 75]
    phase_zero = {(row["design_id"], row["object"]): row for row in phase_rows if row["phase_deg"] == 0}
    for row in phase_rows:
        base = phase_zero[row["design_id"], row["object"]]
        for metric in ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "h1_clean_rms_over_sigma",
                       "h2_clean_rms_over_sigma", "h1_clean_norm", "h2_modulated_rel_l2",
                       "h1_noisy_rms_over_sigma", "h2_noisy_rms_over_sigma", "h1_noisy_norm",
                       "h2_noisy_modulated_rel_l2"):
            row[f"delta_{metric}_vs_phase_zero"] = row[metric] - base[metric]
    scorer.save_csv(evidence / "optimal_cavity_3d_scores.csv", main)
    scorer.save_csv(evidence / "phase_robustness_comparison.csv", phase_rows)
    save_npz(evidence / "reconstruction_maps.npz", {
        "design_ids": np.array([design["id"] for design in designs]),
        "snr_db": np.array([snr for snr, _ in CASES]), "phase_deg": np.array([phase for _, phase in CASES]),
        "objects": objects, "axes": axes, "truth": truth, "x": np.stack(predictions),
        "h1_prediction": np.stack(h1_predictions), "h2_prediction": np.stack(h2_predictions),
        **{key: np.stack([payload[key] for payload in raw_holdouts]) for key in raw_holdouts[0]},
    })
    v61.write_json(evidence / "inverse_execution.json", {
        "fit_policy": FIT_POLICY, "completed_fits": len(all_rows), "main_rows": len(main),
        "phase_rows": len(phase_rows), "phase_seed": PHASE_SEED,
        "observations": objects.tolist(), "codes": designs[0]["codes"],
        "scoring_started_after_all_fit_checkpoints": True,
        "holdout_sigma_per_complex_wave": float(np.sqrt(2) * v61.spec.HOLDOUT_SIGMA),
        "arms": [{"contract": v61.read_json(arm / "contract.json"),
                  "acquisition": v61.read_json(arm / "acquisition.json")} for arm, _ in scheduled],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "acquire", "fit", "score"))
    parser.add_argument("--selection", type=Path, default=FROZEN)
    parser.add_argument("--work", type=Path, default=ART)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    _, designs = selection(args.work, args.selection, create=args.stage in ("all", "acquire"))
    with threadpool_limits(limits=1):
        if args.stage in ("all", "acquire"):
            acquire(args.work, designs)
        if args.stage in ("all", "fit"):
            fit(args.work, designs, args.workers)
        if args.stage in ("all", "score"):
            score(args.work, designs, args.evidence)


if __name__ == "__main__":
    main()
