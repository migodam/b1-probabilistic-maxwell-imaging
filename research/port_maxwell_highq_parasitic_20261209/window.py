"""Freeze paired 12-second 3D wave packets and fit their legal observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
ART = ROOT / ".artifacts" / HERE.name
sys.path.append(str(PARENT))

from acquire import rms, save_npz
import design as spec
from fit import EmptyCalibratedModel
from forward import build as weak_build
from inverse import material_vna, native, virtual_vna
from network import cable, load, z_to_s

SNRS = (65, 70, 75, 80, 85)
RESISTANCES = (2., 3.5)
LOSSES = (0., 1., 1.5)
CODES = (10, 15, 20)
METHODS = ("native", "virtual")
MAX_SECONDS = 12.
MAX_MATERIAL_EVALUATIONS = 45
ACTIVE = {n: np.array(ports) for n, ports in spec.ACTIVE["3d"].items()}


def hardware_loads(codes, *, ron, loss, tolerance=None):
    """A matched feed with one-way insertion loss L traversed before and after reflection."""
    return spec.loads(codes, ron=ron, loss=2 * loss, tolerance=tolerance)


def read_npz(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def condition_id(na, k, snr, ron, loss):
    return f"p{na}_k{k}_s{snr}_r{ron:g}_l{loss:g}"


def cases(profile):
    if profile == "window":
        cells = itertools.product((2, 4), CODES, SNRS, RESISTANCES, LOSSES)
    elif profile == "comparison":
        cells = itertools.product((2, 4), CODES, (70, 75, 80, 85), (2.,), (1.,))
    elif profile == "point":
        cells = itertools.product((4,), CODES, (75, 80), (2.,), (1.,))
    else:
        raise ValueError(profile)
    for na, k, snr, ron, loss in cells:
        yield condition_id(na, k, snr, ron, loss), na, k, snr, ron, loss


def make_model(name, frequency=1., fine=False, holdout=False, geometry_config=None):
    if name == "weak":
        return weak_build("3d", frequency, fine=fine, holdout=holdout)
    from geometry import Geometry, build, selection_parameters
    geometry = Geometry(**selection_parameters(geometry_config)) if isinstance(geometry_config, dict) else geometry_config
    return build(frequency, fine=fine, holdout=holdout, geometry=geometry)


def matrix_audit(z):
    scattering, _ = z_to_s(z)
    psd = np.eye(len(z)) - scattering.conj().T @ scattering
    return {
        "minimum_wave_passivity": float(np.linalg.eigvalsh(psd)[0]),
        "minimum_resistance": float(np.linalg.eigvalsh((z + z.conj().T) / 2)[0]),
        "reciprocity_relative": float(np.linalg.norm(z - z.T) / max(np.linalg.norm(z), 1e-30)),
    }


def anchor_material(model, old, key):
    if model.shape == old[key][0].shape:
        old_axes = old["fine_axes"] if key == "truth_fine" else old["axes"]
        if np.allclose(np.stack(model.axes), old_axes, rtol=0., atol=1e-14):
            return old[key]
    return np.stack([spec.material(model, i) for i in range(len(old["truth"]))])


def matrices(model, materials):
    blank = np.zeros(model.shape)
    started = perf_counter()
    result, audits = [], []
    for x in [blank, spec.material(model, -1), *materials]:
        z, _ = model.forward(x, audit=True)
        result.append(z)
        audits.append({**model.last_audit, **matrix_audit(z)})
    return np.asarray(result), audits, perf_counter() - started


def archived_directions(public, sealed, replay=False):
    """Recover the exact stored parent thermal directions, including empty observations."""
    full = spec.time_budget(12, 1, 75, "full")["thermal_sigma"]
    result = {"full": (public["full_s75_raw"] - sealed["s_train_clean"][:, None]) / full}
    s_empty = z_to_s(public["z_empty_fine"])[0]
    for na, active in ACTIVE.items():
        prefix = f"p{na}"
        label = f"{prefix}_k60"
        timing = spec.time_budget(na, 60, 65)
        result[prefix] = (public[f"{label}_raw"] - sealed[f"{label}_before_noise"]) / timing["thermal_sigma"]
        nominal_code = public[f"{prefix}_code_blank"]
        before_noise = np.stack([
            cable(load(s_empty, active, spec.loads(nominal_code, tolerance=tolerance))[0], drift)
            for tolerance, drift in zip(sealed[f"{prefix}_tolerance"], sealed[f"{prefix}_cable"])
        ])
        result[f"{prefix}_blank"] = (public[f"{label}_blank"] - before_noise) / timing["blank_sigma"]
    result.update({key: sealed[f"{key}_raw"] - sealed[f"{key}_clean"] for key in ("h1", "h2")})
    if replay:
        rng = np.random.default_rng(spec.SEED + 410128)
        result["full"] = np.stack([spec.wave_noise(rng, 1, 12) for _ in sealed["names"]])
        for na in ACTIVE:
            result[f"p{na}"] = np.stack([spec.wave_noise(rng, 60, na) for _ in sealed["names"]])
            result[f"p{na}_blank"] = np.stack([
                spec.wave_noise(rng, spec.NB_BLANK, na) for _ in sealed["names"]
            ])
        result["h1"] = spec.HOLDOUT_SIGMA * spec.noise(rng, result["h1"].shape)
        result["h2"] = spec.HOLDOUT_SIGMA * spec.noise(rng, result["h2"].shape)
    return result


def model_floor(reference, estimate, active=None, gamma=None):
    if active is None:
        delta = reference - estimate
    else:
        delta = load(reference, active, gamma)[0] - load(estimate, active, gamma)[0]
    return rms(delta) / np.sqrt(2)


def acquire(directory, geometry_name, profile, config, replay=False, model_matched=False, single=None,
            reference_n=None):
    started = perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    archived_legal = read_npz(PARENT / "evidence" / "legal_3d.npz")
    archived_sealed = read_npz(PARENT / "evidence" / "sealed_3d.npz")
    old = {**archived_sealed, "axes": archived_legal["axes"]}
    noise = archived_directions(archived_legal, archived_sealed, replay)
    fine_mesh = reference_n if reference_n is not None else not model_matched
    constructors = {
        "coarse": (1., False, False), "fine": (1., fine_mesh, False),
        "h1": (1., fine_mesh, True), "h2": (spec.H2_FREQUENCY, fine_mesh, False),
    }
    geometry_models = {key: make_model(geometry_name, *values, geometry_config=config)
                       for key, values in constructors.items()}
    coarse, fine = geometry_models["coarse"], geometry_models["fine"]
    truth = anchor_material(coarse, old, "truth")
    ref_key = "truth" if model_matched else "truth_fine"
    true_ref = anchor_material(fine, old, ref_key)
    all_z, audits, compute = {}, {}, {}
    for key, model in geometry_models.items():
        all_z[key], audits[key], compute[key] = matrices(model, truth if key == "coarse" else true_ref)
    z_coarse, z_fine = all_z["coarse"], all_z["fine"]
    z_h1, z_h2 = all_z["h1"], all_z["h2"]
    if geometry_name == "weak" and not model_matched and reference_n is None:
        # Use the archived forward matrices themselves after verifying the current operator replay.
        for now, before in [(z_fine[2:], old["z_train_clean"]), (z_h1[2:], old["z_h1_clean"]),
                            (z_h2[2:], old["z_h2_clean"]), (z_coarse[2:], old["z_same_clean"])]:
            np.testing.assert_allclose(now, before, rtol=1e-10, atol=1e-12)
        z_fine[2:], z_h1[2:], z_h2[2:], z_coarse[2:] = (
            old["z_train_clean"], old["z_h1_clean"], old["z_h2_clean"], old["z_same_clean"])
    s_fine = z_to_s(z_fine)[0]
    corrected = z_to_s(z_coarse + z_fine[0] - z_coarse[0])[0]
    s_h1, s_h2 = z_to_s(z_h1)[0], z_to_s(z_h2)[0]
    a4 = ACTIVE[4]
    h1_idx = np.stack(np.broadcast_arrays(np.array([12, 13])[:, None], a4))
    h1 = s_h1[:, h1_idx[0], h1_idx[1]]
    gamma_h2 = old["h2_gamma"]
    h2 = np.stack([load(value, a4, gamma_h2)[0] for value in s_h2])
    legal = {
        "objects": archived_legal["objects"], "axes": np.stack(coarse.axes),
        "z_empty_coarse": z_coarse[0], "z_empty_fine": z_fine[0],
        "z_dev_coarse": z_coarse[1], "z_dev_fine": z_fine[1],
    }
    sealed = {
        "names": old["names"], "truth": truth, "truth_fine": true_ref, "fine_axes": np.stack(fine.axes),
        "z_train_clean": z_fine[2:], "s_train_clean": s_fine[2:], "z_same_clean": z_coarse[2:],
        "z_h1_empty": z_h1[0], "z_h2_empty": z_h2[0], "z_h1_clean": z_h1[2:], "z_h2_clean": z_h2[2:],
        "h1_clean": h1[2:], "h1_empty": h1[0], "h1_raw": h1[2:] + noise["h1"], "h1_obs_indices": h1_idx,
        "h2_clean": h2[2:], "h2_empty": h2[0], "h2_raw": h2[2:] + noise["h2"],
        "h2_active": a4, "h2_gamma": gamma_h2, "h2_code": old["h2_code"],
    }
    diagnostics = {
        "train_fine_vs_coarse_corrected_rms": [rms(ref - pred) for ref, pred in zip(s_fine[2:], corrected[2:])],
        "train_fine_vs_empty_rms": [rms(ref - s_fine[0]) for ref in s_fine[2:]],
        "h1_delta_rms": [rms(value - h1[0]) for value in h1[2:]],
        "h2_delta_rms": [rms(value - h2[0]) for value in h2[2:]],
    }
    conditions = {}
    selected = list(cases(profile)) if single is None else [(
        condition_id(4, single["k"], single["snr"], single["ron"], single["loss"]),
        4, single["k"], single["snr"], single["ron"], single["loss"])]
    for snr in sorted({row[3] for row in selected}):
        full = spec.time_budget(12, 1, snr, "full")
        label = f"full_s{snr}"
        legal[f"{label}_raw"] = s_fine[2:, None] + full["thermal_sigma"] * noise["full"]
        conditions[label] = dict(full, method="full", snr=snr, na=12, k=1,
                                 model_sigma=model_floor(s_fine[1], corrected[1]))
    for na, active in ACTIVE.items():
        prefix = f"p{na}"
        codes = archived_legal[f"{prefix}_code"]
        blank = archived_legal[f"{prefix}_code_blank"]
        legal.update({f"{prefix}_active": active, f"{prefix}_code": codes, f"{prefix}_code_blank": blank})
        tolerance = old[f"{prefix}_tolerance"]
        sealed[f"{prefix}_tolerance"] = tolerance
        gamma_static = np.zeros((1, 12 - na))
        for snr in sorted({row[3] for row in selected if row[1] == na}):
            label = f"static_p{na}_s{snr}"
            timing = spec.time_budget(na, 1, snr, "static")
            static = np.stack([load(s, active, gamma_static)[0] for s in s_fine[2:]])
            legal[f"{label}_raw"] = static + timing["thermal_sigma"] * noise[prefix][:, :1]
            legal[f"{label}_gamma"] = gamma_static
            conditions[label] = dict(timing, method="static", snr=snr, na=na, k=1,
                                     model_sigma=model_floor(s_fine[1], corrected[1], active, gamma_static))
        for label, cell_na, k, snr, ron, loss in selected:
            if cell_na != na:
                continue
            gamma = hardware_loads(codes[:k], ron=ron, loss=loss)
            gamma_blank = hardware_loads(blank, ron=ron, loss=loss)
            true_gamma = np.stack([hardware_loads(codes[:k], ron=ron, loss=loss, tolerance=t) for t in tolerance])
            true_b = np.stack([hardware_loads(blank, ron=ron, loss=loss, tolerance=t) for t in tolerance])
            truth_waves = np.stack([load(s, active, g)[0] for s, g in zip(s_fine[2:], true_gamma)])
            blank_waves = np.stack([load(s_fine[0], active, g)[0] for g in true_b])
            timing = spec.time_budget(na, k, snr)
            legal[f"{label}_raw"] = truth_waves + timing["thermal_sigma"] * noise[prefix][:, :k]
            legal[f"{label}_blank"] = blank_waves + timing["blank_sigma"] * noise[f"{prefix}_blank"]
            legal[f"{label}_gamma"] = gamma
            legal[f"{label}_gamma_blank"] = gamma_blank
            sealed[f"{label}_gamma"] = true_gamma
            sealed[f"{label}_wave_clean"] = truth_waves
            switch_bias = np.array([rms(w - load(s, active, gamma)[0]) for w, s in zip(truth_waves, s_fine[2:])])
            diagnostics[label] = {"switch_error_rms": switch_bias.tolist(),
                                  "actual_minimum_passivity": min(
                                      float(np.linalg.eigvalsh(np.eye(na) - w.conj().T @ w)[0])
                                      for example in truth_waves for w in example)}
            conditions[label] = dict(timing, method="switch", snr=snr, na=na, k=k, ron=ron, loss=loss,
                                     model_sigma=model_floor(s_fine[1], corrected[1], active, gamma),
                                     static=f"static_p{na}_s{snr}", full=f"full_s{snr}")
    save_npz(directory / "legal.npz", legal)
    save_npz(directory / "sealed.npz", sealed)
    contract = {"geometry": geometry_name, "geometry_config": config, "profile": profile,
                "replay": replay, "model_matched": model_matched, "discretization": coarse.discretization,
                "loss_convention": "one-way matched feedline S21 insertion dB; gamma attenuation 10^(-L/10)",
                "coarse_n": coarse.n, "fine_n": fine.n, "observations": legal["objects"].tolist(),
                "conditions": conditions}
    write_json(directory / "contract.json", contract)
    write_json(directory / "acquisition.json",
               dict(audits=audits, diagnostics=diagnostics, forward_seconds=compute,
                    setup_seconds={key: model.setup_seconds for key, model in geometry_models.items()},
                    elapsed_seconds=perf_counter() - started))
    print(f"acquired {directory.name}: {len(conditions)} cells in {perf_counter() - started:.2f}s", flush=True)


def fit_schedule(contract):
    condition = contract["conditions"]
    # Shared reference endpoints first. Then the 75–80 dB bridge rows, then the rest.
    ordered = sorted(condition.items(), key=lambda item: (
        item[1]["method"] == "switch",
        not (item[1]["na"] == 4 and item[1]["snr"] in (75, 80)
             and item[1].get("ron") == 2. and item[1].get("loss") == 1.),
        item[1]["snr"], item[1]["na"], item[1]["k"], item[0]))
    for label, setting in ordered:
        methods = METHODS if setting["method"] == "switch" else (setting["method"],)
        for index in range(len(contract["observations"])):
            for method in methods:
                yield label, method, index


def checkpoint(directory, condition, method, index):
    return directory / "fits" / f"{condition}__{method}__{index:02}.npz"


def carry_identical_baselines(directory, source):
    """Reuse only existing non-switch fits whose legal observations and model agree exactly."""
    here, past = (read_json(path / "contract.json") for path in (directory, source))
    new, old = (read_npz(path / "legal.npz") for path in (directory, source))
    model_fields = ("geometry", "geometry_config", "discretization", "coarse_n", "fine_n", "observations")
    if any(here[key] != past[key] for key in model_fields):
        raise ValueError("baseline source and destination models differ")
    for key in ("axes", "z_empty_coarse", "z_empty_fine"):
        np.testing.assert_array_equal(new[key], old[key])
    (directory / "fits").mkdir(exist_ok=True)
    transferred = []
    for label, method, index in fit_schedule(here):
        if method not in ("static", "full") or here["conditions"][label] != past["conditions"].get(label):
            continue
        origin, target = (checkpoint(path, label, method, index) for path in (source, directory))
        if origin.is_file() and not target.exists():
            np.testing.assert_array_equal(new[f"{label}_raw"][index], old[f"{label}_raw"][index])
            shutil.copy2(origin, target)
            transferred.append(target.name)
    write_json(directory / "reused_baselines.json", {"source": source.name, "fit_checkpoints": transferred})
    print(f"carried {len(transferred)} unchanged baseline fits for {directory.name}", flush=True)


def initialize(directory, evaluations, virtual_evaluations):
    global STATE, SINGLE_THREAD
    SINGLE_THREAD = threadpool_limits(limits=1)
    legal = read_npz(directory / "legal.npz")
    contract = read_json(directory / "contract.json")
    model = make_model(contract["geometry"], geometry_config=contract["geometry_config"])
    effective = EmptyCalibratedModel(model, legal["z_empty_fine"] - legal["z_empty_coarse"])
    STATE = directory, legal, contract, effective, model.setup_seconds, evaluations, virtual_evaluations


def fit_one(job):
    directory, legal, contract, model, setup_seconds, evaluations, virtual_evaluations = STATE
    label, method, index = job
    out = checkpoint(directory, *job)
    if out.is_file():
        return "cached", 0.
    settings = contract["conditions"][label]
    raw = legal[f"{label}_raw"][index]
    active = ACTIVE.get(settings["na"])
    sigma = np.hypot(settings["thermal_sigma"], settings["model_sigma"])
    options = dict(x0=.12, bounds=(0., 4.), prior=.75, smooth_prior=.55,
                   max_nfev=evaluations, max_seconds=MAX_SECONDS)
    gamma = legal.get(f"{label}_gamma")
    started = perf_counter()
    try:
        if method in ("full", "static"):
            result = material_vna(model, raw, sigma=sigma, active=active, gamma=gamma, **options)
        elif method == "native":
            result = native(model, active, gamma, raw, sigma=sigma, **options)
        else:
            result = virtual_vna(model, active, gamma, raw, sigma=sigma, stage1_nfev=virtual_evaluations, **options)
    except (np.linalg.LinAlgError, ArithmeticError, ValueError) as exc:
        raise RuntimeError(f"inversion stops at {job}") from exc
    at = perf_counter() - started
    trace = result["trace"]
    stages = {
        "actual_seconds": at, "solver_seconds": result["seconds"], "shared_setup_seconds": setup_seconds,
        "success": bool(result["success"]), "stop": result["stop"], "nfev": result["nfev"],
        "elapsed": [row["elapsed"] for row in trace],
        "objective": [row["objective_sse"] for row in trace],
        "accepted": [row["accepted"] for row in trace],
        "data_sse": result["data_sse"], "combined_component_sigma": float(sigma),
        "in_budget": result["seconds"] <= MAX_SECONDS, "prefix_fallback": False,
        "material_evaluation_limit": evaluations, "virtual_stage1_evaluation_limit": virtual_evaluations,
    }
    x, s, predicted = result["x"], result["S"], result["prediction"]
    if not stages["in_budget"]:
        legal_prefix = [row for row in trace if row["elapsed"] <= MAX_SECONDS and "x" in row]
        if not legal_prefix:
            stages["stop"] = "no physical material evaluation completed within the wall-clock limit"
            stages["success"] = False
        else:
            best = min(legal_prefix, key=lambda row: row["objective_sse"])
            x = np.asarray(best["x"])
            s = z_to_s(model.forward(x)[0])[0]
            predicted = load(s, active, gamma)[0] if gamma is not None else s
            stages["in_budget"] = True
            stages["prefix_fallback"] = True
            stages["prefix_time"] = best["elapsed"]
            stages["stop"] = "wall-clock limit, saved in-budget material prefix"
            stages["success"] = False
    payload = {"x": x, "S": s, "prediction": predicted}
    if "stage1" in result:
        stage = result["stage1"]
        payload["S_stage1"] = stage["S"]
        payload["stage1_singular_values"] = stage["singular_values"]
        stages.update(stage1_seconds=stage["seconds"], stage1_rank=stage["rank"],
                      stage1_informed_rank=stage["informed_rank_vs_prior"],
                      stage1_nfev=stage["nfev"], stage1_stop=stage["stop"],
                      stage1_wave_sse=stage["data_sse"])
    if not all(np.isfinite(value).all() for value in payload.values()):
        raise ArithmeticError(f"nonfinite fit: {job}")
    payload["receipt"] = np.array(json.dumps(stages, ensure_ascii=False))
    save_npz(out, payload)
    return stages["stop"], at


def fit(directory, workers, bridge_only=False, evaluations=MAX_MATERIAL_EVALUATIONS, virtual_evaluations=48):
    prepared = read_json(directory / "contract.json")
    save = directory / "fits"
    save.mkdir(exist_ok=True)
    choice = {"material_evaluations": evaluations, "virtual_stage1_evaluations": virtual_evaluations,
              "fit_seconds": MAX_SECONDS}
    policy = directory / "fit_policy.json"
    if policy.is_file() and read_json(policy) != choice:
        raise ValueError("reuse requires the same compute policy; pick a fresh experiment directory")
    if not policy.exists() and (evaluations, virtual_evaluations) != (MAX_MATERIAL_EVALUATIONS, 48):
        if next(save.glob("*.npz"), None) is not None:
            raise ValueError("custom budget requires a fresh checkpoint directory")
    write_json(policy, choice)
    schedule = list(fit_schedule(prepared))
    if bridge_only:
        def bridge_slice(job):
            setting = prepared["conditions"][job[0]]
            return setting["snr"] in (75, 80) and (
                setting["method"] == "full" or setting["na"] == 4 and (
                    setting["method"] == "static" or setting["ron"] == 2. and setting["loss"] == 1.))
        schedule = [job for job in schedule if bridge_slice(job)]
    missing = [job for job in schedule if not checkpoint(directory, *job).is_file()]
    start = perf_counter()
    print(f"fit {directory.name}: {len(missing)} missing of {len(schedule)}, {workers} processes", flush=True)
    if not missing:
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize,
                             initargs=(directory, evaluations, virtual_evaluations)) as pool:
        pending = {pool.submit(fit_one, job): job for job in missing}
        for number, future in enumerate(as_completed(pending), 1):
            answer = future.result()
            if number == len(missing) or number % 24 == 0:
                print(f"{number}/{len(missing)}, {perf_counter() - start:.1f}s, {pending[future]}: {answer}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("acquire", "fit", "all"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--geometry", default="weak")
    parser.add_argument("--geometry-config", type=Path)
    parser.add_argument("--profile", choices=("window", "comparison", "point"), default="window")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-nfev", type=int, default=MAX_MATERIAL_EVALUATIONS)
    parser.add_argument("--stage1-nfev", type=int, default=48)
    parser.add_argument("--prior-baselines", type=Path)
    parser.add_argument("--replay", action="store_true")
    grids = parser.add_mutually_exclusive_group()
    grids.add_argument("--model-matched", action="store_true")
    grids.add_argument("--reference-n", type=int)
    parser.add_argument("--bridge-only", action="store_true")
    parser.add_argument("--single", type=Path, help="JSON point with k, snr, ron and loss")
    args = parser.parse_args()
    if args.stage in ("acquire", "all"):
        config = read_json(args.geometry_config) if args.geometry_config else None
        with threadpool_limits(limits=1):
            acquire(args.directory, args.geometry, args.profile, config, args.replay,
                    args.model_matched, read_json(args.single) if args.single else None, args.reference_n)
    if args.stage in ("fit", "all"):
        if args.prior_baselines:
            carry_identical_baselines(args.directory, args.prior_baselines)
        fit(args.directory, args.workers, args.bridge_only, args.max_nfev, args.stage1_nfev)


if __name__ == "__main__":
    main()
