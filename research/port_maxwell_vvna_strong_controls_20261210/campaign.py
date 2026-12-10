"""Run the legal-only replay for the passivity and Fisher controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT_STUDY = HERE.with_name("port_maxwell_highq_parasitic_20261209")
PARENT_ART = ROOT / ".artifacts" / PARENT_STUDY.name
OUT = ROOT / ".artifacts" / HERE.name
sys.path.append(str(PARENT_STUDY))

import window as prior_window
from acquire import save_npz
from fit import EmptyCalibratedModel
from inverse import material_vna, native, virtual_vna
from network import load, z_to_s

GEOMETRIES = ("closed_modal", "near")
ARCHIVE_ARMS = {
    "fixed_4p": "static", "vvna_free": "virtual", "pm_one_stage": "native", "ideal_12p_ref": "full",
}
MAIN_ARMS = ("fixed_4p", "vvna_free", "vvna_passive", "vvna_cov", "vvna_passive_cov",
             "pm_one_stage", "ideal_12p_ref")
PASSIVE_ARMS = ("vvna_passive", "vvna_passive_cov", "vvna_passive_ols", "vvna_passive_projection")
NEW_ARMS = (
    ("vvna_passive", "default"), ("vvna_cov", "default"), ("vvna_passive_cov", "default"),
    ("vvna_free_ols", "default"), ("vvna_passive_ols", "default"),
    ("vvna_cov", "damped"), ("vvna_passive_cov", "damped"),
)
ANCHOR_ARMS = (("vvna_cov", "cut"), ("vvna_passive_cov", "cut"), ("vvna_passive_projection", "projection"))
EXTENDED_ARMS = (("vvna_passive", "extended"), ("vvna_passive_cov", "extended"))
LONG_MATERIAL_ARMS = tuple((method, "long_material") for method in MAIN_ARMS[1:-1])
LONG_MATERIAL_SNRS = {"closed_modal": (70, 75, 80, 85), "near": (70,)}
LAMBDAS = (0.125, 0.5, 1., 2., 8.)
TIMING_SNRS = {"closed_modal": (70, 85), "near": (70,)}
MAX_SECONDS = prior_window.MAX_SECONDS
MATERIAL_EVALS = prior_window.MAX_MATERIAL_EVALUATIONS
VIRTUAL_EVALS = 48
EXTENDED_VIRTUAL_EVALS = 240
LONG_MATERIAL_EVALS = 200


@dataclass(frozen=True)
class Case:
    geometry: str
    condition: str
    index: int


@dataclass
class LegalStudy:
    directory: Path
    contract: dict
    arrays: dict
    model: object
    setup_seconds: float


def anchor(setting):
    return setting["ron"] == 2. and setting["loss"] == 1.


def schedule(parent, geometry, anchors_only=False, timing_only=False):
    contract = prior_window.read_json(parent / geometry / "contract.json")
    conditions = [(label, setting) for label, setting in contract["conditions"].items()
                  if setting["method"] == "switch" and setting["na"] == 4 and setting["k"] == 20]
    if geometry == "near" or anchors_only or timing_only:
        conditions = [(label, setting) for label, setting in conditions if anchor(setting)]
    if geometry == "near":
        conditions = [(label, setting) for label, setting in conditions if setting["snr"] in (70, 75, 80)]
    if timing_only:
        conditions = [(label, setting) for label, setting in conditions if setting["snr"] in TIMING_SNRS[geometry]]
    conditions.sort(key=lambda item: (not anchor(item[1]), abs(item[1]["snr"] - 70), item[0]))
    return [Case(geometry, label, index) for label, _ in conditions
            for index in range(len(contract["observations"]))]


def key(case, method, variant):
    return f"{case.condition}__{case.index:02}__{method}__{variant}"


def path_for(out, case, method, variant="default", kind="fits"):
    return out / kind / case.geometry / (key(case, method, variant) + ".npz")


def open_legal(parent, geometry):
    directory = parent / geometry
    contract = prior_window.read_json(directory / "contract.json")
    arrays = prior_window.read_npz(directory / "legal.npz")
    started = perf_counter()
    model = prior_window.make_model(geometry, geometry_config=contract["geometry_config"])
    model = EmptyCalibratedModel(model, arrays["z_empty_fine"] - arrays["z_empty_coarse"])
    return LegalStudy(directory, contract, arrays, model, perf_counter() - started)


def observation(study, case, arm="pm_one_stage"):
    condition = case.condition
    setting = study.contract["conditions"][condition]
    if arm in ("fixed_4p", "ideal_12p_ref"):
        condition = setting[ARCHIVE_ARMS[arm]]
        setting = study.contract["conditions"][condition]
    active = prior_window.ACTIVE.get(setting["na"])
    gamma = study.arrays.get(f"{condition}_gamma")
    data = study.arrays[f"{condition}_raw"][case.index]
    sigma = np.hypot(setting["thermal_sigma"], setting["model_sigma"])
    return active, gamma, data, sigma, condition


def archive_payload(study, case, method):
    condition = observation(study, case, method)[-1]
    filename = prior_window.checkpoint(study.directory, condition, ARCHIVE_ARMS[method], case.index)
    return prior_window.read_npz(filename)


def init_worker(parent, geometry):
    global STUDY, THREADS
    THREADS = threadpool_limits(limits=1)
    STUDY = open_legal(parent, geometry)


def options(lam=1., material_evals=MATERIAL_EVALS):
    return dict(x0=.12, bounds=(0., 4.), prior=.75 / np.sqrt(lam), smooth_prior=.55 / np.sqrt(lam),
                max_nfev=material_evals, max_seconds=MAX_SECONDS)


def record_result(result, active, gamma, data, sigma, model, setup_seconds, material_evals=MATERIAL_EVALS):
    """Save the same clock and legal-prefix contract as the source experiment."""
    fields = ("x", "S", "prediction")
    arrays = {field: result[field] for field in fields}
    receipt = {"solver_seconds": float(result["seconds"]), "data_sse": float(result["data_sse"]),
               "shared_setup_seconds": setup_seconds, "success": bool(result["success"]),
               "stop": result["stop"], "nfev": result["nfev"], "combined_component_sigma": float(sigma),
               "in_budget": bool(result.get("in_budget", result["seconds"] <= MAX_SECONDS)),
               "prefix_fallback": bool(result.get("prefix_fallback", False)),
               "material_evaluation_limit": material_evals, "virtual_stage1_evaluation_limit": VIRTUAL_EVALS}
    trace = result["trace"]
    for target, source in (("elapsed", "elapsed"), ("objective", "objective_sse"), ("accepted", "accepted")):
        receipt[target] = [step[source] for step in trace]
    if "stage1" in result:
        stage = result["stage1"]
        arrays.update(S_stage1=stage["S"], stage1_singular_values=stage["singular_values"])
        receipt.update(stage1_seconds=stage["seconds"], stage1_rank=stage["rank"],
                       stage1_informed_rank=stage["informed_rank_vs_prior"], stage1_nfev=stage["nfev"],
                       stage1_stop=stage["stop"], stage1_wave_sse=stage["data_sse"],
                       virtual_stage1_evaluation_limit=stage.get("evaluation_limit", VIRTUAL_EVALS))
    if "stage2_seconds" in result:
        receipt.update(stage2_seconds=result["stage2_seconds"], material_sse=result["gls_sse"],
                       transfer_variant=result["damping"], lambda_weight=result["lambda"],
                       prefix_time=result["prefix_time"])
        receipt["elapsed"] = [duration + stage["seconds"] for duration in receipt["elapsed"]]
    if not receipt["in_budget"]:
        if "stage2_seconds" in result:
            raise RuntimeError("No physical evaluation inside the common 12-second budget")
        prefix = [step for step in trace if step["elapsed"] <= MAX_SECONDS and "x" in step]
        if not prefix:
            raise RuntimeError("No physical evaluation inside the common 12-second budget")
        best = min(prefix, key=lambda item: item["objective_sse"])
        x = np.asarray(best["x"])
        full_s = z_to_s(model.forward(x)[0])[0]
        predicted = load(full_s, active, gamma)[0] if gamma is not None else full_s
        rows, cols = np.triu_indices(data.shape[-1])
        raw_difference = (predicted - data)[..., rows, cols] / sigma
        arrays.update(x=x, S=full_s, prediction=predicted)
        receipt.update(in_budget=True, prefix_fallback=True, prefix_time=best["elapsed"], success=False,
                       stop="wall-clock limit, saved in-budget material prefix",
                       data_sse=float(np.sum(np.abs(raw_difference) ** 2)))
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ArithmeticError("Nonfinite solver endpoint")
    arrays["receipt"] = np.array(json.dumps(receipt, ensure_ascii=False))
    return arrays


def baseline(study, case, method, lam=1., material_evals=MATERIAL_EVALS):
    active, gamma, data, sigma, _ = observation(study, case, method)
    model = study.model
    if method in ("fixed_4p", "ideal_12p_ref"):
        fit = material_vna(model, data, sigma=sigma, active=active, gamma=gamma, **options(lam, material_evals))
    elif method == "pm_one_stage":
        fit = native(model, active, gamma, data, sigma=sigma, **options(lam, material_evals))
    else:
        fit = virtual_vna(model, active, gamma, data, sigma=sigma, stage1_nfev=VIRTUAL_EVALS, **options(lam, material_evals))
    return record_result(fit, active, gamma, data, sigma, model, study.setup_seconds, material_evals)


def archive_stage1(study, case):
    data = archive_payload(study, case, "vvna_free")
    receipt = json.loads(data["receipt"].item())
    return {"S": data["S_stage1"], "seconds": receipt["stage1_seconds"], "nfev": receipt["stage1_nfev"],
            "stop": receipt["stage1_stop"], "success": "satisfied" in receipt["stage1_stop"]}


def store_stage1(path, stage):
    arrays = {name: value for name, value in stage.items() if isinstance(value, np.ndarray)}
    details = {name: value for name, value in stage.items() if name not in arrays}
    for name in list(arrays):
        if name in ("network_jacobian", "network_jac", "cable_jac", "fisher", "covariance"):
            arrays.pop(name)
    arrays["receipt"] = np.array(json.dumps(details, ensure_ascii=False))
    save_npz(path, arrays)


def get_stage(study, case, out, passive, cache=True, fresh_free=False, extended=False):
    from estimators import prepare_stage1

    branch = "passive_extended" if extended else ("passive" if passive else "free")
    filename = path_for(out, case, branch, kind="stage1")
    if cache and filename.is_file():
        result = prior_window.read_npz(filename)
        result.update(json.loads(result.pop("receipt").item()))
        return result
    active, gamma, data, sigma, _ = observation(study, case)
    if passive:
        archived = None
    elif fresh_free:
        # The parent entry point exposes original Stage 1 time and endpoint.
        # Its single placeholder Stage 2 evaluation stays outside this clock.
        replay = virtual_vna(study.model, active, gamma, data, sigma=sigma,
                             stage1_nfev=VIRTUAL_EVALS, **{**options(), "max_nfev": 1})
        return replay["stage1"]
    else:
        archived = archive_stage1(study, case)
    result = prepare_stage1(study.model, active, gamma, data, sigma=sigma, archived=archived,
                            max_nfev=EXTENDED_VIRTUAL_EVALS if extended else VIRTUAL_EVALS,
                            warm_nfev=VIRTUAL_EVALS // 4 if extended else None, max_seconds=MAX_SECONDS / 2)
    if cache:
        store_stage1(filename, result)
    return result


def lambda_name(value):
    return f"lambda_{value:g}"


def arms_for(phase, setting):
    if phase == "primary":
        return NEW_ARMS
    if phase == "anchor":
        return ANCHOR_ARMS
    if phase == "extended":
        return EXTENDED_ARMS
    if phase == "long_material":
        return LONG_MATERIAL_ARMS
    if phase == "timing":
        return tuple((arm, "default") for arm in MAIN_ARMS)
    if anchor(setting):
        return tuple((arm, lambda_name(weight)) for weight in LAMBDAS if weight != 1. for arm in MAIN_ARMS)
    return ()


def compute_case(arguments):
    case, out, phase = arguments
    needed = []
    kind = "timing" if phase == "timing" else "fits"
    for method, variant in arms_for(phase, STUDY.contract["conditions"][case.condition]):
        save = path_for(out, case, method, variant, kind)
        if not save.is_file():
            needed.append((method, variant, save))
    if not needed:
        return 0, 0.
    from estimators import fit_stage2

    if phase == "timing":
        # Counterbalance which arm runs first while retaining serial single-core fits.
        shift = case.index % len(needed)
        needed = needed[shift:] + needed[:shift]
    started = perf_counter()
    stage1 = {}
    active, gamma, data, sigma, _ = observation(STUDY, case)
    material_evals = LONG_MATERIAL_EVALS if phase == "long_material" else MATERIAL_EVALS
    for method, variant, save in needed:
        lam = float(variant.split("_")[1]) if variant.startswith("lambda_") else 1.
        if variant == "projection":
            lam = 0.
        if method in ARCHIVE_ARMS:
            payload = baseline(STUDY, case, method, lam, material_evals)
        else:
            passive = method in PASSIVE_ARMS
            if passive not in stage1 or phase == "timing":
                stage1[passive] = get_stage(STUDY, case, out, passive, cache=phase != "timing",
                                            fresh_free=phase == "timing", extended=phase == "extended")
            damping = variant if variant in ("damped", "cut") else "exact"
            result = fit_stage2(STUDY.model, stage1[passive], active, gamma, data, sigma=sigma,
                                method=method, damping=damping, lam=lam,
                                max_seconds=MAX_SECONDS, max_nfev=material_evals)
            payload = record_result(result, active, gamma, data, sigma, STUDY.model, STUDY.setup_seconds, material_evals)
        save_npz(save, payload)
    return len(needed), perf_counter() - started


def phase_cases(parent, geometry, phase):
    cases = schedule(parent, geometry, anchors_only=phase in ("anchor", "lambda", "extended", "long_material"),
                     timing_only=phase == "timing")
    if phase == "long_material":
        contract = prior_window.read_json(parent / geometry / "contract.json")
        cases = [case for case in cases if contract["conditions"][case.condition]["snr"] in LONG_MATERIAL_SNRS[geometry]]
    return cases


def run(parent, out, geometries, phase, workers):
    kind = "timing" if phase == "timing" else "fits"
    if phase == "timing" and workers != 1:
        raise ValueError("the serial timing repeat uses one worker")
    if phase == "timing":
        for prerequisite, arms in (("extended", EXTENDED_ARMS), ("long_material", LONG_MATERIAL_ARMS)):
            if any(not path_for(out, case, method, variant).is_file()
                   for geometry in geometries for case in phase_cases(parent, geometry, prerequisite)
                   for method, variant in arms):
                raise ValueError(f"Complete {prerequisite} before the serial timing repeat")
    for geometry in geometries:
        for subdir in (kind, "stage1"):
            (out / subdir / geometry).mkdir(parents=True, exist_ok=True)
        cases = phase_cases(parent, geometry, phase)
        contract = prior_window.read_json(parent / geometry / "contract.json")
        cases = [case for case in cases if any(
            not path_for(out, case, arm, variant, kind).is_file()
            for arm, variant in arms_for(phase, contract["conditions"][case.condition]))]
        total = len(cases)
        started = perf_counter()
        print(f"{phase} {geometry}: {total} pending paired object-conditions, {workers} workers", flush=True)
        if not total:
            continue
        completed = 0
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(parent, geometry)) as pool:
            pending = {pool.submit(compute_case, (case, out, phase)): case for case in cases}
            for count, future in enumerate(as_completed(pending), 1):
                fits, elapsed = future.result()
                completed += fits
                if count == 1 or count % 6 == 0 or count == total:
                    print(f"{phase} {geometry} {count}/{total} objects, {completed} new fits, "
                          f"{perf_counter() - started:.1f}s campaign; last {elapsed:.2f}s "
                          f"{pending[future].condition}/{pending[future].index:02}", flush=True)


def seal(parent, out):
    manifest = {"cases": {}, "machine": platform.platform(), "python": platform.python_version(),
                "numpy": np.__version__, "scipy": scipy.__version__, "threadpools": threadpool_info(),
                "fit_seconds": MAX_SECONDS, "material_evaluations": MATERIAL_EVALS,
                "extended_material_evaluations": LONG_MATERIAL_EVALS,
                "stage1_evaluations": VIRTUAL_EVALS, "extended_stage1_evaluations": EXTENDED_VIRTUAL_EVALS,
                "lambda_grid": LAMBDAS}
    missing = []
    for geometry in GEOMETRIES:
        directory = parent / geometry
        contract = prior_window.read_json(directory / "contract.json")
        for phase in ("primary", "anchor", "lambda", "extended", "long_material", "timing"):
            kind = "timing" if phase == "timing" else "fits"
            for case in phase_cases(parent, geometry, phase):
                expected = list(arms_for(phase, contract["conditions"][case.condition]))
                if phase == "primary":
                    expected.extend((arm, "default") for arm in ARCHIVE_ARMS)
                    for branch in ("free", "passive"):
                        stage = path_for(out, case, branch, kind="stage1")
                        if not stage.is_file():
                            missing.append(str(stage))
                if phase == "extended":
                    stage = path_for(out, case, "passive_extended", kind="stage1")
                    if not stage.is_file():
                        missing.append(str(stage))
                for arm, variant in expected:
                    if phase == "primary" and arm in ARCHIVE_ARMS:
                        setting = contract["conditions"][case.condition]
                        method = ARCHIVE_ARMS[arm]
                        condition = setting[method] if method in ("static", "full") else case.condition
                        target = prior_window.checkpoint(directory, condition, method, case.index)
                    else:
                        target = path_for(out, case, arm, variant, kind)
                    if not target.is_file():
                        missing.append(str(target))
                manifest["cases"][f"{geometry}_{phase}"] = manifest["cases"].get(f"{geometry}_{phase}", 0) + len(expected)
    if missing:
        raise FileNotFoundError(f"{len(missing)} checkpoints absent; first: {missing[:5]}")
    prior_window.write_json(out / "endpoints_sealed.json", manifest)
    print("Endpoints complete", manifest["cases"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("primary", "anchor", "lambda", "extended", "long_material", "timing", "seal"))
    parser.add_argument("--parent", type=Path, default=PARENT_ART)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--geometry", choices=GEOMETRIES, action="append")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.phase == "seal":
            seal(args.parent, args.out)
        else:
            run(args.parent, args.out, args.geometry or GEOMETRIES, args.phase, args.workers)


if __name__ == "__main__":
    main()
