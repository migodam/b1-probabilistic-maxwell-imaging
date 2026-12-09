"""Acquire, fit and score real switch-network replays of the frozen 3D PEC benchmark."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.linalg import qr, svdvals
from threadpoolctl import threadpool_limits

from hardware_switches import DEVICES, HERE, OUT, device_states

PARENT = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(HERE.parent / "port_maxwell_wideband_blind_20261208" / "em"))

from acquire import rms, save_npz
import design
from evaluate import Holdouts, holdout_metrics, material_metrics, read_arrays
from fit import EmptyCalibratedModel
from forward import build
from inverse import native
from mac_memory_slot import reserve_mac_memory_slot
from network import cable, load, real_rows, upper, upper_jac, z_to_s


def write_json(path, values):
    temporary = path.with_suffix(".part.json")
    temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def condition_defs(devices):
    for ron in (2., 3.5):
        yield f"parent_ideal_{ron:g}", {"ron": ron, "fixed": False}
    yield "fixed_50ohm", {"fixed": True}
    for device in devices:
        yield device, {"device": device, "fixed": False, "variant": "wall"}
    if devices:
        first = devices[0]
        yield f"{first}_lossless_stub", {"device": first, "fixed": False, "variant": "lossless_feed"}
        yield f"{first}_nominal_isolated", {"device": first, "fixed": False, "variant": "ignore_off"}
        yield f"{first}_reactive", {"device": first, "fixed": False, "variant": "reactive"}


def state_table(device, args, variant, factors=None, *, fault_phase=None, frequency_ghz=None):
    options = {"topology": "reactive" if variant == "reactive" else "open_short_match",
               "loss_db": 0. if variant == "lossless_feed" else args.feed_loss_db,
               "delay_s": args.feed_delay_ps*1e-12, "factors": factors}
    if frequency_ghz is None:
        frequency_ghz = args.center_ghz
    states, _ = device_states(device, args.vendor, frequency_ghz*1e9, **options)
    if fault_phase is not None:
        states *= np.exp(1j*fault_phase)
    return states


def prepare(args):
    source = PARENT/"evidence"
    legal = read_arrays(source/"legal_3d.npz")
    sealed = read_arrays(source/"sealed_3d.npz")
    devices = [name for name in args.devices if DEVICES[name]["band"][0] <= args.center_ghz*1e9 <= DEVICES[name]["band"][1]]
    if len(devices) != len(args.devices):
        raise ValueError("A declared switch is outside its rated band")
    baseline = json.loads((source/"fit_contract_3d.json").read_text())
    fit_data, scoring, settings = {}, {}, {}
    for key in ("objects", "z_empty_coarse", "z_empty_fine", "axes"):
        fit_data[key] = legal[key]
    for key in ("names", "truth", "z_h1_empty", "z_h2_empty", "h1_obs_indices",
                "h2_active", "h2_gamma", "h1_empty", "h1_clean", "h1_raw",
                "h2_empty", "h2_clean", "h2_raw"):
        scoring[key] = sealed[key]
    empty = z_to_s(legal["z_empty_fine"])[0]
    dev = z_to_s(sealed["zdev_ref"])[0]
    approximate_dev = z_to_s(sealed["zdev_coarse"]+legal["z_empty_fine"]-legal["z_empty_coarse"])[0]
    h2_frequency = args.center_ghz*design.H2_FREQUENCY
    h2_scattering = z_to_s(sealed["z_h2_clean"])[0]
    h2_empty = z_to_s(sealed["z_h2_empty"])[0]
    h2_noise = sealed["h2_raw"]-sealed["h2_clean"]
    for na in args.active:
        prefix = f"p{na}"
        active = fit_data[f"{prefix}_active"] = legal[f"{prefix}_active"]
        nominal_codes = legal[f"{prefix}_code"]
        blank_codes = legal[f"{prefix}_code_blank"]
        passive = np.flatnonzero(~np.isin(np.arange(len(empty)), active))
        strength = np.sum(abs(empty[np.ix_(active, passive)])**2, axis=0)
        switched = np.ones(len(passive), dtype=bool)
        if args.switched:
            if args.switched >= len(passive):
                raise ValueError("Sparse wall requires fewer switches than passive ports")
            switched.fill(False)
            switched[np.argsort(-strength, kind="stable")[:args.switched]] = True
        # Reconstruct the frozen original seeded directions by subtracting
        # the original complex raw means. This is performed only at acquisition.
        origin = f"{prefix}_k60"
        source_conditions = baseline["conditions"][origin]
        drift = sealed[f"{prefix}_cable"]
        tolerance = sealed[f"{prefix}_tolerance"]
        noise = (legal[f"{origin}_raw"]-sealed[f"{origin}_before_noise"])/source_conditions["thermal_sigma"]
        origin_gamma = np.stack([design.loads(blank_codes, tolerance=t) for t in tolerance])
        original_blank = np.stack([cable(load(empty, active, gamma)[0], d)
                                   for gamma, d in zip(origin_gamma, drift, strict=True)])
        blank_noise = (legal[f"{origin}_blank"]-original_blank)/source_conditions["blank_sigma"]
        nb = len(empty)-na
        rng = np.random.default_rng(design.SEED+3085+na)
        fault_phase = rng.uniform(-np.deg2rad(args.gamma_phase_degree), np.deg2rad(args.gamma_phase_degree),
                                  (len(drift), nb, 3))
        options = list(condition_defs(devices))
        for name, spec in options:
            label = f"{prefix}_{name}"
            codes = nominal_codes[:1 if spec["fixed"] else args.codes]
            if not spec["fixed"] and args.switched:
                _, first = np.unique(codes[:, switched], axis=0, return_index=True)
                codes = codes[np.sort(first)]
            k = len(codes)
            timing = design.time_budget(na, k, args.snr, "static" if spec["fixed"] else "internal")
            ports = np.arange(nb)[None, :]
            if spec["fixed"]:
                gamma_nominal = np.zeros((1, nb), complex)
                nominal_blank = np.zeros(blank_codes.shape, complex)
                target_g = np.broadcast_to(gamma_nominal, (len(drift), *gamma_nominal.shape))
                blank_g = np.broadcast_to(nominal_blank, (len(drift), *nominal_blank.shape))
            elif "ron" in spec:
                gamma_nominal = design.loads(codes, ron=spec["ron"])
                nominal_blank = design.loads(blank_codes, ron=spec["ron"])
                target_g = np.stack([design.loads(codes, ron=spec["ron"], tolerance=t) for t in tolerance])
                blank_g = np.stack([design.loads(blank_codes, ron=spec["ron"], tolerance=t) for t in tolerance])
            else:
                model_variant = spec["variant"]
                device = spec["device"]
                normal_variant = "wall" if model_variant == "ignore_off" else model_variant
                nominal = state_table(device, args, normal_variant)
                if model_variant == "ignore_off":
                    nominal, _ = device_states(device, args.vendor, args.center_ghz*1e9, no_off_loading=True,
                                               loss_db=args.feed_loss_db, delay_s=args.feed_delay_ps*1e-12)
                nominal = np.broadcast_to(nominal, (nb, 3))
                gamma_nominal, nominal_blank = nominal[ports, codes], nominal[ports, blank_codes]
                true_loads = []
                faults = []
                for index, perturbation in enumerate(tolerance):
                    if DEVICES[device]["nport"] == 5:
                        perturbation = np.concatenate((perturbation, np.ones((nb, 1, 3))), axis=1)
                    faults.append(perturbation)
                    true_loads.append(state_table(device, args, normal_variant, perturbation,
                                                  fault_phase=fault_phase[index]))
                target_g = np.stack([values[ports, codes] for values in true_loads])
                blank_g = np.stack([values[ports, blank_codes] for values in true_loads])
                band = DEVICES[device]["band"]
                if na == 4 and band[0] <= h2_frequency*1e9 <= band[1]:
                    h2_codes = sealed["h2_code"]
                    states = state_table(device, args, normal_variant, frequency_ghz=h2_frequency)
                    h2_nominal = np.broadcast_to(states, (nb, 3))[ports, h2_codes]
                    h2_actual = [state_table(device, args, normal_variant, perturbation,
                                             fault_phase=fault_phase[index], frequency_ghz=h2_frequency)
                                 [ports, h2_codes] for index, perturbation in enumerate(faults)]
                    h2_nominal[..., ~switched] = 0
                    for gammas in h2_actual:
                        gammas[..., ~switched] = 0
                    h2_true = np.stack([load(s, active, g)[0]
                                        for s, g in zip(h2_scattering, h2_actual, strict=True)])
                    scoring[f"{label}_h2_switch_gamma"] = h2_nominal
                    scoring[f"{label}_h2_switch_clean"] = h2_true
                    scoring[f"{label}_h2_switch_raw"] = h2_true+h2_noise
                    scoring[f"{label}_h2_switch_empty"] = np.stack([load(h2_empty, active, g)[0]
                                                                   for g in h2_actual])
            if not spec["fixed"]:
                for gammas in (gamma_nominal, nominal_blank, target_g, blank_g):
                    gammas[..., ~switched] = 0
            if np.max(abs(target_g)) > 1+1e-12 or np.max(abs(blank_g)) > 1+1e-12:
                raise ArithmeticError(f"Nonpassive simulated termination in {label}")
            truth_waves = np.stack([cable(load(s, active, g)[0], d)
                                    for s, g, d in zip(sealed["s_train_clean"], target_g, drift, strict=True)])
            blank_waves = np.stack([cable(load(empty, active, g)[0], d)
                                    for g, d in zip(blank_g, drift, strict=True)])
            fit_data[f"{label}_raw"] = truth_waves+timing["thermal_sigma"]*noise[:, :k]
            fit_data[f"{label}_blank"] = blank_waves+timing["blank_sigma"]*blank_noise
            fit_data[f"{label}_gamma"] = gamma_nominal
            fit_data[f"{label}_gamma_blank"] = nominal_blank
            scoring[f"{label}_train_clean"] = truth_waves
            scoring[f"{label}_actual_gamma"] = target_g
            settings[label] = dict(timing, **spec, n_active=na, codes=k, snr=args.snr,
                physical_wall_ports=passive.tolist(),
                switched_ports=[] if spec["fixed"] else passive[switched].tolist(),
                model_sigma=rms(load(dev, active, gamma_nominal)[0]
                                -load(approximate_dev, active, gamma_nominal)[0])/np.sqrt(2),
                gamma_abs_max=float(np.max(abs(target_g))),
                gamma_calibration_rms=rms(target_g-gamma_nominal))
            parent_control = f"{prefix}_r2_l0_s{args.snr:g}"
            if not args.switched and name == "parent_ideal_2" and k == 30 and f"{parent_control}_raw" in legal:
                settings[label]["parent_wave_check"] = rms(fit_data[f"{label}_raw"]-legal[f"{parent_control}_raw"])
                settings[label]["parent_blank_check"] = rms(fit_data[f"{label}_blank"]-legal[f"{parent_control}_blank"])
    contract = {
        "conditions": settings, "center_ghz": args.center_ghz,
        "h2_parent_factor": design.H2_FREQUENCY, "h2_load": "parent frozen measured-code surrogate",
        "feed_loss_db_each_way": args.feed_loss_db, "feed_delay_ps_one_way": args.feed_delay_ps,
        "vendor_state_phase_error_max_degree": args.gamma_phase_degree,
        "max_seconds": args.seconds, "max_nfev": args.iterations,
        "parent_geometry": "Single infinite PEC plane, frozen 3D VIE source modes and scalar chart",
        "seed_and_noise": "Reuse exact complex target and blank directions from parent p*_k60 rows.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    contract_path = args.output/"contract.json"
    if (args.output/"checkpoints").is_dir() and (
        not contract_path.is_file() or json.loads(contract_path.read_text()) != contract
    ):
        raise ValueError("Saved fits have another contract. Choose a fresh output path.")
    save_npz(args.output/"legal.npz", fit_data)
    save_npz(args.output/"sealed.npz", scoring)
    write_json(contract_path, contract)
    print(f"acquired {len(settings)} conditions using the six archived mothers", flush=True)


def cable_jac(w):
    eye = np.eye(w.shape[-1])
    c = w[..., None]*(eye[:, None, :]+eye[None, :, :])
    return real_rows(upper_jac(np.concatenate((c, 1j*c), axis=-1)))


def rank_summary(legal, label, settings):
    original = PARENT/"evidence"/"rank_arrays_3d.npz"
    active = legal[f"p{settings['n_active']}_active"]
    gamma, blank = (legal[f"{label}_{key}"] for key in ("gamma", "gamma_blank"))
    ws, wb = settings["thermal_sigma"], settings["blank_sigma"]
    model_sigma = settings["model_sigma"]
    scale = .10*np.sqrt(np.prod([len(axis) for axis in legal["axes"]]))
    result = {}
    with np.load(original, allow_pickle=False) as anchors:
        for name in ("empty", "dev"):
            base, tangent = anchors[f"{name}_S"], anchors[f"{name}_J_S"]
            wave, dw = load(base, active, gamma, tangent)
            wave_blank = load(base, active, blank)[0]
            matrix = real_rows(upper_jac(dw))
            singular = svdvals(matrix)
            row = {"numeric": int(np.count_nonzero(singular > 1e-10*singular[0])),
                   "thermal_effective": int(np.count_nonzero(singular*scale/ws >= 1)),
                   "thermal_floor": ws, "model_floor": model_sigma}
            for tag, sigma in (("thermal_profiled", ws), ("fit_profiled", np.hypot(ws, model_sigma))):
                mat = np.vstack((matrix/sigma, np.zeros((len(cable_jac(wave_blank)), matrix.shape[-1]))))
                nuisance = np.vstack((cable_jac(wave)/sigma, cable_jac(wave_blank)/wb))
                q, _ = qr(nuisance, mode="economic", check_finite=False)
                ss = svdvals(mat-q@(q.T@mat))
                row[tag] = int(np.count_nonzero(ss*scale >= 1))
            row["spectral_head"] = singular[:8].tolist()
            result[name] = row
    return result


def fit(args):
    legal = read_arrays(args.output/"legal.npz")
    contract = json.loads((args.output/"contract.json").read_text())
    if (args.seconds, args.iterations) != (contract["max_seconds"], contract["max_nfev"]):
        raise ValueError("Budget must equal the one frozen at acquisition")
    checkpoint = args.output/"checkpoints"
    checkpoint.mkdir(exist_ok=True)
    coarse = build("3d")
    estimate = EmptyCalibratedModel(coarse, legal["z_empty_fine"]-legal["z_empty_coarse"])
    empty = z_to_s(legal["z_empty_fine"])[0]
    rank_rows = {}
    for label, settings in contract["conditions"].items():
        if args.only and label not in args.only:
            continue
        rank_rows[label] = rank_summary(legal, label, settings)
        active = legal[f"p{settings['n_active']}_active"]
        gamma, blank_g = (legal[f"{label}_{key}"] for key in ("gamma", "gamma_blank"))
        sigma = np.hypot(settings["thermal_sigma"], settings["model_sigma"])
        for i in range(len(legal["objects"])):
            path = checkpoint / f"{label}_{i:02d}.npz"
            if path.is_file():
                continue
            start = perf_counter()
            cpu = process_time()
            result = native(estimate, active, gamma, legal[f"{label}_raw"][i], sigma=sigma,
                            regime=2, blank=dict(S=empty, gamma=blank_g, data=legal[f"{label}_blank"][i],
                                                 sigma=settings["blank_sigma"]),
                            x0=.12, bounds=(0., 4.), prior=.75, smooth_prior=.55,
                            max_nfev=args.iterations, max_seconds=args.seconds)
            save_npz(path, {
                "x": result["x"], "prediction": result["prediction"],
                "receipt": json.dumps(dict(seconds=result["seconds"], observed_wall_s=perf_counter()-start,
                                           process_cpu_s=process_time()-cpu,
                                           stop=result["stop"], nfev=result["nfev"], success=result["success"]))})
            print(label, legal["objects"][i], result["stop"], f"{result['seconds']:.2f}s", flush=True)
    path = args.output/"ranks.json"
    previous = json.loads(path.read_text()) if path.is_file() else {}
    write_json(path, previous | rank_rows)


def score(args):
    legal = read_arrays(args.output/"legal.npz")
    sealed = read_arrays(args.output/"sealed.npz")
    contract = json.loads((args.output/"contract.json").read_text())
    holdouts = Holdouts("3d", False, sealed)
    volume = float(np.prod(np.abs(np.diff(legal["axes"], axis=1).mean(axis=1))))
    rows = []
    for label, settings in contract["conditions"].items():
        for i, identity in enumerate(legal["objects"]):
            path = args.output/"checkpoints"/f"{label}_{i:02d}.npz"
            if not path.is_file():
                continue
            fit_result = read_arrays(path)
            x = np.asarray(fit_result["x"], dtype=np.float64).reshape(sealed["truth"][i].shape)
            h1, h2 = holdouts.predict(x.tobytes())
            receipt = json.loads(str(fit_result["receipt"].item()))
            prediction = fit_result["prediction"]
            row = dict(condition=label, independent_object_id=str(identity), specimen=str(sealed["names"][i]),
                             active_ports=settings["n_active"], snr_reference_db=settings["snr"],
                             acquisition_seconds=settings["time_s"], **receipt,
                             train_raw_rms=rms(upper(prediction-legal[f"{label}_raw"][i])),
                             train_clean_rms=rms(upper(prediction-sealed[f"{label}_train_clean"][i])),
                             **material_metrics(x, sealed["truth"][i], volume),
                             **holdout_metrics("h1", h1, sealed, i),
                             **holdout_metrics("h2", h2, sealed, i, triangle=True))
            h2_key = f"{label}_h2_switch"
            switched_holdout = {f"h2_switch_{key}": sealed[f"{h2_key}_{key}"]
                                for key in ("clean", "raw", "empty") if f"{h2_key}_{key}" in sealed}
            if switched_holdout:
                switched_holdout["h2_switch_empty"] = switched_holdout["h2_switch_empty"][i]
                h2_model = z_to_s(holdouts.h2.forward(x)[0]+holdouts.h2_offset)[0]
                h2_prediction = load(h2_model, holdouts.h2_active, sealed[f"{h2_key}_gamma"])[0]
                row.update(holdout_metrics("h2_switch", h2_prediction, switched_holdout, i, triangle=True))
            rows.append(row)
    if not rows:
        raise ValueError("No fitted checkpoint to score")
    path = args.output/"object_metrics.csv"
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for label in dict.fromkeys(r["condition"] for r in rows):
        peers = [row for row in rows if row["condition"] == label]
        medians = {key: float(np.median([row[key] for row in peers])) for key in (
            "rel_l2", "iou", "h1_clean_norm", "h2_clean_norm", "train_raw_rms", "seconds")}
        if "h2_switch_clean_norm" in peers[0]:
            medians["h2_switch_clean_norm"] = float(np.median([row["h2_switch_clean_norm"] for row in peers]))
        summary[label] = {"independent_objects": len(peers), **medians}
    write_json(args.output/"metrics.json", summary)
    print(f"scored {len(rows)} paid fits", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("acquire", "fit", "score", "replay"))
    parser.add_argument("--output", type=Path, default=OUT/"phase_b")
    parser.add_argument("--vendor", type=Path, default=OUT/"vendor")
    parser.add_argument("--devices", nargs="+", choices=tuple(DEVICES), default=tuple(DEVICES))
    parser.add_argument("--active", type=int, nargs="+", choices=(2, 4), default=(4,))
    parser.add_argument("--switched", type=int, choices=(0, 2, 4, 8), default=0,
                        help="Keep this many strongest empty-fixture passive ports switchable. Zero uses all.")
    parser.add_argument("--codes", type=int, choices=(10, 30, 60), default=30)
    parser.add_argument("--snr", type=float, default=75.)
    parser.add_argument("--center-ghz", type=float, default=3.)
    parser.add_argument("--feed-loss-db", type=float, default=.30)
    parser.add_argument("--feed-delay-ps", type=float, default=31.)
    parser.add_argument("--gamma-phase-degree", type=float, default=2.)
    parser.add_argument("--seconds", type=float, default=12.)
    parser.add_argument("--iterations", type=int, default=45)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--append", nargs=2, action="append", metavar=("OUTPUT", "CONDITION"),
                        help="During replay keep the same lock for an additional sealed condition.")
    args = parser.parse_args()
    if args.stage != "acquire":
        reserve_mac_memory_slot("3D PEC parasitic wall switch replay")
    with threadpool_limits(limits=1):
        if args.stage in ("fit", "replay"):
            fit(args)
        if args.stage in ("score", "replay"):
            score(args)
        if args.stage == "replay":
            for output, condition in args.append or ():
                args.output, args.only = Path(output), [condition]
                fit(args)
                score(args)
        if args.stage == "acquire":
            prepare(args)


if __name__ == "__main__":
    main()
