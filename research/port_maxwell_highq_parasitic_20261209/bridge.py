"""Replay a dense Regime-II hardware chart with three-state Maxwell wave inversion."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
import csv

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = ROOT / "research" / "port_maxwell_parasitic_ceiling_break_20261209"
BENCH = ROOT / "research" / "port_maxwell_hardware_bench_20261209"
ARTIFACTS = ROOT / ".artifacts" / HERE.name
sys.path.extend((str(PARENT), str(BENCH)))

from acquire import rms, save_npz
from bench import STATES, get_ideal
from calibration import Chart, _board_blocks, _embed, embedded, fit_chart
from circuit_twin import CORNERS, feed, make_board
from design import HARDWARE_FREQUENCY_HZ, HOLDOUT_SIGMA, H2_FREQUENCY, SEED, loads, time_budget, wave_noise
from evaluate import holdout_metrics, material_metrics
from fit import EmptyCalibratedModel
from inverse import _Waves, _deadline, _material_problem, _result, _solve_material
from network import load, upper, z_to_s
from touchstone_io import blocks, cascade_s, s_to_y, sym, y_to_s


ARMS = (
    "oracle_true_gamma",
    "oracle_characterized_gamma",
    "native_true_gamma",
    "native_5plus1",
    "stale_characterized_gamma",
)


def _inverse(value):
    identity = np.broadcast_to(np.eye(value.shape[-1]), value.shape)
    return np.linalg.solve(value, identity)


def absolute_chart(feed_scattering):
    """Convert physical upstream reciprocal 2n-port S into a chart for p admittance."""
    aa, ap, pa, pp = blocks(feed_scattering)
    if not np.allclose(ap, pa.T, rtol=1e-9, atol=1e-11):
        raise ValueError("The upstream scattering model must be reciprocal")
    identity = np.eye(len(aa))
    inverse = _inverse(identity + pp)
    cross = ap @ inverse
    return Chart(sym(aa - cross @ pa), np.sqrt(2.0) * cross, sym(inverse @ (identity - pp)))


@dataclass(frozen=True)
class WavePlane:
    chart: Chart
    off_board: np.ndarray
    anchor_admittance: np.ndarray

    def predict(self, bare_waves, derivative=None):
        """Predict the same instrument raw matrices that entered calibration."""
        shape = bare_waves.shape
        identity = np.eye(shape[-1])
        cayley_inverse = _inverse(identity + bare_waves)
        dut_admittance = sym(2.0 * cayley_inverse - identity)
        board_coefficients = _board_blocks(self.off_board, shape[-1])
        at_p, port_transfer = _embed(board_coefficients, dut_admittance, derivative=True)
        denominator = self.chart.q + at_p - self.anchor_admittance
        tracking = np.linalg.solve(denominator, np.broadcast_to(self.chart.k.T, denominator.shape))
        raw = self.chart.a + self.chart.k @ tracking
        if derivative is None:
            return sym(raw), None
        total = tracking.swapaxes(-1, -2) @ port_transfer @ cayley_inverse
        sensitivity = 2.0 * np.einsum("...ai,...ijq,...bj->...abq", total, derivative, total,
                                     optimize=True)
        return sym(raw), sensitivity


def _absolute_plane(off_board, feed_scattering):
    n = off_board.shape[-1] // 2
    return WavePlane(absolute_chart(feed_scattering), off_board, np.zeros((n, n), complex))


def _fit_native_plane(session, index):
    loads = session["p_loads_declared"]
    standards = session["empty_standard_raw"][index]
    sigma = float(session["calibration_sigma_real"])
    m = loads.shape[-1] * (loads.shape[-1] + 1) // 2
    covariance = np.broadcast_to(np.eye(2*m)*sigma**2, (len(loads), 2*m, 2*m)).copy()
    fitted, report = fit_chart(loads, standards, get_ideal(loads), covariance)
    if not (report["success"] and report["locally_identifiable"]):
        raise ArithmeticError("Five-state raw-wave GLS did not return a locally identifiable chart")
    return WavePlane(fitted, session["off_board_y"], session["p_empty_anchor"]), report


def _hardware(frequency, n_ports, bypass_ff):
    f = np.array([HARDWARE_FREQUENCY_HZ * frequency])
    boards = np.stack([make_board(f, n_ports, state, CORNERS["nominal"], bypass_ff)[0]
                       for state in STATES])
    nominal, live = feed(f, n_ports, 0)[0], feed(f, n_ports, 1)[0]
    board_sigma = np.linalg.svd(y_to_s(boards), compute_uv=False)[..., 0]
    if np.max(board_sigma) > 1.0 + 1e-10:
        raise ValueError("A hardware-board standard is nonpassive")
    for name, upstream in (("nominal", nominal), ("live", live)):
        sigma_max = np.linalg.svd(upstream, compute_uv=False)[0]
        if sigma_max > 1.0 + 1e-10:
            raise ValueError(f"Non-passive {name} feed: sigma_max={sigma_max:.8g}")
    return boards, nominal, live


def _characterize(gamma_true, codebook, generator):
    """Apply correlated characterization error shared per hidden port/state."""
    p_hidden = codebook.shape[-1]
    amplitudes = generator.uniform(-0.005, 0.005, (p_hidden, 3))
    phase_degree = generator.uniform(-2.0, 2.0, (p_hidden, 3))
    port = np.arange(p_hidden)[None, :]
    declared = gamma_true * (1.0 + amplitudes[port, codebook]) * np.exp(
        1j * np.deg2rad(phase_degree[port, codebook]),
    )
    largest = np.max(abs(gamma_true))
    if largest >= 1 or np.max(abs(declared)) >= 1:
        raise ValueError("The true and characterized switch banks must be strictly passive")
    return declared, amplitudes, phase_degree


def capture(
    s_empty, s_target, active, codes, gamma_true, *, snr, ron, loss, model_sigma,
    frequency=1.0, bypass_ff=0.0, seed=SEED + 881200, thermal_direction=None, calibration_direction=None,
):
    """Generate legal raw waves and independently sealed nuisance truth.

    gamma_true has shape (objects, K, ports-na) or (K, ports-na). The
    parent supplies the archived per-object physical RLC tolerances.
    """
    active, codes, s_target = np.asarray(active), np.asarray(codes), np.asarray(s_target)
    active = active.astype(int, copy=False)
    na, k, objects = len(active), len(codes), len(s_target)
    if k < 3:
        raise ValueError("The bridge requires a three-state codebook and at least three codes")
    gamma_true = np.broadcast_to(gamma_true, (objects, k, codes.shape[1])).copy()
    if codes.ndim != 2 or np.any((codes < 0) | (codes > 2)):
        raise ValueError("Codes must be a K-by-hidden-port array in {0,1,2}")
    if thermal_direction is not None:
        thermal_direction = np.asarray(thermal_direction)
        if thermal_direction.shape != (objects, k, na, na):
            raise ValueError("Parent target noise must match the frozen code and active-port count")
    if calibration_direction is not None:
        calibration_direction = np.asarray(calibration_direction)
        if calibration_direction.shape != (objects, len(STATES), na, na):
            raise ValueError("Calibration noise must match the independent five standards")
    for name, scattering in (("empty", s_empty), ("target", s_target)):
        largest = float(np.max(np.linalg.svd(scattering, compute_uv=False)[..., 0]))
        if largest >= 1.+1e-10:
            raise ValueError(f"{name} S had a nonpassive singular value {largest:.7g}")
    timing = time_budget(na, k, snr, n_blank=len(STATES))
    no_calibration = time_budget(na, k, snr, n_blank=0)
    timing["thermal_penalty_vs_no_calibration_db"] = float(
        20*np.log10(timing["thermal_sigma"] / no_calibration["thermal_sigma"])
    )
    timing["five_standard_overhead_fraction"] = timing["blank_s"] / timing["time_s"]
    recapture = time_budget(na, k, snr, n_blank=len(STATES)+1)
    timing["optional_independent_anchor_extra_blank_s"] = recapture["blank_s"] - timing["blank_s"]
    timing["optional_anchor_target_thermal_penalty_db"] = float(
        20*np.log10(recapture["thermal_sigma"] / timing["thermal_sigma"])
    )
    boards, nominal_feed, live_feed = _hardware(frequency, na, bypass_ff)
    matched_admittance = np.broadcast_to(np.eye(na), (len(STATES), na, na))
    p_standard = embedded(boards, matched_admittance)
    p_loads = p_standard - p_standard[:1]
    # Use a fixed characterized public anchor code independent of target. The
    # same known physical anchor applies to the five blank shots.
    gamma_anchor = np.zeros((1, codes.shape[1]), dtype=complex)
    s_anchor = load(s_empty, active, gamma_anchor)[0][0]
    u_anchor = s_to_y(s_anchor)
    p_empty = embedded(boards[0], u_anchor)
    p_anchor_each = embedded(boards, np.broadcast_to(u_anchor, (len(STATES), na, na)))
    anchor_clean = cascade_s(live_feed, y_to_s(p_anchor_each))
    clean_plane = _absolute_plane(boards[0], live_feed)
    scales = np.linalg.norm(p_loads[1:], axis=(-2, -1))
    load_migration = np.linalg.norm(p_anchor_each[1:] - p_empty - p_loads[1:], axis=(-2, -1))
    generator = np.random.default_rng(seed)
    raw, clean, declared, cal_raw, cal_noise, directions = [], [], [], [], [], []
    magnitude, degree = [], []
    for index in range(objects):
        gam = gamma_true[index]
        observed_gamma, amp, deg = _characterize(gam, codes, generator)
        target_at_q = load(s_target[index], active, gam)[0]
        target_at_instrument = clean_plane.predict(target_at_q)[0]
        target_noise = wave_noise(generator, k, na) if thermal_direction is None else thermal_direction[index]
        cal_direction = (wave_noise(generator, len(STATES), na) if calibration_direction is None
                         else calibration_direction[index])
        raw.append(target_at_instrument + timing["thermal_sigma"]*target_noise)
        clean.append(target_at_instrument)
        declared.append(observed_gamma)
        cal_raw.append(anchor_clean + timing["blank_sigma"]*cal_direction)
        cal_noise.append(cal_direction)
        directions.append(target_noise)
        magnitude.append(amp)
        degree.append(deg)
    legal = {
        "active": active, "codes": codes, "gamma_characterized": np.stack(declared),
        "target_raw": np.stack(raw), "empty_standard_raw": np.stack(cal_raw),
        "p_loads_declared": p_loads, "p_empty_anchor": p_empty,
        "off_board_y": boards[0], "feed_nominal": nominal_feed,
        "target_sigma_real": float(timing["thermal_sigma"]),
        "calibration_sigma_real": float(timing["blank_sigma"]),
        "model_sigma_real": float(model_sigma), "frequency": float(frequency),
    }
    sealed = {
        "gamma_true": gamma_true, "target_clean": np.stack(clean), "empty_standard_clean": anchor_clean,
        "feed_live": live_feed, "target_thermal_direction": np.stack(directions),
        "standard_thermal_direction": np.stack(cal_noise), "board_state_y": boards,
        "gamma_anchor": gamma_anchor, "gamma_defined_amplitude_error": np.stack(magnitude),
        "gamma_defined_phase_error_deg": np.stack(degree),
    }
    _, feed_cross, _, _ = blocks(live_feed)
    raw_sigma = float(np.max(np.linalg.svd(np.stack(clean), compute_uv=False)[..., 0]))
    cross = feed_cross - np.diag(np.diag(feed_cross))
    contract = {
        "snr_db": snr, "ron_ohm": ron, "loss_db": loss, "n_active": na, "k": k,
        "frequency_relative": frequency, "cap_bypass_ff": bypass_ff,
        "seed": seed, "scope": "full dense archived Regime-II circuit model with Maxwell DUT",
        "calibration_acquisition": "five blank standards, matched hidden anchor, one frozen chart on all target codes",
        "timing": timing, "p_characterization_load_migration_rel": (load_migration / scales).tolist(),
        "raw_passive_sigma_max": raw_sigma,
        "raw_minimum_power_defect": 1 - raw_sigma**2,
        "maximum_board_state_sigma": float(np.max(np.linalg.svd(y_to_s(boards), compute_uv=False)[..., 0])),
        "true_gamma_max": float(np.max(abs(gamma_true))),
        "characterized_gamma_max": float(np.max(abs(legal["gamma_characterized"]))),
        "feed_passive_sigma_max": float(np.linalg.svd(live_feed, compute_uv=False)[0]),
        "feed_open_matched_crosstalk_max_db": float(20*np.log10(max(np.max(abs(cross)), 1e-30))),
        "max_phase_characterization_error_degree": float(np.max(abs(np.stack(degree)))),
        "max_magnitude_characterization_error_fraction": float(np.max(abs(np.stack(magnitude)))),
        "codebook_distinct": int(np.unique(codes, axis=0).shape[0]),
        "same_noise_source_all_arms": True,
        "target_noise_direction": "restored frozen campaign" if thermal_direction is not None else "seeded replay",
        "standard_noise_direction": "first five restored frozen campaign directions"
        if calibration_direction is not None else "seeded replay",
    }
    return legal, sealed, contract


def _chart_for_arm(session, sealed, index, method):
    if method.startswith("native"):
        return _fit_native_plane(session, index)
    feed_s = sealed["feed_live"] if method.startswith("oracle") else session["feed_nominal"]
    return _absolute_plane(session["off_board_y"], feed_s), None


def fit_arm(
    model, legal, index, method, *, sealed=None, x0=.12, prior=.75, smooth_prior=.55,
    max_nfev=45, max_seconds=12.0,
):
    """Fit one material with the archived bounded raw-wave optimizer.

    Non-oracle arms only need the legal input. The native true-switch arm is
    a declared offline control that receives hidden switch truth.
    """
    if method not in ARMS:
        raise ValueError(f"Unknown bridge arm {method}")
    oracle_scope = method.startswith("oracle") or method == "native_true_gamma"
    if oracle_scope and sealed is None:
        raise ValueError("Offline truth must be explicitly supplied for oracle arms")
    start, cpu_start = perf_counter(), process_time()
    plane, calibration = _chart_for_arm(legal, sealed, index, method)
    calibrate_s = perf_counter() - start
    gamma_source = sealed["gamma_true"] if method in ("native_true_gamma", "oracle_true_gamma") else legal["gamma_characterized"]
    gamma = gamma_source[index]
    active = legal["active"]
    sigma = float(np.hypot(legal["target_sigma_real"], legal["model_sigma_real"]))
    target = _Waves(legal["target_raw"][index], sigma, len(active))
    material = _material_problem(model, x0, (0.0, 4.0), prior, smooth_prior)
    volume_calls = 0

    def objective(scattering, derivative):
        nonlocal volume_calls
        volume_calls += 1
        at_q, local_jacobian = load(scattering, active, gamma, derivative)
        raw, raw_jacobian = plane.predict(at_q, local_jacobian)
        return target.residual(raw), target.jacobian(raw_jacobian), raw

    run = _solve_material(model, objective, material, start, _deadline(start, max_seconds), max_nfev)
    result = _result(method, run, len(material[0]), start, np.zeros(len(active), dtype=complex))
    solver_elapsed = result["seconds"]
    result["in_budget"] = solver_elapsed <= max_seconds
    result["prefix_fallback"] = False
    result["prefix_time"] = None
    result["prefix_replay_seconds"] = 0.0
    if not result["in_budget"]:
        valid = [row for row in run.trace if row["elapsed"] <= max_seconds and "x" in row]
        if valid:
            best = min(valid, key=lambda row: row["objective_sse"])
            replay_started = perf_counter()
            x = np.asarray(best["x"])
            scattering = z_to_s(model.forward(x)[0])[0]
            prediction = plane.predict(load(scattering, active, gamma)[0])[0]
            result.update(x=x, S=scattering, prediction=prediction, in_budget=True,
                          prefix_fallback=True, prefix_time=best["elapsed"],
                          prefix_replay_seconds=perf_counter()-replay_started,
                          data_sse=best["data_sse"], success=False,
                          stop="wall-clock limit, saved in-budget material prefix")
        else:
            result.update(success=False,
                          stop="no physical material evaluation completed within the wall-clock limit")
    result.update(
        calibration=calibration, calibration_seconds=calibrate_s,
        process_cpu_seconds=process_time() - cpu_start,
        oracle_scope=oracle_scope, budget_overrun=max(0.0, solver_elapsed-max_seconds),
        fit_sigma_real=sigma,
        full_wave_material_tangent_calls=volume_calls,
        schur_code_reductions=volume_calls * len(gamma),
        right_hand_sides_per_nonempty_body_solve=int(model.ports),
    )
    return result


def _read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _py_value(value):
    if isinstance(value, dict):
        return {key: _py_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_py_value(item) for item in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return _py_value(value.tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(_py_value(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _window_input(source, condition):
    public, withheld = _read_npz(source/"legal.npz"), _read_npz(source/"sealed.npz")
    contract = json.loads((source/"contract.json").read_text())
    settings = contract["conditions"][condition]
    if settings["method"] != "switch":
        raise ValueError("The bridge must replay a three-state switch condition")
    na, k = settings["na"], settings["k"]
    prefix = f"p{na}"
    active, codes = public[f"{prefix}_active"], public[f"{prefix}_code"][:k]
    gamma_true = withheld[f"{condition}_gamma"]
    s_empty = z_to_s(public["z_empty_fine"])[0]
    thermal = (
        public[f"{condition}_raw"] - withheld[f"{condition}_wave_clean"]
    ) / settings["thermal_sigma"]
    blank_codes = public[f"{prefix}_code_blank"]
    declared_blank = public[f"{condition}_gamma_blank"]
    nominal_without_extra_loss = loads(blank_codes, ron=settings["ron"])
    reflected_attenuation = (np.vdot(nominal_without_extra_loss, declared_blank)
                             / np.vdot(nominal_without_extra_loss, nominal_without_extra_loss)).real
    if not np.allclose(declared_blank, reflected_attenuation*nominal_without_extra_loss,
                       rtol=1e-10, atol=1e-12):
        raise ValueError("Archived nominal blank gamma does not match the passive bank's common attenuation")
    true_blank = np.stack([
        load(s_empty, active, reflected_attenuation*loads(
            blank_codes, ron=settings["ron"], tolerance=tolerance,
        ))[0] for tolerance in withheld[f"{prefix}_tolerance"]
    ])
    blank_direction = (
        (public[f"{condition}_blank"] - true_blank) / settings["blank_sigma"]
    )[:, :len(STATES)]
    return public, withheld, contract, settings, active, codes, gamma_true, thermal, blank_direction


def _observation_ids(geometry, condition, parents, loss_convention, bypass_ff, seed):
    loss_tag = "oneway" if loss_convention.startswith("one-way") else "reflected"
    variant = f"{loss_tag}_C{bypass_ff:g}_{seed}"
    return [f"pmhq09_bridge_{geometry}_{condition}_{variant}_{name}" for name in parents]


def prepare_window(source, condition, destination, bypass_ff=0.0, seed=SEED+881200):
    """Prepare immutable bridge packets using the same physical truth and thermal directions."""
    started = perf_counter()
    p, s, base_contract, setting, active, codes, gamma, raw_noise, cal_noise = _window_input(source, condition)
    loss_convention = base_contract.get("loss_convention")
    if base_contract["geometry"] != "weak" and loss_convention is None:
        raise ValueError("A strong-geometry bridge requires the stamped one-way-loss campaign")
    loss_convention = loss_convention or "provisional parent reflected-wave magnitude loss"
    # Use the public nominal hardware and development case to propagate the
    # parent model discrepancy to the instrument-wave metric before fitting.
    board, nominal, _ = _hardware(1.0, len(active), bypass_ff)
    nominal_plane = _absolute_plane(board[0], nominal)
    s_dev = z_to_s(p["z_dev_fine"])[0]
    z_dev_coarse = p["z_dev_coarse"] + p["z_empty_fine"] - p["z_empty_coarse"]
    s_dev_coarse = z_to_s(z_dev_coarse)[0]
    nominal_gamma = p[f"{condition}_gamma"]
    pred_ref, pred_model = [
        nominal_plane.predict(load(stimulus, active, nominal_gamma)[0])[0]
        for stimulus in (s_dev, s_dev_coarse)
    ]
    model_sigma = rms(upper(pred_ref - pred_model)) / np.sqrt(2)
    legal, sealed, bridge_contract = capture(
        z_to_s(p["z_empty_fine"])[0], s["s_train_clean"], active, codes, gamma,
        snr=setting["snr"], ron=setting["ron"], loss=setting["loss"], model_sigma=model_sigma,
        bypass_ff=bypass_ff, seed=seed, thermal_direction=raw_noise, calibration_direction=cal_noise,
    )
    legal.update({key: p[key] for key in ("objects", "axes", "z_empty_coarse", "z_empty_fine")})
    sealed["s_target_scoring"] = s["s_train_clean"]
    artifact_relative = lambda path: str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path.resolve())
    bridge_contract.update(
        observation_ids=_observation_ids(base_contract["geometry"], condition, p["objects"], loss_convention,
                                         bypass_ff, seed),
        parents=p["objects"].tolist(), source=artifact_relative(source), source_condition=condition,
        geometry=base_contract["geometry"], geometry_config=base_contract["geometry_config"],
        model_matched=base_contract["model_matched"], parent_timing=setting,
        loss_convention=loss_convention,
        model_sigma_real=float(model_sigma), parent_q_model_sigma_real=float(setting["model_sigma"]),
        preparation_wall_s=perf_counter()-started,
    )
    destination.mkdir(parents=True, exist_ok=True)
    if (destination/"bridge_contract.json").is_file():
        previous = json.loads((destination/"bridge_contract.json").read_text())
        identity = ("source", "source_condition", "cap_bypass_ff", "seed", "loss_convention",
                    "geometry_config", "model_matched", "observation_ids")
        if any(previous.get(key) != bridge_contract[key] for key in identity):
            raise ValueError("The destination contains a different frozen bridge packet")
        stored = _read_npz(destination/"bridge_legal.npz")
        identity_arrays = ("active", "codes", "off_board_y", "gamma_characterized",
                           "target_raw", "empty_standard_raw", "p_empty_anchor")
        if any(stored[key].shape != np.shape(legal[key]) or
               not np.allclose(stored[key], legal[key], rtol=0.0, atol=1e-13)
               for key in identity_arrays):
            raise ValueError("The legal arrays differ. Choose a separate bridge output directory")
        return
    save_npz(destination/"bridge_legal.npz", legal)
    save_npz(destination/"bridge_sealed.npz", sealed)
    _write_json(destination/"bridge_contract.json", bridge_contract)


def _source_path(contract):
    path = Path(contract["source"])
    return path if path.is_absolute() else ROOT/path


def _setup_fit(directory, require_truth):
    from window import make_model

    legal = _read_npz(directory/"bridge_legal.npz")
    sealed = _read_npz(directory/"bridge_sealed.npz") if require_truth else None
    contract = json.loads((directory/"bridge_contract.json").read_text())
    native = make_model(contract["geometry"], geometry_config=contract["geometry_config"])
    model = EmptyCalibratedModel(native, legal["z_empty_fine"]-legal["z_empty_coarse"])
    return legal, sealed, contract, model


def _fit_path(directory, method, index):
    return directory/"fits"/f"{method}__{index:02d}.npz"


def run_fit(directory, indices, arms, max_nfev, max_seconds):
    literal_methods = set(arms)
    privileged = bool(literal_methods & {"oracle_true_gamma", "oracle_characterized_gamma", "native_true_gamma"})
    legal, sealed, contract, model = _setup_fit(directory, privileged)
    (directory/"fits").mkdir(exist_ok=True)
    run_config = {"max_nfev": max_nfev, "max_seconds": max_seconds}
    config_path = directory/"fit_contract.json"
    if config_path.is_file() and json.loads(config_path.read_text()) != run_config:
        raise ValueError("Use a separate artifact directory for another fit budget")
    _write_json(config_path, run_config)
    for index in (range(len(legal["objects"])) if indices is None else indices):
        # Rotate arm order over objects to share contemporaneous system load.
        order = tuple(arms[index % len(arms):]) + tuple(arms[:index % len(arms)])
        for method in order:
            path = _fit_path(directory, method, index)
            if path.is_file():
                continue
            try:
                allowed = None if method in ("native_5plus1", "stale_characterized_gamma") else sealed
                fit = fit_arm(model, legal, index, method, sealed=allowed,
                              max_nfev=max_nfev, max_seconds=max_seconds)
                arrays = {key: fit[key] for key in ("x", "S", "prediction", "log_d")}
                receipt = {key: value for key, value in fit.items() if key not in arrays}
                arrays["receipt"] = json.dumps(_py_value(receipt), ensure_ascii=False, allow_nan=False)
                if not all(np.isfinite(value).all() for key, value in arrays.items() if key != "receipt"):
                    raise ArithmeticError("Nonfinite inversion endpoint")
                save_npz(path, arrays)
                print(method, str(legal["objects"][index]), fit["nfev"], f'{fit["seconds"]:.3f}s', fit["stop"],
                      flush=True)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
                _write_json(path.with_suffix(".error.json"), {"method": method, "index": index, "error": str(exc)})
                print(method, str(legal["objects"][index]), "FAILED", str(exc), flush=True)


class _HoldoutScorer:
    def __init__(self, contract, sealed):
        from window import make_model

        self.h1 = make_model(contract["geometry"], holdout=True, geometry_config=contract["geometry_config"])
        self.h2 = make_model(contract["geometry"], H2_FREQUENCY, geometry_config=contract["geometry_config"])
        self.h1_offset = sealed["z_h1_empty"] - self.h1.forward(np.zeros(self.h1.shape))[0]
        self.h2_offset = sealed["z_h2_empty"] - self.h2.forward(np.zeros(self.h2.shape))[0]
        self.h1_indices = tuple(sealed["h1_obs_indices"])
        self.h2_active = sealed["h2_active"]
        self.h2_gamma = sealed["h2_gamma"]

    def predict(self, material):
        a = z_to_s(self.h1.forward(material)[0] + self.h1_offset)[0]
        b = z_to_s(self.h2.forward(material)[0] + self.h2_offset)[0]
        return a[self.h1_indices], load(b, self.h2_active, self.h2_gamma)[0]


def _cell_volume(legal):
    axes = legal["axes"]
    return float(np.prod([abs(line[1]-line[0]) for line in axes]))


def _receipt_metrics(legal, sealed, index, method, fit):
    ref = sealed["target_clean"][index]
    noisy = legal["target_raw"][index]
    data = fit["prediction"]
    noise_rms = rms(upper(noisy-ref))
    plane, audit = _chart_for_arm(legal, sealed if method != "native_5plus1" else None, index, method)
    gamma = sealed["gamma_true"] if method in ("native_true_gamma", "oracle_true_gamma") else legal["gamma_characterized"]
    q_truth = load(sealed["s_target_scoring"][index], legal["active"], gamma[index])[0]
    truth_input_rms = rms(upper(plane.predict(q_truth)[0]-ref))
    return {
        "train_clean_rms": rms(upper(data-ref)),
        "train_noisy_rms": rms(upper(data-noisy)),
        "train_thermal_rms": noise_rms,
        "instrument_mismatch_at_fine_truth_rms": truth_input_rms,
        "instrument_mismatch_at_fine_truth_over_sigma_complex": truth_input_rms
        / (np.sqrt(2)*float(legal["target_sigma_real"])),
        "calibration_condition": None if audit is None else audit["jacobian_condition"],
        "calibration_fit_raw_rms": None if audit is None else audit["raw_wave_rms"],
    }


def run_score(directory, indices, arms):
    legal = _read_npz(directory/"bridge_legal.npz")
    sealed = _read_npz(directory/"bridge_sealed.npz")
    contract = json.loads((directory/"bridge_contract.json").read_text())
    independently_sealed = _read_npz(_source_path(contract)/"sealed.npz")
    scorer = _HoldoutScorer(contract, independently_sealed)
    truth = independently_sealed["truth"]
    results, raw_arrays, errors = [], {}, []
    source = _source_path(contract)
    cell = json.loads((source/"contract.json").read_text())["conditions"][contract["source_condition"]]
    parent_paths = {
        "native": (contract["source_condition"], "native"),
        "full": (cell["full"], "full"),
        "static": (cell["static"], "static"),
        "virtual": (contract["source_condition"], "virtual"),
    }
    original_results = {key: [] for key in parent_paths}
    cell_volume = _cell_volume(legal)

    for index in (range(len(legal["objects"])) if indices is None else indices):
        for key, (condition, method) in parent_paths.items():
            baseline = source/"fits"/f"{condition}__{method}__{index:02d}.npz"
            if not baseline.is_file():
                continue
            pristine = _read_npz(baseline)
            original_receipt = json.loads(pristine["receipt"].item())
            if not original_receipt.get("in_budget", True):
                continue
            estimate = pristine["x"].reshape(truth.shape[1:])
            h1, h2 = scorer.predict(estimate)
            original_results[key].append(dict(
                index=index, object_id=str(legal["objects"][index]),
                **material_metrics(estimate, truth[index], cell_volume),
                **holdout_metrics("h1", h1, independently_sealed, index),
                **holdout_metrics("h2", h2, independently_sealed, index, triangle=True),
                solve_seconds=original_receipt["solver_seconds"],
            ))
            if key == "native":
                raw_arrays[f"parent_ideal_chain__{index:02d}__x"] = estimate
                raw_arrays[f"parent_ideal_chain__{index:02d}__H1"] = h1
                raw_arrays[f"parent_ideal_chain__{index:02d}__H2"] = h2
        for method in arms:
            path = _fit_path(directory, method, index)
            if not path.is_file():
                errors.append({"method": method, "index": index, "error": "endpoint missing"})
                continue
            fit = _read_npz(path)
            material = fit["x"].reshape(truth.shape[1:])
            h1, h2 = scorer.predict(material)
            record = json.loads(fit["receipt"].item())
            if not record.get("in_budget", record["budget_overrun"] == 0.0):
                errors.append({"method": method, "index": index, "error": "no endpoint within budget"})
                continue
            train = _receipt_metrics(legal, sealed, index, method, fit)
            row = {
                "index": index, "object_id": str(legal["objects"][index]), "method": method,
                "compound_observation_id": contract["observation_ids"][index],
                **material_metrics(material, truth[index], _cell_volume(legal)),
                **holdout_metrics("h1", h1, independently_sealed, index),
                **holdout_metrics("h2", h2, independently_sealed, index, triangle=True),
                **train,
            }
            for name in ("h1", "h2"):
                for target in ("clean", "noisy"):
                    row[f"{name}_{target}_over_sigma_complex"] = (
                        row[f"{name}_{target}_rms"] / (np.sqrt(2) * HOLDOUT_SIGMA)
                    )
            row.update({key: record[key] for key in ("seconds", "process_cpu_seconds", "calibration_seconds",
                                                    "budget_overrun", "stop", "nfev", "success", "oracle_scope")})
            row["full_wave_material_tangent_calls"] = record.get("full_wave_material_tangent_calls", record["nfev"])
            row["schur_code_reductions"] = record.get("schur_code_reductions", record["nfev"]*contract["k"])
            row["prefix_fallback"] = record.get("prefix_fallback", False)
            row["prefix_time"] = record.get("prefix_time")
            row["prefix_replay_seconds"] = record.get("prefix_replay_seconds", 0.0)
            results.append(row)
            raw_arrays[f"{method}__{index:02d}__x"] = material
            raw_arrays[f"{method}__{index:02d}__H1"] = h1
            raw_arrays[f"{method}__{index:02d}__H2"] = h2
            raw_arrays[f"{method}__{index:02d}__training_prediction"] = fit["prediction"]
    _summarize(directory, results, contract, raw_arrays, errors, original_results)
    return results


def _summarize(directory, rows, contract, arrays, errors, original_results):
    measured = (
        "rel_l2", "iou", "inside_rel_l2", "bg_rms", "h1_clean_rms", "h2_clean_rms",
        "h1_noisy_rms", "h2_noisy_rms", "h1_clean_over_sigma_complex", "h2_clean_over_sigma_complex",
        "train_clean_rms", "train_noisy_rms", "instrument_mismatch_at_fine_truth_rms",
        "seconds", "process_cpu_seconds", "calibration_seconds",
    )
    arm_summary, paired = {}, {}
    oracle_by_id = {row["object_id"]: row for row in rows if row["method"] == "oracle_true_gamma"}
    for method in ARMS:
        current = [row for row in rows if row["method"] == method]
        if not current:
            continue
        arm_summary[method] = {
            "n": len(current),
            "medians": {key: float(np.median([row[key] for row in current])) for key in measured},
        }
        pairs = [(row, oracle_by_id[row["object_id"]]) for row in current if row["object_id"] in oracle_by_id]
        if not pairs:
            continue
        paired[method] = {
            "n": len(pairs),
            "median_deltas": {key: float(np.median([row[key]-oracle[key] for row, oracle in pairs]))
                             for key in measured},
            "near_oracle_material_count": sum(
                row["rel_l2"]-oracle["rel_l2"] <= .08 and oracle["iou"]-row["iou"] <= .08
                for row, oracle in pairs
            ),
        }
    end_to_end, benchmark = {}, {}
    pristine = {row["object_id"]: row for row in original_results["native"]}
    original_by_id = {
        name: {row["object_id"]: row for row in values} for name, values in original_results.items()
    }
    physical = ("rel_l2", "iou", "h1_clean_rms", "h2_clean_rms", "h1_noisy_rms", "h2_noisy_rms")
    for method in ARMS:
        matched = [(row, pristine[row["object_id"]]) for row in rows
                   if row["method"] == method and row["object_id"] in pristine]
        if matched:
            end_to_end[method] = {
                "n": len(matched),
                "median_deltas": {metric: float(np.median([now[metric] - ideal[metric] for now, ideal in matched]))
                                  for metric in physical},
                "near_parent_ideal_material_count": sum(
                    now["rel_l2"]-ideal["rel_l2"] <= .08 and ideal["iou"]-now["iou"] <= .08
                    for now, ideal in matched
                ),
            }
    for method in ARMS:
        values = [r for r in rows if r["method"] == method]
        comparison = []
        for row in values:
            object_id = row["object_id"]
            if any(object_id not in original_by_id[name] for name in ("full", "static", "virtual")):
                continue
            full, static, virtual = [original_by_id[name][object_id] for name in ("full", "static", "virtual")]
            near = row["rel_l2"] - full["rel_l2"] <= .08 and full["iou"] - row["iou"] <= .08
            held = all(
                row[metric] < static[metric] and row[metric] < virtual[metric]
                for metric in ("h1_clean_rms", "h2_clean_rms", "h1_noisy_rms", "h2_noisy_rms")
            )
            comparison.append({"object_id": object_id, "near_full_material": near,
                               "h1_h2_lower_than_ideal_chain_static_and_virtual": held,
                               "joint": near and held})
        if comparison:
            benchmark[method] = {"n": len(comparison), "objects": comparison,
                                 **{key: sum(item[key] for item in comparison) for key in comparison[0]
                                    if key != "object_id"}}
    result = {
        "contract": contract, "by_method": arm_summary, "paired_against_oracle_true_gamma": paired,
        "paired_against_unchanged_parent_ideal_raw_chain": end_to_end,
        "parent_ideal_chain": original_results["native"],
        "original_unperturbed_references": original_results,
        "original_gate_replay": benchmark, "rows": rows, "errors": errors,
    }
    _write_json(directory/"bridge_scores.json", result)
    if arrays:
        save_npz(directory/"bridge_score_arrays.npz", arrays)
    if rows:
        with (directory/"bridge_scores.csv").open("w", newline="") as fd:
            writer = csv.DictWriter(fd, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def self_test():
    rng = np.random.default_rng(SEED)
    report = []
    for n in (2, 4):
        board, _, live = _hardware(1., n, 0.)
        plane = _absolute_plane(board[0], live)
        bare = .04 * sym(rng.standard_normal((3, n, n)) + 1j*rng.standard_normal((3, n, n)))
        perturb = sym(rng.standard_normal((n, n)) + 1j*rng.standard_normal((n, n)))
        expected = cascade_s(live, y_to_s(embedded(board[0], s_to_y(bare))))
        raw, analytic = plane.predict(bare, np.broadcast_to(perturb[:, :, None], (*bare.shape, 1)))
        epsilon = 1e-6
        finite = (plane.predict(bare+epsilon*perturb)[0] - plane.predict(bare-epsilon*perturb)[0])/(2*epsilon)
        mapping = float(np.max(abs(expected-raw)))
        tangent = float(np.linalg.norm(finite-analytic[..., 0])/np.linalg.norm(finite))
        if mapping > 1e-12 or tangent > 1e-8:
            raise ArithmeticError(f"{n}p archive cascade or raw Jacobian failure")
        report.append(dict(active_ports=n, raw_equivalence_max=mapping, jacobian_relative=tangent))
    return report


def verify_capture(directory):
    """Recompute frozen raw waves by the archived independent circuit cascade."""
    legal = _read_npz(directory/"bridge_legal.npz")
    sealed = _read_npz(directory/"bridge_sealed.npz")
    chart = json.loads((directory/"bridge_contract.json").read_text())
    raw = []
    for target, gamma in zip(sealed["s_target_scoring"], sealed["gamma_true"]):
        at_q = load(target, legal["active"], gamma)[0]
        at_p = embedded(legal["off_board_y"], s_to_y(at_q))
        raw.append(cascade_s(sealed["feed_live"], y_to_s(at_p)))
    raw = np.stack(raw)
    noisy = raw + float(legal["target_sigma_real"])*sealed["target_thermal_direction"]
    reconstructed_std = sealed["empty_standard_clean"] + (
        float(legal["calibration_sigma_real"])*sealed["standard_thermal_direction"]
    )
    ratio = legal["gamma_characterized"]/sealed["gamma_true"]
    metrics = {
        "case_count": len(raw),
        "wave_chain_max_abs": float(np.max(abs(raw-sealed["target_clean"]))),
        "target_raw_replay_max_abs": float(np.max(abs(noisy-legal["target_raw"]))),
        "standards_raw_replay_max_abs": float(np.max(abs(reconstructed_std-legal["empty_standard_raw"]))),
        "switch_amplitude_fraction_max": float(np.max(abs(abs(ratio)-1.0))),
        "switch_phase_degree_max": float(np.max(abs(np.rad2deg(np.angle(ratio))))),
        "instrument_clean_passivity_minimum": float(1-np.max(np.linalg.svd(raw,compute_uv=False)[...,0])**2),
        "total_dwell_schedule_s": sum(chart["timing"][key] for key in (
            "blank_s", "switch_s", "source_s", "target_integration_s",
        )),
    }
    if max(metrics[key] for key in ("wave_chain_max_abs", "target_raw_replay_max_abs",
                                    "standards_raw_replay_max_abs")) > 1e-11:
        raise ArithmeticError("The stored wave packet failed an independent cascade replay")
    if metrics["switch_amplitude_fraction_max"] > .00500000001 or metrics["switch_phase_degree_max"] > 2.000000001:
        raise ArithmeticError("A recorded switch perturbation exceeded the declared bounds")
    if abs(metrics["total_dwell_schedule_s"]-chart["timing"]["time_s"]) > 1e-12:
        raise ArithmeticError("The site ledger does not sum to the frozen total time")
    _write_json(directory/"bridge_validation.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "acquire", "fit", "score", "test", "verify"), default="all")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--condition")
    parser.add_argument("--out", type=Path, default=ARTIFACTS/"bridge")
    parser.add_argument("--objects", nargs="+", type=int)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--bypass-ff", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=SEED+881200)
    parser.add_argument("--max-nfev", type=int, default=45)
    parser.add_argument("--max-seconds", type=float, default=12.0)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "test":
            print(json.dumps(self_test(), indent=2))
            return
        if args.stage == "verify":
            print(json.dumps(verify_capture(args.out), indent=2))
            return
        if args.stage in ("all", "acquire"):
            if args.source is None or args.condition is None:
                parser.error("--source and --condition identify the frozen parent acquisition")
            prepare_window(args.source, args.condition, args.out, args.bypass_ff, args.seed)
        if args.stage in ("all", "fit"):
            run_fit(args.out, args.objects, args.arms, args.max_nfev, args.max_seconds)
        if args.stage in ("all", "score"):
            run_score(args.out, args.objects, args.arms)


if __name__ == "__main__":
    main()
