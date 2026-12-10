"""Paired switch-characterization sweep using immutable 3D instrument-wave captures."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / ".artifacts" / "port_maxwell_highq_parasitic_20261209"
OUT = ROOT / ".artifacts" / HERE.name / "phase_sweep"
EVIDENCE = HERE / "evidence"
sys.path[:0] = [str(ROOT / "research" / OLD.name), str(OLD / "bridge_deps")]

import bridge
from window import make_model

WINDOWS = {"closed75": ("closed_modal", 75), "near75": ("near", 75), "near80": ("near", 80)}
PHASES = (0., .25, .5, 1., 1.5, 2., 3.)
AMPS = (0., .005)
METHODS = ("oracle_characterized_gamma", "native_5plus1")
SEED = 2027002103
SCHEDULE_SEED = 20261210
BUDGET = dict(x0=.12, prior=.75, smooth_prior=.55, max_nfev=45, max_seconds=12.)
_WORKER = {}
_LIMIT = None


def _relative(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _bridge_path(window, out):
    geometry, snr = WINDOWS[window]
    name = f"bridge_{geometry}_p4_k20_s{snr}_r2_l1"
    return out / name if window == "near75" else OLD / name


def _record(out, window, file):
    return out / "packets" / window / file


def _phase_key(phase):
    if not np.isfinite(phase) or phase < 0 or phase > 3:
        raise ValueError("A phase bound must be in [0, 3] degrees")
    return f"{float(phase):.9f}".rstrip("0").rstrip(".")


def _job_path(out, job):
    window, phase, amplitude, method, index = job
    return out / "fits" / window / f"p{_phase_key(phase)}_a{amplitude:g}_{method}_{index:02d}.npz"


def _array_keys(path, requested):
    with np.load(path, allow_pickle=False) as packet:
        return {key: packet[key] for key in requested}


def _gamma(bank, phase, amplitude):
    return (bank["baseline_gamma"]
            * (1 + amplitude * bank["amplitude_unit"])
            * np.exp(1j * np.deg2rad(phase * bank["phase_unit"])))


def _freeze(path, arrays):
    if path.exists():
        previous = bridge._read_npz(path)
        if previous.keys() != arrays.keys() or any(
            not np.array_equal(previous[key], value) for key, value in arrays.items()
        ):
            raise ValueError(f"A frozen array has changed in {path}")
        return
    bridge.save_npz(path, arrays)


def prepare(out):
    """Freeze legal fit packets once, deriving declared Gamma without touching truth arrays."""
    out.mkdir(parents=True, exist_ok=True)
    records, noises, switch_banks = {}, {}, {}
    for window, (geometry, snr) in WINDOWS.items():
        directory = _bridge_path(window, out)
        if window == "near75" and not (directory / "bridge_contract.json").is_file():
            bridge.prepare_window(OLD / geometry, "p4_k20_s75_r2_l1", directory, seed=SEED)
        contract = json.loads((directory / "bridge_contract.json").read_text())
        expected = dict(geometry=geometry, snr_db=snr, n_active=4, k=20, ron_ohm=2., loss_db=1.,
                        cap_bypass_ff=0., seed=SEED)
        if any(contract[key] != value for key, value in expected.items()):
            raise ValueError(f"An observation contract differs in {window}: {expected}")
        legal = bridge._read_npz(directory / "bridge_legal.npz")
        nuisance = _array_keys(directory / "bridge_sealed.npz", (
            "gamma_true", "gamma_defined_amplitude_error", "gamma_defined_phase_error_deg",
            "target_thermal_direction", "standard_thermal_direction",
            "target_clean", "empty_standard_clean", "feed_live",
        ))
        codes = legal["codes"]
        port = np.arange(codes.shape[-1])[None, :]
        if len(legal["objects"]) != 6:
            raise ValueError("Expected six independent targets in each fixed window")
        rng = np.random.default_rng(SEED)
        for index, true in enumerate(nuisance["gamma_true"]):
            declared, amp, phase = bridge._characterize(true, codes, rng)
            for label, actual, expected_array in (
                ("gamma", legal["gamma_characterized"][index], declared),
                ("amplitude draw", nuisance["gamma_defined_amplitude_error"][index], amp),
                ("phase draw", nuisance["gamma_defined_phase_error_deg"][index], phase),
            ):
                if not np.array_equal(actual, expected_array):
                    raise ValueError(f"{label} historical replay differs in {window}, object {index}")
        bank = dict(
            baseline_gamma=nuisance["gamma_true"],
            amplitude_unit=nuisance["gamma_defined_amplitude_error"][:, port, codes] / .005,
            phase_unit=nuisance["gamma_defined_phase_error_deg"][:, port, codes] / 2.,
        )
        default_delta = float(np.max(abs(_gamma(bank, 2., .005) - legal["gamma_characterized"])))
        if default_delta > 1e-15:
            raise ValueError(f"Historical declared bank mismatch in {window}")
        # The strongest amplitude bound has the largest magnitude over this sweep.
        if np.max(abs(_gamma(bank, 3., .005))) >= 1. or np.max(abs(_gamma(bank, 0., 0.))) >= 1.:
            raise ValueError(f"An endpoint would be nonpassive in {window}")
        target_replay = (nuisance["target_clean"]
                         + legal["target_sigma_real"] * nuisance["target_thermal_direction"])
        standard_replay = (nuisance["empty_standard_clean"]
                           + legal["calibration_sigma_real"] * nuisance["standard_thermal_direction"])
        if not np.array_equal(legal["target_raw"], target_replay):
            raise ValueError(f"Frozen target waves fail noise replay in {window}")
        if not np.array_equal(legal["empty_standard_raw"], standard_replay):
            raise ValueError(f"Frozen standard waves fail noise replay in {window}")
        noises[window] = [nuisance[key] for key in ("target_thermal_direction", "standard_thermal_direction")]
        switch_banks[window] = bank
        packet = _record(out, window, "fit.npz")
        packet.parent.mkdir(parents=True, exist_ok=True)
        _freeze(packet, {**legal, **bank})
        _freeze(_record(out, window, "oracle_frontend.npz"), {"feed_live": nuisance["feed_live"]})
        # Front-end and Gamma are explicit calibration inputs. No clean targets, material
        # maps, target noise directions or held-out arrays are in either online packet.
        bridge._write_json(_record(out, window, "contract.json"), contract)
        objects = [str(value) for value in legal["objects"]]
        records[window] = {
            "capture": _relative(directory), "fit_packet": _relative(packet),
            "observation_ids": contract["observation_ids"], "object_ids": objects,
            "gamma_0p005_2deg_max_abs_against_archive": default_delta,
            "gamma_amplitude_unit_max_abs": float(np.max(abs(bank["amplitude_unit"]))),
            "gamma_phase_unit_max_abs": float(np.max(abs(bank["phase_unit"]))),
            "thermal_complex_sigma": float(np.sqrt(2) * legal["target_sigma_real"]),
            "p_blank_thermal_complex_sigma": float(np.sqrt(2) * legal["calibration_sigma_real"]),
            "model_sigma_real": float(legal["model_sigma_real"]),
            "objects": len(objects), "geometry": geometry, "snr_db": snr,
        }
        print(f"frozen {window} {_relative(directory)}", flush=True)
    primary = records["closed75"]["object_ids"]
    if any(record["object_ids"] != primary for record in records.values()):
        raise ValueError("Frozen windows no longer share the exact six ordered parent objects")
    pair_deltas = {}
    for a, b in (("closed75", "near75"), ("near75", "near80"), ("closed75", "near80")):
        pair_deltas[f"{a}_vs_{b}"] = {
            "target_noise_direction_max_abs": float(np.max(abs(noises[a][0] - noises[b][0]))),
            "standards_noise_direction_max_abs": float(np.max(abs(noises[a][1] - noises[b][1]))),
            **{f"{name}_max_abs": float(np.max(abs(switch_banks[a][name] - switch_banks[b][name])))
               for name in ("baseline_gamma", "amplitude_unit", "phase_unit")},
        }
    if any(pair["target_noise_direction_max_abs"] > 1e-9 or pair["standards_noise_direction_max_abs"] > 1e-9
           or pair["amplitude_unit_max_abs"] > 1e-14 or pair["phase_unit_max_abs"] > 1e-14
           for pair in pair_deltas.values()):
        raise ValueError(f"Archived groups are not correctly paired: {pair_deltas}")
    bridge._write_json(out / "freeze.json", {
        "coverage": records, "noise_and_switch_pair_audit": pair_deltas, "seed": SEED,
        "physical_claim": "Sensitivity to declared switch phase on frozen closed and open 3D geometries",
        "amplitude_fraction_bounds": AMPS, "phase_degree_bounds": PHASES,
        "fit": BUDGET, "material_box": [0., 4.], "endpoint_count": 504,
    })


def _init_worker():
    global _LIMIT
    _LIMIT = threadpool_limits(limits=1)


def _run_endpoint(out, job):
    window, phase, amplitude, method, index = job
    if window not in _WORKER:
        path = _record(out, window, "fit.npz")
        packet = bridge._read_npz(path)
        contract = json.loads(_record(out, window, "contract.json").read_text())
        model = make_model(contract["geometry"], geometry_config=contract["geometry_config"])
        model = bridge.EmptyCalibratedModel(model, packet["z_empty_fine"] - packet["z_empty_coarse"])
        _WORKER[window] = packet, model
    packet, model = _WORKER[window]
    legal = {key: value for key, value in packet.items()
             if key not in ("baseline_gamma", "amplitude_unit", "phase_unit")}
    legal["gamma_characterized"] = _gamma(packet, phase, amplitude)
    frontend = None
    if method == METHODS[0]:
        key = (window, "oracle_frontend")
        if key not in _WORKER:
            _WORKER[key] = bridge._read_npz(_record(out, window, "oracle_frontend.npz"))
        frontend = _WORKER[key]
    result = bridge.fit_arm(model, legal, index, method, sealed=frontend, **BUDGET)
    arrays = {key: result[key] for key in ("x", "S", "prediction", "log_d")}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ArithmeticError(f"Nonfinite inversion endpoint {job}")
    receipt = {key: value for key, value in result.items() if key not in arrays}
    receipt.update(window=window, phase_bound_deg=phase, amplitude_bound_frac=amplitude,
                   method=method, index=index, object_id=str(packet["objects"][index]))
    arrays["receipt"] = json.dumps(bridge._py_value(receipt), ensure_ascii=False, allow_nan=False)
    path = _job_path(out, job)
    bridge.save_npz(path, arrays)
    return f"{path.name} {window} nfev={result['nfev']} wall={result['seconds']:.4f} in_budget={result['in_budget']}"


def fit(out, windows, phases, amplitudes, methods, indices, workers):
    if not (out / "freeze.json").exists():
        raise ValueError("Run the prepare stage before fitting")
    if workers < 1:
        raise ValueError("Require at least one worker")
    jobs = list(product(windows, phases, amplitudes, methods, indices))
    jobs = [job for job in dict.fromkeys(jobs) if not _job_path(out, job).exists()]
    indices_randomized = np.random.default_rng(SCHEDULE_SEED).permutation(len(jobs))
    jobs = sorted((jobs[i] for i in indices_randomized),
                  key=lambda job: (job[1] not in (0., 2.) or job[2] != .005))
    if not jobs:
        print("All requested endpoint files exist", flush=True)
        return
    for window in windows:
        (out / "fits" / window).mkdir(parents=True, exist_ok=True)
    print(f"Phase fit queue n={len(jobs)} workers={workers} scheduling_seed={SCHEDULE_SEED}", flush=True)
    start = perf_counter()
    failed = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        running = {pool.submit(_run_endpoint, out, job): job for job in jobs}
        for index, future in enumerate(as_completed(running), 1):
            job = running[future]
            try:
                message = future.result()
            except Exception as exc:
                failed.append(job)
                bridge._write_json(_job_path(out, job).with_suffix(".error.json"),
                                   {"job": job, "type": type(exc).__name__, "message": str(exc)})
                message = f"FAILED {job}: {exc}"
            print(f"{index:03d}/{len(jobs)} {message}", flush=True)
    print(f"fit total wall={perf_counter() - start:.3f}s missing_due_to_errors={len(failed)}", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} phase fits failed. Endpoint errors are next to the artifacts")


def _safe_ratio(numerator, denominator):
    return numerator / denominator if denominator != 0. else None


def _score_endpoint(out, job):
    window, phase, amplitude, method, index = job
    if window not in _WORKER:
        directory = _bridge_path(window, out)
        contract = json.loads(_record(out, window, "contract.json").read_text())
        fit_packet = bridge._read_npz(_record(out, window, "fit.npz"))
        archive = bridge._read_npz(directory / "bridge_sealed.npz")
        independent = bridge._read_npz(bridge._source_path(contract) / "sealed.npz")
        scorer = bridge._HoldoutScorer(contract, independent)
        _WORKER[window] = contract, fit_packet, archive, independent, scorer
    contract, packet, archive, independent, scorer = _WORKER[window]
    identity = {
        "window": window, "geometry": contract["geometry"], "snr_db": contract["snr_db"],
        "index": index, "object_id": str(packet["objects"][index]),
        "compound_observation_id": contract["observation_ids"][index],
        "method": method, "amplitude_bound_frac": amplitude, "phase_bound_deg": phase,
    }
    path = _job_path(out, job)
    if not path.exists():
        return dict(identity, score_status="endpoint_missing")
    endpoint = bridge._read_npz(path)
    receipt = json.loads(endpoint["receipt"].item())
    if any(receipt[key] != identity[key] for key in (
        "window", "phase_bound_deg", "amplitude_bound_frac", "method", "index", "object_id",
    )):
        raise ValueError(f"Endpoint receipt mismatch: {path}")
    timings = {key: receipt.get(key) for key in (
        "seconds", "process_cpu_seconds", "calibration_seconds", "budget_overrun", "stop", "nfev", "success",
        "oracle_scope", "full_wave_material_tangent_calls", "schur_code_reductions", "prefix_fallback",
        "prefix_time", "prefix_replay_seconds",
    )}
    if not receipt["in_budget"]:
        return dict(identity, **timings, score_status="no_physical_endpoint_in_budget")
    truth = independent["truth"][index]
    estimate = endpoint["x"].reshape(truth.shape)
    h1, h2 = scorer.predict(estimate)
    legal = dict(packet, gamma_characterized=_gamma(packet, phase, amplitude))
    train = bridge._receipt_metrics(legal, archive, index, method, endpoint)
    thermal_sigma = float(np.sqrt(2) * legal["target_sigma_real"])
    holdout_sigma = float(np.sqrt(2) * bridge.HOLDOUT_SIGMA)
    plane, _ = bridge._chart_for_arm(legal, archive if method == METHODS[0] else None, index, method)
    nominal, _ = bridge._chart_for_arm(legal, None, index, "stale_characterized_gamma")
    fine_at_q = bridge.load(archive["s_target_scoring"][index], legal["active"],
                            legal["gamma_characterized"][index])[0]
    fine_at_raw = plane.predict(fine_at_q)[0]
    fine_at_raw_nominal = nominal.predict(fine_at_q)[0]
    noisy = legal["target_raw"][index]
    clean = archive["target_clean"][index]

    def rms_error(predicted, measured):
        return bridge.rms(bridge.upper(predicted - measured))

    row = {
        **identity, **timings, "score_status": "scored", "in_budget": True,
        "endpoint_artifact": _relative(path), "thermal_sigma_real": float(legal["target_sigma_real"]),
        "fit_sigma_real": receipt["fit_sigma_real"], "target_sigma_complex": thermal_sigma,
        "holdout_sigma_complex": holdout_sigma, "model_sigma_real": float(legal["model_sigma_real"]),
        **bridge.material_metrics(estimate, truth, bridge._cell_volume(legal)),
        **bridge.holdout_metrics("h1", h1, independent, index),
        **bridge.holdout_metrics("h2", h2, independent, index, triangle=True),
        **train,
        "instrument_noisy_at_fine_truth_rms": rms_error(fine_at_raw, noisy),
        "instrument_nominal_uncalibrated_at_fine_truth_rms": rms_error(fine_at_raw_nominal, clean),
        "instrument_nominal_uncalibrated_noisy_at_fine_truth_rms": rms_error(fine_at_raw_nominal, noisy),
    }
    for channel in ("h1", "h2"):
        for signal in ("clean", "noisy"):
            key = f"{channel}_{signal}"
            row[f"{key}_over_sigma_complex"] = row[f"{key}_rms"] / holdout_sigma
    for label in ("instrument_noisy_at_fine_truth", "instrument_nominal_uncalibrated_at_fine_truth",
                  "instrument_nominal_uncalibrated_noisy_at_fine_truth", "train_clean", "train_noisy",
                  "train_thermal"):
        row[f"{label}_over_sigma_complex"] = row[f"{label}_rms"] / thermal_sigma
    predictions = out / "holdout_predictions" / window / path.name
    bridge.save_npz(predictions, {"H1": h1, "H2": h2, "fine_truth_instrument": fine_at_raw,
                                  "fine_truth_nominal_instrument": fine_at_raw_nominal})
    return row


METRICS = (
    "rel_l2", "iou", "inside_rel_l2", "bg_rms", "pred_volume", "truth_volume", "volume_ratio",
    "h1_clean_rms", "h1_noisy_rms", "h2_clean_rms", "h2_noisy_rms",
    "h1_clean_over_sigma_complex", "h1_noisy_over_sigma_complex",
    "h2_clean_over_sigma_complex", "h2_noisy_over_sigma_complex",
    "h1_clean_norm", "h2_clean_norm", "h1_noisy_norm", "h2_noisy_norm",
    "instrument_mismatch_at_fine_truth_rms", "instrument_mismatch_at_fine_truth_over_sigma_complex",
    "instrument_noisy_at_fine_truth_rms", "instrument_noisy_at_fine_truth_over_sigma_complex",
    "instrument_nominal_uncalibrated_at_fine_truth_rms",
    "instrument_nominal_uncalibrated_at_fine_truth_over_sigma_complex",
    "instrument_nominal_uncalibrated_noisy_at_fine_truth_rms",
    "instrument_nominal_uncalibrated_noisy_at_fine_truth_over_sigma_complex",
    "target_sigma_complex", "holdout_sigma_complex", "thermal_sigma_real", "model_sigma_real", "fit_sigma_real",
    "train_clean_rms", "train_noisy_rms", "train_thermal_rms",
    "train_clean_over_sigma_complex", "train_noisy_over_sigma_complex", "train_thermal_over_sigma_complex",
    "calibration_condition", "calibration_fit_raw_rms", "seconds", "process_cpu_seconds",
    "calibration_seconds", "budget_overrun", "nfev", "full_wave_material_tangent_calls", "schur_code_reductions",
)
GROUP_KEYS = ("window", "phase_bound_deg", "amplitude_bound_frac", "method")


def _table(path, rows):
    if not rows:
        return
    import csv

    columns = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp.csv")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _grouped(rows):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in GROUP_KEYS), []).append(row)
    return groups


def _iqr(rows):
    output = {}
    for metric in METRICS:
        values = [row[metric] for row in rows if row.get(metric) is not None and np.isfinite(row[metric])]
        if values:
            low, mid, high = np.quantile(values, (.25, .5, .75))
        else:
            low = mid = high = None
        output.update({f"{metric}_median": mid, f"{metric}_q1": low, f"{metric}_q3": high})
    return output


def _summary(rows):
    summaries = []
    for group, endpoints in _grouped(rows).items():
        valid = [row for row in endpoints if row["score_status"] == "scored"]
        summaries.append({
            **dict(zip(GROUP_KEYS, group)), "geometry": endpoints[0]["geometry"], "snr_db": endpoints[0]["snr_db"],
            "n_expected": len(endpoints), "n_scored": len(valid),
            "n_converged": sum(row["success"] for row in valid),
            "n_prefix_fallback": sum(row["prefix_fallback"] for row in valid),
            "n_missing_or_invalid": len(endpoints) - len(valid), **_iqr(valid),
        })
    return summaries


def _phase_curves(summaries):
    groups = {}
    for point in summaries:
        if point["n_expected"] == point["n_scored"] == 6:
            group = (point["window"], point["amplitude_bound_frac"], point["method"])
            groups.setdefault(group, {})[point["phase_bound_deg"]] = point
    return {group: dict(sorted(points.items())) for group, points in groups.items()}


def _bracket(gap_left, gap_right, low, high):
    if gap_left == gap_right:
        return None
    return low - gap_left * (high - low) / (gap_right - gap_left)


def _thresholds(summaries, requested_phases):
    output = []
    for (window, amp, method), points in _phase_curves(summaries).items():
        grid = tuple(points)
        for threshold in (.45, .50):
            values = [point["rel_l2_median"] for point in points.values()]
            passes = [value <= threshold for value in values]
            flips = [(grid[i], grid[i + 1], values[i], values[i + 1])
                     for i in range(len(grid) - 1) if passes[i] != passes[i + 1]]
            first_failure = next((i for i, passes_gate in enumerate(passes) if not passes_gate), None)
            maximum_tested = max((phase for phase, passed in zip(grid, passes) if passed), default=None)
            lower = upper = linear = contiguous = None
            if not set(requested_phases).issubset(grid):
                status = "incomplete_curve"
            elif grid[0] != 0.:
                status = "zero_not_sampled"
            elif first_failure == 0:
                status = "fails_at_zero"
            elif first_failure is None:
                status = "passes_through_largest_sampled_phase"
                contiguous = grid[-1]
            else:
                status = "first_exit_bracketed"
                lower, upper = grid[first_failure - 1:first_failure + 1]
                contiguous = lower
                linear = _bracket(values[first_failure - 1] - threshold, values[first_failure] - threshold,
                                  lower, upper)
            output.append({
                "window": window, "amplitude_bound_frac": amp, "method": method, "rel_l2_gate": threshold,
                "status": status, "n_mothers_per_point": 6, "sampled_phase_count": len(points),
                "largest_passing_sampled_phase_deg": maximum_tested,
                "contiguous_passing_grid_through_deg": contiguous, "first_exit_passing_phase_deg": lower,
                "first_exit_failing_phase_deg": upper, "first_exit_secant_phase_deg": linear,
                "all_transition_brackets_phase_and_rel_l2": json.dumps(flips),
            })
    return output


def _comparisons(summaries, rows):
    curves = _phase_curves(summaries)
    tables = _grouped(row for row in rows if row["score_status"] == "scored")
    compare = []
    crossings = []
    for (closed, amp, method), points in curves.items():
        if closed != "closed75":
            continue
        for near in ("near75", "near80"):
            other = curves.get((near, amp, method), {})
            comparison = "same_75db" if near == "near75" else "cross_snr_75db_vs_80db"
            shared = sorted(points.keys() & other.keys())
            current = []
            for phase in shared:
                p, q = points[phase], other[phase]
                objects_p = {r["object_id"]: r for r in tables[(closed, phase, amp, method)]}
                objects_q = {r["object_id"]: r for r in tables[(near, phase, amp, method)]}
                ids = sorted(objects_p.keys() & objects_q.keys())
                median_difference = p["rel_l2_median"] - q["rel_l2_median"]
                row = dict(
                    open_window=near, comparison=comparison, amplitude_bound_frac=amp, method=method,
                    phase_bound_deg=phase, n_pairs=len(ids), closed_rel_l2_median=p["rel_l2_median"],
                    open_rel_l2_median=q["rel_l2_median"], closed_minus_open_rel_l2_median_gap=median_difference,
                    closed_minus_open_rel_l2_median_paired_gap=np.median([
                        objects_p[mother]["rel_l2"] - objects_q[mother]["rel_l2"] for mother in ids
                    ]),
                )
                if 0. in points and 0. in other:
                    zero_p = {r["object_id"]: r for r in tables[(closed, 0., amp, method)]}
                    zero_q = {r["object_id"]: r for r in tables[(near, 0., amp, method)]}
                    for label, metric in (
                        ("rel_l2", "rel_l2"), ("iou", "iou"),
                        ("instrument", "instrument_mismatch_at_fine_truth_over_sigma_complex"),
                        ("instrument_raw_rms", "instrument_mismatch_at_fine_truth_rms"),
                    ):
                        closed_delta = p[f"{metric}_median"] - points[0.][f"{metric}_median"]
                        open_delta = q[f"{metric}_median"] - other[0.][f"{metric}_median"]
                        paired_p = float(np.median([objects_p[m][metric] - zero_p[m][metric] for m in ids]))
                        paired_q = float(np.median([objects_q[m][metric] - zero_q[m][metric] for m in ids]))
                        row.update({
                            f"closed_{label}_median_increase_from_zero": closed_delta,
                            f"open_{label}_median_increase_from_zero": open_delta,
                            f"closed_over_open_{label}_median_increase_ratio": _safe_ratio(closed_delta, open_delta),
                            f"closed_{label}_median_paired_increase_from_zero": paired_p,
                            f"open_{label}_median_paired_increase_from_zero": paired_q,
                            f"closed_over_open_{label}_median_paired_increase_ratio": _safe_ratio(paired_p, paired_q),
                        })
                compare.append(row)
                current.append((phase, median_difference, row["closed_minus_open_rel_l2_median_paired_gap"]))
            for column, statistic in ((1, "gap_of_medians"), (2, "median_of_paired_gaps")):
                changes = []
                for left, right in zip(current[:-1], current[1:]):
                    if left[column] * right[column] < 0.:
                        changes.append((left[0], right[0], left[column], right[column],
                                        _bracket(left[column], right[column], left[0], right[0])))
                exact = [(p[0], p[0], 0., 0., p[0]) for p in current if p[column] == 0.]
                intervals = sorted(changes + exact)
                common = dict(open_window=near, comparison=comparison, amplitude_bound_frac=amp, method=method,
                              gap_statistic=statistic, n_shared_grid_phases=len(current))
                for low, high, left_gap, right_gap, secant in intervals:
                    crossings.append(dict(common, status="tie_at_sample" if low == high else "sign_change_bracketed",
                                          lower_phase_deg=low, upper_phase_deg=high, lower_gap=left_gap,
                                          upper_gap=right_gap, secant_phase_deg=secant))
                if not intervals:
                    crossings.append(dict(common, status="no_crossing_in_sampled_grid"))
    return compare, crossings


def _historical_references(out, windows, indices):
    """Preserve ideal-chain baselines and archived bridge arms in their original contracts."""
    results = []
    for window in windows:
        directory = _bridge_path(window, out)
        contract = json.loads(_record(out, window, "contract.json").read_text())
        historical = directory / "bridge_scores.json"
        source = bridge._source_path(contract)
        permitted = set(indices)
        if historical.exists():
            report = json.loads(historical.read_text())
            for method, rows in report["original_unperturbed_references"].items():
                for row in rows:
                    if row["index"] in permitted:
                        results.append(dict(window=window, reference_source=_relative(historical), method=method,
                                            reference_contract="unchanged_original_ideal_raw_chain", **row))
            for row in report["rows"]:
                if row["index"] in permitted:
                    results.append(dict(window=window, reference_source=_relative(historical),
                                        reference_contract="archived_full_hardware_bridge_2deg_0p005", **row))
            continue
        # A fresh hardware bridge score is needed only for the matched 75 dB open control.
        # Its ideal-chain parent endpoints already exist and are rescored with the old scorer.
        legal = bridge._read_npz(_record(out, window, "fit.npz"))
        independent = bridge._read_npz(source / "sealed.npz")
        scorer = bridge._HoldoutScorer(contract, independent)
        condition = contract["source_condition"]
        config = json.loads((source / "contract.json").read_text())["conditions"][condition]
        for method, name in (("native", condition), ("full", config["full"]),
                             ("static", config["static"]), ("virtual", condition)):
            for index in indices:
                path = source / "fits" / f"{name}__{method}__{index:02d}.npz"
                if not path.exists():
                    continue
                fit = bridge._read_npz(path)
                receipt = json.loads(fit["receipt"].item())
                if not receipt.get("in_budget", True):
                    continue
                truth = independent["truth"][index]
                estimate = fit["x"].reshape(truth.shape)
                h1, h2 = scorer.predict(estimate)
                results.append(dict(
                    window=window, reference_contract="unchanged_original_ideal_raw_chain",
                    reference_source=_relative(path), index=index, method=method, object_id=str(legal["objects"][index]),
                    solve_seconds=receipt["solver_seconds"],
                    **bridge.material_metrics(estimate, truth, bridge._cell_volume(legal)),
                    **bridge.holdout_metrics("h1", h1, independent, index),
                    **bridge.holdout_metrics("h2", h2, independent, index, triangle=True),
                ))
    return results


def _archive_replay(rows, references):
    historical = {
        (row["window"], row["method"], row["object_id"]): row
        for row in references
        if row["reference_contract"] == "archived_full_hardware_bridge_2deg_0p005"
    }
    replay = []
    for row in rows:
        if row["phase_bound_deg"] != 2. or row["amplitude_bound_frac"] != .005:
            continue
        key = (row["window"], row["method"], row["object_id"])
        old = historical.get(key)
        if not old or row["score_status"] != "scored":
            continue
        metrics = ("rel_l2", "iou", "h1_clean_rms", "h1_noisy_rms", "h2_clean_rms", "h2_noisy_rms",
                   "instrument_mismatch_at_fine_truth_over_sigma_complex")
        replay.append({
            "window": key[0], "method": key[1], "object_id": key[2], "index": row["index"],
            "full_observation_id": row["compound_observation_id"],
            **{f"{metric}_ours_minus_archive": row[metric] - old[metric] for metric in metrics},
            "nfev_ours": row["nfev"], "nfev_archive": old["nfev"],
        })
    return replay


def _subset_directory(out, windows, phases, amplitudes, methods, indices):
    phase_names = "-".join(_phase_key(phase) for phase in phases)
    if len(phase_names) > 60:
        phase_names = f"{_phase_key(min(phases))}-to-{_phase_key(max(phases))}-n{len(phases)}"
    names = ("-".join(windows), f"phase{phase_names}",
             "amp" + "-".join(f"{bound:g}" for bound in amplitudes),
             "-".join("oracle" if method == METHODS[0] else "native" for method in methods),
             "objects" + "-".join(str(index) for index in indices))
    base = out / "subset_evidence" / "_".join(names)
    selection = dict(windows=list(windows), phases=list(phases), amplitudes=list(amplitudes),
                     methods=list(methods), indices=list(indices))
    directory = base
    number = 1
    while (directory / "selection.json").exists():
        if json.loads((directory / "selection.json").read_text()) == selection:
            return directory
        number += 1
        directory = base.with_name(f"{base.name}_run{number}")
    directory.mkdir(parents=True, exist_ok=True)
    bridge._write_json(directory / "selection.json", selection)
    return directory


def score(out, evidence, windows, phases, amplitudes, methods, indices, workers, allow_partial):
    jobs = list(product(windows, phases, amplitudes, methods, indices))
    missing = [job for job in jobs if not _job_path(out, job).exists()]
    if missing and not allow_partial:
        raise ValueError(f"{len(missing)} requested endpoints missing, e.g. {missing[0]}")
    for window in windows:
        (out / "holdout_predictions" / window).mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        rows = list(pool.map(_score_endpoint, [out] * len(jobs), jobs, chunksize=2))
    summaries = _summary(rows)
    thresholds = _thresholds(summaries, phases)
    comparisons, crossings = _comparisons(summaries, rows)
    full_grid = (tuple(windows) == tuple(WINDOWS) and tuple(phases) == PHASES and tuple(amplitudes) == AMPS
                 and tuple(methods) == METHODS and tuple(indices) == tuple(range(6)))
    if missing or (evidence == EVIDENCE and not full_grid):
        evidence = _subset_directory(out, windows, phases, amplitudes, methods, indices)
    evidence.mkdir(parents=True, exist_ok=True)
    paths = {
        "phase_q_sensitivity_objects": rows, "phase_q_sensitivity": summaries,
        "phase_q_sensitivity_thresholds": thresholds, "phase_q_sensitivity_pairs": comparisons,
        "phase_q_sensitivity_crossings": crossings,
    }
    if not missing:
        references = _historical_references(out, windows, indices)
        paths["phase_q_sensitivity_references"] = references
        paths["phase_q_sensitivity_archive_replay"] = _archive_replay(rows, references)
    for label, records in paths.items():
        _table(evidence / f"{label}.csv", records)
    scored = sum(row["score_status"] == "scored" for row in rows)
    print(f"phase scored={scored}/{len(rows)} summaries={len(summaries)} wall={perf_counter()-start:.3f}s "
          f"export={_relative(evidence)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "score", "all"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--windows", nargs="+", choices=WINDOWS, default=tuple(WINDOWS))
    parser.add_argument("--phases", nargs="+", type=float, default=PHASES)
    parser.add_argument("--amplitudes", nargs="+", type=float, choices=AMPS, default=AMPS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--objects", nargs="+", type=int, choices=range(6), default=range(6))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    phases = tuple(dict.fromkeys(float(_phase_key(phase)) for phase in args.phases))
    windows = tuple(dict.fromkeys(args.windows))
    amplitudes = tuple(dict.fromkeys(args.amplitudes))
    methods = tuple(dict.fromkeys(args.methods))
    objects = tuple(dict.fromkeys(args.objects))
    if args.workers < 1:
        parser.error("--workers must be positive")
    with threadpool_limits(limits=1):
        if args.stage in ("prepare", "all"):
            prepare(args.out)
        if args.stage in ("fit", "all"):
            fit(args.out, windows, phases, amplitudes, methods, objects, args.workers)
        if args.stage in ("score", "all"):
            score(args.out, args.evidence, windows, phases, amplitudes, methods, objects,
                  args.workers, args.allow_partial)


if __name__ == "__main__":
    main()
