"""Offline board characterization and blind VNA inference.

Commands and manifest contracts are in REPRODUCE_ZH.md and SOP_ZH.md.
"""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from calibration import fit_chart, embedded, recover_series, unembed
from touchstone_io import (
    Z0, blocks, cascade_s, deembed_s, read_network, read_s, s_to_y, same_grid,
    solve_checked, sym, uncoupled_fixture, write_s, y_to_s,
)

STATES = ("off", "g", "two_g", "label", "ring")
SERIES = "series"
WITNESS = "series_witness"
PASSIVE_TOL = 5e-12
WAVE_FLOOR = 1e-8


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    def json_value(item):
        if isinstance(item, dict):
            return {key: json_value(element) for key, element in item.items()}
        if isinstance(item, (tuple, list)):
            return [json_value(element) for element in item]
        if isinstance(item, (np.ndarray, np.generic)):
            return json_value(item.tolist())
        if isinstance(item, float) and not np.isfinite(item):
            return None
        return item

    path.write_text(
        json.dumps(json_value(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def fro(matrix):
    return np.linalg.norm(matrix, axis=(-2, -1))


def reciprocity(s):
    return float(np.max(abs(s - s.swapaxes(-1, -2))))


def spectrum(s):
    return np.linalg.svd(s, compute_uv=False)[..., 0]


def error(predicted, actual):
    return fro(predicted - actual) / np.maximum(fro(actual), WAVE_FLOOR)


def band_metrics(relative, frequency):
    peak = int(np.argmax(relative))
    return {
        "max_pct": float(relative[peak] * 100),
        "rms_pct": float(np.sqrt(np.mean(relative**2)) * 100),
        "peak_ghz": float(frequency[peak] / 1e9),
        "per_frequency_pct": (100 * relative).tolist(),
    }


def get_ideal(loads):
    # Near-scalar initialization model only. GLS receives all measured matrices.
    n = loads.shape[-1]
    ideal = loads.copy()
    g1 = np.trace(loads[..., 1, :, :], axis1=-2, axis2=-1) / n
    g2 = np.trace(loads[..., 2, :, :], axis1=-2, axis2=-1) / (2*n)
    g = (g1 + g2) / 2
    ideal[..., 0, :, :] = 0
    ideal[..., 1, :, :] = g[..., None, None] * np.eye(n)
    ideal[..., 2, :, :] = 2 * ideal[..., 1, :, :]
    ideal[..., 3, :, :] *= np.eye(n)
    ring = np.eye(n) + np.roll(np.eye(n), 1, axis=1) + np.roll(np.eye(n), -1, axis=1)
    ideal[..., 4, :, :] *= (ring > 0)
    return ideal


def terminate_y(board, load):
    a, b, c, d = blocks(board)
    return sym(a - b @ solve_checked(d + load, c, "board termination at q"))


def characterize(manifest, output):
    spec = read_json(manifest)
    base = manifest.parent
    n = int(spec["ports"])
    if n not in (2, 4):
        raise ValueError("Characterize expects a 2-port or 4-port DUT board")
    f, cal_s = read_s(base / spec["characterization_load"], n)
    cal_y = sym(s_to_y(cal_s))
    used = list(STATES)
    if SERIES in spec["states"]:
        used.append(SERIES)
    if WITNESS in spec["states"]:
        if SERIES not in used:
            raise ValueError("Characterize the normal series state before the series witness")
        used.append(WITNESS)
    fixture = None
    if "launches" in spec:
        if len(spec["launches"]) != 2*n:
            raise ValueError("Provide one outer→inner launch s2p for each p and q")
        fixture = uncoupled_fixture([read_s(base / p, 2, f)[1] for p in spec["launches"]])
    board = {}
    net_audit = {}
    for state in used:
        _, s, source_audit = read_network(spec["states"][state], base, 2*n, f)
        corrected = s if fixture is None else deembed_s(fixture, s)
        net_audit[state] = {
            **source_audit, "raw_sigma_max": float(spectrum(s).max()),
            "p_q_sigma_max": float(spectrum(corrected).max()),
            "raw_reciprocity_abs": reciprocity(s),
            "p_q_reciprocity_abs": reciprocity(corrected),
            "max_condition_I_plus_S": float(np.max(np.linalg.cond(np.eye(2*n) + corrected))),
        }
        board[state] = sym(s_to_y(corrected))
    board0 = board["off"]
    reduced = np.stack([terminate_y(board[x], cal_y) for x in STATES], axis=1)
    loads = reduced - reduced[:, :1]
    out = {
        "frequency_hz": f, "loads": loads, "ideal": get_ideal(loads), "board0": board0,
        "run_type": np.array(spec.get("run_type", "unspecified")),
    }
    if SERIES in board:
        nominal = np.asarray(spec["nominal_series_ohm"], float)
        if nominal.shape != (n,) or not np.isfinite(nominal).all() or np.min(nominal) <= 0:
            raise ValueError("nominal_series_ohm must be n positive differential series resistances")
        out.update(board1=board[SERIES], nominal_s=np.diag(nominal / Z0))
    if WITNESS in board:
        out["board2"] = board[WITNESS]
    repartition = {}
    for index, state in enumerate(STATES[1:], start=1):
        diff = board[state] - board0
        da, db, dc, dd = blocks(diff)
        leaked = np.sqrt(fro(db)**2 + fro(dc)**2 + fro(dd)**2)
        denom = np.maximum(fro(da), WAVE_FLOOR)
        repartition[state] = {
            "non_p_blocks_over_p": band_metrics(leaked / denom, f),
            "non_p_blocks_max_mS": float(leaked.max() * 1000 / Z0),
        }
    probes = {}
    for id_, name in spec.get("audit_terminations", {}).items():
        # Independent terminations check the load model. They do not alter its estimate.
        y = sym(s_to_y(read_s(base / name, n, f)[1]))
        yz = terminate_y(board0, y)
        probes[id_] = {
            state: band_metrics(error(terminate_y(board[state], y) - yz, loads[:, j]), f)
            for j, state in enumerate(STATES[1:], start=1)
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(stream, **out)
    write_json(output.with_suffix(".json"), {
        "run_type": spec.get("run_type"), "ports": n, "board_s_audit": net_audit,
        "p_q_state_participation": repartition, "load_reuse_audit": probes,
    })


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data.items())


def waves_at(base, spec, n, f):
    return read_s(base / spec, n, f)[1]


def get_covariance(base, spec, f, n):
    if "covariance" not in spec:
        return [None] * len(f)
    data = archive(base / spec["covariance"])
    same_grid(data["frequency_hz"], f, spec["covariance"])
    cov = data["covariance"]
    if cov.shape != (len(f), 5*n*(n+1), 5*n*(n+1)) or not np.isfinite(cov).all():
        raise ValueError("covariance has wrong dimensions or nonfinite entries")
    return cov


def series_covariance(base, spec, key, f, n):
    if key not in spec:
        return [None] * len(f)
    data = archive(base / spec[key])
    same_grid(data["frequency_hz"], f, spec[key])
    cov = data["covariance"]
    m = n*(n+1)
    if cov.shape != (len(f), m, m) or not np.isfinite(cov).all():
        raise ValueError(f"{key}: expected one finite {m}×{m} block per frequency")
    return cov


def per_port_sol(stale, data, base, f, n):
    """Refresh the three diagonal reciprocal SOL terms; retain stale cross terms."""
    refreshed = stale.copy()
    if len(data) != n:
        raise ValueError("SOL must report one independent O/S/L experiment per port")
    for port, entry in enumerate(data):
        if len(entry["known"]) != 3 or len(entry["observed"]) != 3:
            raise ValueError("Each SOL needs three measured and known reflections")
        gamma = np.stack([waves_at(base, path, 1, f)[:, 0, 0] for path in entry["known"]], axis=1)
        wave = np.stack([waves_at(base, path, 1, f)[:, 0, 0] for path in entry["observed"]], axis=1)
        system = np.stack((np.ones_like(gamma), gamma, gamma * wave), axis=-1)
        a, nuisance, d = solve_checked(system, wave[..., None], "SOL standards")[..., 0].T
        stale_tracking = (stale[:, port, n + port] + stale[:, n + port, port]) / 2
        if np.any(abs(stale_tracking) < 1e-7):
            raise ValueError("A nonzero pre-bend through is required for the SOL tracking phase")
        squared = (nuisance + a*d) / stale_tracking**2
        phase = np.unwrap(np.angle(squared))
        t = stale_tracking * np.sqrt(abs(squared)) * np.exp(0.5j * phase)
        refreshed[:, port, port] = a
        refreshed[:, n + port, n + port] = d
        refreshed[:, port, n + port] = refreshed[:, n + port, port] = t
    return refreshed


def challenge_specs(base, spec, f, n):
    challenges = []
    for id_, entry in spec.get("hold_models", {}).items():
        if entry["state"] not in (*STATES, SERIES):
            raise ValueError(f"{id_}: invalid held state")
        load = (s_to_y(waves_at(base, entry["q_load"], n, f))
                if "q_load" in entry else np.zeros((len(f), n, n), complex))
        challenges.append((id_, entry["state"], sym(load)))
    return challenges


def target_inputs(base, spec, data, f, n):
    mode = spec["method"]
    target = None
    if mode in ("native", "stale", "sol"):
        target = waves_at(base, spec["target_wave"], n, f)
    if mode in ("native", "downstream"):
        anchors = np.stack([waves_at(base, spec["anchor_waves"][state], n, f)
                            for state in STATES], axis=1)
        series = (waves_at(base, spec["series_wave"], n, f) if mode == "downstream" else None)
        if series is not None and "board1" not in data:
            raise ValueError("Downstream method requires offline characterization of both arms")
        return anchors, target, series, None
    if mode in ("stale", "sol"):
        _, feed, _ = read_network(spec["feed"], base, 2*n, f)
        if mode == "sol":
            feed = per_port_sol(feed, spec["sol"], base, f, n)
        return None, target, None, feed
    raise ValueError(f"Unrecognized method: {mode}")


def solve_run(manifest, output):
    started = perf_counter()
    spec = read_json(manifest)
    base = manifest.parent
    data = archive(base / spec["characterization"])
    f = data["frequency_hz"]
    n = data["loads"].shape[-1]
    mode = spec["method"]
    anchors, targets, series, feed = target_inputs(base, spec, data, f, n)
    covariances = get_covariance(base, spec, f, n)
    witness = None
    if "series_witness_wave" in spec:
        if mode != "downstream" or "board2" not in data:
            raise ValueError("The witness needs the downstream method and a characterized third arm")
        witness = waves_at(base, spec["series_witness_wave"], n, f)
    series_cov = series_covariance(base, spec, "series_covariance", f, n)
    witness_cov = series_covariance(base, spec, "witness_covariance", f, n)
    if witness is not None and (("series_covariance" in spec) != ("witness_covariance" in spec)):
        raise ValueError("Provide both series covariance blocks or unit weights for both")
    bg = sym(s_to_y(waves_at(base, spec["background_bare"], n, f))) if "background_bare" in spec else None
    challenges = challenge_specs(base, spec, f, n)
    if mode == "native" and bg is None and challenges:
        raise ValueError("Absolute q-plane prediction requires independent background_bare")
    use_series = any(state == SERIES for _, state, _ in challenges)
    if use_series and "board1" not in data:
        raise ValueError("Held series state requires independent series board characterization")
    if "known_p_addition" in spec:
        known_p = sym(s_to_y(waves_at(base, spec["known_p_addition"], n, f)))
    else:
        known_p = np.zeros((len(f), n, n), complex)

    delta_p_plane = np.full((len(f), n, n), np.nan, complex)
    bare = np.full_like(delta_p_plane, np.nan)
    pred = np.full((len(challenges), len(f), n, n), np.nan, complex)
    residuals = []
    errors = []
    display_raw = anchors.reshape((-1, n, n)) if anchors is not None else targets
    for k, freq in enumerate(f):
        try:
            board0 = data["board0"][k]
            chart = None
            entry = {"ghz": float(freq / 1e9)}
            if anchors is not None:
                chart, entry["chart"] = fit_chart(data["loads"][k], sym(anchors[k]),
                                                   data["ideal"][k], covariances[k])
                if not (entry["chart"]["success"] and entry["chart"]["locally_identifiable"]):
                    errors.append({"ghz": float(freq/1e9), "failure": "calibration fit flagged"})
            if mode == "native":
                delta_p_plane[k] = chart.inverse(sym(targets[k]))
                if bg is None:
                    residuals.append(entry)
                    continue
                reference = embedded(board0, bg[k])
                bare[k] = unembed(board0, reference + delta_p_plane[k])
            elif mode == "downstream":
                extra = ((sym(witness[k]), data["board2"][k], witness_cov[k])
                         if witness is not None else None)
                bare[k], entry["series"] = recover_series(
                    chart, sym(series[k]), board0, data["board1"][k], data["nominal_s"],
                    series_cov[k], extra=extra
                )
                series_report = entry["series"]
                if not (series_report["success"] and series_report["locally_identifiable"]
                        and series_report["strictly_passive"]
                        and not series_report["distinct_competitive_passive_candidate"]):
                    errors.append({"ghz": float(freq/1e9), "failure": "series fit flagged"})
                reference = embedded(board0, bare[k])
                if bg is not None:
                    delta_p_plane[k] = reference - embedded(board0, bg[k])
            else:
                y_p = s_to_y(deembed_s(feed[k], targets[k])) - known_p[k]
                bare[k] = unembed(board0, sym(y_p))
                if bg is not None:
                    delta_p_plane[k] = embedded(board0, bare[k]) - embedded(board0, bg[k])
            for index, (_, state, added) in enumerate(challenges):
                u = bare[k] + added[k]
                if state == SERIES:
                    y_p = embedded(data["board1"][k], u)
                else:
                    y_p = embedded(board0, u) + data["loads"][k, STATES.index(state)]
                if chart is not None:
                    pred[index, k] = chart.apply(y_p - reference)
                else:
                    pred[index, k] = cascade_s(feed[k], y_to_s(y_p + known_p[k]))
            residuals.append(entry)
        except (ValueError, np.linalg.LinAlgError, ArithmeticError, RuntimeError) as exc:
            errors.append({"ghz": float(freq / 1e9), "failure": str(exc)})

    finite = np.isfinite(bare).all(axis=(-2, -1))
    abs_available = not (mode == "native" and bg is None)
    bare_s = np.full_like(bare, np.nan)
    for k in np.flatnonzero(finite):
        try:
            bare_s[k] = y_to_s(bare[k])
        except ValueError as exc:
            errors.append({"ghz": float(f[k] / 1e9), "failure": str(exc)})
    finite_s = np.isfinite(bare_s).all(axis=(-2, -1))
    sigma_bare = spectrum(bare_s[finite_s]) if np.any(finite_s) else np.empty(0)
    delta_u = bare - bg if bg is not None else np.full_like(bare, np.nan)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "prediction.npz", frequency_hz=f, bare_y=bare, bare_s=bare_s,
                        delta_p_y=delta_p_plane, delta_q_y=delta_u, measured_input=display_raw,
                        held_ids=np.asarray([x[0] for x in challenges]), held_s=pred)
    if abs_available and finite_s.all():
        write_s(output / f"bare.s{n}p", f, bare_s)
    for index, _ in enumerate(challenges):
        if np.isfinite(pred[index]).all():
            write_s(output / f"held_{index+1:02d}.s{n}p", f, pred[index])
    raw_sigma = spectrum(display_raw)
    series_sigma = None if series is None else float(spectrum(series).max())
    witness_sigma = None if witness is None else float(spectrum(witness).max())
    pred_sigma = {id_: float(spectrum(pred[k]).max())
                  for k, (id_, _, _) in enumerate(challenges) if np.isfinite(pred[k]).all()}
    passivity = {
        "raw_sigma_max": float(raw_sigma.max()), "series_raw_sigma_max": series_sigma,
        "witness_raw_sigma_max": witness_sigma,
        "bare_sigma_max": float(sigma_bare.max()) if len(sigma_bare) else None,
        "held_predicted_sigma_max": pred_sigma, "tolerance_roundoff_only": PASSIVE_TOL,
        "bare_passive_entire_band": bool(finite_s.all() and np.all(sigma_bare <= 1 + PASSIVE_TOL)),
        "held_predicted_passive_entire_band": (len(pred_sigma) == len(challenges)
                                               and all(x <= 1 + PASSIVE_TOL for x in pred_sigma.values())),
    }
    write_json(output / "solve.json", {
        "id": spec.get("id"), "method": mode, "frequency_points": len(f),
        "raw_reciprocity_max_abs": reciprocity(display_raw),
        "target_zero_reciprocity_max_abs": None if targets is None else reciprocity(targets),
        "target_zero_sigma_max": None if targets is None else float(spectrum(targets).max()),
        "series_reciprocity_max_abs": None if series is None else reciprocity(series),
        "passivity": passivity, "abs_available": abs_available, "errors": errors,
        "freq_diagnostics": residuals, "seconds": perf_counter() - started,
    })


def score_run(solved, manifest, output):
    private = read_json(manifest)
    lock = solved / "prediction.npz"
    data = archive(lock)
    fit = read_json(solved / "solve.json")
    base, f = manifest.parent, data["frequency_hz"]
    n = data["bare_y"].shape[-1]
    scores = {}
    if set(data["held_ids"]) != set(private.get("observed", {})):
        raise ValueError("Scorer requires exactly all registered holdout IDs")
    for k, id_ in enumerate(data["held_ids"]):
        prediction = data["held_s"][k]
        entry = private["observed"][id_]
        reference = waves_at(base, entry["wave"], n, f)
        if not np.isfinite(prediction).all():
            scores[id_] = {"status": "failed_frequency"}
            continue
        score = {"raw_full": band_metrics(error(prediction, reference), f),
                 "raw_truth_sigma_max": float(spectrum(reference).max())}
        if "zero_wave" in entry:
            zero = waves_at(base, entry["zero_wave"], n, f)
            score["raw_increment"] = band_metrics(error(prediction-zero, reference-zero), f)
            score["min_truth_increment_norm"] = float(fro(reference-zero).min())
        scores[id_] = score
    bare_score = None
    if "bare_truth" in private and np.isfinite(data["bare_s"]).all():
        truth = waves_at(base, private["bare_truth"], n, f)
        bare_score = band_metrics(error(data["bare_s"], truth), f)
    max_errors = [item["raw_full"]["max_pct"] for item in scores.values() if "raw_full" in item]
    if not scores and bare_score is not None:
        max_errors.append(bare_score["max_pct"])
    complete = bool(max_errors) and len(max_errors) == max(1, len(scores)) and not fit["errors"]
    band_ok = abs(f[0] - 0.5e9) < 1 and abs(f[-1] - 4e9) < 1
    result = {"fit_sha256": sha256(lock.read_bytes()).hexdigest(), "fit_complete": complete,
              "independent": scores, "requested_band_covered": bool(band_ok),
              "independent_lt_2pct": bool(complete and band_ok and max(max_errors) < 2),
              "redesign_gt_5pct": None if not max_errors else max(max_errors) > 5,
              "passivity": fit["passivity"]}
    if bare_score is not None:
        result["bare_s"] = bare_score
        if not scores:
            result["primary_metric"] = "blind_bare_q_raw_s"
    if "delta_q_truth" in private and np.isfinite(data["delta_q_y"]).all():
        with np.load(base / private["delta_q_truth"], allow_pickle=False) as reference:
            same_grid(reference["frequency_hz"], f, private["delta_q_truth"])
            delta = reference["delta_q_y"]
        if delta.shape != data["delta_q_y"].shape or not np.isfinite(delta).all():
            raise ValueError("Independent delta_q_y has invalid dimensions or entries")
        result["delta_q_y"] = band_metrics(error(data["delta_q_y"], delta), f)
        result["delta_q_y_absolute_mS_rms"] = float(
            np.sqrt(np.mean(fro(data["delta_q_y"] - delta)**2)) * 1000 / Z0
        )
    write_json(output, result)


def repeat_run(manifest, output):
    spec = read_json(manifest)
    base = manifest.parent
    data = archive(base / spec["characterization"])
    f, loads = data["frequency_hz"], data["loads"]
    n = loads.shape[-1]
    anchor = np.stack([waves_at(base, spec["reference_anchors"][j], n, f) for j in STATES], axis=1)
    if len(spec["cycles"]) < 50:
        raise ValueError("H-1 needs at least 50 complete cycles")
    measured = np.stack([
        np.stack([waves_at(base, cycle[j], n, f) for j in STATES], axis=1)
        for cycle in spec["cycles"]
    ])
    coordinates = sym(measured)[..., *np.triu_indices(n)]
    coordinates = np.concatenate([coordinates.real, coordinates.imag], axis=-1)
    coordinates = coordinates.reshape((len(measured), len(f), -1))
    corrections = np.empty_like(measured)
    covariance = []
    for k in range(len(f)):
        chart, diag = fit_chart(loads[k], sym(anchor[k]), data["ideal"][k])
        if not diag.get("success", True):
            raise ValueError(f"Reference chart fit flagged at {f[k]} Hz")
        corrections[:, k] = chart.inverse(sym(measured[:, k]))
        sample = np.cov(coordinates[:, k, :], rowvar=False)
        shrink = 0.25
        covariance.append((1 - shrink)*sample + shrink*np.diag(np.diag(sample))
                          + np.eye(len(sample))*(1e-6)**2)
    inferred = corrections[:, :, 1:] - corrections[:, :, :1]
    centered = np.mean(inferred, axis=0)
    relative = fro(inferred - centered) / np.maximum(fro(loads[:, 1:]), WAVE_FLOOR)
    bias = error(centered, loads[:, 1:])
    report = {}
    for j, state in enumerate(STATES[1:]):
        report[state] = {
            "cycle_rms": band_metrics(np.sqrt(np.mean(relative[..., j]**2, axis=0)), f),
            "cycle_max": band_metrics(np.max(relative[..., j], axis=0), f),
            "mean_from_offline": band_metrics(bias[..., j], f),
            "mean_from_offline_max_mS": float(fro(centered[:, j] - loads[:, j+1]).max() * 1000 / Z0),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(stream, frequency_hz=f, covariance=np.asarray(covariance))
    write_json(output.with_suffix(".json"), {"cycles": len(measured), "states": report,
        "repeat_max_pct": float(relative.max()*100), "bias_max_pct": float(bias.max()*100),
        "repeat_within_0_2pct": bool(relative.max() <= .002),
        "redesign_repeat_above_0_3pct": bool(relative.max() > .003)})


def delta_reference(manifest, output):
    spec = read_json(manifest)
    base = manifest.parent
    f, before = read_s(base / spec["background"])
    after = read_s(base / spec["target"], before.shape[-1], f)[1]
    y = s_to_y(after) - s_to_y(before)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(stream, frequency_hz=f, delta_q_y=y)
    write_json(output.with_suffix(".json"), {
        "background_sigma_max": float(spectrum(before).max()),
        "target_sigma_max": float(spectrum(after).max()),
        "background_reciprocity_abs": reciprocity(before),
        "target_reciprocity_abs": reciprocity(after),
    })


def audit_injection(manifest, output):
    """Test whether the calibrated injection changes the same p load in all arms."""
    spec = read_json(manifest)
    base = manifest.parent
    f, independent = read_s(base / spec["independent_injection"])
    n = independent.shape[-1]
    if n not in (2, 4):
        raise ValueError("Injection coupon must have two or four p ports")
    y_ref = s_to_y(independent)
    if np.any(fro(y_ref) < WAVE_FLOOR):
        raise ValueError("The independent injection reference needs a nonzero signal on-band")
    if not {"A", "B"} <= set(spec["arms"]):
        raise ValueError("Measure both A and B arms")
    expected = set(spec["arms"]["A"])
    if len(expected) < 3 or any(set(arm) != expected for arm in spec["arms"].values()):
        raise ValueError("Each arm must have the same three or more independent terminations")
    traces = {}
    checks = {}
    for arm, terminations in spec["arms"].items():
        for key, pair in terminations.items():
            lower = s_to_y(waves_at(base, pair["off"], n, f))
            upper = s_to_y(waves_at(base, pair["on"], n, f))
            trace = upper - lower
            id_ = f"{arm}/{key}"
            traces[id_] = trace
            checks[id_] = band_metrics(error(trace, y_ref), f)
    mutual = {}
    for (label_a,a), (label_b,b) in combinations(traces.items(), 2):
        id_ = f"{label_a} vs {label_b}"
        mutual[id_] = band_metrics(fro(a-b)/fro(y_ref), f)
    worst = max(item["max_pct"] for item in [*checks.values(), *mutual.values()])
    write_json(output, {"max_difference_pct": worst, "within_0_20pct": worst <= .2,
                        "independent_reference_comparison": checks, "all_pair_comparisons": mutual,
                        "independent_peak_mS": float(fro(y_ref).max()*1000/Z0)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("characterize", "solve", "repeat", "score", "delta", "injection"):
        command = sub.add_parser(name)
        command.add_argument("manifest", type=Path)
        command.add_argument("output", type=Path)
        if name == "score":
            command.add_argument("--solved", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "score":
        score_run(args.solved.resolve(), args.manifest.resolve(), args.output.resolve())
    else:
        function = {"characterize": characterize, "solve": solve_run, "repeat": repeat_run,
                    "delta": delta_reference, "injection": audit_injection}[args.action]
        function(args.manifest.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
