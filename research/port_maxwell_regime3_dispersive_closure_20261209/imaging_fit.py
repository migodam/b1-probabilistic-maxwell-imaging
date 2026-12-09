"""Blind material fits from five measured blank states and target OFF waves."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

from imaging_model import (CONTROL_CASES, FIT, HOLD_STATES, K, NOISE, P, WORK, all_states, boards, cases,
                           relative_bank, save_npz)

import numpy as np
from threadpoolctl import threadpool_limits

from bench import get_ideal
from calibration import Chart, embedded, fit_chart, unembed
from fit import EmptyCalibratedModel
from forward import build
from inverse import _Waves, _deadline, _material_problem, _solve_material, material_vna, native
from network import load
from touchstone_io import cascade_s, deembed_s, s_to_y, sym, y_to_s


def get_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _chart_terms(board, chart, y_bg, s):
    # The q reference plane uses the hardware phasor convention.
    eye = np.broadcast_to(np.eye(P), s.shape)
    e = np.linalg.solve(eye + s.conj(), eye)
    y = sym(2 * e - eye)
    qq = board[P:, P:]
    qp = board[P:, :P]
    pp = board[:P, :P]
    pq = board[:P, P:]
    inv_embed = np.linalg.solve(qq + y, np.broadcast_to(qp, y.shape))
    yp = sym(pp - pq @ inv_embed)
    inv_chart = np.linalg.solve(chart.q + yp - y_bg, chart.k.swapaxes(-1, -2))
    waves = sym(chart.a + chart.k @ inv_chart)
    return waves, y, inv_chart.swapaxes(-1, -2) @ inv_embed.swapaxes(-1, -2) @ e


def forward_p(scattering, derivative, active, gamma, board, chart, y_bg):
    s, ds = load(scattering, active, gamma, derivative)
    wave, q, outer = _chart_terms(board, chart, y_bg, s)
    if ds is None:
        return wave, q, None
    # dU_q = -2 E dS^* E, dP0 = T dU_q T^T, dW = -D dP0 D^T.
    d_wave = 2 * np.einsum("kab,kbcm,kdc->kadm", outer, ds.conj(), outer, optimize=True)
    return wave, q, d_wave


def external_prediction(q, external, standards, board, chart, y_bg):
    banks = np.broadcast_to(standards, (K, *standards.shape[-3:]))
    wave = []
    for state, added in zip(HOLD_STATES, external, strict=True):
        delta = embedded(board, q + added) - y_bg + banks[:, state]
        waves = [Chart(a, k, shift).apply(d) for a, k, shift, d in zip(chart.a, chart.k, chart.q, delta, strict=True)]
        wave.append(sym(np.stack(waves)))
    return np.stack(wave, axis=1)


def calibrate(standard, seed, blank, sigma):
    standards = np.broadcast_to(standard, (K, *standard.shape[-3:]))
    nominal_seed = np.broadcast_to(seed, standards.shape)
    covariance = np.eye(5 * P * (P + 1)) * sigma ** 2
    charts = []
    audit = []
    for load_standard, wave, ideal in zip(standards, blank, nominal_seed, strict=True):
        chart, record = fit_chart(load_standard, wave, ideal, covariance=covariance)
        charts.append(chart)
        audit.append(record)
    return Chart(*(np.stack([getattr(item, field) for item in charts]) for field in ("a", "k", "q"))), audit


def initialize(work, corrected):
    global STATE, THREAD_LIMIT
    THREAD_LIMIT = threadpool_limits(limits=1)
    work = Path(work)
    legal = get_arrays(work / "imaging_legal.npz")
    independent_characterization = get_arrays(work / "imaging_characterized_control.npz") if corrected else None
    model = EmptyCalibratedModel(build("3d"), legal["z_offset"])
    material = _material_problem(model, FIT["x0"], FIT["bounds"], FIT["prior"], FIT["smooth_prior"])
    STATE = work, legal, independent_characterization, model, material


def native_pcb(legal, characterized, model, material, ci, ni, specimen, method):
    started = perf_counter()
    alpha = list(NOISE.values())[ni] / np.sqrt(2)
    sigma = np.hypot(alpha, legal["pcb_model_sigma"])
    if method == "characterized":
        board = characterized["board"][ci]
        standard = characterized["standards"][ci]
        seed = get_ideal(standard)
    elif method == "coupon":
        # Parent 4 static-C contract: the matched coupon already includes C.
        board_coupon = boards(cap_ff=list(cases())[ci][2])
        board = board_coupon[0]
        standard = relative_bank(all_states(board_coupon, np.eye(P)))
        seed = get_ideal(standard)
    else:
        board, standard, seed = (legal[k] for k in ("old_board", "standards", "standards_seed"))
    target = legal["target"][ni, ci, specimen]
    y_bg = embedded(board, legal["u_bg"])
    chart, chart_audit = calibrate(standard, seed, legal["blank"][ni, ci, specimen], alpha)
    calibration_seconds = perf_counter() - started
    wave_data = _Waves(target, sigma, P)
    active, gamma = legal["active"], legal["gamma"]

    def objective(scattering, derivative):
        wave, _, tangent = forward_p(scattering, derivative, active, gamma, board, chart, y_bg)
        return wave_data.residual(wave), wave_data.jacobian(tangent), wave

    solution = _solve_material(model, objective, material, started, _deadline(started, FIT["max_seconds"]),
                               FIT["max_nfev"])
    dbim_end = perf_counter()
    fitted_wave, fitted_q, _ = forward_p(solution.evaluation.scattering, None, active, gamma, board, chart, y_bg)
    # Diagnostic reproduction of the parent's direct five-plus-one unembed.
    # This inverse uses only target OFF and known characterization data.
    inverse_charts = [Chart(a, k, q).inverse(wave) for a, k, q, wave in zip(chart.a, chart.k, chart.q, target, strict=True)]
    q_proxy = unembed(board, y_bg + np.stack(inverse_charts))
    predicted_p = external_prediction(fitted_q, legal["external"], standard, board, chart, y_bg)
    calibration_p = external_prediction(q_proxy, legal["external"], standard, board, chart, y_bg)
    stale_feeder = legal["stale_feeder"]
    stale_proxy = unembed(board, sym(s_to_y(deembed_s(stale_feeder, target))))
    banks = np.broadcast_to(standard, (K, *standard.shape[-3:]))
    before_p = np.stack([sym(cascade_s(stale_feeder, y_to_s(embedded(board, stale_proxy + added) + banks[:, state])))
                         for state, added in zip(HOLD_STATES, legal["external"], strict=True)], axis=1)
    arrays = dict(x=solution.value, S=solution.evaluation.scattering, train_pred=fitted_wave,
                  q_pred=fitted_q, q_proxy=q_proxy, p_hold_pred=predicted_p, p_hold_cal=calibration_p, p_hold_before=before_p,
                  a=chart.a, k=chart.k, q=chart.q)
    details = dict(calibration_seconds=calibration_seconds, dbim_seconds=dbim_end - started - calibration_seconds,
                   seconds=perf_counter() - started, nfev=solution.nfev, success=solution.success,
                   stop=solution.stop, weighted_sse=solution.evaluation.data_sse, sigma=float(sigma),
                   calibration_audit=chart_audit, objective_trace=solution.trace)
    return arrays, details


def direct_reference(legal, model, ni, specimen, method):
    alpha = list(NOISE.values())[ni] / np.sqrt(2)
    q = method == "ideal_q"
    sigma = float(np.hypot(alpha, legal["q_model_sigma" if q else "full_model_sigma"]))
    if q:
        result = native(model, legal["active"], legal["gamma"], legal["q_reference"][ni, specimen],
                        sigma=sigma, regime=1, **FIT)
    else:
        result = material_vna(model, legal["full_reference"][ni, specimen], sigma=sigma, **FIT)
    arrays = dict(x=result["x"], S=result["S"], train_pred=result["prediction"])
    details = dict(seconds=result["seconds"], dbim_seconds=result["seconds"], calibration_seconds=0., nfev=result["nfev"],
                   success=result["success"], stop=result["stop"], weighted_sse=result["data_sse"],
                   sigma=sigma, objective_trace=result["trace"])
    return arrays, details


def fit_one(job):
    ni, ci, index, method = job
    work, legal, characterized, model, material = STATE
    case, noise = str(legal["case"][ci]), str(legal["noise_id"][ni])
    dest = work / "fit" / f"{noise}__{case}__{method}__{index:02d}.npz"
    if dest.is_file():
        return job, 0., "cached"
    if method in ("nominal", "coupon", "characterized"):
        arrays, receipt = native_pcb(legal, characterized, model, material, ci, ni, index, method)
    else:
        arrays, receipt = direct_reference(legal, model, ni, index, method)
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ArithmeticError(f"nonfinite fit arrays in {job!r}")
    receipt.update(method=method, case=case, noise=noise, object_index=index, solver=FIT)
    save_npz(dest, **arrays, receipt=np.asarray(json.dumps(receipt, ensure_ascii=False)))
    return job, receipt["seconds"], receipt["stop"]


def schedule(legal, pilot=False, nominal_only=False):
    lookup = {str(label): i for i, label in enumerate(legal["case"])}
    for ni in range(len(NOISE)):
        for ci, label in enumerate(legal["case"]):
            if not pilot or label in ("zero", "cap_020", "parent_10"):
                for index in (0,) if pilot else range(len(legal["ids"])):
                    yield ni, ci, index, "nominal"
            if str(label).startswith(("cap_", "joint_")) or label == "zero":
                if not pilot or label == "cap_020":
                    for index in (0,) if pilot else range(len(legal["ids"])):
                        yield ni, ci, index, "coupon"
        if not nominal_only:
            for label in CONTROL_CASES:
                if not pilot or label == "cap_020":
                    for index in (0,) if pilot else range(len(legal["ids"])):
                        yield ni, lookup[label], index, "characterized"
        for method in ("ideal_q", "ideal_full"):
            for index in (0,) if pilot else range(len(legal["ids"])):
                yield ni, 0, index, method


def run(work, workers, pilot, nominal_only):
    start = perf_counter()
    (work / "fit").mkdir(parents=True, exist_ok=True)
    legal = get_arrays(work / "imaging_legal.npz")
    todo = list(schedule(legal, pilot, nominal_only))
    print(f"scheduled {len(todo)} fits at {work}", flush=True)
    if workers == 1:
        initialize(work, not nominal_only)
        for j, job in enumerate(todo, start=1):
            result = fit_one(job)
            if pilot or j % 12 == 0 or j == len(todo):
                print(j, len(todo), result, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(work, not nominal_only)) as pool:
            for j, result in enumerate(pool.map(fit_one, todo), start=1):
                if pilot or j % 12 == 0 or j == len(todo):
                    print(j, len(todo), result, flush=True)
    print(f"completed {len(todo)} scheduled fits in {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--nominal-only", action="store_true")
    args = parser.parse_args()
    run(args.work, args.workers, args.pilot, args.nominal_only)
