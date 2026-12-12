"""P7 open-domain final estimation using only the acquired data and nominal states.

All arms begin at the same constant contrast. Only fixture assemblies are
cached across calls. The accepted-prefix checkpoint uses actual objective
evaluation indices within the four-frequency stage, including rejected trials.
No truth or held measurements are read here.
"""
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import least_squares

HIGHRES = Path(__file__).resolve().parents[1] / "port_maxwell_highres_3d_benchmark_20261211"
if str(HIGHRES) not in sys.path:
    sys.path.insert(0, str(HIGHRES))

from contract import (FIT_FREQS, FREQUENCIES, MATERIAL_BOUNDS, NC, coded,
                      load_states, take_upper)
from reconstruct import (MaterialObjective, TOLERANCE, estimate, fixtures,
                         ledger_sum, original_mvp, used)

N = 12
BANDS = (1, 2, 4)


def _codes(codes, lengths):
    codes = np.asarray(codes)
    if (codes.ndim != 2 or codes.shape[0] not in lengths or codes.shape[1] != 12
            or not np.isin(codes, (0, 1, 2)).all()):
        raise ValueError("Expected a three-state K by 12 integer codebook")
    return codes.astype(int, copy=False)


def fit(codes, y, sigma, held_codes, caps=(7, 9, 16)):
    """Return numeric/string NPZ fields. mvp and cpu_s include prediction.

    Fit inputs are K×12 nominal codes, four K×4×4 power-wave arrays, and
    thermal sigma per real component. held_codes always has 24 nominal codes.
    setup_s is incremental per-process assembly wall time. fit_s and predict_s
    exclude this assembly. x8 is the latest accepted material by four-band
    trial eight (or earlier stopping), with x8_eval its acceptance index.
    """
    start, cpu0 = perf_counter(), process_time()
    codes, held_codes = _codes(codes, (12, 16, 24)), _codes(held_codes, (24,))
    y, sigma = np.asarray(y), float(sigma)
    if (y.shape != (4, len(codes), 4, 4) or not np.isfinite(y).all()
            or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("Invalid training data or noise")
    if len(caps) != len(BANDS) or any(v != int(v) or v < 1 for v in caps):
        raise ValueError("Need one positive integer evaluation cap per stage")
    model, held = fixtures(N), fixtures(N, held=True)
    begun, cpu1 = perf_counter(), process_time()
    before = ledger_sum(model)
    gamma = np.stack([load_states(codes, f) for f in FIT_FREQS])
    objective = MaterialObjective(model, "pm_one_stage", gamma, y, sigma, None)
    x = np.full(N**3, .025)
    stage_end, stage_wall, stage_nfev, stage_status, stage_stop = [], [], [], [], []
    stage_cost, stage_opt, stage_mvp = [], [], []
    residuals, costs, accepted, band_ids = [], [], [], []
    prefix = None
    prefix_idx = 0
    for bands, cap in zip(BANDS, caps):
        objective.use_bands(bands)
        stage_start, idx0 = perf_counter(), objective.count
        ledger0 = ledger_sum(model)

        def fun(point):
            value = objective.fun(point)
            residuals.append([item.last_audit["max_original_residual"] if i < bands else 0.
                              for i, item in enumerate(model)])
            costs.append(.5 * (value @ value))
            accepted.append(False)
            band_ids.append(bands)
            return value

        def jac(point):
            nonlocal prefix, prefix_idx
            # TRF requests the Jacobian at stage entry and accepted iterates.
            # The objective already computed it alongside the residual.
            if not np.array_equal(point, objective.point) or objective.count != len(costs):
                raise RuntimeError("Unexpected TRF Jacobian request or trial counter")
            accepted[-1] = True
            if bands == 4 and objective.count - idx0 <= 8:
                prefix, prefix_idx = point.copy(), objective.count - idx0
            return objective.jac(point)

        result = least_squares(
            fun, x, jac=jac, bounds=MATERIAL_BOUNDS, method="trf",
            tr_solver="lsmr", tr_options={"maxiter": 28, "atol": 1e-5, "btol": 1e-5},
            max_nfev=int(cap), **TOLERANCE,
        )
        if (result.nfev != objective.count - idx0 or result.status < 0
                or not np.isfinite(result.x).all()):
            raise RuntimeError(f"TRF failed at stage {bands}, status {result.status}")
        x = result.x
        stage_end.append(x.copy())
        stage_nfev.append(result.nfev)
        stage_status.append(result.status)
        stage_stop.append(str(result.message))
        stage_cost.append(result.cost)
        stage_opt.append(result.optimality)
        stage_mvp.append(original_mvp(model, ledger0))
        stage_wall.append(perf_counter() - stage_start)

    if prefix is None or objective.count != len(costs) or NC != 1920:
        raise RuntimeError("Missing accepted checkpoint or changed parent contract")
    fit_mvp = original_mvp(model, before)
    tpred, cpu2 = perf_counter(), process_time()
    held_gamma = np.stack([load_states(held_codes, f) for f in FREQUENCIES])
    held_before = ledger_sum(held)
    s_fit, h1, h2, resid_held, _, predict_mvp = estimate(x, held, held_gamma)
    train_pred = np.stack([coded(s, g) for s, g in zip(s_fit, gamma)])
    e = take_upper(train_pred - y)
    train_rms_sigma = np.linalg.norm(e) / (sigma * np.sqrt(2 * e.size))
    held_resid = np.array([item.last_audit["max_original_residual"] for item in held])
    max_resid = max(objective.max_state, resid_held)
    if not np.isfinite(max_resid) or max_resid > 1e-5 or objective.failed_state_trials:
        raise ArithmeticError(f"Unaudited Maxwell state, residual {max_resid}")
    tend, cpu3 = perf_counter(), process_time()
    return dict(
        x=x.reshape((N,)*3), x8=prefix.reshape((N,)*3), x8_eval=prefix_idx,
        h1=h1, h2=h2, train_pred=train_pred, s_fit=s_fit, train_rms_sigma=train_rms_sigma,
        setup_s=begun-start, fit_s=tpred-begun, predict_s=tend-tpred,
        cpu_s=cpu3-cpu0, setup_cpu_s=cpu1-cpu0, fit_cpu_s=cpu2-cpu1, predict_cpu_s=cpu3-cpu2,
        mvp=fit_mvp+predict_mvp, fit_mvp=fit_mvp, predict_mvp=predict_mvp,
        fit_rhs=used(model, before, "forward_solve_rhs"),
        predict_rhs=used(held, held_before, "forward_solve_rhs"),
        fit_batches=used(model, before, "green_apply_calls"),
        predict_batches=used(held, held_before, "green_apply_calls"),
        nfev=objective.count, stop=stage_stop[-1], status=stage_status[-1],
        max_resid=max_resid, objective=stage_cost[-1], optimality=stage_opt[-1],
        stage_x=np.asarray(stage_end).reshape(3,N,N,N),
        stage_caps=np.asarray(caps), stage_nfev=np.asarray(stage_nfev),
        stage_status=np.asarray(stage_status), stage_stop=np.asarray(stage_stop),
        stage_s=np.asarray(stage_wall), stage_mvp=np.asarray(stage_mvp),
        stage_cost=np.asarray(stage_cost), stage_optimality=np.asarray(stage_opt),
        trial_bands=np.asarray(band_ids), trial_resid=np.asarray(residuals),
        trial_cost=np.asarray(costs), trial_accepted=np.asarray(accepted),
        prediction_resid=held_resid, failed_state_trials=objective.failed_state_trials,
    )
