"""Workstream 3 / P1-2: Root-cause diagnosis of held-out noise-gate failure in learning module.

Writes all outputs strictly inside:
  .artifacts/port_maxwell_20261203/report_v3/ws3_cie_subspace_learning/

Computes the complete 5-component residual budget (in units of sigma = 2e-4) on:
  - 48 matched-grid OOD phantoms (nominal, ood_shared, ood_nonshared)
  - 8 cross-grid (80^2 -> 40^2) OOD phantoms (nominal) + their 8 matched-grid pairs
  - 8 background-mismatch (+1%, +5%, +10% host permittivity) nominal phantoms

Components:
  (1) Pure receiver noise floor (true material, true grid, true instrument)
  (2) Discretization error lower bound (fine 80^2 truth projected to 40^2, true & estimated instrument)
  (3) Calibration error lower bound (true material, matched grid, 5-state estimated N_hat_b)
  (4) Background model error (+1%, +5%, +10% host perturbation on true material & refined L2)
  (5) Inversion & nullspace residual: X^0 vs 30-step refined vs 120-step refined vs
      noise-free/true-cal 120-step control, plus exact SVD nullspace decomposition of
      J_fit (72 x 400) vs J_held (20 x 400).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.linalg import svd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[4]
W3_DIR = ROOT / ".artifacts/port_maxwell_20261203/w3_learning_graft"
LR_DIR = ROOT / ".artifacts/port_maxwell_20261203/report_revision/learning"
OUT_DIR = Path(__file__).resolve().parent

for p in (str(W3_DIR), str(LR_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_learning_review import perturbed_fixture
from w3_calibration import _patterns, fit_native_background, make_measurement
from w3_evaluate import material_metrics
from w3_physics import (
    FAMILIES, FIT, HELD, SIDE, XMAX, Fixture, RawObjective, each_material,
    matrix_noise_rms, noise_limit, refine,
)

SEED = 20261203
SIGMA = 2e-4
FIT_GATE = float(noise_limit(len(FIT)))    # 1.135343...
HELD_GATE = float(noise_limit(len(HELD)))  # 1.253205...
L2_NAME = "L2_Native_5Plus1_Input"
L0_NAME = "L0_Legacy_Input"


def stats(vals, gate=None):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    out = {
        "n": int(len(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "mean": float(np.mean(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
    if gate is not None:
        out["pass_count"] = int(np.sum(arr <= gate))
        out["pass_rate"] = float(np.mean(arr <= gate))
    return out


# Global worker state
_ARCHIVE = None
_FIXTURE = None
_FINE = None
_BIASED = None
_MATERIALS = None
_Z_COARSE = None
_Z_FINE = None
_L2_IDX = None


def _init_worker():
    global _ARCHIVE, _FIXTURE, _FINE, _BIASED, _MATERIALS, _Z_COARSE, _Z_FINE, _L2_IDX
    threadpool_limits(limits=1)
    with np.load(W3_DIR / "ood_reconstructions.npz", allow_pickle=False) as d:
        _ARCHIVE = {k: d[k] for k in d.files}
    _FIXTURE = Fixture(SIDE)
    _FINE = Fixture(2 * SIDE)
    _BIASED = {p: perturbed_fixture(p / 100.0) for p in (1, 5, 10)}
    _L2_IDX = list(_ARCHIVE["method_names"]).index(L2_NAME)
    _MATERIALS = {}
    for fam in FAMILIES:
        for m in each_material(SEED, "ood_test", fam, 12):
            _MATERIALS[m.object_id] = m


def _reconstruct_true_maps(obj_id, grid, condition):
    """Regenerate exact true Measurement objects to obtain exact ideal_native_map."""
    mat = _MATERIALS[obj_id]
    acq = _FIXTURE if grid == "matched" else _FINE
    truth_acq = mat.raster(SIDE if grid == "matched" else 2 * SIDE)
    z_all, _ = acq.solve(truth_acq)
    fit_m = make_measurement(acq.zb(FIT), z_all[np.ix_(FIT, FIT)], mat.hardware_seed, condition, SIGMA)
    held_m = make_measurement(acq.zb(HELD), z_all[np.ix_(HELD, HELD)], mat.hardware_seed + 2**32, condition, SIGMA)
    return fit_m, held_m


def _nullspace_analysis(fixture, cal_fit, cal_held, obs_fit, obs_held, chi_true, chi_30, chi_120,
                        clean_held, fit_obj_true, held_obj_true):
    """Exact SVD decomposition of J_fit (72 x 400) vs J_held (20 x 400) at chi_true."""
    # Evaluate exact analytic Jacobians at chi_true under true calibration
    fwd_f, ev_f, r_f = fit_obj_true.eval(chi_true, want_jacobian=True)
    fwd_h, ev_h, r_h = held_obj_true.eval(chi_true, want_jacobian=True)
    Jf = fwd_f.jacobian  # (72, 400)
    Jh = fwd_h.jacobian  # (20, 400)
    assert Jf.shape == (72, 400) and Jh.shape == (20, 400)

    Uf, sf, Vhf = svd(Jf, full_matrices=False, check_finite=False)
    Vf = Vhf.T  # (400, 72) orthonormal columns spanning row(J_fit)

    # Effective well-conditioned fit subspace at thresholds rtol = 1e-2 and 1e-1
    r_1e2 = int(np.count_nonzero(sf >= 1e-2 * sf[0]))
    r_1e1 = int(np.count_nonzero(sf >= 1e-1 * sf[0]))
    # SNR-based cutoff: singular value where unit contrast perturbation exceeds 1*sigma
    # ||r_fit||_2 / (sigma * sqrt(36)) = 1 => ||r_fit||_2 = 6 * sigma
    # Actually report singular values directly and split into:
    #   strong (sf >= 0.05 * sf[0]), weak_tail (sf < 0.05 * sf[0], up to 72), exact_null (dim 328)
    r_strong = int(np.count_nonzero(sf >= 0.05 * sf[0]))
    V_strong = Vf[:, :r_strong]
    V_tail = Vf[:, r_strong:]

    # Operator sensitivity leakage of J_held into row(J_fit) vs exact nullspace N(J_fit)
    Jh_row = Jh @ Vf @ Vf.T
    Jh_null = Jh - Jh_row
    Jh_strong = Jh @ V_strong @ V_strong.T
    Jh_tail = Jh @ V_tail @ V_tail.T
    jh_norm = float(np.linalg.norm(Jh, "fro"))
    leak_exact_null = float(np.linalg.norm(Jh_null, "fro") / jh_norm)
    leak_tail_plus_null = float(np.linalg.norm(Jh - Jh_strong, "fro") / jh_norm)
    leak_tail = float(np.linalg.norm(Jh_tail, "fro") / jh_norm)
    leak_strong = float(np.linalg.norm(Jh_strong, "fro") / jh_norm)

    # Principal angles between row(J_held) (20-dim) and row(J_fit) (72-dim)
    Uh, sh, Vhh = svd(Jh, full_matrices=False, check_finite=False)
    Vh = Vhh.T  # (400, 20)
    cos_angles = np.clip(svd(Vh.T @ Vf, compute_uv=False, check_finite=False), 0.0, 1.0)
    sin_angles = np.sqrt(np.maximum(0.0, 1.0 - cos_angles**2))

    # Decompose reconstruction error dx = chi_hat - chi_true for 30-step and 120-step
    def decompose_dx(chi_hat):
        dx = chi_hat - chi_true
        dx_norm = max(float(np.linalg.norm(dx)), 1e-30)
        dx_row = Vf @ (Vf.T @ dx)
        dx_null = dx - dx_row
        dx_strong = V_strong @ (V_strong.T @ dx)
        dx_tail = V_tail @ (V_tail.T @ dx)

        # Linearized held-out residuals (in units of sigma: norm / (sigma * sqrt(10)))
        denom_h = SIGMA * np.sqrt(10.0)
        lin_total = float(np.linalg.norm(Jh @ dx) / denom_h)
        lin_null = float(np.linalg.norm(Jh @ dx_null) / denom_h)
        lin_row = float(np.linalg.norm(Jh @ dx_row) / denom_h)
        lin_strong = float(np.linalg.norm(Jh @ dx_strong) / denom_h)
        lin_tail = float(np.linalg.norm(Jh @ dx_tail) / denom_h)
        lin_tail_plus_null = float(np.linalg.norm(Jh @ (dx_tail + dx_null)) / denom_h)

        # Exact nonlinear noiseless held-out model error (true cal)
        raw_hat_h = held_obj_true.eval(chi_hat)[0].raw
        nl_clean_sigma = matrix_noise_rms(raw_hat_h - clean_held, SIGMA)

        # Linearized fit residual (in units of sigma: norm / (sigma * sqrt(36)))
        denom_f = SIGMA * np.sqrt(36.0)
        lin_fit_total = float(np.linalg.norm(Jf @ dx) / denom_f)

        return {
            "dx_rel_l2": float(dx_norm / np.linalg.norm(chi_true)),
            "dx_frac_exact_null": float(np.linalg.norm(dx_null) / dx_norm),
            "dx_frac_rowspace": float(np.linalg.norm(dx_row) / dx_norm),
            "dx_frac_strong": float(np.linalg.norm(dx_strong) / dx_norm),
            "dx_frac_weak_tail": float(np.linalg.norm(dx_tail) / dx_norm),
            "dx_frac_tail_plus_null": float(np.linalg.norm(dx_tail + dx_null) / dx_norm),
            "held_sigma_nonlinear_clean": float(nl_clean_sigma),
            "held_sigma_linearized_total": lin_total,
            "held_sigma_linearized_exact_null": lin_null,
            "held_sigma_linearized_rowspace": lin_row,
            "held_sigma_linearized_strong": lin_strong,
            "held_sigma_linearized_weak_tail": lin_tail,
            "held_sigma_linearized_tail_plus_null": lin_tail_plus_null,
            "fit_sigma_linearized_total": lin_fit_total,
        }

    return {
        "J_fit_shape": list(Jf.shape),
        "J_held_shape": list(Jh.shape),
        "J_fit_sv_max": float(sf[0]),
        "J_fit_sv_10": float(sf[9]),
        "J_fit_sv_20": float(sf[19]),
        "J_fit_sv_36": float(sf[35]),
        "J_fit_sv_50": float(sf[49]),
        "J_fit_sv_min_72": float(sf[-1]),
        "J_fit_rank_1e1": r_1e1,
        "J_fit_rank_5e2": r_strong,
        "J_fit_rank_1e2": r_1e2,
        "J_fit_exact_null_dim": 400 - 72,
        "J_held_fro_frac_exact_null": leak_exact_null,
        "J_held_fro_frac_weak_tail": leak_tail,
        "J_held_fro_frac_strong_fit": leak_strong,
        "J_held_fro_frac_tail_plus_null": leak_tail_plus_null,
        "principal_sin_min": float(np.min(sin_angles)),
        "principal_sin_median": float(np.median(sin_angles)),
        "principal_sin_max": float(np.max(sin_angles)),
        "dx_at_step30": decompose_dx(chi_30),
        "dx_at_step120": decompose_dx(chi_120),
    }


def _process_observation(idx):
    a = _ARCHIVE
    obs_id = str(a["observation_id"][idx])
    obj_id = str(a["object_id"][idx])
    fam = str(a["family"][idx])
    cond = str(a["condition"][idx])
    grid = str(a["discretization"][idx])

    truth = a["truth"][idx]
    chi_true = truth.ravel()
    x0 = a["x0"][idx, _L2_IDX].ravel()
    x30_archived = a["refined"][idx, _L2_IDX].ravel()

    raw_fit = a["raw_target_fit"][idx]
    raw_held = a["raw_target_held"][idx]
    clean_fit = a["raw_target_fit_noise_free"][idx]
    clean_held = a["raw_target_held_noise_free"][idx]

    # Exact verification of true instrument regeneration
    fit_m, held_m = _reconstruct_true_maps(obj_id, grid, cond)
    assert np.max(np.abs(fit_m.raw_target_clean - clean_fit)) < 1e-12, f"Clean fit mismatch {obs_id}"
    assert np.max(np.abs(held_m.raw_target_clean - clean_held)) < 1e-12, f"Clean held mismatch {obs_id}"
    assert np.max(np.abs(fit_m.raw_target - raw_fit)) < 1e-12, f"Noisy fit mismatch {obs_id}"
    assert np.max(np.abs(held_m.raw_target - raw_held)) < 1e-12, f"Noisy held mismatch {obs_id}"

    # Estimated 5-state calibrations (exact same routine as W3)
    cal_fit, _ = fit_native_background(a["declared_shunt_loads"], a["raw_background_fit"][idx])
    cal_held, _ = fit_native_background(_patterns(len(HELD)), a["raw_background_held"][idx])

    # Exact true native maps (mapping bare delta_U -> clean raw wave when shared; note
    # for nonshared, target_chain != background_chain so ideal_native_map is for background_chain)
    true_map_fit = fit_m.truth["ideal_native_map"]
    true_map_held = held_m.truth["ideal_native_map"]

    obj_fit_est = RawObjective(_FIXTURE, FIT, cal_fit, raw_fit)
    obj_held_est = RawObjective(_FIXTURE, HELD, cal_held, raw_held)
    obj_fit_true = RawObjective(_FIXTURE, FIT, true_map_fit, raw_fit)
    obj_held_true = RawObjective(_FIXTURE, HELD, true_map_held, raw_held)

    # --- Component 1: Pure receiver noise floor (true material, true grid, true instrument) ---
    comp1_fit_noise = matrix_noise_rms(raw_fit - clean_fit, SIGMA)
    comp1_held_noise = matrix_noise_rms(raw_held - clean_held, SIGMA)

    # --- Component 2 & 3: Truth evaluated on coarse grid with true instrument vs estimated cal ---
    w_truth_truecal_fit = obj_fit_true.eval(chi_true)[0].raw
    w_truth_truecal_held = obj_held_true.eval(chi_true)[0].raw
    w_truth_estcal_fit = obj_fit_est.eval(chi_true)[0].raw
    w_truth_estcal_held = obj_held_est.eval(chi_true)[0].raw

    # For matched grid + shared/nominal: w_truth_truecal == clean (verify!)
    truth_truecal_clean_fit = matrix_noise_rms(w_truth_truecal_fit - clean_fit, SIGMA)
    truth_truecal_clean_held = matrix_noise_rms(w_truth_truecal_held - clean_held, SIGMA)
    truth_truecal_noisy_fit = matrix_noise_rms(w_truth_truecal_fit - raw_fit, SIGMA)
    truth_truecal_noisy_held = matrix_noise_rms(w_truth_truecal_held - raw_held, SIGMA)

    truth_estcal_clean_fit = matrix_noise_rms(w_truth_estcal_fit - clean_fit, SIGMA)
    truth_estcal_clean_held = matrix_noise_rms(w_truth_estcal_held - clean_held, SIGMA)
    truth_estcal_noisy_fit = matrix_noise_rms(w_truth_estcal_fit - raw_fit, SIGMA)
    truth_estcal_noisy_held = matrix_noise_rms(w_truth_estcal_held - raw_held, SIGMA)

    # --- Component 5: X^0, 30-step, and 120-step refinement ---
    w0_fit = obj_fit_est.eval(x0)[0].raw
    w0_held = obj_held_est.eval(x0)[0].raw
    x0_fit_sig = matrix_noise_rms(w0_fit - raw_fit, SIGMA)
    x0_held_sig = matrix_noise_rms(w0_held - raw_held, SIGMA)
    x0_met = material_metrics(x0.reshape(SIDE, SIDE), truth)

    # Verify 30-step matches archived refined
    x30, _, w30_fit, hist30, cost30 = refine(x0, obj_fit_est, 30)
    assert np.max(np.abs(x30 - x30_archived)) < 1e-10, f"30-step mismatch {obs_id}"
    w30_held = obj_held_est.eval(x30)[0].raw
    x30_fit_sig = matrix_noise_rms(w30_fit - raw_fit, SIGMA)
    x30_held_sig = matrix_noise_rms(w30_held - raw_held, SIGMA)
    x30_held_clean_sig = matrix_noise_rms(obj_held_true.eval(x30)[0].raw - clean_held, SIGMA)
    x30_fit_clean_sig = matrix_noise_rms(obj_fit_true.eval(x30)[0].raw - clean_fit, SIGMA)
    x30_met = material_metrics(x30.reshape(SIDE, SIDE), truth)

    # Extended 120-step refinement (skip only ood_nonshared to save time? No, run nominal + shared + cross_grid)
    x120_info = None
    noisefree_120_info = None
    nullspace_info = None

    if cond in ("nominal", "ood_shared"):
        x120, _, w120_fit, hist120, cost120 = refine(x0, obj_fit_est, 120)
        w120_held = obj_held_est.eval(x120)[0].raw
        x120_fit_sig = matrix_noise_rms(w120_fit - raw_fit, SIGMA)
        x120_held_sig = matrix_noise_rms(w120_held - raw_held, SIGMA)
        x120_held_clean_sig = matrix_noise_rms(obj_held_true.eval(x120)[0].raw - clean_held, SIGMA)
        x120_fit_clean_sig = matrix_noise_rms(obj_fit_true.eval(x120)[0].raw - clean_fit, SIGMA)
        x120_met = material_metrics(x120.reshape(SIDE, SIDE), truth)

        # Also evaluate intermediate checkpoints (step 60) via quick slice? We already have hist120 for fit!
        fit_traj_sigma = (np.sqrt(hist120 / 36.0) / SIGMA).tolist()
        x120_info = {
            "fit_sigma": x120_fit_sig,
            "held_sigma": x120_held_sig,
            "fit_clean_sigma": x120_fit_clean_sig,
            "held_clean_sigma": x120_held_clean_sig,
            "fit_pass": bool(x120_fit_sig <= FIT_GATE),
            "held_pass": bool(x120_held_sig <= HELD_GATE),
            "relative_l2": x120_met["relative_l2"],
            "support_iou": x120_met["support_iou"],
            "raw_accepted": int(cost120["raw_accepted"]),
            "raw_stalled": int(cost120["raw_stalled"]),
            "fit_sigma_at_0_15_30_60_90_120": [fit_traj_sigma[k] for k in (0, 15, 30, 60, 90, 120)],
        }

        # Noise-free + True-Calibration 120-step control on matched nominal (and cross-grid nominal)
        if cond == "nominal":
            obj_fit_nf = RawObjective(_FIXTURE, FIT, true_map_fit, clean_fit)
            x30_nf, _, w30_nf_fit, _, _ = refine(x0, obj_fit_nf, 30)
            w30_nf_held = obj_held_true.eval(x30_nf)[0].raw
            x120_nf, _, w120_nf_fit, _, _ = refine(x0, obj_fit_nf, 120)
            w120_nf_held = obj_held_true.eval(x120_nf)[0].raw
            noisefree_120_info = {
                "step30_fit_clean_sigma": matrix_noise_rms(w30_nf_fit - clean_fit, SIGMA),
                "step30_held_clean_sigma": matrix_noise_rms(w30_nf_held - clean_held, SIGMA),
                "step30_relative_l2": material_metrics(x30_nf.reshape(SIDE, SIDE), truth)["relative_l2"],
                "step120_fit_clean_sigma": matrix_noise_rms(w120_nf_fit - clean_fit, SIGMA),
                "step120_held_clean_sigma": matrix_noise_rms(w120_nf_held - clean_held, SIGMA),
                "step120_relative_l2": material_metrics(x120_nf.reshape(SIDE, SIDE), truth)["relative_l2"],
                "step120_held_pass_if_noise_added": bool(
                    matrix_noise_rms(w120_nf_held - raw_held, SIGMA) <= HELD_GATE
                ),
                "step120_held_sigma_with_obs_noise": matrix_noise_rms(w120_nf_held - raw_held, SIGMA),
            }

        # Exact SVD nullspace analysis on matched nominal
        if grid == "matched" and cond == "nominal":
            nullspace_info = _nullspace_analysis(
                _FIXTURE, cal_fit, cal_held, raw_fit, raw_held,
                chi_true, x30, x120, clean_held, obj_fit_true, obj_held_true,
            )

    # --- Component 4: Background model error on the 8 nominal cases (_001, _002) ---
    bg_mismatch_info = None
    if grid == "matched" and cond == "nominal" and int(obj_id.rsplit("_", 1)[1]) <= 2:
        bg_mismatch_info = {}
        for pct, model in _BIASED.items():
            obj_f_b_true = RawObjective(model, FIT, true_map_fit, raw_fit)
            obj_h_b_true = RawObjective(model, HELD, true_map_held, raw_held)
            obj_f_b_est = RawObjective(model, FIT, cal_fit, raw_fit)
            obj_h_b_est = RawObjective(model, HELD, cal_held, raw_held)

            wt_f_true = obj_f_b_true.eval(chi_true)[0].raw
            wt_h_true = obj_h_b_true.eval(chi_true)[0].raw
            wt_f_est = obj_f_b_est.eval(chi_true)[0].raw
            wt_h_est = obj_h_b_est.eval(chi_true)[0].raw

            x30_b, _, w30_bf, _, _ = refine(x0, obj_f_b_est, 30)
            w30_bh = obj_h_b_est.eval(x30_b)[0].raw
            x120_b, _, w120_bf, _, _ = refine(x0, obj_f_b_est, 120)
            w120_bh = obj_h_b_est.eval(x120_b)[0].raw

            bg_mismatch_info[f"plus_{pct}pct"] = {
                "truth_pure_model_fit_sigma": matrix_noise_rms(wt_f_true - clean_fit, SIGMA),
                "truth_pure_model_held_sigma": matrix_noise_rms(wt_h_true - clean_held, SIGMA),
                "truth_estcal_noisy_fit_sigma": matrix_noise_rms(wt_f_est - raw_fit, SIGMA),
                "truth_estcal_noisy_held_sigma": matrix_noise_rms(wt_h_est - raw_held, SIGMA),
                "refined30_fit_sigma": matrix_noise_rms(w30_bf - raw_fit, SIGMA),
                "refined30_held_sigma": matrix_noise_rms(w30_bh - raw_held, SIGMA),
                "refined30_relative_l2": material_metrics(x30_b.reshape(SIDE, SIDE), truth)["relative_l2"],
                "refined120_fit_sigma": matrix_noise_rms(w120_bf - raw_fit, SIGMA),
                "refined120_held_sigma": matrix_noise_rms(w120_bh - raw_held, SIGMA),
                "refined120_relative_l2": material_metrics(x120_b.reshape(SIDE, SIDE), truth)["relative_l2"],
            }

    return {
        "index": int(idx),
        "observation_id": obs_id,
        "object_id": obj_id,
        "family": fam,
        "condition": cond,
        "discretization": grid,
        "comp1_pure_noise": {
            "fit_sigma": comp1_fit_noise,
            "held_sigma": comp1_held_noise,
        },
        "truth_coarse_truecal": {
            "fit_clean_sigma": truth_truecal_clean_fit,
            "held_clean_sigma": truth_truecal_clean_held,
            "fit_noisy_sigma": truth_truecal_noisy_fit,
            "held_noisy_sigma": truth_truecal_noisy_held,
        },
        "truth_coarse_estcal": {
            "fit_clean_sigma": truth_estcal_clean_fit,
            "held_clean_sigma": truth_estcal_clean_held,
            "fit_noisy_sigma": truth_estcal_noisy_fit,
            "held_noisy_sigma": truth_estcal_noisy_held,
            "fit_pass": bool(truth_estcal_noisy_fit <= FIT_GATE),
            "held_pass": bool(truth_estcal_noisy_held <= HELD_GATE),
            "both_pass": bool(truth_estcal_noisy_fit <= FIT_GATE and truth_estcal_noisy_held <= HELD_GATE),
        },
        "x0": {
            "fit_sigma": x0_fit_sig,
            "held_sigma": x0_held_sig,
            "relative_l2": x0_met["relative_l2"],
            "support_iou": x0_met["support_iou"],
        },
        "refined30": {
            "fit_sigma": x30_fit_sig,
            "held_sigma": x30_held_sig,
            "fit_clean_sigma": x30_fit_clean_sig,
            "held_clean_sigma": x30_held_clean_sig,
            "fit_pass": bool(x30_fit_sig <= FIT_GATE),
            "held_pass": bool(x30_held_sig <= HELD_GATE),
            "relative_l2": x30_met["relative_l2"],
            "support_iou": x30_met["support_iou"],
            "raw_accepted": int(cost30["raw_accepted"]),
            "raw_stalled": int(cost30["raw_stalled"]),
        },
        "refined120": x120_info,
        "noisefree_truecal_control": noisefree_120_info,
        "nullspace_analysis": nullspace_info,
        "bg_mismatch": bg_mismatch_info,
    }


def summarize_cohort(rows, label):
    out = {"label": label, "count": len(rows)}
    out["comp1_pure_noise_fit"] = stats([r["comp1_pure_noise"]["fit_sigma"] for r in rows], FIT_GATE)
    out["comp1_pure_noise_held"] = stats([r["comp1_pure_noise"]["held_sigma"] for r in rows], HELD_GATE)

    out["truth_truecal_clean_fit"] = stats([r["truth_coarse_truecal"]["fit_clean_sigma"] for r in rows], FIT_GATE)
    out["truth_truecal_clean_held"] = stats([r["truth_coarse_truecal"]["held_clean_sigma"] for r in rows], HELD_GATE)
    out["truth_truecal_noisy_fit"] = stats([r["truth_coarse_truecal"]["fit_noisy_sigma"] for r in rows], FIT_GATE)
    out["truth_truecal_noisy_held"] = stats([r["truth_coarse_truecal"]["held_noisy_sigma"] for r in rows], HELD_GATE)

    out["truth_estcal_clean_fit"] = stats([r["truth_coarse_estcal"]["fit_clean_sigma"] for r in rows], FIT_GATE)
    out["truth_estcal_clean_held"] = stats([r["truth_coarse_estcal"]["held_clean_sigma"] for r in rows], HELD_GATE)
    out["truth_estcal_noisy_fit"] = stats([r["truth_coarse_estcal"]["fit_noisy_sigma"] for r in rows], FIT_GATE)
    out["truth_estcal_noisy_held"] = stats([r["truth_coarse_estcal"]["held_noisy_sigma"] for r in rows], HELD_GATE)
    out["truth_estcal_both_pass"] = int(sum(r["truth_coarse_estcal"]["both_pass"] for r in rows))

    out["x0_fit"] = stats([r["x0"]["fit_sigma"] for r in rows], FIT_GATE)
    out["x0_held"] = stats([r["x0"]["held_sigma"] for r in rows], HELD_GATE)
    out["x0_rel_l2"] = stats([r["x0"]["relative_l2"] for r in rows])

    out["refined30_fit"] = stats([r["refined30"]["fit_sigma"] for r in rows], FIT_GATE)
    out["refined30_held"] = stats([r["refined30"]["held_sigma"] for r in rows], HELD_GATE)
    out["refined30_fit_clean"] = stats([r["refined30"]["fit_clean_sigma"] for r in rows], FIT_GATE)
    out["refined30_held_clean"] = stats([r["refined30"]["held_clean_sigma"] for r in rows], HELD_GATE)
    out["refined30_rel_l2"] = stats([r["refined30"]["relative_l2"] for r in rows])

    if rows[0]["refined120"] is not None:
        out["refined120_fit"] = stats([r["refined120"]["fit_sigma"] for r in rows], FIT_GATE)
        out["refined120_held"] = stats([r["refined120"]["held_sigma"] for r in rows], HELD_GATE)
        out["refined120_fit_clean"] = stats([r["refined120"]["fit_clean_sigma"] for r in rows], FIT_GATE)
        out["refined120_held_clean"] = stats([r["refined120"]["held_clean_sigma"] for r in rows], HELD_GATE)
        out["refined120_rel_l2"] = stats([r["refined120"]["relative_l2"] for r in rows])

    if rows[0]["noisefree_truecal_control"] is not None:
        nf = [r["noisefree_truecal_control"] for r in rows]
        out["noisefree_step30_fit_clean"] = stats([x["step30_fit_clean_sigma"] for x in nf], FIT_GATE)
        out["noisefree_step30_held_clean"] = stats([x["step30_held_clean_sigma"] for x in nf], HELD_GATE)
        out["noisefree_step30_rel_l2"] = stats([x["step30_relative_l2"] for x in nf])
        out["noisefree_step120_fit_clean"] = stats([x["step120_fit_clean_sigma"] for x in nf], FIT_GATE)
        out["noisefree_step120_held_clean"] = stats([x["step120_held_clean_sigma"] for x in nf], HELD_GATE)
        out["noisefree_step120_rel_l2"] = stats([x["step120_relative_l2"] for x in nf])
        out["noisefree_step120_held_with_obs_noise"] = stats(
            [x["step120_held_sigma_with_obs_noise"] for x in nf], HELD_GATE
        )

    if rows[0]["nullspace_analysis"] is not None:
        ns = [r["nullspace_analysis"] for r in rows]
        out["nullspace_summary"] = {
            "J_fit_exact_null_dim": 328,
            "J_fit_rank_5e2": stats([x["J_fit_rank_5e2"] for x in ns]),
            "J_fit_rank_1e2": stats([x["J_fit_rank_1e2"] for x in ns]),
            "J_held_fro_frac_exact_null": stats([x["J_held_fro_frac_exact_null"] for x in ns]),
            "J_held_fro_frac_weak_tail": stats([x["J_held_fro_frac_weak_tail"] for x in ns]),
            "J_held_fro_frac_strong_fit": stats([x["J_held_fro_frac_strong_fit"] for x in ns]),
            "J_held_fro_frac_tail_plus_null": stats([x["J_held_fro_frac_tail_plus_null"] for x in ns]),
            "principal_sin_median": stats([x["principal_sin_median"] for x in ns]),
            "step30_dx_frac_exact_null": stats([x["dx_at_step30"]["dx_frac_exact_null"] for x in ns]),
            "step30_dx_frac_tail_plus_null": stats([x["dx_at_step30"]["dx_frac_tail_plus_null"] for x in ns]),
            "step30_held_lin_total": stats([x["dx_at_step30"]["held_sigma_linearized_total"] for x in ns]),
            "step30_held_lin_exact_null": stats([x["dx_at_step30"]["held_sigma_linearized_exact_null"] for x in ns]),
            "step30_held_lin_rowspace": stats([x["dx_at_step30"]["held_sigma_linearized_rowspace"] for x in ns]),
            "step30_held_lin_weak_tail": stats([x["dx_at_step30"]["held_sigma_linearized_weak_tail"] for x in ns]),
            "step30_held_lin_strong": stats([x["dx_at_step30"]["held_sigma_linearized_strong"] for x in ns]),
            "step30_held_lin_tail_plus_null": stats([x["dx_at_step30"]["held_sigma_linearized_tail_plus_null"] for x in ns]),
            "step120_dx_frac_exact_null": stats([x["dx_at_step120"]["dx_frac_exact_null"] for x in ns]),
            "step120_held_lin_total": stats([x["dx_at_step120"]["held_sigma_linearized_total"] for x in ns]),
            "step120_held_lin_exact_null": stats([x["dx_at_step120"]["held_sigma_linearized_exact_null"] for x in ns]),
            "step120_held_lin_rowspace": stats([x["dx_at_step120"]["held_sigma_linearized_rowspace"] for x in ns]),
            "step120_held_lin_tail_plus_null": stats([x["dx_at_step120"]["held_sigma_linearized_tail_plus_null"] for x in ns]),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = perf_counter()
    with np.load(W3_DIR / "ood_reconstructions.npz", allow_pickle=False) as d:
        splits = d["split"]
        discs = d["discretization"]
        conds = d["condition"]

    indices = np.flatnonzero(splits == "ood_test").tolist()
    print(f"[P1-2] Evaluating {len(indices)} OOD observations across {args.workers} workers...", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futs = [pool.submit(_process_observation, idx) for idx in indices]
        for k, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if k % 24 == 0 or k == len(indices):
                print(f"  completed {k:3d}/{len(indices)} ({perf_counter() - t0:.1f}s)", flush=True)

    rows.sort(key=lambda r: r["index"])

    matched_nom = [r for r in rows if r["discretization"] == "matched" and r["condition"] == "nominal"]
    matched_sh = [r for r in rows if r["discretization"] == "matched" and r["condition"] == "ood_shared"]
    matched_non = [r for r in rows if r["discretization"] == "matched" and r["condition"] == "ood_nonshared"]
    cross_nom = [r for r in rows if r["discretization"] == "fine_to_coarse" and r["condition"] == "nominal"]
    cross_ids = {r["object_id"] for r in cross_nom}
    matched_nom_8 = [r for r in matched_nom if r["object_id"] in cross_ids]

    # Split matched_nom into 36 moderate-contrast families vs 12 high_contrast
    matched_nom_mod36 = [r for r in matched_nom if r["family"] != "high_contrast"]
    matched_nom_hc12 = [r for r in matched_nom if r["family"] == "high_contrast"]
    matched_nom_fitpass36 = [r for r in matched_nom if r["refined30"]["fit_pass"]]

    # Summarize background mismatch (8 nominal cases)
    bg_rows = [r for r in matched_nom if r["bg_mismatch"] is not None]
    bg_summary = {}
    for pct in (1, 5, 10):
        k = f"plus_{pct}pct"
        bg_summary[k] = {
            "count": len(bg_rows),
            "truth_pure_model_fit": stats([r["bg_mismatch"][k]["truth_pure_model_fit_sigma"] for r in bg_rows], FIT_GATE),
            "truth_pure_model_held": stats([r["bg_mismatch"][k]["truth_pure_model_held_sigma"] for r in bg_rows], HELD_GATE),
            "truth_estcal_noisy_fit": stats([r["bg_mismatch"][k]["truth_estcal_noisy_fit_sigma"] for r in bg_rows], FIT_GATE),
            "truth_estcal_noisy_held": stats([r["bg_mismatch"][k]["truth_estcal_noisy_held_sigma"] for r in bg_rows], HELD_GATE),
            "refined30_fit": stats([r["bg_mismatch"][k]["refined30_fit_sigma"] for r in bg_rows], FIT_GATE),
            "refined30_held": stats([r["bg_mismatch"][k]["refined30_held_sigma"] for r in bg_rows], HELD_GATE),
            "refined30_rel_l2": stats([r["bg_mismatch"][k]["refined30_relative_l2"] for r in bg_rows]),
            "refined120_fit": stats([r["bg_mismatch"][k]["refined120_fit_sigma"] for r in bg_rows], FIT_GATE),
            "refined120_held": stats([r["bg_mismatch"][k]["refined120_held_sigma"] for r in bg_rows], HELD_GATE),
            "refined120_rel_l2": stats([r["bg_mismatch"][k]["refined120_relative_l2"] for r in bg_rows]),
        }

    # Family breakdown on matched nominal
    family_summaries = {
        fam: summarize_cohort([r for r in matched_nom if r["family"] == fam], f"matched_nominal_{fam}")
        for fam in FAMILIES
    }

    # Also cross-check against learning_review.json noise-stop arm
    lr = json.loads((LR_DIR / "learning_review.json").read_text())
    noise_stop_summary = [s for s in lr["summary"] if s["arm"] == "L2 noise stop"]

    payload = {
        "workstream": "WS3 / P1-2: Root-Cause Diagnosis of Held-Out Noise-Gate Failure",
        "setup": {
            "full_grid": [40, 40],
            "roi_grid": [20, 20],
            "real_material_unknowns": 400,
            "fit_ports": 8,
            "fit_complex_channels": 36,
            "fit_real_constraints": 72,
            "held_ports": 4,
            "held_complex_channels": 10,
            "held_real_constraints": 20,
            "exact_fit_nullspace_min_dim": 400 - 72,
            "sigma_target": SIGMA,
            "fit_gate_sigma": FIT_GATE,
            "held_gate_sigma": HELD_GATE,
            "method": L2_NAME,
        },
        "wall_seconds": float(perf_counter() - t0),
        "cohorts": {
            "matched_nominal_48": summarize_cohort(matched_nom, "matched_nominal_48"),
            "matched_shared_48": summarize_cohort(matched_sh, "matched_shared_48"),
            "matched_nonshared_48": summarize_cohort(matched_non, "matched_nonshared_48"),
            "cross_grid_nominal_8": summarize_cohort(cross_nom, "cross_grid_nominal_8"),
            "matched_nominal_paired_8": summarize_cohort(matched_nom_8, "matched_nominal_paired_8"),
            "matched_nominal_moderate_36": summarize_cohort(matched_nom_mod36, "matched_nominal_moderate_36"),
            "matched_nominal_high_contrast_12": summarize_cohort(matched_nom_hc12, "matched_nominal_high_contrast_12"),
            "matched_nominal_fitpass30_36": summarize_cohort(matched_nom_fitpass36, "matched_nominal_fitpass30_36"),
        },
        "family_matched_nominal": family_summaries,
        "background_mismatch_8": bg_summary,
        "learning_review_noise_stop_reference": noise_stop_summary,
        "per_observation": rows,
    }

    out_path = OUT_DIR / "ws3_learning_gate_budget.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB) in {perf_counter() - t0:.1f}s", flush=True)

    # Print executive summary table
    for key in ("matched_nominal_48", "matched_shared_48", "matched_nominal_moderate_36",
                "matched_nominal_high_contrast_12", "cross_grid_nominal_8", "matched_nominal_paired_8"):
        c = payload["cohorts"][key]
        print(f"\n=== {key} (n={c['count']}) ===")
        print(f"  Comp1 Pure noise     : fit={c['comp1_pure_noise_fit']['median']:.3f}σ, held={c['comp1_pure_noise_held']['median']:.3f}σ")
        print(f"  Comp2/Truth true-cal : fit_clean={c['truth_truecal_clean_fit']['median']:.3f}σ, held_clean={c['truth_truecal_clean_held']['median']:.3f}σ | noisy held={c['truth_truecal_noisy_held']['median']:.3f}σ")
        print(f"  Comp3 Truth est-cal  : fit_clean={c['truth_estcal_clean_fit']['median']:.3f}σ, held_clean={c['truth_estcal_clean_held']['median']:.3f}σ | noisy fit={c['truth_estcal_noisy_fit']['median']:.3f}σ ({c['truth_estcal_noisy_fit']['pass_count']}/{c['count']}), held={c['truth_estcal_noisy_held']['median']:.3f}σ ({c['truth_estcal_noisy_held']['pass_count']}/{c['count']}), both={c['truth_estcal_both_pass']}/{c['count']}")
        print(f"  Comp5 X0             : fit={c['x0_fit']['median']:.2f}σ, held={c['x0_held']['median']:.2f}σ, L2={c['x0_rel_l2']['mean']:.3f}")
        print(f"  Comp5 Refined 30     : fit={c['refined30_fit']['median']:.3f}σ ({c['refined30_fit']['pass_count']}/{c['count']}), held={c['refined30_held']['median']:.3f}σ ({c['refined30_held']['pass_count']}/{c['count']}), held_clean={c['refined30_held_clean']['median']:.3f}σ, L2={c['refined30_rel_l2']['mean']:.3f}")
        if "refined120_fit" in c:
            print(f"  Comp5 Refined 120    : fit={c['refined120_fit']['median']:.3f}σ ({c['refined120_fit']['pass_count']}/{c['count']}), held={c['refined120_held']['median']:.3f}σ ({c['refined120_held']['pass_count']}/{c['count']}), held_clean={c['refined120_held_clean']['median']:.3f}σ, L2={c['refined120_rel_l2']['mean']:.3f}")
        if "noisefree_step120_fit_clean" in c:
            print(f"  Noisefree-TrueCal 30 : fit_clean={c['noisefree_step30_fit_clean']['median']:.3f}σ, held_clean={c['noisefree_step30_held_clean']['median']:.3f}σ, L2={c['noisefree_step30_rel_l2']['mean']:.3f}")
            print(f"  Noisefree-TrueCal 120: fit_clean={c['noisefree_step120_fit_clean']['median']:.3f}σ, held_clean={c['noisefree_step120_held_clean']['median']:.3f}σ, L2={c['noisefree_step120_rel_l2']['mean']:.3f}, held+noise={c['noisefree_step120_held_with_obs_noise']['median']:.3f}σ ({c['noisefree_step120_held_with_obs_noise']['pass_count']}/{c['count']})")
        if "nullspace_summary" in c:
            ns = c["nullspace_summary"]
            print(f"  Nullspace J_held leak: exact_null={100*ns['J_held_fro_frac_exact_null']['median']:.1f}%, weak_tail={100*ns['J_held_fro_frac_weak_tail']['median']:.1f}%, tail+null={100*ns['J_held_fro_frac_tail_plus_null']['median']:.1f}%, strong_fit={100*ns['J_held_fro_frac_strong_fit']['median']:.1f}%")
            print(f"  Nullspace dx@30      : exact_null={100*ns['step30_dx_frac_exact_null']['median']:.1f}% | lin_held total={ns['step30_held_lin_total']['median']:.2f}σ (null={ns['step30_held_lin_exact_null']['median']:.2f}σ, row={ns['step30_held_lin_rowspace']['median']:.2f}σ, tail+null={ns['step30_held_lin_tail_plus_null']['median']:.2f}σ)")
            print(f"  Nullspace dx@120     : exact_null={100*ns['step120_dx_frac_exact_null']['median']:.1f}% | lin_held total={ns['step120_held_lin_total']['median']:.2f}σ (null={ns['step120_held_lin_exact_null']['median']:.2f}σ, row={ns['step120_held_lin_rowspace']['median']:.2f}σ, tail+null={ns['step120_held_lin_tail_plus_null']['median']:.2f}σ)")

    print("\n=== Comp4 Background Mismatch (n=8 nominal) ===")
    for pct in (1, 5, 10):
        b = bg_summary[f"plus_{pct}pct"]
        print(f"  +{pct:2d}% host: truth_pure held={b['truth_pure_model_held']['median']:.2f}σ | truth_est_noisy held={b['truth_estcal_noisy_held']['median']:.2f}σ | ref30 held={b['refined30_held']['median']:.2f}σ (L2={b['refined30_rel_l2']['mean']:.3f}) | ref120 held={b['refined120_held']['median']:.2f}σ (L2={b['refined120_rel_l2']['mean']:.3f})")


if __name__ == "__main__":
    main()
