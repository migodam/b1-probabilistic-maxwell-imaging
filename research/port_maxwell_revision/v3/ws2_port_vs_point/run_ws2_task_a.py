"""Workstream 2 - Task A: Mathematical & Diagnostic Audit of Fig. 16 vs. RF Isolation.

Reconciles the 13.2-40.6x noise forward discrepancy in audit_v2_rf_isolation.json
with Fig. 16's 0.27 pp held-out wave / 0.004 Rel-L2 port-modeling main effect by:
  1. Auditing definitions, physics conditions, denominators, and proving exact Woodbury
     equivalence of Fig. 16's PointReferenceBlock (which already embeds full coupled
     Z_b and exact low-rank port feedback G_V - G_oc).
  2. Performing exact SVD projection of whitened model error e_model(X) onto the
     whitened material Jacobian J_X = U_X Sigma_X V_X^T, computing TV-regularized
     data-space filtering P_data = J_X (J_X^T J_X + H_R)^{-1} J_X^T, and comparing
     exact linearized Gauss-Newton + TV material bias delta_x_lin against full
     180-step nonlinear DBIM-GN inversion differences hat_x_approx - hat_x_port
     across all 4 existing phantoms (pm2_001..pm2_004).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for _var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy.linalg import cholesky, cho_factor, cho_solve, solve_triangular, svd
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

ROOT = Path("/Volumes/migodam's-external-brain/Research/Inv_SLAM")
W2 = ROOT / ".artifacts/port_maxwell_20261203/w2_classical_graft"
BG = ROOT / ".artifacts/port_maxwell_20261203/report_revision/background"
OUT = ROOT / ".artifacts/port_maxwell_20261203/report_v3/ws2_port_vs_point"
RUNS_DIR = OUT / "task_a_runs"

sys.path.insert(0, str(W2))
sys.path.insert(0, str(BG))

from active_state import active_state
from background_models import full_port, inverse, nominal, physical_background, point_model
from graft_data import COARSE_SIDE, FREQUENCIES_HZ, GAMMA, LIGHT_M_S, N_PORTS, atomic_npz
from graft_instrument import CompositeLink, fit_initial
from graft_refinement import TVPrior, dbim_gn
from graft_solvers import Budget, Deadline, History, RawTerm
from port_maxwell_block import (
    ContractError, MaxwellFactory, PortMaxwellObservationBlock, RawJointLikelihood,
)
from run_background_study import fit_link_control
from run_classical_graft import (
    TV_EPSILON, TV_WEIGHT, covariance_factors, dump_json, load, material_metrics, relative,
)
from run_dbim_fixture_ablation import refit_five_backgrounds

SHAPE = (COARSE_SIDE, COARSE_SIDE)
FIT_HZ = float(FREQUENCIES_HZ[0])
HELD_HZ = float(FREQUENCIES_HZ[1])
ITER_LIMIT = 180
WALL_LIMIT = 90.0


class ScaledNoFeedbackPointBlock:
    """Calibrated point-source model with diagonal Z_b, no port feedback, and
    optional pairwise empty-chamber reference-field normalization.

    Delta U(chi) = -U_diag @ (gain * Delta Z_oc^{pt,free}(chi)) @ U_diag.
    Exact analytical Jacobian via open-port current-drive block.
    """

    def __init__(self, manifest, B_pt, G_free, C_pt, Z_diag, gain=None):
        self.manifest = manifest
        self.Z_diag = Z_diag
        self.U_diag = inverse(Z_diag)
        self.u_diag_vec = np.diag(self.U_diag)
        self.block = active_state(
            MaxwellFactory.from_reduced(manifest, B_pt, G_free, C_pt, Z_diag)
            .drive("current", dense_state=True)
        )
        self.gain = np.ones((len(Z_diag), len(Z_diag)), dtype=complex) if gain is None else np.asarray(gain, dtype=complex)
        self.counts = self.block.counts

    def state(self, chi):
        return self.block.state(chi)

    def forward(self, chi, state=None):
        dZ = self.block.forward(chi, state)
        return -self.U_diag @ (self.gain * dZ) @ self.U_diag

    def diagonal_jacobian(self, chi, state=None):
        J_dZ = self.block.diagonal_jacobian(chi, state)
        scale = -(self.u_diag_vec[:, None] * self.u_diag_vec[None, :]) * self.gain
        return scale[:, :, None] * J_dZ


def build_existing_chamber_models(frequency_hz):
    """Construct all Task A forward models for the existing R=1.13 m chamber."""
    coarse, ops, circuit = nominal(frequency_hz)
    bg = physical_background(frequency_hz)
    Z_b = inverse(ops.U)
    U_b = ops.U
    Z_diag = np.diag(np.diag(Z_b))
    U_diag = inverse(Z_diag)
    B_pt = bg.point_illumination
    C_pt = -1j * GAMMA * coarse.operator.coeff * B_pt.T
    gain_ref = bg.radiation_reference / bg.point_radiation

    blk_full = active_state(full_port(frequency_hz, ops))
    manifest = blk_full.manifest

    # Fig. 16 models (exact same objects as run_background_study.py)
    blk_fig16_pt = point_model(frequency_hz, False)
    blk_fig16_pt.block = active_state(blk_fig16_pt.block)
    blk_fig16_pt.counts = blk_fig16_pt.block.counts

    blk_fig16_ref = point_model(frequency_hz, True)
    blk_fig16_ref.block = active_state(blk_fig16_ref.block)
    blk_fig16_ref.counts = blk_fig16_ref.block.counts

    # Explicit voltage-driven point model with exact coupled Z_b (to verify Woodbury equivalence)
    blk_pt_coupled_voltage = active_state(
        MaxwellFactory.from_reduced(manifest, B_pt, ops.G, C_pt, Z_b)
        .drive("voltage", dense_state=True)
    )

    # Diagonal Z_b with diagonal self-feedback (point illumination)
    blk_pt_diag_fb = active_state(
        MaxwellFactory.from_reduced(manifest, B_pt, ops.G, C_pt, Z_diag)
        .drive("voltage", dense_state=True)
    )

    # Finite aperture + coupled Z_b, DELETING low-rank port feedback G_V - G_oc
    blk_ap_nofb = active_state(
        PortMaxwellObservationBlock.from_driven(
            manifest, ops.B @ U_b, ops.G, -U_b @ ops.C, U_b,
            mode="aperture_no_feedback", data_kind="delta_admittance", dense_state=True,
        )
    )

    # True calibrated ideal point-source: free-space point + diagonal Z_b + NO feedback
    blk_calpoint = ScaledNoFeedbackPointBlock(manifest, B_pt, ops.G, C_pt, Z_diag, gain=None)
    blk_calpoint_ref = ScaledNoFeedbackPointBlock(manifest, B_pt, ops.G, C_pt, Z_diag, gain=gain_ref)

    return {
        "FullPort": blk_full,
        "Fig16_Point": blk_fig16_pt,
        "Fig16_PointRef": blk_fig16_ref,
        "Pt_CoupledZ_VoltageCheck": blk_pt_coupled_voltage,
        "Pt_DiagZ_WithFB": blk_pt_diag_fb,
        "Aperture_NoFeedback": blk_ap_nofb,
        "CalPoint": blk_calpoint,
        "CalPoint_RefNorm": blk_calpoint_ref,
    }, coarse, ops, bg, circuit


def exact_tv_hessian(prior: TVPrior, chi: np.ndarray, channels: int) -> np.ndarray:
    """Exact second derivative of smoothed edge TV prior."""
    d = prior._differences(chi)
    low, high = prior._low, prior._high
    n = prior.size
    s = np.hypot(np.abs(d), prior.epsilon)

    def _mat(w):
        return coo_matrix(
            (np.tile(w, 4) * np.repeat((1, 1, -1, -1), prior.edge_count),
             (np.r_[low, high, low, high], np.r_[low, high, high, low])),
            shape=(n, n),
        ).toarray()

    if channels == 1:
        w = prior._scale * (prior.epsilon ** 2) / (s ** 3)
        return _mat(w)
    dr, di = d.real, d.imag
    H_rr = _mat(prior._scale * (1.0 / s - (dr * dr) / (s ** 3)))
    H_ii = _mat(prior._scale * (1.0 / s - (di * di) / (s ** 3)))
    H_ri = _mat(prior._scale * (-(dr * di) / (s ** 3)))
    return np.block([[H_rr, H_ri], [H_ri, H_ii]])


def lagged_tv_hessian(prior: TVPrior, chi: np.ndarray, channels: int) -> np.ndarray:
    L = prior._lagged_laplacian(chi).toarray()
    if channels == 1:
        return L
    z = np.zeros_like(L)
    return np.block([[L, z], [z, L]])


def run_single_nonlinear_arm(args):
    """Run 5-state Fixed GLS + 180-step DBIM-GN for one (case, model_name)."""
    case, model_name = args
    fit = load("fit_observations.npz")
    hold = load("frequency_holdout.npz")
    audit = load("offline_truth_and_circuit.npz")
    cid = str(fit["scenario_ids"][case])
    npz_path = RUNS_DIR / f"{cid}__{model_name}.npz"
    json_path = RUNS_DIR / f"{cid}__{model_name}.json"
    if json_path.exists() and npz_path.exists():
        return json.loads(json_path.read_text())

    models_350, _, ops_350, _, _ = build_existing_chamber_models(FIT_HZ)
    models_425, _, ops_425, _, _ = build_existing_chamber_models(HELD_HZ)
    blk_fit = models_350[model_name]
    blk_held = models_425[model_name]
    blk_held_common = models_425["FullPort"]

    truth = audit["chi_coarse"][case].reshape(SHAPE)
    limits = (float(fit["material_box_real_upper"][case]),
              float(fit["material_box_imag_upper"][case]))
    prior = TVPrior(SHAPE, TV_WEIGHT, TV_EPSILON)
    budget = Budget(WALL_LIMIT, ITER_LIMIT)

    t0 = perf_counter()
    init_link, _ = fit_initial(fit["loads"], fit["raw_obs"][case, :5])
    link, gls_trace = refit_five_backgrounds(fit, case, init_link, budget)
    cal_sec = perf_counter() - t0

    term = RawTerm(fit["raw_obs"][case, :0], fit["raw_obs"][case, 6], None,
                   fit["loads"][:0], link=link,
                   separable_covariance=covariance_factors(fit, (6,)))
    history = History(blk_fit, term, budget, limits, prior)
    error = None
    try:
        stop = dbim_gn(history, np.zeros(COARSE_SIDE ** 2), link)
    except Deadline:
        stop = "wall_limit"
    except (ContractError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        stop = "numerical_failure"
        error = f"{type(exc).__name__}: {exc}"

    sel = history.best
    chi = sel.chi
    metrics = material_metrics(chi.reshape(SHAPE), truth)

    # Fit marginal residual
    like_marg = RawJointLikelihood(None, fit["raw_obs"][case, 6], order="C", weight=2.0,
                                   separable_covariance=covariance_factors(fit, (6,)))
    fit_W = link.predict(sel.point.delta)
    fit_rms = float(np.linalg.norm(like_marg.evaluate(None, fit_W).whitened_residual)
                    / np.sqrt(2 * fit_W.size))

    # Held-out 425 MHz predictions
    held_inc_clean = audit["raw_clean"][case, 1, 6] - audit["raw_clean"][case, 1, 0]
    exact_hold_link = fit_link_control(HELD_HZ)
    # Model's own transported link
    if model_name in ("CalPoint", "CalPoint_RefNorm", "Pt_DiagZ_WithFB"):
        u350_m = inverse(np.diag(np.diag(inverse(ops_350.U))))
        u425_m = inverse(np.diag(np.diag(inverse(ops_425.U))))
        transport = u425_m - u350_m
    else:
        transport = ops_425.U - ops_350.U
    # Also evaluate with common empty U shift (exact Fig. 16 protocol!)
    held_link_common_shift = link.transport(ops_425.U - ops_350.U)
    held_link_own_shift = link.transport(transport)

    held_dU_own = blk_held.forward(chi)
    held_W_common_shift = (held_link_common_shift.predict(held_dU_own)
                           - held_link_common_shift.predict(np.zeros_like(held_dU_own)))
    held_W_own_shift = (held_link_own_shift.predict(held_dU_own)
                        - held_link_own_shift.predict(np.zeros_like(held_dU_own)))

    common_dU = blk_held_common.forward(chi)
    common_W = (exact_hold_link.predict(common_dU)
                - exact_hold_link.predict(np.zeros_like(common_dU)))

    row = dict(
        scenario_id=cid,
        case_index=case,
        model=model_name,
        stop_reason=stop,
        error=error,
        selected_iteration=int(sel.iteration),
        online_seconds=float(budget.elapsed()),
        cal_seconds=float(cal_sec),
        fit_white_target_rms_sigma=fit_rms,
        holdout_raw_increment_relative_clean=relative(held_W_common_shift - held_inc_clean, held_inc_clean),
        holdout_own_transport_relative_clean=relative(held_W_own_shift - held_inc_clean, held_inc_clean),
        common_model_holdout_raw_increment_relative_clean=relative(common_W - held_inc_clean, held_inc_clean),
        **metrics,
    )
    atomic_npz(npz_path, dict(chi=chi.reshape(SHAPE), truth=truth,
                              fit_link_A=link.A, fit_link_T=link.T, fit_link_D=link.D))
    dump_json(json_path, row)
    return row


def analyze_point(chi_eval, models, link, like, diff_noise_rms, diff_chol, prior,
                  channels, truth_vec, nl_estimates, full_est_vec, limits):
    """Compute exact SVD projection, TV data-space filter, and linearized GN+TV bias."""
    blk_full = models["FullPort"]
    st = blk_full.state(chi_eval)
    dU_full = blk_full.forward(chi_eval, st)
    W_full = link.predict(dU_full)
    W_off = link.predict(np.zeros_like(dU_full))
    sig_norm = float(np.linalg.norm(W_full - W_off))

    # Whitened material Jacobian J_X (512 x M)
    J_dU = blk_full.diagonal_jacobian(chi_eval, st)
    J_W = link.jvp(dU_full, J_dU)
    J_wc = like.whiten_jacobian(None, J_W)  # (256, 1024)
    if channels == 1:
        J_X = np.vstack([J_wc.real, J_wc.imag])
        x_eval_vec = chi_eval.real.copy()
        upper = np.full(COARSE_SIDE ** 2, limits[0])
    else:
        J_X = np.block([[J_wc.real, -J_wc.imag], [J_wc.imag, J_wc.real]])
        x_eval_vec = np.r_[chi_eval.real, chi_eval.imag]
        upper = np.r_[np.full(COARSE_SIDE ** 2, limits[0]),
                      np.full(COARSE_SIDE ** 2, limits[1])]

    U_svd, s_svd, _ = svd(J_X, full_matrices=True)
    rank = int(np.sum(s_svd > 1e-10 * s_svd[0]))
    free = (x_eval_vec > 1e-3) & (x_eval_vec < upper - 1e-3)

    H_lag = lagged_tv_hessian(prior, chi_eval, channels)
    H_exact = exact_tv_hessian(prior, chi_eval, channels)
    eye_m = 1e-10 * np.eye(J_X.shape[1])

    JTJ = J_X.T @ J_X
    cho_lag = cho_factor(JTJ + H_lag + eye_m, lower=True)
    cho_exact = cho_factor(JTJ + H_exact + eye_m, lower=True)

    # Active-set (box-constrained) solver at chi_eval
    if np.any(free):
        H_exact_ff = (JTJ + H_exact)[np.ix_(free, free)] + 1e-10 * np.eye(int(np.sum(free)))
        cho_exact_box = cho_factor(H_exact_ff, lower=True)
        J_free = J_X[:, free]
    else:
        cho_exact_box = None
        J_free = None

    # Unregularized truncated SVD pseudoinverse (threshold 1e-2 * s1 for reference)
    strong_med_mask = s_svd >= 1e-2 * s_svd[0]

    per_model = {}
    for name in ("Fig16_Point", "Fig16_PointRef", "Pt_DiagZ_WithFB",
                 "Aperture_NoFeedback", "CalPoint", "CalPoint_RefNorm"):
        blk = models[name]
        dU_m = blk.forward(chi_eval)
        W_m = link.predict(dU_m)
        e_raw = W_m - W_full
        e_c = like.whiten_jacobian(None, e_raw[..., None])[:, 0]
        e_vec = np.r_[e_c.real, e_c.imag]
        e_norm = float(np.linalg.norm(e_vec))
        e2 = float(np.dot(e_vec, e_vec))
        rms_sigma = float(e_norm / np.sqrt(e_vec.size))
        rel_sig = float(np.linalg.norm(e_raw) / sig_norm)
        in_diff_noise = float(np.linalg.norm(e_raw) / diff_noise_rms)
        w_diff = float(np.linalg.norm(solve_triangular(diff_chol, e_raw.ravel(), lower=True)) / np.sqrt(N_PORTS ** 2))

        # SVD energy decomposition
        coeffs = U_svd.T @ e_vec
        frac_exact_ker = float(np.sum(coeffs[rank:] ** 2) / e2)
        m_strong = s_svd >= 0.1 * s_svd[0]
        m_med = (s_svd < 0.1 * s_svd[0]) & (s_svd >= 0.01 * s_svd[0])
        m_weak = (s_svd < 0.01 * s_svd[0]) & (s_svd > 1e-10 * s_svd[0])
        m_vweak = (s_svd < 0.001 * s_svd[0]) & (s_svd > 1e-10 * s_svd[0])
        frac_strong = float(np.sum(coeffs[:len(s_svd)][m_strong] ** 2) / e2)
        frac_med = float(np.sum(coeffs[:len(s_svd)][m_med] ** 2) / e2)
        frac_weak = float(np.sum(coeffs[:len(s_svd)][m_weak] ** 2) / e2)
        frac_vweak = float(np.sum(coeffs[:len(s_svd)][m_vweak] ** 2) / e2)

        # Exact linearized GN+TV biases and data-space filter P_data e_model = -J_X dx_lin
        rhs = J_X.T @ e_vec
        dx_lag = -cho_solve(cho_lag, rhs)
        dx_exact = -cho_solve(cho_exact, rhs)
        dx_box = np.zeros_like(dx_exact)
        if cho_exact_box is not None:
            dx_box[free] = -cho_solve(cho_exact_box, rhs[free])

        # Data-space leakage vs rejection into irreducible wave residual
        # Note: predicted explained error is -J_X dx_lin = P_data e_vec
        e_explained_lag = -J_X @ dx_lag
        e_explained_exact = -J_X @ dx_exact
        e_explained_box = -J_X @ dx_box
        tv_resid_frac_lag = float(np.sum((e_vec - e_explained_lag) ** 2) / e2)
        tv_leak_frac_lag = float(np.sum(e_explained_lag ** 2) / e2)
        tv_resid_frac_exact = float(np.sum((e_vec - e_explained_exact) ** 2) / e2)
        tv_leak_frac_exact = float(np.sum(e_explained_exact ** 2) / e2)
        tv_resid_frac_box = float(np.sum((e_vec - e_explained_box) ** 2) / e2)
        tv_leak_frac_box = float(np.sum(e_explained_box ** 2) / e2)

        # Unregularized truncated-SVD bias (modes >= 1e-2 s1) to show TV attenuation
        # Compute via min-norm pseudoinverse on modes >= 1e-2 s1
        V_full = svd(J_X, full_matrices=False)[2]
        inv_s = np.where(strong_med_mask, 1.0 / s_svd, 0.0)
        dx_unreg_tsvd = -(V_full.T @ (inv_s * coeffs[:len(s_svd)]))

        # Compare against actual full nonlinear inversion difference
        chi_nl = nl_estimates[name]
        diff_nl = (chi_nl - full_est_vec)
        nl_norm_rel = float(np.linalg.norm(diff_nl) / np.linalg.norm(truth_vec))

        def _cos(a, b):
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0

        per_model[name] = dict(
            rel_to_object_signal=rel_sig,
            whitened_rms_sigma=rms_sigma,
            whitened_l2_norm=e_norm,
            in_differenced_noise_rms=in_diff_noise,
            in_whitened_diff_noise_rms=w_diff,
            svd_energy_fractions=dict(
                exact_ker_JT=frac_exact_ker,
                strong_ge_0p1_s1=frac_strong,
                moderate_0p01_to_0p1_s1=frac_med,
                weak_lt_0p01_s1=frac_weak,
                very_weak_lt_0p001_s1=frac_vweak,
            ),
            tv_data_filter=dict(
                lagged_tv_rejected_residual_frac=tv_resid_frac_lag,
                lagged_tv_leaked_signal_frac=tv_leak_frac_lag,
                exact_tv_rejected_residual_frac=tv_resid_frac_exact,
                exact_tv_leaked_signal_frac=tv_leak_frac_exact,
                exact_tv_box_rejected_residual_frac=tv_resid_frac_box,
                exact_tv_box_leaked_signal_frac=tv_leak_frac_box,
            ),
            linearized_bias_rel_truth=dict(
                unreg_tsvd_1e2=float(np.linalg.norm(dx_unreg_tsvd) / np.linalg.norm(truth_vec)),
                lagged_tv=float(np.linalg.norm(dx_lag) / np.linalg.norm(truth_vec)),
                exact_tv=float(np.linalg.norm(dx_exact) / np.linalg.norm(truth_vec)),
                exact_tv_box=float(np.linalg.norm(dx_box) / np.linalg.norm(truth_vec)),
                tv_attenuation_ratio_vs_unreg=float(
                    np.linalg.norm(dx_exact) / max(np.linalg.norm(dx_unreg_tsvd), 1e-30)
                ),
            ),
            nonlinear_comparison=dict(
                actual_nl_diff_rel_truth=nl_norm_rel,
                cosine_lagged_tv=float(_cos(dx_lag, diff_nl)),
                cosine_exact_tv=float(_cos(dx_exact, diff_nl)),
                cosine_exact_tv_box=float(_cos(dx_box, diff_nl)),
                ratio_exact_tv_box_to_nl=float(
                    np.linalg.norm(dx_box) / max(np.linalg.norm(diff_nl), 1e-30)
                ),
            ),
        )

    return dict(
        jacobian_shape=list(J_X.shape),
        exact_rank=rank,
        antisymmetric_kernel_dim=int(J_X.shape[0] - rank),
        free_box_count=int(np.sum(free)),
        singular_values=s_svd.tolist(),
        s1=float(s_svd[0]),
        s50=float(s_svd[49]),
        s100=float(s_svd[99]),
        s150=float(s_svd[149]),
        s200=float(s_svd[199]),
        s272=float(s_svd[271]),
        models=per_model,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    fit = load("fit_observations.npz")
    audit = load("offline_truth_and_circuit.npz")

    # 1. Run nonlinear 5-state Fixed GLS DBIM-GN for the 4 new ablation arms across all 4 phantoms
    new_arms = ("Pt_DiagZ_WithFB", "Aperture_NoFeedback", "CalPoint", "CalPoint_RefNorm")
    tasks = [(case, m) for case in range(4) for m in new_arms]
    print(f"Running {len(tasks)} Task A nonlinear 5-state GLS DBIM-GN inversions (4 workers)...", flush=True)
    t_start = perf_counter()
    with threadpool_limits(limits=1), ProcessPoolExecutor(max_workers=4) as pool:
        new_rows = list(pool.map(run_single_nonlinear_arm, tasks))
    print(f"Task A nonlinear runs complete in {perf_counter() - t_start:.1f}s", flush=True)

    # 2. Load existing Fig. 16 factorial results and audit_v2_rf_isolation.json
    rf_iso = json.loads((W2 / "audit_v2_rf_isolation.json").read_text())
    bg_summary = json.loads((BG / "background_summary.json").read_text())
    factorial_rows = json.loads((BG / "results/factorial/results.json").read_text())["rows"]

    # Verify Fig. 16 calibration provenance
    fresh_rows = [r for r in factorial_rows if r["mode"].startswith("fresh_")]
    live_cal_counts = sorted({r["live_calibration_matrix_count"] for r in fresh_rows})
    cal_regimes = sorted({r["calibration_regime"] for r in fresh_rows})

    # 3. Woodbury equivalence proof + physical coupling metrics
    models_350, coarse_350, ops_350, bg_350, circuit_350 = build_existing_chamber_models(FIT_HZ)
    models_425, coarse_425, ops_425, bg_425, circuit_425 = build_existing_chamber_models(HELD_HZ)

    woodbury_check = []
    for freq_hz, mdls in ((FIT_HZ, models_350), (HELD_HZ, models_425)):
        for case in range(4):
            chi = audit["chi_coarse"][case]
            dU_fig16 = mdls["Fig16_Point"].forward(chi)
            dU_volt = mdls["Pt_CoupledZ_VoltageCheck"].forward(chi)
            woodbury_check.append(dict(
                frequency_hz=freq_hz,
                scenario_id=str(fit["scenario_ids"][case]),
                relative_diff=relative(dU_fig16 - dU_volt, dU_volt),
            ))
    max_woodbury_err = max(x["relative_diff"] for x in woodbury_check)

    # Physical chamber parameters at 350 MHz
    Z_b = inverse(ops_350.U)
    Z_diag = np.diag(np.diag(Z_b))
    lam0 = LIGHT_M_S / FIT_HZ
    d_spacing = 2.0 * 1.13 * np.sin(np.pi / N_PORTS)
    chamber_physics = dict(
        frequency_hz=FIT_HZ,
        lambda0_m=float(lam0),
        array_radius_m=1.13,
        array_radius_lambda=float(1.13 / lam0),
        inter_port_spacing_m=float(d_spacing),
        inter_port_spacing_lambda=float(d_spacing / lam0),
        mean_aperture_width_m=float(2.0 * 0.097),
        mean_aperture_width_lambda=float(2.0 * 0.097 / lam0),
        mutual_coupling_ratio=float(np.linalg.norm(Z_b - Z_diag) / np.linalg.norm(Z_diag)),
        radiation_off_over_diag=float(
            np.linalg.norm(bg_350.radiation_reference - np.diag(np.diag(bg_350.radiation_reference)))
            / np.linalg.norm(np.diag(np.diag(bg_350.radiation_reference)))
        ),
        circuit_off_over_diag=float(
            np.linalg.norm(circuit_350 - np.diag(np.diag(circuit_350)))
            / np.linalg.norm(np.diag(np.diag(circuit_350)))
        ),
        per_phantom_feedback_ratio={},
        per_phantom_dZ_Ub_spectral_norm={},
    )

    # Empty-reference gain failure audit
    gain_ref = bg_350.radiation_reference / bg_350.point_radiation
    diag_g = np.diag(gain_ref)
    off_g = gain_ref[~np.eye(N_PORTS, dtype=bool)]
    # True port-to-interior illumination ratio vs empty-reference ratio
    B_ratio = ops_350.B / bg_350.point_illumination
    ref_norm_audit = dict(
        diag_gain_abs_min=float(np.min(np.abs(diag_g))),
        diag_gain_abs_max=float(np.max(np.abs(diag_g))),
        diag_gain_abs_median=float(np.median(np.abs(diag_g))),
        diag_gain_phase_deg_median=float(np.median(np.angle(diag_g, deg=True))),
        offdiag_gain_abs_min=float(np.min(np.abs(off_g))),
        offdiag_gain_abs_max=float(np.max(np.abs(off_g))),
        offdiag_gain_abs_median=float(np.median(np.abs(off_g))),
        offdiag_gain_phase_deg_median=float(np.median(np.angle(off_g, deg=True))),
        interior_B_ratio_abs_median=float(np.median(np.abs(B_ratio))),
        interior_B_ratio_abs_min=float(np.min(np.abs(B_ratio))),
        interior_B_ratio_abs_max=float(np.max(np.abs(B_ratio))),
        interior_B_ratio_phase_deg_std=float(np.std(np.angle(B_ratio, deg=True))),
        explanation=(
            "Empty-reference pairwise gain Z_rad_ap / Z_rad_pt distorts self-port diagonal "
            "entries (where 3-node aperture quadrature couples distinct aperture segments, "
            "whereas the point self-term is renormalized to i/4) and applies direct "
            "port-to-port far-field ratios that differ in amplitude and phase from the "
            "port-to-target illumination ratio B_ap / B_pt; it also cannot reconstruct "
            "off-diagonal mutual coupling Z_b,off or low-rank port feedback G_V - G_oc."
        ),
    )

    # 4. Differenced covariance for exact noise-multiple matching with audit_v2_rf_isolation
    slots = N_PORTS ** 2
    cov_full = fit["covariance"]
    delta_cov = (cov_full[-slots:, -slots:] + cov_full[:slots, :slots]
                 - cov_full[-slots:, :slots] - cov_full[:slots, -slots:])
    diff_chol = cholesky(delta_cov, lower=True)
    diff_noise_rms = float(np.sqrt(delta_cov.trace().real))

    # 5. Per-phantom SVD projection, TV filter, and linearized vs nonlinear bias audit
    prior = TVPrior(SHAPE, TV_WEIGHT, TV_EPSILON)
    exact_link = fit_link_control(FIT_HZ)

    # Assemble nonlinear metrics table across ALL 7 models (fresh_full, fresh_point, fresh_reference + 4 new arms)
    all_nl_rows = []
    for r in factorial_rows:
        if r["mode"] in ("fresh_full", "fresh_point", "fresh_reference"):
            map_name = {"fresh_full": "FullPort", "fresh_point": "Fig16_Point",
                        "fresh_reference": "Fig16_PointRef"}[r["mode"]]
            all_nl_rows.append(dict(
                scenario_id=r["scenario_id"],
                model=map_name,
                source="report_revision/background/results/factorial",
                stop_reason=r["stop_reason"],
                selected_iteration=r["selected_iteration"],
                material_l2_relative=r["material_l2_relative"],
                target_interior_l2_relative=r["target_interior_l2_relative"],
                background_ghost_l2_over_total_truth=r["background_ghost_l2_over_total_truth"],
                support_iou=r["support_iou"],
                fit_white_target_rms_sigma=r["fit_white_target_rms_sigma"],
                holdout_raw_increment_relative_clean=r["holdout_raw_increment_relative_clean"],
                common_model_holdout_raw_increment_relative_clean=r["common_model_holdout_raw_increment_relative_clean"],
            ))
    for r in new_rows:
        all_nl_rows.append(dict(
            scenario_id=r["scenario_id"],
            model=r["model"],
            source="ws2_port_vs_point/task_a_runs",
            stop_reason=r["stop_reason"],
            selected_iteration=r["selected_iteration"],
            material_l2_relative=r["material_l2_relative"],
            target_interior_l2_relative=r["target_interior_l2_relative"],
            background_ghost_l2_over_total_truth=r["background_ghost_l2_over_total_truth"],
            support_iou=r["support_iou"],
            fit_white_target_rms_sigma=r["fit_white_target_rms_sigma"],
            holdout_raw_increment_relative_clean=r["holdout_raw_increment_relative_clean"],
            common_model_holdout_raw_increment_relative_clean=r["common_model_holdout_raw_increment_relative_clean"],
        ))

    by_phantom_truth = {}
    by_phantom_hatx = {}

    for case in range(4):
        cid = str(fit["scenario_ids"][case])
        truth = audit["chi_coarse"][case]
        channels = 2 if case == 3 else 1
        limits = (float(fit["material_box_real_upper"][case]),
                  float(fit["material_box_imag_upper"][case]))
        truth_vec = truth.real if channels == 1 else np.r_[truth.real, truth.imag]

        # Feedback ratio & ||dZ U_b||_2 at true material
        st_true = models_350["FullPort"].state(truth)
        G_oc_J = ops_350.G @ st_true.J
        fb_J = -(ops_350.B @ ops_350.U @ ops_350.C) @ st_true.J
        chamber_physics["per_phantom_feedback_ratio"][cid] = float(
            np.linalg.norm(fb_J) / np.linalg.norm(G_oc_J)
        )
        dZ_true = audit["Z_t"][case, 0] - audit["Z_b"][0]
        chamber_physics["per_phantom_dZ_Ub_spectral_norm"][cid] = float(
            np.linalg.norm(dZ_true @ ops_350.U, 2)
        )

        # Load converged nonlinear estimates for all models
        d_full = np.load(BG / f"results/factorial/{cid}__fresh_full__p0.000.npz")
        d_f16pt = np.load(BG / f"results/factorial/{cid}__fresh_point__p0.000.npz")
        d_f16ref = np.load(BG / f"results/factorial/{cid}__fresh_reference__p0.000.npz")
        chi_hat_full = d_full["chi"].ravel()
        gls_link = CompositeLink(d_full["fit_link_A"], d_full["fit_link_T"], d_full["fit_link_D"])

        def _vec(arr):
            arr = arr.ravel()
            return arr.real if channels == 1 else np.r_[arr.real, arr.imag]

        full_est_vec = _vec(chi_hat_full)
        nl_estimates = {
            "Fig16_Point": _vec(d_f16pt["chi"]),
            "Fig16_PointRef": _vec(d_f16ref["chi"]),
        }
        for m in new_arms:
            nl_estimates[m] = _vec(np.load(RUNS_DIR / f"{cid}__{m}.npz")["chi"])

        like = RawJointLikelihood(None, fit["raw_obs"][case, 6], order="C", weight=2.0,
                                  separable_covariance=covariance_factors(fit, (6,)))

        by_phantom_truth[cid] = analyze_point(
            truth, models_350, exact_link, like, diff_noise_rms, diff_chol, prior,
            channels, truth_vec, nl_estimates, full_est_vec, limits,
        )
        by_phantom_hatx[cid] = analyze_point(
            chi_hat_full, models_350, gls_link, like, diff_noise_rms, diff_chol, prior,
            channels, truth_vec, nl_estimates, full_est_vec, limits,
        )

    # Aggregate medians across the 4 phantoms
    summary_by_model = {}
    for m in ("FullPort", "Fig16_Point", "Fig16_PointRef",
              "Pt_DiagZ_WithFB", "Aperture_NoFeedback", "CalPoint", "CalPoint_RefNorm"):
        m_rows = [r for r in all_nl_rows if r["model"] == m]
        entry = dict(
            n=len(m_rows),
            median_rel_l2=float(np.median([r["material_l2_relative"] for r in m_rows])),
            median_iou=float(np.median([r["support_iou"] for r in m_rows])),
            median_fit_rms_sigma=float(np.median([r["fit_white_target_rms_sigma"] for r in m_rows])),
            median_held_own=float(np.median([r["holdout_raw_increment_relative_clean"] for r in m_rows])),
            median_held_common=float(np.median([r["common_model_holdout_raw_increment_relative_clean"] for r in m_rows])),
        )
        if m != "FullPort":
            entry["at_truth_medians"] = dict(
                rel_to_object_signal=float(np.median([by_phantom_truth[c]["models"][m]["rel_to_object_signal"] for c in by_phantom_truth])),
                whitened_rms_sigma=float(np.median([by_phantom_truth[c]["models"][m]["whitened_rms_sigma"] for c in by_phantom_truth])),
                in_differenced_noise_rms=float(np.median([by_phantom_truth[c]["models"][m]["in_differenced_noise_rms"] for c in by_phantom_truth])),
                weak_svd_energy_frac=float(np.median([by_phantom_truth[c]["models"][m]["svd_energy_fractions"]["weak_lt_0p01_s1"] for c in by_phantom_truth])),
                strong_svd_energy_frac=float(np.median([by_phantom_truth[c]["models"][m]["svd_energy_fractions"]["strong_ge_0p1_s1"] for c in by_phantom_truth])),
                exact_tv_rejected_resid_frac=float(np.median([by_phantom_truth[c]["models"][m]["tv_data_filter"]["exact_tv_rejected_residual_frac"] for c in by_phantom_truth])),
                lin_bias_lagged_tv=float(np.median([by_phantom_truth[c]["models"][m]["linearized_bias_rel_truth"]["lagged_tv"] for c in by_phantom_truth])),
                lin_bias_exact_tv=float(np.median([by_phantom_truth[c]["models"][m]["linearized_bias_rel_truth"]["exact_tv"] for c in by_phantom_truth])),
            )
            entry["at_hat_x_medians"] = dict(
                exact_tv_box_bias=float(np.median([by_phantom_hatx[c]["models"][m]["linearized_bias_rel_truth"]["exact_tv_box"] for c in by_phantom_hatx])),
                actual_nl_diff=float(np.median([by_phantom_hatx[c]["models"][m]["nonlinear_comparison"]["actual_nl_diff_rel_truth"] for c in by_phantom_hatx])),
                cosine_exact_tv_box=float(np.median([by_phantom_hatx[c]["models"][m]["nonlinear_comparison"]["cosine_exact_tv_box"] for c in by_phantom_hatx])),
                exact_tv_box_rejected_resid_frac=float(np.median([by_phantom_hatx[c]["models"][m]["tv_data_filter"]["exact_tv_box_rejected_residual_frac"] for c in by_phantom_hatx])),
            )
        summary_by_model[m] = entry

    output_doc = dict(
        audit_rf_isolation_summary=dict(
            source=str(W2 / "audit_v2_rf_isolation.json"),
            normalization=rf_iso["normalization"],
            physical_models=rf_iso["physical_models"],
            measured_delta_noise_rms=diff_noise_rms,
            range_350mhz_change_only_Gv_to_G_open_diff_noise=[
                min(r["change_only_Gv_to_G_open"]["in_differenced_noise_RMS"] for r in rf_iso["rows"] if r["frequency_hz"] == 350000000),
                max(r["change_only_Gv_to_G_open"]["in_differenced_noise_RMS"] for r in rf_iso["rows"] if r["frequency_hz"] == 350000000),
            ],
            range_425mhz_change_only_Gv_to_G_open_diff_noise=[
                min(r["change_only_Gv_to_G_open"]["in_differenced_noise_RMS"] for r in rf_iso["rows"] if r["frequency_hz"] == 425000000),
                max(r["change_only_Gv_to_G_open"]["in_differenced_noise_RMS"] for r in rf_iso["rows"] if r["frequency_hz"] == 425000000),
            ],
            range_350mhz_diagonal_anchor_diff_noise=[
                min(r["diagonal_anchor_calibrated_same_off"]["in_differenced_noise_RMS"] for r in rf_iso["rows"] if r["frequency_hz"] == 350000000),
                max(r["diagonal_anchor_calibrated_same_off"]["in_differenced_noise_RMS"] for r in rf_iso["rows"] if r["frequency_hz"] == 350000000),
            ],
        ),
        fig16_audit=dict(
            source=str(BG / "background_summary.json"),
            fresh_live_calibration_matrix_count=live_cal_counts,
            fresh_calibration_regimes=cal_regimes,
            fresh_uses_5state_gls_not_external_dense=True,
            factorial_effects_rel_l2=bg_summary["factorial_effects"]["material_l2_relative"]["summary"],
            factorial_effects_heldout_wave=bg_summary["factorial_effects"]["holdout_raw_increment_relative_clean"]["summary"],
            woodbury_equivalence_max_relative_error=max_woodbury_err,
            woodbury_equivalence_checks=woodbury_check,
        ),
        chamber_physics_350mhz=chamber_physics,
        ref_norm_failure_audit=ref_norm_audit,
        summary_by_model=summary_by_model,
        nonlinear_rows=all_nl_rows,
        svd_and_bias_at_truth=by_phantom_truth,
        svd_and_bias_at_hat_x=by_phantom_hatx,
    )
    dump_json(OUT / "ws2_projection_audit.json", output_doc)

    # Print crisp summary table
    print("\n=== TASK A SUMMARY (4-PHANTOM MEDIANS, 5-STATE FIXED GLS, 180-STEP DBIM-GN) ===")
    print(f"Woodbury equivalence max rel err (Fig16_Point vs coupled-Z_b voltage drive): {max_woodbury_err:.2e}")
    print(f"{'Model':20s} | {'e_sig%':>6s} | {'RMS/s':>5s} | {'weak%':>5s} | {'TVrej%':>6s} | {'lin_bx':>6s} | {'nl_dif':>6s} | {'cos':>5s} | {'RelL2':>6s} | {'IoU':>5s} | {'Held%':>6s}")
    for m, s in summary_by_model.items():
        if m == "FullPort":
            print(f"{m:20s} | {'0.00':>6s} | {'0.00':>5s} | {'--':>5s} | {'--':>6s} | {'0.000':>6s} | {'0.000':>6s} | {'--':>5s} | {s['median_rel_l2']:6.4f} | {s['median_iou']:5.3f} | {s['median_held_own']*100:5.2f}%")
        else:
            t = s["at_truth_medians"]
            h = s["at_hat_x_medians"]
            print(f"{m:20s} | {t['rel_to_object_signal']*100:6.2f} | {t['whitened_rms_sigma']:5.2f} | "
                  f"{t['weak_svd_energy_frac']*100:5.1f} | {h['exact_tv_box_rejected_resid_frac']*100:6.1f} | "
                  f"{h['exact_tv_box_bias']:6.4f} | {h['actual_nl_diff']:6.4f} | {h['cosine_exact_tv_box']:5.3f} | "
                  f"{s['median_rel_l2']:6.4f} | {s['median_iou']:5.3f} | {s['median_held_own']*100:5.2f}%")


if __name__ == "__main__":
    main()
