"""Task B (P0-2): Deep Mathematical & Numerical Analysis of Calibration-Material
Parameter Confounding across the 4 classic W2 phantoms + 8 Table VIII strong-nonlinearity cases,
including Woodbury identity verification, spatial absorbed mode spectrum, Shield & Austria
NLL-vs-Rel-L2 dissection, DPCS/APCS mechanism audit, diagnostic predictors, and unshared drift proof."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, svd
from threadpoolctl import threadpool_limits

from ws1_common import (
    COARSE_SIDE, FISHER_DIR, N_PORTS, P04_DIR, W2_DIR, WS1_DIR,
    Budget, CompositeLink, RawJointLikelihood, RawTerm, TVPrior,
    compute_5state_fisher_and_covprop, condition_5plus1_weights,
    dbim_gn, dump_json, fit_initial, make_coarse, read_npz,
    refit_five_backgrounds, sym, w2,
)


def realify_complex_matrix(mat: np.ndarray, complex_cols: bool = True) -> np.ndarray:
    """Realify complex linear map y = M x into [Re y; Im y] = M_R [Re x; Im x] (or [Re x] if real cols)."""
    if complex_cols:
        return np.block([[mat.real, -mat.imag], [mat.imag, mat.real]])
    return np.vstack((mat.real, mat.imag))


def spatial_mode_metrics(vec_real: np.ndarray, xy: np.ndarray, lossy: bool) -> dict:
    """Compute radial localization (boundary vs interior) and 2D FFT spatial-frequency centroid
    for a realified material perturbation vector on the 32x32 grid."""
    m = COARSE_SIDE * COARSE_SIDE
    if lossy and vec_real.size == 2 * m:
        mag_sq = vec_real[:m] ** 2 + vec_real[m:] ** 2
        grid_field = vec_real[:m].reshape(COARSE_SIDE, COARSE_SIDE) + 1j * vec_real[m:].reshape(COARSE_SIDE, COARSE_SIDE)
    else:
        mag_sq = vec_real[:m] ** 2
        grid_field = vec_real[:m].reshape(COARSE_SIDE, COARSE_SIDE)
    total = float(np.sum(mag_sq))
    if total <= 1e-30:
        return {"mean_radius_m": 0.0, "boundary_frac_r_gt_050": 0.0,
                "interior_frac_r_le_035": 0.0, "fft_freq_centroid_cycles": 0.0}
    w = mag_sq / total
    r = np.hypot(xy[:, 0], xy[:, 1])
    mean_r = float(np.sum(w * r))
    boundary_frac = float(np.sum(w[r > 0.50]))
    interior_frac = float(np.sum(w[r <= 0.35]))

    # 2D FFT spatial-frequency centroid (cycles across domain width)
    spec = np.abs(np.fft.fft2(grid_field)) ** 2
    freqs = np.fft.fftfreq(COARSE_SIDE) * COARSE_SIDE  # cycles per width
    fy, fx = np.meshgrid(freqs, freqs, indexing="ij")
    kr = np.hypot(fx, fy)
    freq_centroid = float(np.sum(spec * kr) / max(float(np.sum(spec)), 1e-30))
    return {
        "mean_radius_m": mean_r,
        "boundary_frac_r_gt_050": boundary_frac,
        "interior_frac_r_le_035": interior_frac,
        "fft_freq_centroid_cycles": freq_centroid,
    }


def analyze_local_confounding(
    fit: dict,
    offline: dict,
    scenario: int,
    link: CompositeLink,
    chi_point: np.ndarray,
    lossy: bool,
    xy: np.ndarray,
    *,
    save_modes: bool = False,
) -> dict:
    """Compute H_fixed, H_cov (exact correlated & uncorr_J), H_eff (Schur complement),
    Fisher-anchored H_eff^(mu), Woodbury identity verification, canonical correlations,
    and spatial singular-mode curvature loss."""
    freq = float(fit["frequency_hz"])
    coarse = make_coarse(freq)
    block = w2.make_block(coarse, freq, coarse.Z_b)
    raw = fit["raw_obs"][scenario]
    term = RawTerm(
        raw[:5], raw[6], None, fit["loads"], link=link, joint=False,
        separable_covariance=w2.covariance_factors(fit),
    )

    state = block.state(chi_point)
    delta = block.forward(chi_point, state)
    point = term.evaluate(delta, link)

    # Whitened target-conditional material Jacobian (weight=2.0 -> 0.5 ||white||^2 = r^H Sigma^{-1} r)
    # In RawTerm: design = sqrt(2) * L_Gamma^{-1} J_{t,X} (complex 256 x 1024)
    d_full = term.data_jacobian(point, block.diagonal_jacobian(chi_point, state))
    j_x_c = d_full[-delta.size:]  # (256, 1024) complex
    # Note: in realified coordinates with factor 2.0, H_real = J_X_R^T J_X_R
    j_x_r = realify_complex_matrix(j_x_c, complex_cols=lossy)  # (512, 1024 or 2048)

    # Whitened nuisance Jacobian (same weight=2.0 convention!)
    j_eta_full = term.nuisance_jacobian(point)  # (6*256, 528) complex
    j_b_c = j_eta_full[:-delta.size]  # (5*256, 528)
    j_c_c = j_eta_full[-delta.size:]  # (256, 528)
    # Note: j_b_c = sqrt(2) L_{bb}^{-1} J_{b,eta}, j_c_c = sqrt(2) L_Gamma^{-1} J_{t|b,eta}
    # So F_bg_w = j_b_c^H j_b_c = 2 * F_bg (proper), and j_c_c^H j_c_c = 2 * J_{t|b}^H Gamma^{-1} J_{t|b}
    # Notice the factor 2 cancels identically in Q = j_c (F_bg_w + j_c^H j_c)^{-1} j_c^H!
    f_bg_w = j_b_c.conj().T @ j_b_c
    f_bg_w = 0.5 * (f_bg_w + f_bg_w.conj().T)
    g_c_w = j_c_c.conj().T @ j_c_c
    g_c_w = 0.5 * (g_c_w + g_c_w.conj().T)

    # 1. Exact Schur-complement projector Q_schur in whitened target space (complex -> real)
    f_tot = f_bg_w + g_c_w
    q_schur_c = j_c_c @ cho_solve(cho_factor(f_tot, lower=True, check_finite=False), j_c_c.conj().T, check_finite=False)
    q_schur_c = 0.5 * (q_schur_c + q_schur_c.conj().T)
    q_schur_r = realify_complex_matrix(q_schur_c, complex_cols=True)  # (512, 512) symmetric

    # 2. Covariance-propagated Fixed GLS precision (via Woodbury: I - Q_schur == (I + J_c F_bg^{-1} J_c^H)^{-1})
    cp = compute_5state_fisher_and_covprop(fit, scenario, link, delta)
    l_g = np.linalg.cholesky(cp["gamma_tb"])
    w_cov_c = l_g.conj().T @ np.linalg.solve(cp["gamma_eff"], l_g)
    w_cov_c = 0.5 * (w_cov_c + w_cov_c.conj().T)
    w_cov_r = realify_complex_matrix(w_cov_c, complex_cols=True)

    # Also uncorrelated-Jacobian covprop check
    w_cov_uncorr_c = l_g.conj().T @ np.linalg.solve(cp["gamma_eff_uncorr_j"], l_g)
    w_cov_uncorr_c = 0.5 * (w_cov_uncorr_c + w_cov_uncorr_c.conj().T)
    w_cov_uncorr_r = realify_complex_matrix(w_cov_uncorr_c, complex_cols=True)

    # Material Hessians (explicitly formed on 1024x1024 or 2048x2048)
    h_fixed = j_x_r.T @ j_x_r
    h_eff = j_x_r.T @ ((np.eye(512) - q_schur_r) @ j_x_r)
    h_cov = j_x_r.T @ (w_cov_r @ j_x_r)
    h_cov_uncorr = j_x_r.T @ (w_cov_uncorr_r @ j_x_r)

    woodbury_hessian_rel_diff = float(np.linalg.norm(h_cov - h_eff) / max(np.linalg.norm(h_fixed), 1e-30))
    uncorr_vs_corr_hessian_rel_diff = float(np.linalg.norm(h_cov_uncorr - h_cov) / max(np.linalg.norm(h_fixed), 1e-30))

    # 3. SVD of whitened material Jacobian J_X_R = U_X S_X V_X^T
    u_x, s_x, vh_x = svd(j_x_r, full_matrices=False, check_finite=False)
    vis_mask = s_x > 1e-6 * s_x[0]
    r_vis = int(vis_mask.sum())
    u_vis = u_x[:, :r_vis]
    s_vis = s_x[:r_vis]
    v_vis = vh_x[:r_vis].T  # (p, r_vis)

    # Unweighted geometric canonical correlations between range(U_vis) and range(J_c_R)
    j_c_r = realify_complex_matrix(j_c_c, complex_cols=True)
    u_jc, s_jc, _ = svd(j_c_r, full_matrices=False, check_finite=False)
    r_jc = int(np.count_nonzero(s_jc > 1e-10 * s_jc[0]))
    geom_cos = svd(u_vis.T @ u_jc[:, :r_jc], compute_uv=False, check_finite=False)

    # Fisher-weighted canonical correlations: sqrt(eigvals(U_vis^T Q_schur_R U_vis))
    proj_q = u_vis.T @ (q_schur_r @ u_vis)
    proj_q = 0.5 * (proj_q + proj_q.T)
    loss_eigs, loss_vecs = eigh(proj_q, check_finite=False)
    # Sort descending by curvature loss (alpha_1 >= alpha_2 >= ...)
    order = np.argsort(loss_eigs)[::-1]
    loss_eigs = np.clip(loss_eigs[order], 0.0, 1.0)
    loss_vecs = loss_vecs[:, order]
    fisher_canon_cos = np.sqrt(loss_eigs)

    # Per-singular-mode directional curvature loss & spatial localization (top 48 modes)
    n_track = min(48, r_vis)
    mode_losses = np.diag(proj_q)[:n_track]
    mode_records = []
    for k in range(n_track):
        sm = spatial_mode_metrics(v_vis[:, k], xy, lossy)
        mode_records.append({
            "mode_index": k,
            "singular_value": float(s_vis[k]),
            "curvature_fixed": float(s_vis[k] ** 2),
            "curvature_loss": float(mode_losses[k]),
            "curvature_retention": float(1.0 - mode_losses[k]),
            **sm,
        })

    # Also compute worst-absorbed vs best-preserved generalized eigenmodes on well-resolved top-48 subspace
    k_well = min(48, r_vis)
    proj_well = u_vis[:, :k_well].T @ (q_schur_r @ u_vis[:, :k_well])
    proj_well = 0.5 * (proj_well + proj_well.T)
    w_eigs, w_vecs = eigh(proj_well, check_finite=False)
    w_ord = np.argsort(w_eigs)[::-1]
    w_eigs = np.clip(w_eigs[w_ord], 0.0, 1.0)
    w_vecs = w_vecs[:, w_ord]
    worst_modes = []
    best_modes = []
    saved_maps = {}
    for rank_idx, idx_list, label in ((range(5), worst_modes, "worst"), (range(k_well - 5, k_well), best_modes, "best")):
        for j in rank_idx:
            # Spatial pattern in V_{vis,:k_well}
            spatial_pat = v_vis[:, :k_well] @ w_vecs[:, j]
            spatial_pat = spatial_pat / max(np.linalg.norm(spatial_pat), 1e-30)
            sm = spatial_mode_metrics(spatial_pat, xy, lossy)
            entry = {
                "rank": int(j),
                "curvature_loss": float(w_eigs[j]),
                "curvature_retention": float(1.0 - w_eigs[j]),
                **sm,
            }
            idx_list.append(entry)
            if save_modes and (j < 3 or j >= k_well - 3):
                saved_maps[f"{label}_{j}"] = spatial_pat[:COARSE_SIDE * COARSE_SIDE].reshape(COARSE_SIDE, COARSE_SIDE)

    # Curvature-weighted loss & Fisher multiplier sweep mu in {0, 1, 9}
    mu_sweep = {}
    for mu in (0.0, 1.0, 9.0):
        f_mu = (1.0 + mu) * f_bg_w + g_c_w
        q_mu_c = j_c_c @ cho_solve(cho_factor(f_mu, lower=True, check_finite=False), j_c_c.conj().T, check_finite=False)
        q_mu_r = realify_complex_matrix(0.5 * (q_mu_c + q_mu_c.conj().T), complex_cols=True)
        pq = u_vis.T @ (q_mu_r @ u_vis)
        ev = np.clip(eigh(0.5 * (pq + pq.T), eigvals_only=True, check_finite=False), 0.0, 1.0)
        diag_loss = np.diag(pq)
        mu_sweep[f"mu_{int(mu)}"] = {
            "weighted_curvature_loss": float(np.average(diag_loss, weights=s_vis ** 2)),
            "weighted_curvature_retention": float(1.0 - np.average(diag_loss, weights=s_vis ** 2)),
            "max_curvature_loss": float(ev[-1]),
            "median_curvature_loss": float(np.median(ev)),
            "min_curvature_loss": float(ev[0]),
            "top_fisher_canon_corr": float(np.sqrt(ev[-1])),
        }

    # Correlation between mode_loss and radial/frequency localization across top 48 singular modes
    losses_arr = np.array([m["curvature_loss"] for m in mode_records])
    radii_arr = np.array([m["mean_radius_m"] for m in mode_records])
    freqs_arr = np.array([m["fft_freq_centroid_cycles"] for m in mode_records])
    sv_arr = np.array([m["singular_value"] for m in mode_records])
    corr_loss_radius = float(np.corrcoef(losses_arr, radii_arr)[0, 1]) if len(losses_arr) > 2 else 0.0
    corr_loss_freq = float(np.corrcoef(losses_arr, freqs_arr)[0, 1]) if len(losses_arr) > 2 else 0.0
    corr_loss_logsv = float(np.corrcoef(losses_arr, np.log10(sv_arr + 1e-30))[0, 1]) if len(losses_arr) > 2 else 0.0

    # Background and target NLL at this linearization point
    bg_white = point.white[:-delta.size]
    tgt_white = point.white[-delta.size:]
    bg_nll = float(0.5 * np.vdot(bg_white, bg_white).real)
    tgt_nll = float(0.5 * np.vdot(tgt_white, tgt_white).real)

    return {
        "visible_material_real_rank": r_vis,
        "nuisance_target_real_rank": r_jc,
        "woodbury_hessian_rel_diff": woodbury_hessian_rel_diff,
        "uncorr_vs_corr_hessian_rel_diff": uncorr_vs_corr_hessian_rel_diff,
        "tr_pushed_over_gamma_tb": cp["tr_pushed_over_gamma_tb"],
        "geometric_canon_corr_min": float(geom_cos[-1]),
        "geometric_canon_corr_max": float(geom_cos[0]),
        "fisher_canon_corr_top5": [float(c) for c in fisher_canon_cos[:5]],
        "fisher_canon_corr_median": float(np.median(fisher_canon_cos)),
        "mu_sweep": mu_sweep,
        "corr_mode_loss_vs_radius": corr_loss_radius,
        "corr_mode_loss_vs_spatial_freq": corr_loss_freq,
        "corr_mode_loss_vs_log_sv": corr_loss_logsv,
        "top48_modes": mode_records,
        "well48_worst5_absorbed": worst_modes,
        "well48_best5_preserved": best_modes,
        "bg5_nll_at_point": bg_nll,
        "target_cond_nll_at_point": tgt_nll,
        "saved_maps": saved_maps,
    }


def dissect_shield_and_austria() -> dict:
    """Pull exact Shield & Austria traces from report_revision/fisher/scored/ and
    dissect why target conditional NLL drops while true material Rel-L2 rises."""
    fit = read_npz(W2_DIR / "data_v2/fit_observations.npz")
    offline = read_npz(W2_DIR / "data_v2/offline_truth_and_circuit.npz")
    out = {}
    for case_idx, case_id in ((0, "pm2_001__nom"), (1, "pm2_002__nom"), (2, "pm2_003__nom"), (3, "pm2_004__nom")):
        truth = offline["chi_coarse"][case_idx].reshape(COARSE_SIDE, COARSE_SIDE)
        truth_norm = float(np.linalg.norm(truth))
        # Decompose target residual at chi_true: noise vs grid(96->32) vs Z_b mismatch
        freq = float(fit["frequency_hz"])
        coarse = make_coarse(freq)
        true_blk = w2.make_block(coarse, freq, offline["Z_b"][0])
        nom_blk = w2.make_block(coarse, freq, coarse.Z_b)
        true_lk = w2.true_link(offline, 0)
        raw = fit["raw_obs"][case_idx]
        clean = offline["raw_clean"][case_idx, 0]
        noise = offline["raw_noise"][case_idx, 0]
        _, _, gamma_tb = condition_5plus1_weights(fit)
        l_g = np.linalg.cholesky(gamma_tb)
        beta, _, _ = condition_5plus1_weights(fit)

        def cond_nll(w_pred_t, w_pred_bg):
            r_t = (w_pred_t - raw[6]) - np.einsum("s,sij->ij", beta, w_pred_bg - raw[:5])
            w_r = np.linalg.solve(l_g, r_t.ravel())
            return float(np.vdot(w_r, w_r).real)  # weight=2.0 -> half of 2*||L^{-1}r||^2 = ||L^{-1}r||^2

        # Pure noise NLL (fine true model)
        nll_pure_noise = cond_nll(clean[6], clean[:5])
        # Coarse true Z_b + true link (adds 96^2 -> 32^2 grid mismatch)
        d_coarse_truez = true_blk.forward(truth.ravel())
        nll_coarse_truez = cond_nll(true_lk.predict(d_coarse_truez), clean[:5])
        # Coarse nominal Z_b + true link (adds Z_b mismatch)
        d_coarse_nomz = nom_blk.forward(truth.ravel())
        nll_coarse_nomz = cond_nll(true_lk.predict(d_coarse_nomz), clean[:5])

        arms_data = {}
        for arm in ("fixed_gls", "fisher15_gls", "fisher0_gls", "joint", "oracle"):
            jpath = FISHER_DIR / f"scored/{case_id}__S1_DBIM_GN__{arm}.json"
            npath = FISHER_DIR / f"scored/{case_id}__S1_DBIM_GN__{arm}.npz"
            if not jpath.is_file():
                continue
            row = json.loads(jpath.read_text())
            arr = read_npz(npath)
            entry = {
                "material_l2_relative": float(row["material_l2_relative"]),
                "support_iou": float(row["support_iou"]),
                "holdout_raw_increment_relative_clean": float(row["holdout_raw_increment_relative_clean"]),
                "selected_raw_background_nll": float(row.get("selected_raw_background_nll", np.nan)),
                "selected_raw_target_conditional_nll": float(row.get("selected_raw_target_conditional_nll", np.nan)),
                "raw_train_common_5plus1_nll": float(row["raw_train_common_5plus1_nll"]),
                "fixture_param_move_rel": float(row.get("fixture", {}).get("selected_parameter_l2_relative_to_initial", 0.0)),
            }
            if "trace_chi" in arr and "trace_iteration" in arr:
                it = arr["trace_iteration"]
                bg_tr = arr["trace_raw_background_nll"]
                tg_tr = arr["trace_raw_target_conditional_nll"]
                chi_tr = arr["trace_chi"]
                l2_tr = [float(np.linalg.norm(c.reshape(COARSE_SIDE, COARSE_SIDE) - truth) / truth_norm) for c in chi_tr]
                # Keep one entry per unique outer iteration (last accepted at each iter)
                uniq = {}
                for idx_i, iter_num in enumerate(it):
                    uniq[int(iter_num)] = {
                        "iter": int(iter_num),
                        "bg_nll": float(bg_tr[idx_i]),
                        "target_cond_nll": float(tg_tr[idx_i]),
                        "rel_l2": l2_tr[idx_i],
                    }
                entry["trace"] = [uniq[k] for k in sorted(uniq)]
            arms_data[arm] = entry

        out[case_id] = {
            "residual_floor_at_truth": {
                "expected_noise_nll_dof": 256.0,
                "pure_noise_cond_nll": nll_pure_noise,
                "coarse_grid_true_zb_cond_nll": nll_coarse_truez,
                "coarse_grid_nom_zb_cond_nll": nll_coarse_nomz,
            },
            "arms": arms_data,
        }
    return out


def dissect_dpcs_vs_dbim_mechanism(fit: dict, scenario: int) -> dict:
    """Compare step-0 target conditional NLL & nuisance step magnitude between
    DBIM-GN (chi=0) and TSOM/FFT-TSOM (DPCS auxiliary current J_d)."""
    freq = float(fit["frequency_hz"])
    coarse = make_coarse(freq)
    block = w2.make_block(coarse, freq, coarse.Z_b)
    raw = fit["raw_obs"][scenario]
    alg_link, _ = fit_initial(fit["loads"], raw[:5])
    gls_link, _ = refit_five_backgrounds(fit, scenario, alg_link, Budget(90.0, 120))
    term_alg = RawTerm(raw[:5], raw[6], None, fit["loads"], link=alg_link, joint=True,
                       separable_covariance=w2.covariance_factors(fit))
    term_gls = RawTerm(raw[:5], raw[6], None, fit["loads"], link=gls_link, joint=True,
                       separable_covariance=w2.covariance_factors(fit))

    # DBIM-GN step 0: chi = 0 -> delta = 0
    delta_zero = np.zeros((N_PORTS, N_PORTS), dtype=complex)
    # DPCS step 0: offset = V_r S_r^{-1} U_r^H seed
    seed = sym(alg_link.inverse(sym(raw[6])))
    left, singular, right_h = svd(block.S_rx, full_matrices=False, check_finite=False)
    from ws1_common import deterministic_rank, bounded_cie_readout, adjust_link, TINY
    rank, _ = deterministic_rank(singular)
    visible = right_h[:rank].conj().T
    offset = visible @ ((left[:, :rank].conj().T @ seed) / singular[:rank, None])
    delta_dpcs_aux = block.S_rx @ offset
    # Full-wave replayed DPCS material
    limits = (float(fit["material_box_real_upper"][scenario]), float(fit["material_box_imag_upper"][scenario]))
    sw = 1.0 / np.maximum(np.sum(abs(block.B) ** 2, axis=0), TINY)
    chi_dpcs = bounded_cie_readout(offset, block.B + block.apply_G(offset), np.zeros(COARSE_SIDE ** 2, complex), 0.0, sw, limits)
    delta_dpcs_fw = block.forward(chi_dpcs)

    def probe_step(term, delta):
        pt = term.evaluate(delta, term.link)
        n_t = delta.size
        bg0 = float(0.5 * np.vdot(pt.white[:-n_t], pt.white[:-n_t]).real)
        tg0 = float(0.5 * np.vdot(pt.white[-n_t:], pt.white[-n_t:]).real)
        adj = adjust_link(term, pt, Budget(90.0, 120))
        bg1 = float(0.5 * np.vdot(adj.white[:-n_t], adj.white[:-n_t]).real)
        tg1 = float(0.5 * np.vdot(adj.white[-n_t:], adj.white[-n_t:]).real)
        eta_move = float(np.linalg.norm(adj.link.pack() - pt.link.pack()) / np.linalg.norm(pt.link.pack()))
        return {
            "bg_nll_before": bg0, "tgt_cond_nll_before": tg0,
            "bg_nll_after": bg1, "tgt_cond_nll_after": tg1,
            "delta_bg_nll": bg1 - bg0, "delta_tgt_nll": tg1 - tg0,
            "eta_rel_move": eta_move,
        }

    return {
        "from_algebraic_dbim_chi0": probe_step(term_alg, delta_zero),
        "from_algebraic_dpcs_aux": probe_step(term_alg, delta_dpcs_aux),
        "from_algebraic_dpcs_fullwave": probe_step(term_alg, delta_dpcs_fw),
        "from_gls_dbim_chi0": probe_step(term_gls, delta_zero),
        "from_gls_dpcs_aux": probe_step(term_gls, delta_dpcs_aux),
        "from_gls_dpcs_fullwave": probe_step(term_gls, delta_dpcs_fw),
    }


def dissect_unshared_drift() -> dict:
    """Prove numerically on pm2_002__drift (W2 scenario 4) why unshared target-time drift
    breaks shared-M identifiability and CANNOT be cured even by infinite Fisher anchoring (exact M_bg)."""
    fit = read_npz(W2_DIR / "data_v2/fit_observations.npz")
    held = read_npz(W2_DIR / "data_v2/frequency_holdout.npz")
    offline = read_npz(W2_DIR / "data_v2/offline_truth_and_circuit.npz")
    scen = 4  # pm2_002__drift
    drift_350 = offline["drift"][scen, 0]
    delta_u_350 = offline["delta_U"][scen, 0]
    truth = offline["chi_coarse"][scen].reshape(COARSE_SIDE, COARSE_SIDE)

    # 1. Run DBIM-GN with EXACT true background fixture (infinite Fisher anchoring, NO drift knowledge!)
    #    vs Fixed GLS vs Oracle (which knows drift)
    freq = float(fit["frequency_hz"])
    coarse = make_coarse(freq)
    raw = fit["raw_obs"][scen]
    limits = (float(fit["material_box_real_upper"][scen]), float(fit["material_box_imag_upper"][scen]))
    prior = TVPrior((COARSE_SIDE, COARSE_SIDE), w2.TV_WEIGHT, w2.TV_EPSILON)
    chi0 = np.zeros(COARSE_SIDE ** 2, complex)

    results = {}
    # (a) Exact true N_b(350) & Z_b(350), WITHOUT drift knowledge (infinite Fisher anchoring)
    blk_true_z = w2.make_block(coarse, freq, offline["Z_b"][0])
    lk_true = w2.true_link(offline, 0)
    for label, blk, lk, shift, joint in (
        ("infinite_fisher_exact_Nb_Zb_no_drift", blk_true_z, lk_true, np.zeros_like(drift_350), False),
        ("oracle_exact_Nb_Zb_with_drift", blk_true_z, lk_true, drift_350, False),
    ):
        term = RawTerm(raw[:5], raw[6], None, fit["loads"], link=lk, shift=shift, joint=joint,
                       separable_covariance=w2.covariance_factors(fit))
        bud = Budget(90.0, 120)
        from ws1_common import History
        hist = History(blk, term, bud, limits, prior)
        stop = dbim_gn(hist, chi0, lk, update_nuisance_every=0, nuisance_freeze_steps=0)
        chi_rec = hist.best.chi.reshape(COARSE_SIDE, COARSE_SIDE)
        m = w2.material_metrics(chi_rec, truth)
        results[label] = {
            "stop_reason": stop,
            "material_l2_relative": m["material_l2_relative"],
            "support_iou": m["support_iou"],
            "background_ghost_l2": m["background_ghost_l2_over_total_truth"],
            "training_data_loss": float(hist.best.point.loss),
        }

    # (b) Also compute linear projection of drift onto range(J_X) at chi_true!
    st = blk_true_z.state(truth.ravel())
    j_du = blk_true_z.diagonal_jacobian(truth.ravel(), st)  # (16, 16, 1024)
    j_mat = j_du.reshape(256, -1)
    j_r = realify_complex_matrix(j_mat, complex_cols=False)
    drift_r = np.r_[drift_350.ravel().real, drift_350.ravel().imag]
    u_j, s_j, _ = svd(j_r, full_matrices=False, check_finite=False)
    r_j = int(np.count_nonzero(s_j > 1e-6 * s_j[0]))
    proj_drift = u_j[:, :r_j] @ (u_j[:, :r_j].T @ drift_r)
    drift_in_material_range_frac = float(np.linalg.norm(proj_drift) / np.linalg.norm(drift_r))

    # Also grab sealed W2 formal results on pm2_002__drift for F1, F2, Oracle
    w2_metrics = json.loads((W2_DIR / "graft_metrics.json").read_text())["rows"]
    w2_drift_rows = {
        f"{r['front_end']}__{r['solver']}": {
            "material_l2_relative": r["material_l2_relative"],
            "support_iou": r["support_iou"],
            "holdout_raw_increment_relative_clean": r["holdout_raw_increment_relative_clean"],
        }
        for r in w2_metrics if r["scenario_id"] == "pm2_002__drift" and r["solver"] in ("S1_DBIM_GN", "S3_FFT_TSOM")
    }

    return {
        "scenario_id": "pm2_002__drift",
        "drift_350_fro_norm": float(np.linalg.norm(drift_350)),
        "material_delta_u_350_fro_norm": float(np.linalg.norm(delta_u_350)),
        "drift_to_material_signal_ratio": float(np.linalg.norm(drift_350) / np.linalg.norm(delta_u_350)),
        "drift_fraction_in_material_jacobian_range": drift_in_material_range_frac,
        "controlled_infinite_fisher_vs_oracle_dbim": results,
        "w2_formal_drift_reference": w2_drift_rows,
    }


def main():
    t0 = perf_counter()
    with threadpool_limits(limits=1):
        # 1. Analyze all 4 classic phantoms (W2 data_v2)
        fit_w2 = read_npz(W2_DIR / "data_v2/fit_observations.npz")
        off_w2 = read_npz(W2_DIR / "data_v2/offline_truth_and_circuit.npz")
        xy_w2 = off_w2["coarse_xy"]

        classic_results = {}
        saved_mode_arrays = {}
        print("=== Task B: Analyzing 4 classic W2 phantoms ===", flush=True)
        for c in range(4):
            cid = str(fit_w2["scenario_ids"][c])
            alg_lk, _ = fit_initial(fit_w2["loads"], fit_w2["raw_obs"][c, :5])
            gls_lk, _ = refit_five_backgrounds(fit_w2, c, alg_lk, Budget(90.0, 120))
            lossy = float(fit_w2["material_box_imag_upper"][c]) > 0
            chi_true = off_w2["chi_coarse"][c].astype(complex)
            chi_zero = np.zeros_like(chi_true)
            res_true = analyze_local_confounding(fit_w2, off_w2, c, gls_lk, chi_true, lossy, xy_w2, save_modes=(c in (0, 1)))
            res_zero = analyze_local_confounding(fit_w2, off_w2, c, gls_lk, chi_zero, lossy, xy_w2, save_modes=False)
            for mk, mv in res_true.pop("saved_maps").items():
                saved_mode_arrays[f"{cid}__true__{mk}"] = mv
            res_zero.pop("saved_maps")
            dpcs_diag = dissect_dpcs_vs_dbim_mechanism(fit_w2, c)
            classic_results[cid] = {
                "at_truth": res_true,
                "at_chi_zero": res_zero,
                "dpcs_vs_dbim_step0": dpcs_diag,
            }
            ms = res_true["mu_sweep"]["mu_0"]
            print(f"  {cid:15s}: Woodbury={res_true['woodbury_hessian_rel_diff']:.2e} "
                  f"wt_loss={ms['weighted_curvature_loss']:.3f} max_loss={ms['max_curvature_loss']:.3f} "
                  f"cos_theta1={ms['top_fisher_canon_corr']:.3f} "
                  f"corr(loss,r)={res_true['corr_mode_loss_vs_radius']:+.3f} "
                  f"corr(loss,k)={res_true['corr_mode_loss_vs_spatial_freq']:+.3f}", flush=True)

        # 2. Analyze all 8 Table VIII strong-nonlinearity cases
        fit_p04 = read_npz(P04_DIR / "data/fit_observations.npz")
        off_p04 = read_npz(P04_DIR / "data/offline_truth_and_circuit.npz")
        xy_p04 = off_p04["coarse_xy"]

        p04_results = {}
        print("=== Task B: Analyzing 8 Table VIII strong-nonlinearity cases ===", flush=True)
        for c in range(len(fit_p04["scenario_ids"])):
            cid = str(fit_p04["scenario_ids"][c])
            alg_lk, _ = fit_initial(fit_p04["loads"], fit_p04["raw_obs"][c, :5])
            gls_lk, _ = refit_five_backgrounds(fit_p04, c, alg_lk, Budget(90.0, 120))
            lossy = float(fit_p04["material_box_imag_upper"][c]) > 0
            chi_true = off_p04["chi_coarse"][c].astype(complex)
            chi_zero = np.zeros_like(chi_true)
            res_true = analyze_local_confounding(fit_p04, off_p04, c, gls_lk, chi_true, lossy, xy_p04, save_modes=(cid == "nl05_double_small"))
            res_zero = analyze_local_confounding(fit_p04, off_p04, c, gls_lk, chi_zero, lossy, xy_p04, save_modes=False)
            for mk, mv in res_true.pop("saved_maps").items():
                saved_mode_arrays[f"{cid}__true__{mk}"] = mv
            res_zero.pop("saved_maps")
            dpcs_diag = dissect_dpcs_vs_dbim_mechanism(fit_p04, c)
            p04_results[cid] = {
                "at_truth": res_true,
                "at_chi_zero": res_zero,
                "dpcs_vs_dbim_step0": dpcs_diag,
            }
            ms = res_true["mu_sweep"]["mu_0"]
            print(f"  {cid:18s}: Woodbury={res_true['woodbury_hessian_rel_diff']:.2e} "
                  f"wt_loss={ms['weighted_curvature_loss']:.3f} max_loss={ms['max_curvature_loss']:.3f} "
                  f"cos_theta1={ms['top_fisher_canon_corr']:.3f} "
                  f"DBIM_tg0={dpcs_diag['from_gls_dbim_chi0']['tgt_cond_nll_before']:.0f} "
                  f"DPCS_aux_tg0={dpcs_diag['from_gls_dpcs_aux']['tgt_cond_nll_before']:.0f}", flush=True)

        # 3. Shield & Austria trajectory & NLL-vs-Rel-L2 dissection
        print("=== Task B: Dissecting Shield & Austria NLL vs Rel-L2 ===", flush=True)
        shield_austria = dissect_shield_and_austria()

        # 4. Unshared target-time drift proof on pm2_002__drift
        print("=== Task B: Auditing unshared target-time drift on pm2_002__drift ===", flush=True)
        drift_audit = dissect_unshared_drift()
        print(f"  pm2_002__drift: drift/signal={drift_audit['drift_to_material_signal_ratio']:.3f}, "
              f"in_range={drift_audit['drift_fraction_in_material_jacobian_range']:.3f}, "
              f"inf_fisher_L2={drift_audit['controlled_infinite_fisher_vs_oracle_dbim']['infinite_fisher_exact_Nb_Zb_no_drift']['material_l2_relative']:.3f}, "
              f"oracle_L2={drift_audit['controlled_infinite_fisher_vs_oracle_dbim']['oracle_exact_Nb_Zb_with_drift']['material_l2_relative']:.3f}", flush=True)

        # Save spatial mode arrays for plotting
        from ws1_common import atomic_npz
        atomic_npz(WS1_DIR / "ws1_confounding_modes.npz", saved_mode_arrays | {"coarse_xy": xy_w2})

        payload = {
            "elapsed_seconds": perf_counter() - t0,
            "classic_4_phantoms": classic_results,
            "table_viii_8_cases": p04_results,
            "shield_austria_and_classic_trajectories": shield_austria,
            "unshared_drift_identifiability": drift_audit,
        }
        dump_json(WS1_DIR / "ws1_confounding_diagnostics.json", payload)
        print(f"Task B complete in {perf_counter()-t0:.1f}s -> ws1_confounding_diagnostics.json", flush=True)


if __name__ == "__main__":
    main()
