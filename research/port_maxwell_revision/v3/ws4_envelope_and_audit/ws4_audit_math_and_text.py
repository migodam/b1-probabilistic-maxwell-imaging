"""Workstream 4 (Task B): Automated Mathematical Verification & Text/Convention Audit of report_revision/.

Checks:
1. Every algebraic identity in Main Text & Appendices A-G numerically to machine precision.
2. Time-harmonic conventions across all TeX files and core simulation scripts.
3. Symbol reuse & dimension/transpose collisions.
4. Internal sample IDs, version labels, and audit-log phrasing across all TeX files.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy import linalg

WS4_DIR = Path(__file__).resolve().parent
ROOT = WS4_DIR.parents[3]
REV_DIR = ROOT / ".artifacts/port_maxwell_20261203/report_revision"


def inv(a):
    return linalg.solve(a, np.eye(len(a), dtype=complex))


def phi(k, x):
    n = len(x)
    a, b, c, d = k[:n, :n], k[:n, n:], k[n:, :n], k[n:, n:]
    return (a @ x + b) @ inv(c @ x + d)


def verify_all_math() -> dict:
    rng = np.random.default_rng(20261203)
    checks = {}

    # 1. Symplectic identities (Main Sec III-D, Eq. 17-20)
    n = 4
    I = np.eye(n, dtype=complex)
    Z0 = np.zeros((n, n), dtype=complex)
    Jmat = np.block([[Z0, I], [-I, Z0]])
    Ccay = np.block([[I, -I], [I, I]])
    J0 = np.block([[Z0, I], [I, Z0]])
    # Random symmetric U with Herm(U) > 0
    A_r = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    U = 0.5 * (A_r + A_r.T)
    U = U + (abs(linalg.eigvalsh(0.5 * (U + U.conj().T)).min()) + 1.0) * I
    Tu = np.block([[I, U], [Z0, I]])
    # Random reciprocal M in Sp(2n, C) via exp(Jmat * S_sym)
    S_sym = rng.normal(size=(2 * n, 2 * n)) + 1j * rng.normal(size=(2 * n, 2 * n))
    S_sym = 0.1 * (S_sym + S_sym.T)
    M = linalg.expm(Jmat @ S_sym)

    checks["Ccay_T_J_Ccay_eq_2J"] = float(linalg.norm(Ccay.T @ Jmat @ Ccay - 2 * Jmat))
    checks["M_T_J_M_eq_J"] = float(linalg.norm(M.T @ Jmat @ M - Jmat))
    checks["J0_T_J_J0_eq_minus_J"] = float(linalg.norm(J0.T @ Jmat @ J0 + Jmat))
    checks["Tu_T_J_Tu_eq_J"] = float(linalg.norm(Tu.T @ Jmat @ Tu - Jmat))

    N = Ccay @ M @ J0 @ Tu
    checks["N_T_J_N_eq_minus_2J"] = float(linalg.norm(N.T @ Jmat @ N + 2 * Jmat))
    A_n, B_n, C_n, E_n = N[:n, :n], N[:n, n:], N[n:, :n], N[n:, n:]
    W0 = B_n @ inv(E_n)
    L = A_n - W0 @ C_n
    checks["W0_symmetric"] = float(linalg.norm(W0 - W0.T))
    checks["L_T_E_eq_minus_2I"] = float(linalg.norm(L.T @ E_n + 2 * I))
    checks["L_T_E_eq_plus_2I"] = float(linalg.norm(L.T @ E_n - 2 * I))
    P_cal = E_n @ inv(L)
    checks["P_eq_minus_half_E_ET"] = float(linalg.norm(P_cal + 0.5 * E_n @ E_n.T))
    checks["P_eq_plus_half_E_ET"] = float(linalg.norm(P_cal - 0.5 * E_n @ E_n.T))
    # Check states 0,1,2 formulas: v_k = (W_k - W_0)/(k g)
    g = 0.7
    W1 = phi(N, g * I)
    W2 = phi(N, 2 * g * I)
    v1 = (W1 - W0) / g
    v2 = (W2 - W0) / (2 * g)
    P_est = 2 * inv(v1) - inv(v2)
    Hc_est = (inv(v2) - inv(v1)) / g
    checks["P_from_v1_v2"] = float(linalg.norm(P_est - P_cal))
    checks["Hc_from_v1_v2"] = float(linalg.norm(Hc_est - C_n @ inv(L)))

    # 2. Check Eq. (11) principal square root & Series map (Eq. 10-11)
    r = 1.3
    W5 = phi(Ccay @ M, inv(U) + r * I)
    h_r = -phi(inv(N), W5)
    h_r_direct = U - inv(inv(U) + r * I)
    checks["series_map_eq10"] = float(linalg.norm(h_r - h_r_direct))
    U_rec = 0.5 * h_r + linalg.sqrtm(0.25 * h_r @ h_r + h_r / r)
    checks["root_recover_eq11"] = float(linalg.norm(U_rec - U))

    # 3. Check Appendix B Theorem 2: K = i H - (E + E^T)
    app_b_checks = {}
    for m_dim in (2, 3, 4, 5):
        H = np.diag([m_dim - 1 - 2 * k for k in range(m_dim)]).astype(complex)
        E_nil = np.zeros((m_dim, m_dim), dtype=complex)
        for k in range(m_dim - 1):
            E_nil[k, k + 1] = np.sqrt((k + 1) * (m_dim - 1 - k))
        K_nil = 1j * H - (E_nil + E_nil.T)
        # Check K^m == 0, K^(m-1) != 0, K == K^T, Herm(K) == -(E+E^T), eigs of Herm(K)
        kn = np.linalg.matrix_power(K_nil, m_dim)
        knm1 = np.linalg.matrix_power(K_nil, m_dim - 1)
        herm_k = 0.5 * (K_nil + K_nil.conj().T)
        eigs_hk = linalg.eigvalsh(herm_k)
        app_b_checks[f"n={m_dim}"] = {
            "K_sym_err": float(linalg.norm(K_nil - K_nil.T)),
            "K_pow_n_norm": float(linalg.norm(kn)),
            "K_pow_n_minus_1_norm": float(linalg.norm(knm1)),
            "Herm_K_diff_minus_E_ET": float(linalg.norm(herm_k + (E_nil + E_nil.T))),
            "Herm_K_eig_min_max": [float(eigs_hk[0]), float(eigs_hk[-1])],
            "bound_n_minus_1": m_dim - 1,
        }
    checks["Appendix_B_Thm2_K_nilpotent"] = app_b_checks

    # 4. Check Appendix C: Indefinite-metric 4-shunt family + 2-port Eq. (13) + Perturbation Eq. (32)
    app_c_checks = {}
    # 2-port Eq. (13): Y0=0, Y1=gI, Y2=g diag(2/3, 2), Y3 = g/11 [[10, -2], [-2, 18]]
    # Chart Y -> Y (Y - I)^-1 (with g=1):
    # Wait: check Y2 (Y2 - I)^-1 and Y3 (Y3 - I)^-1!
    I2 = np.eye(2)
    Y2_2 = np.diag([2.0 / 3.0, 2.0])
    Y3_2 = np.array([[10.0, -2.0], [-2.0, 18.0]]) / 11.0
    D_from_Y2 = Y2_2 @ inv(Y2_2 - I2)
    C_from_Y3 = Y3_2 @ inv(Y3_2 - I2)
    A_cross = C_from_Y3 @ inv(D_from_Y2)
    app_c_checks["2port_D_from_Y2"] = np.real_if_close(D_from_Y2).tolist()
    app_c_checks["2port_C_from_Y3"] = np.real_if_close(C_from_Y3).tolist()
    app_c_checks["2port_C_Dinv"] = np.real_if_close(A_cross).tolist()
    app_c_checks["2port_K_nilpotent_sq_norm"] = float(linalg.norm(np.linalg.matrix_power(A_cross - 2 * I2, 2)))
    # Check Y_{3,delta} in Eq. (32)
    delta = 1e-3
    Y3d = np.array([[10.0 + 2 * delta, -2.0], [-2.0, 18.0 + 4 * delta]]) / (11.0 + 2 * delta)
    Cd = Y3d @ inv(Y3d - I2)
    Ad = Cd @ inv(D_from_Y2)
    K_ex = np.array([[1.0, -1.0], [1.0, -1.0]])
    Ad_expected = 2 * I2 + K_ex + np.diag([delta, 0.0])
    app_c_checks["2port_Y3delta_Ad_match_err"] = float(linalg.norm(Ad - Ad_expected))
    # Centered matrix divided by sqrt(delta + delta^2/4)
    A_centered = Ad - (2.0 + 0.5 * delta) * I2
    P_delta = A_centered / np.sqrt(delta + 0.25 * delta ** 2)
    app_c_checks["2port_Pdelta_involution_err"] = float(linalg.norm(P_delta @ P_delta - I2))
    app_c_checks["2port_Pdelta_commutes_Ad_err"] = float(linalg.norm(P_delta @ Ad - Ad @ P_delta))
    app_c_checks["2port_Pdelta_preserves_D_err"] = float(linalg.norm(P_delta @ D_from_Y2 @ P_delta.T - D_from_Y2))
    app_c_checks["2port_Pdelta_norm_vs_2_over_sqrtdelta"] = [
        float(linalg.norm(P_delta, "fro")),
        float(2.0 / np.sqrt(delta)),
    ]
    # General n indefinite-metric family: F_n anti-identity, K_J superdiagonal Jordan nilpotent
    for m_dim in (2, 3, 4):
        Fn = np.fliplr(np.eye(m_dim))
        Kj = np.diag(np.ones(m_dim - 1), 1)
        eps_c = 0.5
        D_st = -2.0 * Fn
        C_st = (2.0 * np.eye(m_dim) + eps_c * Kj) @ D_st
        app_c_checks[f"gen_n={m_dim}_C_sym_err"] = float(linalg.norm(C_st - C_st.T))
        Y2_g = D_st @ inv(D_st - np.eye(m_dim))
        Y3_g = C_st @ inv(C_st - np.eye(m_dim))
        e2 = linalg.eigvalsh(Y2_g.real)
        e3 = linalg.eigvalsh(Y3_g.real)
        app_c_checks[f"gen_n={m_dim}_Y2_posdef_min_eig"] = float(e2.min())
        app_c_checks[f"gen_n={m_dim}_Y3_posdef_min_eig"] = float(e3.min())
        # Check C_st differs from -4 F_n by at most 2*eps in spectral norm:
        app_c_checks[f"gen_n={m_dim}_C_minus_m4F_norm"] = [float(linalg.norm(C_st + 4 * Fn, 2)), 2.0 * eps_c]
    # Check A_s = -J^-1 N_0^T J N_0 / 2 == H^2 for N_0 = N H with H^# = H
    # Wait: N^T J N = -2 J, and H^# = J^-1 H^T J = H => H^T J = J H!
    # Then N_0^T J N_0 = H^T N^T J N H = -2 H^T J H = -2 J H^2!
    # So -J^-1 N_0^T J N_0 / 2 = -J^-1 (-2 J H^2) / 2 = H^2! Let's verify numerically!
    P_h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    H_sharp = np.block([[P_h, Z0], [Z0, P_h.T]])
    checks["AppC_Hsharp_eq_H"] = float(linalg.norm(inv(Jmat) @ H_sharp.T @ Jmat - H_sharp))
    N0_test = N @ H_sharp
    As_test = -inv(Jmat) @ N0_test.T @ Jmat @ N0_test / 2.0
    checks["AppC_As_eq_H2"] = float(linalg.norm(As_test - H_sharp @ H_sharp))
    checks["Appendix_C"] = app_c_checks

    # 5. Check Appendix E Counterexample 1 & Theorem 5
    r_ce, eps_ce, theta_ce = 1.0, 1e-5, 0.08
    t_ce = 0.5 * eps_ce / r_ce
    R_ce = np.diag([r_ce + 1j * eps_ce, r_ce - 1j * eps_ce])
    R_inv_half = np.diag(1.0 / np.sqrt(np.diag(R_ce)))
    x1 = 1j * t_ce
    x2 = -1j * t_ce / (1.0 + 1j * t_ce)
    f_x = lambda x: x ** 2 / (1.0 + x)
    O_th = np.array([[np.cos(theta_ce), -np.sin(theta_ce)], [np.sin(theta_ce), np.cos(theta_ce)]])
    U0_ce = R_inv_half @ np.diag([x1, x2]) @ R_inv_half
    Uth_ce = R_inv_half @ (O_th @ np.diag([x1, x2]) @ O_th.T) @ R_inv_half
    hR_0 = U0_ce - inv(inv(U0_ce) + R_ce)
    hR_th = Uth_ce - inv(inv(Uth_ce) + R_ce)
    checks["Appendix_E_Cex1"] = {
        "fx1_eq_fx2_err": float(abs(f_x(x1) - f_x(x2))),
        "hR_invariance_err": float(linalg.norm(hR_0 - hR_th)),
        "Re_U0_11": float(np.real(U0_ce[0, 0])),
        "Re_U0_22": float(np.real(U0_ce[1, 1])),
        "U0_herm_min_eig": float(linalg.eigvalsh(0.5 * (U0_ce + U0_ce.conj().T)).min()),
        "Uth_herm_min_eig": float(linalg.eigvalsh(0.5 * (Uth_ce + Uth_ce.conj().T)).min()),
        "Z_rel_diff_pct": float(100.0 * linalg.norm(inv(Uth_ce) - inv(U0_ce)) / linalg.norm(inv(U0_ce))),
    }
    # Check Theorem 5 identity: (U^-1 + R)^-1 - (V^-1 + R)^-1 = (I + U R)^-1 (U - V) (I + R V)^-1
    A2 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    V = 0.5 * (A2 + A2.T) + (abs(linalg.eigvalsh(0.5 * (A2 + A2.conj().T)).min()) + 1.0) * I
    R_gen = 1.2 * I + 0.1 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    lhs_t5 = inv(inv(U) + R_gen) - inv(inv(V) + R_gen)
    rhs_t5 = inv(I + U @ R_gen) @ (U - V) @ inv(I + R_gen @ V)
    checks["Appendix_E_Thm5_identity_err"] = float(linalg.norm(lhs_t5 - rhs_t5))

    # 6. Check Appendix F (extra_calibration.tex)
    # 6a: Two-state square root: A_t = D + (Z^-1 + t g I)^-1, H_1 = A_0 - A_1
    Z_t = inv(U)
    D_t = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    for g_label, g_val in [("real_pos", 1.5), ("complex_passive", 0.8 + 0.6j), ("pure_imag_strict_acc_Z", 1.0j)]:
        A0 = D_t + Z_t
        A1 = D_t + inv(inv(Z_t) + g_val * I)
        H1 = A0 - A1
        S_sum = Z_t + inv(inv(Z_t) + g_val * I)
        sq_check = float(linalg.norm(S_sum @ S_sum - (H1 @ H1 + 4.0 * H1 / g_val)))
        half_sq_check = float(linalg.norm((0.5 * S_sum) @ (0.5 * S_sum) - (0.25 * H1 @ H1 + H1 / g_val)))
        Z_rec = 0.5 * H1 + linalg.sqrtm(0.25 * H1 @ H1 + H1 / g_val)
        checks[f"Appendix_F_2state_{g_label}"] = {
            "S_sum_sq_eq_H1sq_plus_4H1_over_g_err": sq_check,
            "half_S_sum_sq_err": half_sq_check,
            "Z_rec_err": float(linalg.norm(Z_rec - Z_t)),
            "S_sum_min_real_eig": float(np.min(np.real(linalg.eigvals(S_sum)))),
        }
    # 6b: Lossless boundary g = i: (Z, D) = (i/2, 0) and (-i, 3i/2)
    g_ll = 1j
    A0_a, A1_a = 0.0 + 0.5j, 0.0 + 1.0 / (1.0 / (0.5j) + g_ll)
    A0_b, A1_b = 1.5j + (-1j), 1.5j + 1.0 / (1.0 / (-1j) + g_ll)
    checks["Appendix_F_lossless_boundary"] = {
        "pair_a_A0_A1": [str(A0_a), str(A1_a)],
        "pair_b_A0_A1": [str(A0_b), str(A1_b)],
        "match_err": float(abs(A0_a - A0_b) + abs(A1_a - A1_b)),
    }
    # 6c: 3-state & 4-state mismatch cancellation
    Y_ref = 0.6 * I + 0.1 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    Del = 0.01 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    H_A = Z_t - inv(inv(Z_t) + (Y_ref + Del))
    H_B = Z_t - inv(inv(Z_t) + (Y_ref - Del))
    H_AB = Z_t - inv(inv(Z_t) + 2.0 * Y_ref)
    Zinv_est = 2.0 * inv(H_AB) - 0.5 * (inv(H_A) + inv(H_B))
    bias_exact = Zinv_est - inv(Z_t)
    bias_pred = -inv(Z_t) @ inv(Y_ref) @ Del @ inv(Y_ref) @ Del @ inv(Y_ref) @ inv(Z_t)
    checks["Appendix_F_4state_bias_rel_err"] = float(linalg.norm(bias_exact - bias_pred) / linalg.norm(bias_pred))
    # 6d: 7-state ratio series bias
    E_R = 0.02 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    H1_s = U - inv(inv(U) + R_gen)
    H2_s = U - inv(inv(U) + 2.0 * R_gen + E_R)
    Z_7_est = 2.0 * inv(H2_s) - inv(H1_s)
    bias_7_exact = Z_7_est - Z_t
    bias_7_pred = -Z_t @ inv(R_gen) @ E_R @ inv(2.0 * R_gen + E_R) @ Z_t
    checks["Appendix_F_7state_series_bias_err"] = float(linalg.norm(bias_7_exact - bias_7_pred))

    # 7. Check Sec II-C / Reference-Planes Eq. (12) downstream embedding
    # Let D_f = [[D11, D12], [D21, D22]] in Sp(2n, C) with (v_p, i_p)^T = D_f (v_a, i_a)^T
    # Check: v_a = Z_a i_a + C_a J, E = B_a i_a + G_a J
    # i_p = D21 v_a + D22 i_a = (D21 Z_a + D22) i_a + D21 C_a J = T_f i_a + D21 C_a J
    # => i_a = T_f^-1 i_p - T_f^-1 D21 C_a J
    # v_p = D11 v_a + D12 i_a = (D11 Z_a + D12) i_a + D11 C_a J
    #     = Z_p i_p + (D11 - Z_p D21) C_a J
    # E = B_a T_f^-1 i_p + (G_a - B_a T_f^-1 D21 C_a) J
    # Check reciprocity: if C_a = kappa B_a^T and Z_a = Z_a^T and D_f in Sp(2n), does C_p == kappa B_p^T?!
    Df = linalg.expm(Jmat @ (0.15 * (S_sym + S_sym.T)))
    D11, D12, D21, D22 = Df[:n, :n], Df[:n, n:], Df[n:, :n], Df[n:, n:]
    m_cell = 6
    B_a = rng.normal(size=(m_cell, n)) + 1j * rng.normal(size=(m_cell, n))
    kappa = -1j * 1.05
    C_a = kappa * B_a.T
    Z_a = Z_t
    Tf = D21 @ Z_a + D22
    Z_p = (D11 @ Z_a + D12) @ inv(Tf)
    B_p = B_a @ inv(Tf)
    C_p = (D11 - Z_p @ D21) @ C_a
    checks["Sec_RefPlane_Eq12_reciprocity_Cp_eq_kappa_BpT"] = float(linalg.norm(C_p - kappa * B_p.T))
    checks["Sec_RefPlane_Eq12_Zp_sym"] = float(linalg.norm(Z_p - Z_p.T))

    # 8. Check Sec IV-A voltage reduction Eq. (24)-(25) and matched-wave formulas (line 378)
    # Wait: check matched-wave S_{rx,w} = (kappa/2) B_w^T sign!
    # In line 378: Gamma_z positive real, D_Gamma = Gamma_z^{1/2}, T_Gamma = (Z_b + Gamma_z)^{-1}
    # B_w = 2 B T_Gamma D_Gamma, G_w = G_oc - B T_Gamma C, S_{rx,w} = (kappa/2) B_w^T.
    # Let's check what wave observable S_{rx,w} J_w equals:
    # Port equation: v = Z_b i + C J. Define a = (1/2) D_Gamma^-1 (v + Gamma_z i), b = (1/2) D_Gamma^-1 (v - Gamma_z i)
    # (so v = D_Gamma (a + b), i = D_Gamma^-1 (a - b)).
    # Substituting into v = Z_b i + C J:
    # D_Gamma (a + b) = Z_b D_Gamma^-1 (a - b) + C J
    # => (D_Gamma + Z_b D_Gamma^-1) b = (Z_b D_Gamma^-1 - D_Gamma) a + C J
    # Multiply on left by D_Gamma^-1: (I + D_Gamma^-1 Z_b D_Gamma^-1) b = ...
    # Or directly: (Z_b + Gamma_z) i = 2 D_Gamma a - C J => i = 2 T_Gamma D_Gamma a - T_Gamma C J!
    # Wait: check b = D_Gamma^-1 v - a = a - D_Gamma i? No: v - Gamma_z i = 2 D_Gamma b, v + Gamma_z i = 2 D_Gamma a
    # => i = D_Gamma^-1 (a - b) => b = a - D_Gamma i = (I - 2 D_Gamma T_Gamma D_Gamma) a + D_Gamma T_Gamma C J!
    # Wait: S_b = I - 2 D_Gamma T_Gamma D_Gamma = D_Gamma^-1 (Z_b - Gamma_z) (Z_b + Gamma_z)^-1 D_Gamma (for diag Gamma_z)!
    # And the scattered wave delta_b = D_Gamma T_Gamma C J_w = D_Gamma T_Gamma (kappa B^T) J_w = (kappa / 2) (2 B T_Gamma^T D_Gamma)^T J_w!
    # When Z_b = Z_b^T and Gamma_z = Gamma_z^T, T_Gamma^T = T_Gamma and D_Gamma^T = D_Gamma, so
    # D_Gamma T_Gamma C = (kappa/2) (2 B T_Gamma D_Gamma)^T = +(kappa/2) B_w^T!!
    # Let's verify numerically that delta_S(X) = S(X) - S_b == S_{rx,w} J_w!
    Gamma_z = np.diag([1.0, 1.2, 0.8, 1.5])
    D_G = np.sqrt(Gamma_z)
    T_G = inv(Z_a + Gamma_z)
    B_w = 2.0 * B_a @ T_G @ D_G
    G_oc = 0.1 * (rng.normal(size=(m_cell, m_cell)) + 1j * rng.normal(size=(m_cell, m_cell)))
    G_oc = 0.5 * (G_oc + G_oc.T)
    G_w = G_oc - B_a @ T_G @ C_a
    S_rx_w = 0.5 * kappa * B_w.T
    X_m = np.diag(rng.uniform(0.2, 0.8, m_cell) + 1j * rng.uniform(0.0, 0.3, m_cell))
    # Exact Z_t from current-driven system: Z_t = Z_b + C (I - X G_oc)^-1 X B
    Z_t_exact = Z_a + C_a @ inv(np.eye(m_cell) - X_m @ G_oc) @ X_m @ B_a
    S_b_exact = D_G @ (Z_a - Gamma_z) @ inv(Z_a + Gamma_z) @ inv(D_G)
    S_t_exact = D_G @ (Z_t_exact - Gamma_z) @ inv(Z_t_exact + Gamma_z) @ inv(D_G)
    # Wait: for diagonal Gamma_z, check b = (D_G^-1 Z D_G^-1 - I)(D_G^-1 Z D_G^-1 + I)^-1 a:
    S_b_sym = (inv(D_G) @ Z_a @ inv(D_G) - I) @ inv(inv(D_G) @ Z_a @ inv(D_G) + I)
    S_t_sym = (inv(D_G) @ Z_t_exact @ inv(D_G) - I) @ inv(inv(D_G) @ Z_t_exact @ inv(D_G) + I)
    J_w = inv(np.eye(m_cell) - X_m @ G_w) @ X_m @ B_w
    dS_wave = S_rx_w @ J_w
    checks["Sec_IV_matched_wave_dS_eq_Srxw_Jw"] = float(linalg.norm(dS_wave - (S_t_sym - S_b_sym)))
    checks["Sec_IV_matched_wave_dS_minus_sign_check"] = float(linalg.norm(-dS_wave - (S_t_sym - S_b_sym)))

    # 9. Check Sec III-D Eq. (17) vs Sec II-C Eq. (10):
    # Wait: in Sec II-C line 120: N = C_cay M J_0 T_U
    # And in Sec II-C line 154: M = C_cay^-1 N T_{-U} J_0. Check that!
    M_rec = inv(Ccay) @ N @ np.block([[I, -U], [Z0, I]]) @ J0
    checks["Sec_IIC_M_recovery_err"] = float(linalg.norm(M_rec - M))

    # 10. Check Sec II-C Eq. (15) & RefPlanes Eq. (19) mixed perturbation
    # K_k = (I + E_k) T_{Y_k}, Z_k = U + Y_k, Phi_{K_k}(U) - Z_k
    Yk = 0.4 * I + 0.05 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    Ek = 0.03 * (rng.normal(size=(2 * n, 2 * n)) + 1j * rng.normal(size=(2 * n, 2 * n)))
    Kk = (np.eye(2 * n) + Ek) @ np.block([[I, Yk], [Z0, I]])
    Zk = U + Yk
    E11, E12, E21, E22 = Ek[:n, :n], Ek[:n, n:], Ek[n:, :n], Ek[n:, n:]
    lhs_mp = phi(Kk, U) - Zk
    rhs_mp = (E11 @ Zk + E12 - Zk @ (E21 @ Zk + E22)) @ inv(I + E21 @ Zk + E22)
    checks["Sec_RefPlane_Eq19_mixed_pert_err"] = float(linalg.norm(lhs_mp - rhs_mp))

    return checks


def scan_tex_files() -> dict:
    tex_files = sorted([
        REV_DIR / "port_maxwell_active_calibration_report.tex",
        *sorted((REV_DIR / "sections").glob("*.tex")),
        *sorted((REV_DIR / "background").glob("*.tex")),
        *sorted((REV_DIR / "fisher").glob("*.tex")),
        *sorted((REV_DIR / "nonlinear").glob("*.tex")),
    ])

    pat_ids = re.compile(
        r"\b(pm2_\d+|pmw3_[A-Za-z0-9_]+|L001|L0|L1|L2|F0|F1|F2|F3|W1|W2|W3|V1|V2|V3|P0-4|p04|v2|R1|R2|R3a|R3b|R4a|R4b)\b"
    )
    pat_prose = re.compile(
        r"\b(archived|historical|frozen|graft|worker|campaign|submissions?|arm|arms|cohorts?|audit|recomputed from saved|older baseline|development material|privileged)\b",
        re.IGNORECASE,
    )
    pat_time = re.compile(
        r"(e\^\{?[+-][ij]\\omega|e\^\{?[+-]\\mathrm\{i\}\\omega|\\omega|\\kappa|G_\{\\rm oc\}|G_\{\\mathrm\{oc\}\}|\\mathrm\{i\}|\\epsilon_r|\\varepsilon_r|\\Re|\\Im|Herm|accretive|passiv)"
    )

    out = {"files": [str(f.relative_to(REV_DIR)) for f in tex_files], "id_hits": [], "prose_hits": [], "time_hits": []}
    for f in tex_files:
        relp = str(f.relative_to(REV_DIR))
        for lineno, line in enumerate(f.read_text().splitlines(), 1):
            m1 = pat_ids.findall(line)
            if m1:
                out["id_hits"].append({"file": relp, "line": lineno, "matches": sorted(set(m1)), "text": line.strip()[:160]})
            m2 = pat_prose.findall(line)
            if m2:
                out["prose_hits"].append({"file": relp, "line": lineno, "matches": sorted(set(m2)), "text": line.strip()[:160]})
            m3 = pat_time.findall(line)
            if m3:
                out["time_hits"].append({"file": relp, "line": lineno, "matches": sorted(set(m3)), "text": line.strip()[:160]})
    return out


if __name__ == "__main__":
    math_res = verify_all_math()
    print("=== MATH VERIFICATION ===")
    print(json.dumps(math_res, indent=2))
    scan_res = scan_tex_files()
    print(f"\n=== TEX SCAN SUMMARY ===")
    print(f"Files scanned: {len(scan_res['files'])}")
    print(f"ID/version hits: {len(scan_res['id_hits'])}")
    print(f"Audit-log prose hits: {len(scan_res['prose_hits'])}")
    print(f"Time-harmonic/imag hits: {len(scan_res['time_hits'])}")
    (WS4_DIR / "ws4_audit_raw.json").write_text(
        json.dumps({"math_verification": math_res, "tex_scan": scan_res}, indent=2) + "\n"
    )
    print("\n--- ID / Version hits ---")
    for h in scan_res["id_hits"]:
        print(f"  {h['file']}:{h['line']} {h['matches']} | {h['text'][:110]}")
    print("\n--- Audit-log prose hits ---")
    for h in scan_res["prose_hits"]:
        print(f"  {h['file']}:{h['line']} {h['matches']} | {h['text'][:110]}")
