"""Workstream 3 / P1-1: CIE/NIE contraction & auxiliary current subspace bottleneck audit.

Writes all outputs strictly inside:
  .artifacts/port_maxwell_20261203/report_v3/ws3_cie_subspace_learning/

Tasks:
  A1. Exact true-current subspace representation floor across all 8 P0-4 cases
      at 350 MHz (32^2 grid, m=1024) for DPCS (L_d=12), TSOM (G_V right singular),
      and FFT-TSOM (2-D Fourier) over L in {64, 100, 144, 256, 400, 576, 784, 1012}.
  A2. Spectral radius rho(M_beta) vs operator 2-norm ||M_beta||_2 across real beta
      sweep {0, 0.2, 0.4, 0.8, 1.5, 3, 6, 12, 25, 50, 100, 1000}, exact equivalence
      audit with Zhong-Chen (2016) NIE / Zhong-Xu (2019) CIE-I, and analytic +
      numerical non-contraction theorem & counterexample.
  A3. Controlled bottleneck-separation inversions on 3 hard cases
      (nl02_ring_high, nl05_double_small, nl04_shell) with Fixed GLS & Oracle
      front-ends, expanded subspaces (L=576, 784), higher-beta schedules, and
      offline initialization probes.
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
from scipy.linalg import eigh, eigvals, svd, svdvals
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[4]
P04_DIR = ROOT / ".artifacts/port_maxwell_20261203/report_revision/nonlinear"
W2_DIR = ROOT / ".artifacts/port_maxwell_20261203/w2_classical_graft"
OUT_DIR = Path(__file__).resolve().parent

for p in (str(P04_DIR), str(W2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from generate_p04 import CASES, DATA as P04_DATA
from graft_data import COARSE_SIDE, FREQUENCIES_HZ, N_PORTS, make_coarse
from graft_instrument import sym
from graft_refinement import TVPrior, dbim_gn
from graft_solvers import (
    AUX_AUDIT_EVERY, CURRENT_CG_STEPS, NUISANCE_EVERY, SOLVERS, TINY,
    Budget, CurrentMetric, Deadline, History, RawTerm, StateNearResonance,
    StateToleranceNotMet, adjust_link, bounded_cie_readout, coefficient_change,
    deterministic_rank, phase_basis, split_step, state_cost,
)
from port_maxwell_block import ContractError
import run_classical_graft as w2
from run_dbim_fixture_ablation import refit_five_backgrounds
from run_p04 import FIT_FRONT_DIR, ITERATION_LIMIT, WALL_LIMIT, read_npz
from research.research_max_struct_r6.src.fft_tsom_ops import NativeFourierAPCS


L_GRID = (64, 100, 144, 256, 400, 576, 784, 1012)
BETA_SWEEP = (0.0, 0.2, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0, 25.0, 50.0, 100.0, 1000.0)
HARD_CASES = ("nl02_ring_high", "nl05_double_small", "nl04_shell")


def orthonormal_basis(matrix, rtol=1e-12):
    u, s, _ = svd(matrix, full_matrices=False, check_finite=False)
    if len(s) == 0 or s[0] <= TINY:
        return np.zeros((matrix.shape[0], 0), dtype=complex), 0, 0.0
    keep = s > s[0] * rtol
    return u[:, keep], int(np.count_nonzero(keep)), float(s[keep][-1])


def radial_fourier_columns(shape, count):
    """Select `count` lowest spatial-frequency 2-D orthonormal DFT columns."""
    ny, nx = shape
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.fftfreq(nx) * nx
    ky_g, kx_g = np.meshgrid(ky, kx, indexing="ij")
    r2 = (ky_g**2 + kx_g**2).ravel()
    order = np.argsort(r2, kind="stable")[:count]
    iy, ix = np.unravel_index(order, shape)
    grid_y, grid_x = np.indices(shape)
    gy = grid_y.ravel()[:, None] / ny
    gx = grid_x.ravel()[:, None] / nx
    cols = np.exp(2j * np.pi * (gy * iy[None, :] + gx * ix[None, :])) / np.sqrt(ny * nx)
    return cols


# ---------------------------------------------------------------------------
# Task A1: True-Current Subspace Representation Floor
# ---------------------------------------------------------------------------

def audit_subspace_floor():
    offline = read_npz(P04_DATA / "offline_truth_and_circuit.npz")
    freq = float(FREQUENCIES_HZ[0])  # 350 MHz
    block = w2.make_block(make_coarse(freq), freq, offline["Z_b"][0])
    G_V = block.dense_G()
    m = G_V.shape[0]
    assert m == COARSE_SIDE**2 == 1024

    U_s, sigma_s, Vh_s = svd(block.S_rx, full_matrices=False, check_finite=False)
    rank_d, energy_d = deterministic_rank(sigma_s)
    V_d = Vh_s[:rank_d].conj().T
    assert V_d.shape == (m, rank_d)

    # Full right singular vectors of G_V (ordered descending by singular value).
    _, s_G, Vh_G = svd(G_V, full_matrices=False, check_finite=False)
    V_G = Vh_G.conj().T

    # Precompute orthonormalized projected subspaces Q_L for each L.
    tsom_subspaces = {}
    fft_subspaces = {}
    for L in L_GRID:
        # TSOM: top-L right singular vectors of G_V projected orthogonal to V_d.
        T_tsom = V_G[:, :L]
        P_tsom = T_tsom - V_d @ (V_d.conj().T @ T_tsom)
        Q_tsom, r_tsom, min_sv_tsom = orthonormal_basis(P_tsom)
        tsom_subspaces[L] = (Q_tsom, r_tsom, min_sv_tsom)

        # FFT-TSOM: four-corner square mask when L = (2*mf)^2; for L=1012 use
        # full mf=16 (1024 Fourier modes -> projected rank 1012) AND also check
        # 1012 lowest radial Fourier modes.
        side_even = int(round(np.sqrt(L)))
        if side_even * side_even == L and side_even % 2 == 0:
            mf = side_even // 2
            apcs = NativeFourierAPCS((COARSE_SIDE, COARSE_SIDE), mf, V_d)
            P_fft = apcs.apply(np.eye(apcs.k, dtype=complex))
            Q_fft, r_fft, min_sv_fft = orthonormal_basis(P_fft)
            fft_subspaces[L] = {
                "kind": f"four_corner_mf{mf}",
                "raw_modes": int(apcs.k),
                "Q": Q_fft,
                "rank": r_fft,
                "min_sv": min_sv_fft,
            }
        else:
            # L = 1012: exact full mf=16 (1024 modes -> projected rank 1012)
            apcs_full = NativeFourierAPCS((COARSE_SIDE, COARSE_SIDE), COARSE_SIDE // 2, V_d)
            P_full = apcs_full.apply(np.eye(apcs_full.k, dtype=complex))
            Q_full, r_full, min_sv_full = orthonormal_basis(P_full)
            # Also 1012 lowest radial Fourier modes
            F_rad = radial_fourier_columns((COARSE_SIDE, COARSE_SIDE), L)
            P_rad = F_rad - V_d @ (V_d.conj().T @ F_rad)
            Q_rad, r_rad, min_sv_rad = orthonormal_basis(P_rad)
            fft_subspaces[L] = {
                "kind": "full_fourier_mf16_rank1012",
                "raw_modes": int(apcs_full.k),
                "Q": Q_full,
                "rank": r_full,
                "min_sv": min_sv_full,
                "radial_1012_Q": Q_rad,
                "radial_1012_rank": r_rad,
            }

    # Also add L=1024 for TSOM to confirm exact zero floor.
    P_tsom_full = V_G - V_d @ (V_d.conj().T @ V_G)
    Q_tsom_full, r_tsom_full, _ = orthonormal_basis(P_tsom_full)

    state_weight = 1.0 / np.maximum(np.sum(abs(block.B)**2, axis=0), TINY)
    limits = (6.0, 1.1)

    case_results = []
    for idx, (name, family, peak_eps, size_scale, loss_tan) in enumerate(CASES):
        chi = offline["chi_coarse"][idx]
        state = block.state(chi)
        J_true = state.J
        dU_true = block.forward(chi, state)
        J_norm = float(np.linalg.norm(J_true))
        dU_norm = float(np.linalg.norm(dU_true))

        # Verify noise-free DPCS identity: J_d = V_d V_d^H J_true = V_d Sigma_d^{-1} U_d^H dU_true
        J_d_proj = V_d @ (V_d.conj().T @ J_true)
        J_d_data = V_d @ ((U_s[:, :rank_d].conj().T @ dU_true) / sigma_s[:rank_d, None])
        dpcs_identity_err = float(np.linalg.norm(J_d_proj - J_d_data) / max(J_norm, TINY))
        assert dpcs_identity_err < 1e-12, f"DPCS identity check failed: {dpcs_identity_err}"

        J_amb = J_true - J_d_proj
        J_amb_norm = float(np.linalg.norm(J_amb))
        dpcs_only_rel_err = float(J_amb_norm / J_norm)
        dpcs_only_port_err = float(np.linalg.norm(block.S_rx @ J_d_proj - dU_true) / dU_norm)
        # Material readout from DPCS-only current
        E_d = block.B + G_V @ J_d_proj
        chi_d = bounded_cie_readout(J_d_proj, E_d, np.zeros_like(chi), 0.0, state_weight, limits)
        dpcs_readout_mat_err = float(np.linalg.norm(chi_d - chi) / np.linalg.norm(chi))

        tsom_rows = []
        fft_rows = []
        for L in L_GRID:
            # TSOM projection
            Q_t, r_t, _ = tsom_subspaces[L]
            J_t_best = J_d_proj + Q_t @ (Q_t.conj().T @ J_amb)
            rem_t = J_true - J_t_best
            err_t = float(np.linalg.norm(rem_t) / J_norm)
            err_t_amb = float(np.linalg.norm(rem_t) / max(J_amb_norm, TINY))
            port_err_t = float(np.linalg.norm(block.S_rx @ rem_t) / dU_norm)
            E_t = block.B + G_V @ J_t_best
            chi_t = bounded_cie_readout(J_t_best, E_t, np.zeros_like(chi), 0.0, state_weight, limits)
            mat_err_t = float(np.linalg.norm(chi_t - chi) / np.linalg.norm(chi))
            tsom_rows.append({
                "L": int(L),
                "projected_rank": int(r_t),
                "min_current_rel_error": err_t,
                "min_ambiguous_rel_error": err_t_amb,
                "oracle_proj_port_rel_error": port_err_t,
                "oracle_proj_readout_material_rel_l2": mat_err_t,
            })

            # FFT-TSOM projection
            finfo = fft_subspaces[L]
            Q_f = finfo["Q"]
            J_f_best = J_d_proj + Q_f @ (Q_f.conj().T @ J_amb)
            rem_f = J_true - J_f_best
            err_f = float(np.linalg.norm(rem_f) / J_norm)
            err_f_amb = float(np.linalg.norm(rem_f) / max(J_amb_norm, TINY))
            port_err_f = float(np.linalg.norm(block.S_rx @ rem_f) / dU_norm)
            E_f = block.B + G_V @ J_f_best
            chi_f = bounded_cie_readout(J_f_best, E_f, np.zeros_like(chi), 0.0, state_weight, limits)
            mat_err_f = float(np.linalg.norm(chi_f - chi) / np.linalg.norm(chi))
            row_f = {
                "L": int(L),
                "kind": finfo["kind"],
                "raw_modes": finfo["raw_modes"],
                "projected_rank": int(finfo["rank"]),
                "min_current_rel_error": err_f,
                "min_ambiguous_rel_error": err_f_amb,
                "oracle_proj_port_rel_error": port_err_f,
                "oracle_proj_readout_material_rel_l2": mat_err_f,
            }
            if "radial_1012_Q" in finfo:
                Qr = finfo["radial_1012_Q"]
                rem_r = J_true - (J_d_proj + Qr @ (Qr.conj().T @ J_amb))
                row_f["radial_1012_projected_rank"] = int(finfo["radial_1012_rank"])
                row_f["radial_1012_min_current_rel_error"] = float(np.linalg.norm(rem_r) / J_norm)
            fft_rows.append(row_f)

        # Full TSOM L=1024 zero check
        rem_full = J_true - (J_d_proj + Q_tsom_full @ (Q_tsom_full.conj().T @ J_amb))
        tsom_full_err = float(np.linalg.norm(rem_full) / J_norm)

        # Also check exact current readout on J_true itself (should be ~0)
        E_true = block.B + G_V @ J_true
        chi_true_readout = bounded_cie_readout(J_true, E_true, np.zeros_like(chi), 0.0, state_weight, limits)
        exact_readout_err = float(np.linalg.norm(chi_true_readout - chi) / np.linalg.norm(chi))

        case_results.append({
            "scenario_index": idx,
            "scenario_id": name,
            "peak_epsilon_real": float(peak_eps),
            "size_scale": float(size_scale),
            "loss_tangent": float(loss_tan),
            "active_cells_coarse": int(np.count_nonzero(chi)),
            "state_relative_residual": float(state.relative_residual),
            "dpcs_identity_error": dpcs_identity_err,
            "exact_current_readout_material_rel_l2": exact_readout_err,
            "dpcs_only_current_rel_error": dpcs_only_rel_err,
            "dpcs_only_port_rel_error": dpcs_only_port_err,
            "dpcs_only_readout_material_rel_l2": dpcs_readout_mat_err,
            "tsom_L1024_full_rank": int(r_tsom_full),
            "tsom_L1024_full_current_rel_error": tsom_full_err,
            "tsom": tsom_rows,
            "fft_tsom": fft_rows,
        })
        l400_t = next(r for r in tsom_rows if r["L"] == 400)
        l400_f = next(r for r in fft_rows if r["L"] == 400)
        print(
            f"[A1] {name:18s} | DPCS={dpcs_only_rel_err:.4f} | "
            f"TSOM@400={l400_t['min_current_rel_error']:.4f} (mat {l400_t['oracle_proj_readout_material_rel_l2']:.4f}) | "
            f"FFT@400={l400_f['min_current_rel_error']:.4f} (mat {l400_f['oracle_proj_readout_material_rel_l2']:.4f})",
            flush=True,
        )

    return {
        "frequency_hz": freq,
        "grid_shape": [COARSE_SIDE, COARSE_SIDE],
        "ambient_dim": m,
        "dpcs_rank": int(rank_d),
        "dpcs_energy_fraction": float(energy_d),
        "receiver_singular_values": sigma_s.tolist(),
        "G_V_singular_values_summary": {
            "s_max": float(s_G[0]),
            "s_at_L64": float(s_G[63]),
            "s_at_L100": float(s_G[99]),
            "s_at_L256": float(s_G[255]),
            "s_at_L400": float(s_G[399]),
            "s_at_L576": float(s_G[575]),
            "s_at_L784": float(s_G[783]),
            "s_min": float(s_G[-1]),
        },
        "L_grid": list(L_GRID),
        "cases": case_results,
    }


# ---------------------------------------------------------------------------
# Task A2: Spectral Radius vs Operator Norm & Non-Contraction Counterexample
# ---------------------------------------------------------------------------

def audit_cie_contraction():
    offline = read_npz(P04_DATA / "offline_truth_and_circuit.npz")
    fine_betas = np.concatenate(([0.0], np.geomspace(1e-2, 1e4, 160)))
    results = []

    for band, freq in enumerate(FREQUENCIES_HZ):
        block = w2.make_block(make_coarse(float(freq)), float(freq), offline["Z_b"][band])
        G_V = block.dense_G()
        m = len(G_V)
        I_m = np.eye(m, dtype=complex)

        for idx, (name, family, peak_eps, size_scale, loss_tan) in enumerate(CASES):
            chi = offline["chi_coarse"][idx]
            support = np.flatnonzero(chi)
            chi_S = chi[support]
            G_SS = G_V[np.ix_(support, support)]
            G_S_full = G_V[support, :]
            XG_SS = chi_S[:, None] * G_SS

            # Eigenvalues of X G_V on support and of (G_V - X^{-1}) on support
            eigs_XG = eigvals(XG_SS, check_finite=False)
            max_re_XG = float(np.max(eigs_XG.real))
            eigs_shift = eigvals(G_SS - np.diag(1.0 / chi_S), check_finite=False)
            max_re_shift = float(np.max(eigs_shift.real))

            sweep_rows = []
            max_cie_convention_diff = 0.0
            for beta in BETA_SWEEP:
                # W2 convention: R_beta = X (I + beta X)^{-1}, M_beta = R_beta (G_V + beta I)
                r_beta_S = chi_S / (1.0 + beta * chi_S)
                M_S_full = r_beta_S[:, None] * (G_S_full + beta * I_m[support, :])
                M_SS = M_S_full[:, support]

                # Verify exact equality with Zhong-Chen (2016) / Zhong-Xu (2019) CIE-I:
                # R_cie = beta X (I + beta X)^{-1}, M_cie = R_cie (I + G_V / beta)
                if beta > 0.0:
                    r_cie_S = (beta * chi_S) / (1.0 + beta * chi_S)
                    M_cie_S_full = r_cie_S[:, None] * (I_m[support, :] + G_S_full / beta)
                    diff = float(np.linalg.norm(M_cie_S_full - M_S_full) / max(np.linalg.norm(M_S_full), TINY))
                    max_cie_convention_diff = max(max_cie_convention_diff, diff)
                    r_cie_inf = float(np.max(np.abs(r_cie_S)))
                else:
                    r_cie_inf = 0.0

                rho = float(np.max(np.abs(eigvals(M_SS, check_finite=False))))
                norm2_full = float(svdvals(M_S_full, check_finite=False)[0])
                norm2_support = float(svdvals(M_SS, check_finite=False)[0])

                sweep_rows.append({
                    "beta": float(beta),
                    "spectral_radius": rho,
                    "operator_norm_2_full": norm2_full,
                    "operator_norm_2_support": norm2_support,
                    "R_cie_linf_norm": r_cie_inf,
                })

            # Fine grid search for infimum of rho(M_beta) and ||M_beta||_2 over real beta >= 0
            best_rho = (np.inf, 0.0)
            best_norm2_full = (np.inf, 0.0)
            best_norm2_supp = (np.inf, 0.0)
            for beta in fine_betas:
                r_beta_S = chi_S / (1.0 + beta * chi_S)
                M_S_full = r_beta_S[:, None] * (G_S_full + beta * I_m[support, :])
                M_SS = M_S_full[:, support]
                rho = float(np.max(np.abs(eigvals(M_SS, check_finite=False))))
                n_full = float(svdvals(M_S_full, check_finite=False)[0])
                n_supp = float(svdvals(M_SS, check_finite=False)[0])
                if rho < best_rho[0]:
                    best_rho = (rho, float(beta))
                if n_full < best_norm2_full[0]:
                    best_norm2_full = (n_full, float(beta))
                if n_supp < best_norm2_supp[0]:
                    best_norm2_supp = (n_supp, float(beta))

            # Also verify complex-conjugate (exp(+i omega t)) invariance for real chi
            conj_rho_diff = 0.0
            if np.all(chi.imag == 0.0):
                b_test = 0.8
                r_b = chi_S / (1.0 + b_test * chi_S)
                rho_orig = float(np.max(np.abs(eigvals(r_b[:, None] * (G_SS + b_test * np.eye(len(support))), check_finite=False))))
                rho_conj = float(np.max(np.abs(eigvals(r_b[:, None] * (G_SS.conj() + b_test * np.eye(len(support))), check_finite=False))))
                conj_rho_diff = abs(rho_orig - rho_conj)

            row = {
                "scenario_index": idx,
                "scenario_id": name,
                "frequency_hz": float(freq),
                "peak_epsilon_real": float(peak_eps),
                "loss_tangent": float(loss_tan),
                "active_cells_coarse": int(len(support)),
                "max_real_eig_X_GV": max_re_XG,
                "max_real_eig_GV_minus_Xinv": max_re_shift,
                "max_cie_vs_w2_operator_rel_diff": max_cie_convention_diff,
                "time_convention_conjugate_rho_diff": conj_rho_diff,
                "inf_rho_over_real_beta_ge_0": best_rho[0],
                "argmin_beta_for_rho": best_rho[1],
                "inf_norm2_full_over_real_beta_ge_0": best_norm2_full[0],
                "argmin_beta_for_norm2_full": best_norm2_full[1],
                "inf_norm2_support_over_real_beta_ge_0": best_norm2_supp[0],
                "argmin_beta_for_norm2_support": best_norm2_supp[1],
                "any_real_beta_gives_rho_lt_1": bool(best_rho[0] < 1.0),
                "any_real_beta_gives_norm2_full_lt_1": bool(best_norm2_full[0] < 1.0),
                "any_real_beta_gives_norm2_support_lt_1": bool(best_norm2_supp[0] < 1.0),
                "beta_sweep": sweep_rows,
            }
            results.append(row)
            if band == 0:
                print(
                    f"[A2 @350MHz] {name:18s} | maxRe(XG)={max_re_XG:6.3f} | "
                    f"rho(0)={sweep_rows[0]['spectral_radius']:6.3f} | "
                    f"inf_rho={best_rho[0]:.4f} (@beta={best_rho[1]:.2g}) | "
                    f"inf_||M||2_full={best_norm2_full[0]:.4f} | "
                    f"inf_||M||2_supp={best_norm2_supp[0]:.4f}",
                    flush=True,
                )

    # Construct an explicit uniform-contrast counterexample using the actual 350 MHz
    # coarse Green matrix restricted to the ring of nl02_ring_high (uniform chi = 5.0).
    block350 = w2.make_block(make_coarse(float(FREQUENCIES_HZ[0])), float(FREQUENCIES_HZ[0]), offline["Z_b"][0])
    G350 = block350.dense_G()
    chi_ring = offline["chi_coarse"][7]
    # Pure ring cells where chi == 5.0 (uniform real contrast)
    ring_uniform_idx = np.flatnonzero(np.abs(chi_ring - 5.0) < 1e-12)
    G_ring = G350[np.ix_(ring_uniform_idx, ring_uniform_idx)]
    eigs_G_ring = eigvals(G_ring, check_finite=False)
    k_star = int(np.argmax(eigs_G_ring.real))
    g_star = complex(eigs_G_ring[k_star])
    chi_val = 5.0
    # Analytic formula check: (1 + beta*chi)^2 (|lambda(beta)|^2 - 1) = 2*beta*chi*(chi*Re(g)-1) + (chi^2*|g|^2 - 1)
    counterexample_checks = []
    for beta in (0.0, 0.2, 0.8, 3.0, 12.0, 25.0, 100.0, 1000.0):
        lam = chi_val * (g_star + beta) / (1.0 + beta * chi_val)
        lhs = (1.0 + beta * chi_val)**2 * (abs(lam)**2 - 1.0)
        rhs = 2.0 * beta * chi_val * (chi_val * g_star.real - 1.0) + (chi_val**2 * abs(g_star)**2 - 1.0)
        counterexample_checks.append({
            "beta": float(beta),
            "abs_lambda_beta": float(abs(lam)),
            "analytic_identity_abs_diff": float(abs(lhs - rhs)),
        })

    counterexample = {
        "description": (
            "Exact analytic non-contraction theorem for uniform real contrast chi > 0: "
            "for any eigenmode G_{V,SS} v = g v (g = a + i b), the eigenvalue of "
            "M_beta = R_beta (G_V + beta I) = (beta X / (I + beta X))(I + G_V / beta) is "
            "lambda(beta) = chi*(g + beta)/(1 + beta*chi), which satisfies the exact identity "
            "(1 + beta*chi)^2 * (|lambda(beta)|^2 - 1) = 2*beta*chi*(chi*a - 1) + (chi^2*|g|^2 - 1). "
            "Whenever max Re(eig(X G_V)) > 1 (equivalently chi*a > 1), BOTH terms are strictly "
            "positive for every real beta >= 0, so |lambda(beta)| > 1 and rho(M_beta) > 1 for ALL "
            "real scalar beta >= 0, approaching 1^+ from above as beta -> +infty. Since ||M_beta||_2 >= rho(M_beta), "
            "neither spectral convergence nor operator contraction is achievable for ANY real scalar beta >= 0."
        ),
        "uniform_ring_example": {
            "source_case": "nl02_ring_high (350 MHz, cells with exact chi = 5.0)",
            "uniform_chi": chi_val,
            "num_uniform_cells": int(len(ring_uniform_idx)),
            "critical_eigenvalue_g_real": float(g_star.real),
            "critical_eigenvalue_g_imag": float(g_star.imag),
            "chi_times_Re_g": float(chi_val * g_star.real),
            "chi_sq_times_abs_g_sq_minus_1": float(chi_val**2 * abs(g_star)**2 - 1.0),
            "checks": counterexample_checks,
        },
        "residual_scaling_note": (
            "Algebraic equivalence: Zhong-Chen (2016) NIE / Zhong-Xu (2019) CIE-I defines "
            "R^{CIE}(chi) = beta*X*(I + beta*X)^{-1} and beta*J = R^{CIE}(chi)[B_V + (G_V + beta*I)J]. "
            "Dividing by beta > 0 gives the identical fixed-point operator M_beta = R^{CIE}(I + beta^{-1} G_V) "
            "= X(I + beta*X)^{-1}(G_V + beta*I) on J (and on beta*J). However, the state-equation residual "
            "R^{CIE}_{res} = beta*(I + beta*X)^{-1}[J - X(B_V + G_V J)] differs from W2's "
            "R^{W2}_{res} = (I + beta*X)^{-1}[J - X(B_V + G_V J)] by a scalar factor beta (beta^2 in squared state loss)."
        ),
    }

    return {
        "beta_sweep_values": list(BETA_SWEEP),
        "case_frequency_audits": results,
        "non_contraction_theorem_and_counterexample": counterexample,
    }


# ---------------------------------------------------------------------------
# Task A3: Subspace Expansion & Bottleneck Separation
# ---------------------------------------------------------------------------

def custom_subspace_inverse(history, chi_init, link, latent_initial, *,
                            space, phases, use_cie, warm_mode="native", steps=None):
    """Generalized W2 subspace_inverse supporting arbitrary (corner, beta, tol) phases
    and optional warm initialization (native DPCS, warm070, or offline half-truth probe).
    """
    block, term, budget = history.block, history.term, history.budget
    history.audit(np.zeros_like(chi_init), link, 0, -2)

    left, singular, right_h = svd(block.S_rx, full_matrices=False, check_finite=False)
    rank, energy = deterministic_rank(singular)
    visible = right_h[:rank].conj().T
    offset = visible @ ((left[:, :rank].conj().T @ latent_initial) / singular[:rank, None])
    state_weight = 1.0 / np.maximum(np.sum(abs(block.B)**2, axis=0), TINY)

    warm_state = None
    if warm_mode == "native":
        initial_beta = phases[0][1] if use_cie else 0.0
        initial_field = block.B + block.apply_G(offset)
        chi = bounded_cie_readout(offset, initial_field, chi_init, initial_beta, state_weight, history.limits)
        if not np.linalg.norm(chi) > 0.0:
            raise ValueError("DPCS readout produced empty initializer.")
        history.initialized_chi = chi.copy()
        history.audit(chi, link, 0, -1)
    else:
        warm_state = history.audit(chi_init, link, 0, -3).state
        chi = chi_init.copy()
        history.initialized_chi = chi.copy()

    right_singular = None
    if space == "svd":
        internal = block.dense_G()
        largest = max((2 * corner)**2 for corner, _, _ in phases)
        dimension = internal.shape[1]
        _, right_singular = eigh(
            internal.conj().T @ internal,
            subset_by_index=[dimension - largest, dimension - 1],
            check_finite=False,
        )
        right_singular = np.ascontiguousarray(right_singular[:, ::-1])
        history.count["internal_G_right_svd_setups"] += 1
    history.count["receiver_SVD_setups"] += 1
    history.phases.append({
        "receiver_rank": rank, "receiver_selected_energy": energy,
        "initial_chi_norm": float(np.linalg.norm(chi)),
    })

    old_basis, coefficients = None, None
    sources = offset.shape[1]
    steps = budget.iterations if steps is None else steps
    quotient, remaining = divmod(steps, len(phases))
    total_iterations = 0
    for phase, (corner, cie_beta, threshold) in enumerate(phases):
        budget.check()
        beta = cie_beta if use_cie else 0.0
        basis, actual_rank, min_sv, leakage = phase_basis(
            block, space, corner, visible, right_singular, history)
        receiver_basis = basis.adjoint(block.S_rx.conj().T).conj().T
        metric = CurrentMetric(receiver_basis)
        staged = {
            "stage": phase, "L": basis.k, "rank_after_dpcs_projection": actual_rank,
            "beta": beta, "iterations": 0, "stop_reason": "in_progress",
        }
        history.phases.append(staged)
        if old_basis is None:
            if warm_state is None:
                coefficients = np.zeros((basis.k, sources), complex)
            else:
                synthesis = basis.apply(np.eye(basis.k, dtype=complex))
                target = warm_state.J - offset
                coefficients, _, rank_ls, _ = np.linalg.lstsq(synthesis, target, rcond=1e-10)
                staged["warm_projection_rank"] = int(rank_ls)
                staged["warm_projection_relative_residual"] = float(
                    np.linalg.norm(synthesis @ coefficients - target) / max(np.linalg.norm(target), TINY)
                )
        elif space == "fourier":
            coefficients = basis.transport(coefficients, old_basis.frequencies)
        else:
            coefficients = np.pad(coefficients, ((0, basis.k - old_basis.k), (0, 0)))

        current = offset + basis.apply(coefficients)
        field = block.B + block.apply_G(current)
        point = term.evaluate(block.S_rx @ current, link)
        local_steps = quotient + int(phase < remaining)
        for iteration in range(local_steps):
            budget.check()
            if term.joint and total_iterations % NUISANCE_EVERY == 0:
                point = adjust_link(term, point, budget)
            link = point.link
            increment, current, field, point, port_change = split_step(
                history, basis, coefficients, current, field, chi, beta, point, state_weight, metric)
            change = float(coefficient_change(increment, coefficients))
            coefficients += increment
            chi = bounded_cie_readout(current, field, chi, beta, state_weight, history.limits)
            total_iterations += 1
            history.count["outer_iterations"] = total_iterations
            staged["iterations"] = iteration + 1
            staged["last_coefficient_rms_change"] = change
            defect = current - chi[:, None] * field
            staged["last_auxiliary_original_state_relative"] = float(
                np.linalg.norm(defect) / max(np.linalg.norm(current), TINY)
            )
            reached_gate = iteration >= 14 and change <= threshold and port_change > 0.0
            if total_iterations % AUX_AUDIT_EVERY == 0 or reached_gate or iteration == local_steps - 1:
                try:
                    history.audit(chi, link, total_iterations, phase)
                except (StateNearResonance, StateToleranceNotMet, np.linalg.LinAlgError):
                    history.count["rejected_state_or_chart"] += 1
            if reached_gate:
                staged["stop_reason"] = "coefficient_rms_gate"
                break
        else:
            staged["stop_reason"] = "phase_iteration_limit"
        old_basis = basis
    return "iteration_limit" if total_iterations == steps else "phase_schedule_complete"


# Global worker state for Task A3
_FIT = None
_HELD = None
_OFFLINE = None
_HELD_MODELS = None


def _init_a3_worker():
    global _FIT, _HELD, _OFFLINE, _HELD_MODELS
    threadpool_limits(limits=1)
    _FIT = read_npz(P04_DATA / "fit_observations.npz")
    _HELD = read_npz(P04_DATA / "frequency_holdout.npz")
    _OFFLINE = read_npz(P04_DATA / "offline_truth_and_circuit.npz")
    _HELD_MODELS = {False: make_coarse(float(_HELD["frequency_hz"]))}
    w2.DATA = FIT_FRONT_DIR


def _run_one_a3_job(job):
    scenario_idx, scenario_id, front_tag, cfg_name, cfg = job
    budget = Budget(WALL_LIMIT, ITERATION_LIMIT)
    limits = (
        float(_FIT["material_box_real_upper"][scenario_idx]),
        float(_FIT["material_box_imag_upper"][scenario_idx]),
    )
    prior = TVPrior((COARSE_SIDE, COARSE_SIDE), w2.TV_WEIGHT, w2.TV_EPSILON)

    # Mask series state for 5+1 / Oracle front-ends
    fit_local = _FIT | {"raw_obs": _FIT["raw_obs"].copy()}
    fit_local["raw_obs"][:, 5] = np.nan

    if front_tag == "F2_Fixed_GLS":
        adapter = w2.training_front(w2.FRONTS[2], fit_local, scenario_idx)
        gls_link, gls_trace = refit_five_backgrounds(fit_local, scenario_idx, adapter.term.link, budget)
        # Re-seed latent delta from GLS link and freeze nuisance (joint=False)
        raw_t = fit_local["raw_obs"][scenario_idx]
        seed = sym(gls_link.inverse(sym(raw_t[6])))
        term = RawTerm(
            raw_t[:5], raw_t[6], None, fit_local["loads"],
            link=gls_link, shift=None, joint=False,
            separable_covariance=w2.covariance_factors(fit_local),
        )
        link = gls_link
        front_enum = w2.FRONTS[2]
    elif front_tag == "F3_Oracle":
        adapter = w2.training_front(w2.FRONTS[3], fit_local, scenario_idx)
        term = adapter.term
        link = term.link
        seed = adapter.seed
        gls_trace = None
        front_enum = w2.FRONTS[3]
    else:
        raise ValueError(front_tag)

    warm_mode = cfg.get("warm_mode", "native")
    initial = np.zeros(COARSE_SIDE**2, dtype=complex)
    if warm_mode == "warm070":
        initial.real = 0.70
    elif warm_mode == "half_truth":
        initial = 0.5 * _OFFLINE["chi_coarse"][scenario_idx].copy()

    history = History(adapter.block, term, budget, limits, prior)
    error = None
    try:
        if cfg["kind"] == "dbim":
            stop = dbim_gn(history, initial, link, update_nuisance_every=0)
        else:
            stop = custom_subspace_inverse(
                history, initial, link, seed,
                space=cfg["space"], phases=cfg["phases"],
                use_cie=cfg["use_cie"], warm_mode=warm_mode,
            )
    except Deadline:
        stop = "wall_limit"
    except (ContractError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        stop = "numerical_failure"

    chosen = history.best
    row = {
        "scenario_index": scenario_idx,
        "scenario_id": scenario_id,
        "front_end": front_enum,
        "front_tag": front_tag,
        "config_name": cfg_name,
        "solver": cfg["solver_label"],
        "L_schedule": [int((2 * c)**2) for c, _, _ in cfg["phases"]] if cfg["kind"] != "dbim" else None,
        "beta_schedule": [float(b) for _, b, _ in cfg["phases"]] if cfg.get("use_cie") else None,
        "warm_mode": warm_mode,
        "offline_init_probe": bool(warm_mode == "half_truth"),
        "stop_reason": stop,
        "error": error,
        "status": "OK" if (chosen is not None and error is None) else "FAILED",
        "wall_seconds": float(budget.elapsed()),
        "cpu_seconds": float(budget.cpu_elapsed()),
        "outer_iterations": int(history.count.get("outer_iterations", 0)),
        "selected_iteration": int(chosen.iteration) if chosen is not None else None,
        "selected_stage": int(chosen.phase) if chosen is not None else None,
        "selected_training_objective": float(chosen.objective) if chosen is not None else None,
        "selected_training_data_objective": float(chosen.point.loss) if chosen is not None else None,
        "gls_refit_nll_start": float(gls_trace[0]) if gls_trace else None,
        "gls_refit_nll_end": float(gls_trace[-1]) if gls_trace else None,
        "stages_summary": [
            {k: s[k] for k in ("stage", "L", "beta", "iterations", "stop_reason",
                               "last_auxiliary_original_state_relative",
                               "warm_projection_relative_residual") if k in s}
            for s in history.phases[1:]
        ],
    }

    if chosen is not None:
        arrays = {
            "chi": chosen.chi.reshape(COARSE_SIDE, COARSE_SIDE),
            "fit_Z_b": adapter.anchor_z,
            "fit_nominal_Z_b": adapter.nominal_z,
            "fit_link_a": chosen.point.link.A,
            "fit_link_t": chosen.point.link.T,
            "fit_link_d": chosen.point.link.D,
        }
        w2.score(row, arrays, _FIT, _HELD, _OFFLINE, _HELD_MODELS)
        row["offline_scoring_status"] = "OK" if bool(arrays["valid_reconstruction"]) else "NO_VALID_CANDIDATE"
    else:
        row["offline_scoring_status"] = "NO_VALID_CANDIDATE"
        row["scientific_gate_success"] = False

    # Keep JSON compact
    keep_keys = (
        "scenario_index", "scenario_id", "front_tag", "config_name", "solver",
        "L_schedule", "beta_schedule", "warm_mode", "offline_init_probe",
        "stop_reason", "error", "status", "offline_scoring_status",
        "scientific_gate_success", "wall_seconds", "cpu_seconds",
        "outer_iterations", "selected_iteration", "selected_stage",
        "selected_training_objective", "selected_training_data_objective",
        "material_l2_relative", "target_interior_l2_relative",
        "background_ghost_l2_over_total_truth", "support_iou",
        "holdout_raw_increment_relative_clean",
        "holdout_common_physics_raw_increment_relative_clean",
        "raw_train_increment_relative_clean",
        "raw_train_common_5plus1_nll",
        "gls_refit_nll_start", "gls_refit_nll_end", "stages_summary",
    )
    return {k: row.get(k) for k in keep_keys}


def run_bottleneck_experiments(workers=4):
    case_map = {name: i for i, (name, *_) in enumerate(CASES)}
    configs = [
        ("DBIM_GN_native", {"kind": "dbim", "solver_label": "DBIM-GN", "phases": [], "use_cie": False, "warm_mode": "native"}),
        ("TSOM_L400", {"kind": "split", "solver_label": "TSOM", "space": "svd", "use_cie": False,
                       "phases": ((5, 0.0, 0.001), (8, 0.0, 0.001), (10, 0.0, 0.001))}),
        ("TSOM_L576", {"kind": "split", "solver_label": "TSOM", "space": "svd", "use_cie": False,
                       "phases": ((6, 0.0, 0.001), (10, 0.0, 0.001), (12, 0.0, 0.001))}),
        ("TSOM_L784", {"kind": "split", "solver_label": "TSOM", "space": "svd", "use_cie": False,
                       "phases": ((8, 0.0, 0.001), (12, 0.0, 0.001), (14, 0.0, 0.001))}),
        ("FFT_TSOM_L400", {"kind": "split", "solver_label": "FFT-TSOM", "space": "fourier", "use_cie": False,
                           "phases": ((5, 0.0, 0.001), (8, 0.0, 0.001), (10, 0.0, 0.001))}),
        ("FFT_TSOM_L784", {"kind": "split", "solver_label": "FFT-TSOM", "space": "fourier", "use_cie": False,
                           "phases": ((8, 0.0, 0.001), (12, 0.0, 0.001), (14, 0.0, 0.001))}),
        ("CIE_L400_b08", {"kind": "split", "solver_label": "CIE-adapt", "space": "fourier", "use_cie": True,
                          "phases": ((5, 0.8, 0.001), (8, 0.4, 0.001), (10, 0.2, 0.001))}),
        ("CIE_L784_b08", {"kind": "split", "solver_label": "CIE-adapt", "space": "fourier", "use_cie": True,
                          "phases": ((8, 0.8, 0.001), (12, 0.4, 0.001), (14, 0.2, 0.001))}),
        ("CIE_L400_b30", {"kind": "split", "solver_label": "CIE-adapt", "space": "fourier", "use_cie": True,
                          "phases": ((5, 3.0, 0.001), (8, 1.5, 0.001), (10, 0.8, 0.001))}),
        ("CIE_L784_b30", {"kind": "split", "solver_label": "CIE-adapt", "space": "fourier", "use_cie": True,
                          "phases": ((8, 3.0, 0.001), (12, 1.5, 0.001), (14, 0.8, 0.001))}),
    ]
    # Offline initialization probes on Oracle only to isolate basin/non-convexity vs truncation
    oracle_probes = [
        ("DBIM_GN_warm070", {"kind": "dbim", "solver_label": "DBIM-GN", "phases": [], "use_cie": False, "warm_mode": "warm070"}),
        ("CIE_L400_b08_warm070", {"kind": "split", "solver_label": "CIE-adapt", "space": "fourier", "use_cie": True,
                                  "phases": ((5, 0.8, 0.001), (8, 0.4, 0.001), (10, 0.2, 0.001)), "warm_mode": "warm070"}),
        ("CIE_L784_b08_warm070", {"kind": "split", "solver_label": "CIE-adapt", "space": "fourier", "use_cie": True,
                                  "phases": ((8, 0.8, 0.001), (12, 0.4, 0.001), (14, 0.2, 0.001)), "warm_mode": "warm070"}),
        ("DBIM_GN_halftruth", {"kind": "dbim", "solver_label": "DBIM-GN", "phases": [], "use_cie": False, "warm_mode": "half_truth"}),
        ("CIE_L400_b08_halftruth", {"kind": "split", "solver_label": "CIE-adapt", "space": "fourier", "use_cie": True,
                                    "phases": ((5, 0.8, 0.001), (8, 0.4, 0.001), (10, 0.2, 0.001)), "warm_mode": "half_truth"}),
        ("CIE_L784_b08_halftruth", {"kind": "split", "solver_label": "CIE-adapt", "space": "fourier", "use_cie": True,
                                    "phases": ((8, 0.8, 0.001), (12, 0.4, 0.001), (14, 0.2, 0.001)), "warm_mode": "half_truth"}),
    ]

    jobs = []
    for cname in HARD_CASES:
        idx = case_map[cname]
        for front_tag in ("F2_Fixed_GLS", "F3_Oracle"):
            for cfg_name, cfg in configs:
                jobs.append((idx, cname, front_tag, cfg_name, cfg))
        for cfg_name, cfg in oracle_probes:
            jobs.append((idx, cname, "F3_Oracle", cfg_name, cfg))

    print(f"[A3] Launching {len(jobs)} controlled inversions across {workers} workers...", flush=True)
    started = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_a3_worker) as pool:
        futs = [pool.submit(_run_one_a3_job, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            l2 = r["material_l2_relative"]
            iou = r["support_iou"]
            held = r["holdout_raw_increment_relative_clean"]
            l2_s = f"{l2:.3f}" if l2 is not None else "FAIL"
            iou_s = f"{iou:.3f}" if iou is not None else "FAIL"
            held_s = f"{100*held:5.1f}%" if held is not None else "  FAIL"
            print(
                f"  [{k:2d}/{len(jobs)}] {r['scenario_id']:17s} | {r['front_tag']:12s} | {r['config_name']:22s} | "
                f"L2={l2_s} IoU={iou_s} Held={held_s} pass={r['scientific_gate_success']} ({r['wall_seconds']:.1f}s)",
                flush=True,
            )

    rows.sort(key=lambda r: (HARD_CASES.index(r["scenario_id"]), r["front_tag"], r["config_name"]))
    print(f"[A3] Completed {len(rows)} inversions in {perf_counter() - started:.1f}s.", flush=True)
    return {
        "hard_cases": list(HARD_CASES),
        "wall_limit_seconds": WALL_LIMIT,
        "iteration_limit": ITERATION_LIMIT,
        "total_runs": len(rows),
        "wall_seconds": float(perf_counter() - started),
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = perf_counter()
    with threadpool_limits(limits=1):
        print("=== Task A1: True-Current Subspace Representation Floor ===", flush=True)
        a1 = audit_subspace_floor()
        print("\n=== Task A2: CIE/NIE Spectral Radius vs Operator Norm ===", flush=True)
        a2 = audit_cie_contraction()

    print("\n=== Task A3: Subspace Expansion & Bottleneck Separation ===", flush=True)
    a3 = run_bottleneck_experiments(workers=args.workers)

    payload = {
        "workstream": "WS3 / P1-1: CIE/NIE Contraction & Auxiliary Current Subspace Bottleneck Audit",
        "total_wall_seconds": float(perf_counter() - t0),
        "subspace_floor": a1,
        "cie_contraction_audit": a2,
        "bottleneck_separation": a3,
    }
    out_path = OUT_DIR / "ws3_cie_subspace_audit.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
