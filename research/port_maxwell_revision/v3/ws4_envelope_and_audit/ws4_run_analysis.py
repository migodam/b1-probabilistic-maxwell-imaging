"""Workstream 4 (P1-3): Exact Diagnosis of n=64 Noise Scaling, Remedies, and Operating Envelope.

Outputs ws4_n64_scaling_and_envelope.json into this directory.
Run with:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Gaussian/.venv_nn/bin/python ws4_run_analysis.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment

WS4_DIR = Path(__file__).resolve().parent
ROOT = WS4_DIR.parents[3]
RF_DIR = ROOT / ".artifacts/port_maxwell_20261203/report_revision/rf"
V3_DIR = ROOT / ".artifacts/active_calibration_v3_20261203"
W1_CSV = ROOT / ".artifacts/port_maxwell_20261203/w1_cal_baselines/summary_table.csv"

for p in (str(RF_DIR), str(V3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_rf_reference_planes as rf
from test_reciprocal_solver import (
    general_graph_sign_sync,
    reciprocal_symplectic_frame,
)


def sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def inv(a: np.ndarray) -> np.ndarray:
    return linalg.solve(a, np.eye(len(a), dtype=complex), check_finite=False)


def right_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return linalg.solve(b.T, a.T, check_finite=False).T


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(linalg.norm(a - b) / max(linalg.norm(b), 1e-30))


def sample_sym_noise(n: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    z = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * (sigma / np.sqrt(2.0))
    return np.triu(z) + np.triu(z, 1).T


def make_grid_diagonal_loads(n: int, f_hz: float, r_min: float = 148.0, r_max: float = 650.0) -> list[np.ndarray]:
    """Two-state product-grid diagonal shunts (m x m grid, m = ceil(sqrt(n))).

    Each port p = r * m + c gets (d_r, d_c) so any two distinct ports differ by at least
    the m-level spacing (~sqrt(n) times larger than single-state n-level spacing).
    """
    w = 2.0 * np.pi * f_hz
    m = int(np.ceil(np.sqrt(n)))
    r_levels = np.geomspace(r_min, r_max, m)
    y_levels = 50.0 / (r_levels + 1.7 + 1j * w * 0.50e-9)
    idx = np.arange(n)
    row_id = idx // m
    col_id = idx % m
    # Slight cyclic shift on col_id avoids identical (row, col) symmetries if desired,
    # while keeping exact injective (row_id, col_id) pairs.
    y3a = np.diag(y_levels[row_id])
    y3b = np.diag(y_levels[col_id])
    return [y3a, y3b]


def make_hadamard_like_diagonal_loads(
    n: int, f_hz: float, k_states: int, r_min: float = 148.0, r_max: float = 650.0
) -> list[np.ndarray]:
    """k_states-way product-code diagonal loads using base B = ceil(n^(1/k_states)) levels."""
    w = 2.0 * np.pi * f_hz
    base = int(np.ceil(n ** (1.0 / k_states)))
    while base ** k_states < n:
        base += 1
    r_levels = np.geomspace(r_min, r_max, base)
    y_levels = 50.0 / (r_levels + 1.7 + 1j * w * 0.50e-9)
    idx = np.arange(n)
    out = []
    for s in range(k_states):
        digits = (idx // (base ** s)) % base
        out.append(np.diag(y_levels[digits]))
    return out


def joint_diag_eigenvectors(
    b_list: list[np.ndarray], y_diag_list: list[np.ndarray], n_refine: int = 3
) -> np.ndarray:
    """Closed-form algebraic eigenvector recovery from K_d >= 2 commuting-in-truth B_{3j} = E Y_{3j} E^-1.

    Stage 1: Oblique invariant-subspace clustering on B_{3,0} (m widely separated clusters),
             then diagonalize projected blocks of B_{3,1} (or generic random combination for K_d>=3).
    Stage 2: Vectorized closed-form Sylvester/Jacobi joint-diagonalization updates using ALL K_d states,
             weighted by exact mixing tangent energy sum_j |d_{j,p} - d_{j,q}|^2.
    """
    n = b_list[0].shape[0]
    k_d = len(b_list)
    d_mat = np.array([np.diag(y) for y in y_diag_list])  # (K_d, n)

    if k_d == 1:
        eig, vec = np.linalg.eig(b_list[0])
        rows, cols = linear_sum_assignment(np.abs(d_mat[0][:, None] - eig[None, :]))
        order = cols[np.argsort(rows)]
        return vec[:, order]

    # Stage 1: Group by distinct target levels of state 0
    d0 = d_mat[0]
    # Find unique levels (preserving order)
    uniq_vals = []
    cluster_ports: list[list[int]] = []
    for p in range(n):
        found = -1
        for ci, uv in enumerate(uniq_vals):
            if abs(d0[p] - uv) < 1e-12:
                found = ci
                break
        if found < 0:
            uniq_vals.append(d0[p])
            cluster_ports.append([p])
        else:
            cluster_ports[found].append(p)

    # Eigendecompose B_{3,0} and match eigenvalues to d0 with exact cluster cardinalities
    eig0, vec0 = np.linalg.eig(b_list[0])
    cost0 = np.abs(d0[:, None] - eig0[None, :])
    r0, c0 = linear_sum_assignment(cost0)
    ord0 = c0[np.argsort(r0)]
    vec0 = vec0[:, ord0]

    # Build well-conditioned orthonormal basis Q_r for each cluster's invariant subspace
    q_blocks = []
    block_slices = []
    pos = 0
    for ports in cluster_ports:
        sz = len(ports)
        u_r = vec0[:, ports]
        q_r, _ = np.linalg.qr(u_r)
        q_blocks.append(q_r)
        block_slices.append((pos, pos + sz, ports))
        pos += sz
    q_all = np.hstack(q_blocks)

    # Transform remaining B_{3,1..K_d-1} into Q_all coordinates
    if k_d == 2:
        b_sub_all = np.linalg.solve(q_all, b_list[1] @ q_all)
        d_sub = d_mat[1]
    else:
        # Use a fixed deterministic non-degenerate linear combination of remaining states
        weights = np.array([1.0 / (j + 1.0) * np.exp(1j * 0.73 * j) for j in range(1, k_d)])
        b_comb = sum(w * b for w, b in zip(weights, b_list[1:]))
        b_sub_all = np.linalg.solve(q_all, b_comb @ q_all)
        d_sub = sum(w * d for w, d in zip(weights, d_mat[1:]))

    vec = np.zeros((n, n), dtype=complex)
    for start, end, ports in block_slices:
        if len(ports) == 1:
            vec[:, ports[0]] = q_all[:, start]
        else:
            blk = b_sub_all[start:end, start:end]
            e_b, z_b = np.linalg.eig(blk)
            t_b = d_sub[ports]
            rb, cb = linear_sum_assignment(np.abs(t_b[:, None] - e_b[None, :]))
            ob = cb[np.argsort(rb)]
            v_blk = q_all[:, start:end] @ z_b[:, ob]
            for local_i, port_p in enumerate(ports):
                vec[:, port_p] = v_blk[:, local_i]

    # Normalize columns
    vec = vec / np.maximum(np.linalg.norm(vec, axis=0, keepdims=True), 1e-30)

    # Stage 2: Exact first-order joint diagonalization refinement across ALL K_d states
    # Uses denominator sum_j |d_{j,p} - d_{j,q}|^2 (Appendix F mixing tangent energy).
    # Note: (V^-1 B_j V)_{pq} for V = V0(I + Delta) is M_j + [M_j, Delta] = M_j + (d_{j,p} - d_{j,q}) Delta_{pq}.
    # Wait: (I - Delta) M_j (I + Delta) = M_j + M_j Delta - Delta M_j, so off-diag (p,q) is
    # M_{j,pq} + (d_{j,p} - d_{j,q}) Delta_{pq} = 0 => Delta_{pq} = - sum_j conj(d_{j,p}-d_{j,q}) M_{j,pq} / sum_j |d_{j,p}-d_{j,q}|^2.
    diff_list = [d[:, None] - d[None, :] for d in d_mat]  # each (n, n): (p, q) = d_p - d_q
    denom = sum(np.abs(df) ** 2 for df in diff_list)
    np.fill_diagonal(denom, 1.0)  # avoid 0/0 on diagonal

    for _ in range(n_refine):
        num = np.zeros((n, n), dtype=complex)
        for b_j, df in zip(b_list, diff_list):
            m_j = np.linalg.solve(vec, b_j @ vec)
            num += np.conj(df) * m_j
        delta = -num / denom
        np.fill_diagonal(delta, 0.0)
        # Safeguard step size
        step_norm = float(linalg.norm(delta, 2))
        if step_norm > 0.4:
            delta *= 0.4 / step_norm
        vec = vec @ (np.eye(n, dtype=complex) + delta)
        vec = vec / np.maximum(np.linalg.norm(vec, axis=0, keepdims=True), 1e-30)
        if step_norm < 1e-12:
            break

    return vec


def reciprocal_frame_multi_diag(
    y012: list[np.ndarray],
    y_diags: list[np.ndarray],
    y4: np.ndarray,
    w012: list[np.ndarray],
    w_diags: list[np.ndarray],
    w4: np.ndarray,
    *,
    oracle_pq: tuple[np.ndarray, np.ndarray] | None = None,
    oracle_vec: np.ndarray | None = None,
    oracle_signs: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Reciprocal symplectic frame solver supporting K_d >= 1 diagonal states and exact component ablations."""
    n = w012[0].shape[0]
    ident = np.eye(n, dtype=complex)
    g_est = np.trace(y012[1]) / n

    w0 = sym(w012[0])
    d1 = sym(w012[1]) - w0
    d2 = sym(w012[2]) - w0
    d_diags = [sym(wd) - w0 for wd in w_diags]
    d4 = sym(w4) - w0

    if oracle_pq is not None:
        p_mat, q_mat = oracle_pq
    else:
        v1 = d1 / g_est
        v2 = d2 / (2.0 * g_est)
        p_mat = sym(2.0 * inv(v1) - inv(v2))
        q_mat = sym((inv(v2) - inv(v1)) / g_est)

    b_diags = [p_mat @ right_solve(dd, ident - q_mat @ dd) for dd in d_diags]
    b4 = p_mat @ right_solve(d4, ident - q_mat @ d4)

    if oracle_vec is not None:
        vec = oracle_vec.copy()
    else:
        vec = joint_diag_eigenvectors(b_diags, y_diags, n_refine=3 if len(y_diags) >= 2 else 0)

    g_diag_mat = right_solve(np.linalg.solve(vec, p_mat), vec.T)
    s_base = np.sqrt(-2.0 * np.diag(g_diag_mat))
    v0 = vec @ np.diag(s_base)

    m4 = np.linalg.solve(v0, b4 @ v0)
    if oracle_signs is not None:
        signs = oracle_signs.copy()
        sync_info = {"oracle_signs": True}
    else:
        signs, sync_info = general_graph_sign_sync(m4, y4)

    e_mat = v0 @ np.diag(signs)
    ll = np.linalg.solve(p_mat, e_mat)
    c_n = q_mat @ ll
    b_n = w0 @ e_mat
    a_n = ll + w0 @ c_n
    return np.block([[a_n, b_n], [c_n, e_mat]]), sync_info


def make_pcb_problem(
    n: int, f_hz: float, seed: int, *, r_scalar: float = 220.0, r_min: float = 148.0, r_max: float = 650.0,
    tau_scale: float = 1.0, dut_offset: float = 0.09,
):
    """Build exact PCB reference-plane problem matching run_rf_reference_planes.py, with configurable load span & loss."""
    rng = np.random.default_rng(seed)
    w = 2.0 * np.pi * f_hz
    eye = np.eye(n, dtype=complex)

    g = 50.0 / (r_scalar + 1.7 + 1j * w * 0.40e-9) + 50j * w * 0.020e-12
    d1 = 50.0 / (np.geomspace(r_min, r_max, n) + 1.7 + 1j * w * 0.50e-9)
    y4 = rf.ring(f_hz, n, 0.012)
    y012 = [np.zeros_like(eye), g * eye, 2.0 * g * eye]
    y3_single = np.diag(d1)

    y0, ya, _ = [rf.make_dut(n, rng, offset=x) for x in (0.0, dut_offset, 0.15)]
    upstream = rf.up_fixture(f_hz, n)
    if tau_scale != 1.0:
        # Insert an extra matched attenuator of one-way transmission tau_scale on the VNA side:
        # W -> tau_scale^2 * W, which multiplies top block rows of upstream by tau_scale^2.
        a_u, b_u, c_u, d_u = rf.blocks(upstream)
        upstream = np.block([[tau_scale ** 2 * a_u, tau_scale ** 2 * b_u], [c_u, d_u]])
    feed = rf.background_matrix(f_hz, n)
    off = rf.fixed_off(f_hz, n)
    u = rf.action(feed, y0) + off
    target = rf.action(feed, ya) + off
    true_diff = target - u
    wave0 = rf.action(upstream, u)
    wave1 = rf.action(upstream, target)
    n0 = upstream @ rf.shift(u)

    # Exact oracle P, Q, E_N, V_c from true n0
    a_t, b_t, c_t, e_t = rf.blocks(n0)
    l_t = a_t - wave0 @ c_t
    p_t = sym(e_t @ inv(l_t))
    q_t = sym(c_t @ inv(l_t))
    # Columns of e_t normalized as oracle_vec
    v_t = e_t / np.linalg.norm(e_t, axis=0, keepdims=True)
    # Also compute denominator margin sigma_min(C_N Y + E_N) and T_i = A - W_i C_N
    sv_denom = min(float(linalg.svdvals(c_t @ yk + e_t)[-1]) for yk in (y012 + [y3_single, y4]))
    sv_t = min(float(linalg.svdvals(a_t - rf.action(n0, yk) @ c_t)[-1]) for yk in (y012 + [y3_single, y4]))
    norm_n0 = float(linalg.svdvals(n0)[0])

    return {
        "n": n, "f_hz": f_hz, "seed": seed,
        "y012": y012, "y3_single": y3_single, "y4": y4,
        "n0": n0, "u": u, "target": target, "true_diff": true_diff,
        "wave0": wave0, "wave1": wave1,
        "oracle_pq": (p_t, q_t), "oracle_vec": v_t, "e_true": e_t,
        "sv_denom_min": sv_denom, "sv_T_min": sv_t, "norm_n0": norm_n0,
        "raw_sig_norm": float(linalg.norm(wave1 - wave0)),
        "true_diff_norm": float(linalg.norm(true_diff)),
        "g_abs": float(abs(g)),
        "min_label_gap_single": float(np.min(np.abs(np.diff(np.sort(d1.real))))),
    }


def eval_diff_err(frame: np.ndarray, wave0: np.ndarray, wave1: np.ndarray, true_diff: np.ndarray) -> float:
    dinv = inv(frame)
    est = rf.action(dinv, wave1) - rf.action(dinv, wave0)
    return rel(est, true_diff)


def eval_diff_err_noisy_target(
    frame: np.ndarray, wave0_obs: np.ndarray, wave1_obs: np.ndarray, true_diff: np.ndarray
) -> float:
    dinv = inv(frame)
    est = rf.action(dinv, wave1_obs) - rf.action(dinv, wave0_obs)
    return rel(est, true_diff)


def run_decomposition_sweep() -> dict:
    """Task A.1: Decompose n=4,8,16,32,64 error at 425 MHz PCB into exact mechanisms."""
    ns = [4, 8, 16, 32, 64]
    f_hz = 425e6
    sigma = 1e-4
    n_trials = 15
    rows = []

    for n in ns:
        errs_full = []
        errs_noisy_tgt = []
        errs_oracle_frame_noisy_tgt = []
        errs_only_w012 = []
        errs_only_w3 = []
        errs_only_w4 = []
        errs_p_rel = []
        errs_q_rel = []
        errs_b3_rel = []
        errs_vec_col_rms = []
        sign_flip_count = 0
        min_gap_vals = []
        sv_denoms = []
        sv_ts = []
        raw_norms = []
        true_norms = []

        for tr in range(n_trials):
            seed = 71000 + 100 * n + tr
            prob = make_pcb_problem(n, f_hz, seed)
            rng = np.random.default_rng(seed + 55555)

            n0 = prob["n0"]
            y012, y3, y4 = prob["y012"], prob["y3_single"], prob["y4"]
            w012_c = [rf.action(n0, y) for y in y012]
            w3_c = rf.action(n0, y3)
            w4_c = rf.action(n0, y4)

            n012 = [sample_sym_noise(n, sigma, rng) for _ in range(3)]
            n3 = sample_sym_noise(n, sigma, rng)
            n4 = sample_sym_noise(n, sigma, rng)
            ntgt = sample_sym_noise(n, sigma, rng)

            w012_n = [w + e for w, e in zip(w012_c, n012)]
            w3_n = w3_c + n3
            w4_n = w4_c + n4

            # Exact oracle signs relative to oracle_vec
            p_t, q_t = prob["oracle_pq"]
            v_t = prob["oracle_vec"]
            g_diag_t = right_solve(np.linalg.solve(v_t, p_t), v_t.T)
            s_t = np.sqrt(-2.0 * np.diag(g_diag_t))
            v0_t = v_t @ np.diag(s_t)
            # Determine true signs matching e_true up to global +/-1
            ratios = np.sum(np.conj(v0_t) * prob["e_true"], axis=0) / np.sum(np.abs(v0_t) ** 2, axis=0)
            oracle_signs = np.where(np.real(ratios) >= 0, 1.0, -1.0)
            if oracle_signs[0] < 0:
                oracle_signs = -oracle_signs

            # 1) Full noisy calibration (noiseless target, matching rf_reference_planes.json)
            f_full, info_full = reciprocal_frame_multi_diag(y012, [y3], y4, w012_n, [w3_n], w4_n)
            errs_full.append(eval_diff_err(f_full, prob["wave0"], prob["wave1"], prob["true_diff"]))

            # 1b) Full noisy calibration + noisy target (anchored at noisy W0)
            errs_noisy_tgt.append(
                eval_diff_err_noisy_target(f_full, w012_n[0], prob["wave1"] + ntgt, prob["true_diff"])
            )
            # 1c) Oracle frame + noisy W0 & noisy target (pure measurement floor)
            errs_oracle_frame_noisy_tgt.append(
                eval_diff_err_noisy_target(n0, w012_n[0], prob["wave1"] + ntgt, prob["true_diff"])
            )

            # 2) Noise ONLY in W0, W1, W2 (Step 1 P,Q error + propagated B3 error, noiseless W3, W4)
            # Sub-case 2a: noiseless W3, W4 -> still perturbs B3 via P, Q!
            # Better: true ablation:
            #   (i) Step-1 only (noisy W0,1,2 -> noisy P,Q, oracle eigenvectors V_c, oracle signs)
            f_pq_only, _ = reciprocal_frame_multi_diag(
                y012, [y3], y4, w012_n, [w3_c], w4_c, oracle_vec=v_t, oracle_signs=oracle_signs
            )
            errs_only_w012.append(eval_diff_err(f_pq_only, prob["wave0"], prob["wave1"], prob["true_diff"]))

            #   (ii) Step-2 eigenvector crowding ONLY (oracle P, Q, noisy W3 -> noisy B3 -> noisy V_c, true signs)
            f_vec_only, _ = reciprocal_frame_multi_diag(
                y012, [y3], y4, w012_c, [w3_n], w4_c, oracle_pq=(p_t, q_t)
            )
            errs_only_w3.append(eval_diff_err(f_vec_only, prob["wave0"], prob["wave1"], prob["true_diff"]))

            #   (iii) Step-4 Ring sign sync ONLY (oracle P, Q, oracle V_c, noisy W4)
            f_ring_only, _ = reciprocal_frame_multi_diag(
                y012, [y3], y4, w012_c, [w3_c], w4_n, oracle_pq=(p_t, q_t), oracle_vec=v_t
            )
            e_r = eval_diff_err(f_ring_only, prob["wave0"], prob["wave1"], prob["true_diff"])
            errs_only_w4.append(e_r)
            if e_r > 1e-6:
                sign_flip_count += 1

            # Internal diagnostics: rel error of P, Q, B3, and eigenvector column misalignment
            g_est = np.trace(y012[1]) / n
            d1_n, d2_n, d3_n = w012_n[1] - w012_n[0], w012_n[2] - w012_n[0], w3_n - w012_n[0]
            p_n = sym(2.0 * inv(d1_n / g_est) - inv(d2_n / (2.0 * g_est)))
            q_n = sym((inv(d2_n / (2.0 * g_est)) - inv(d1_n / g_est)) / g_est)
            b3_n = p_n @ right_solve(d3_n, np.eye(n) - q_n @ d3_n)
            b3_t = prob["e_true"] @ y3 @ inv(prob["e_true"])
            errs_p_rel.append(rel(p_n, p_t))
            errs_q_rel.append(rel(q_n, q_t))
            errs_b3_rel.append(rel(b3_n, b3_t))

            # Eigenvector column error (phase-aligned)
            vec_n = joint_diag_eigenvectors([b3_n], [y3], n_refine=0)
            vec_n = vec_n / np.linalg.norm(vec_n, axis=0, keepdims=True)
            overlaps = np.sum(np.conj(v_t) * vec_n, axis=0)
            phases = overlaps / np.maximum(np.abs(overlaps), 1e-30)
            col_errs = np.linalg.norm(vec_n * np.conj(phases)[None, :] - v_t, axis=0)
            errs_vec_col_rms.append(float(np.sqrt(np.mean(col_errs ** 2))))

            min_gap_vals.append(prob["min_label_gap_single"])
            sv_denoms.append(prob["sv_denom_min"])
            sv_ts.append(prob["sv_T_min"])
            raw_norms.append(prob["raw_sig_norm"])
            true_norms.append(prob["true_diff_norm"])

        rows.append({
            "n": n,
            "min_label_gap": float(np.median(min_gap_vals)),
            "sv_denom_min": float(np.median(sv_denoms)),
            "sv_T_min": float(np.median(sv_ts)),
            "raw_sig_norm": float(np.median(raw_norms)),
            "true_diff_norm": float(np.median(true_norms)),
            "med_full_dU_pct": float(100.0 * np.median(errs_full)),
            "p90_full_dU_pct": float(100.0 * np.percentile(errs_full, 90)),
            "med_full_noisy_tgt_dU_pct": float(100.0 * np.median(errs_noisy_tgt)),
            "med_oracle_frame_noisy_tgt_dU_pct": float(100.0 * np.median(errs_oracle_frame_noisy_tgt)),
            "med_step1_PQ_only_dU_pct": float(100.0 * np.median(errs_only_w012)),
            "med_step2_B3_eig_only_dU_pct": float(100.0 * np.median(errs_only_w3)),
            "med_step4_ring_only_dU_pct": float(100.0 * np.median(errs_only_w4)),
            "step4_sign_flips": sign_flip_count,
            "med_P_rel_pct": float(100.0 * np.median(errs_p_rel)),
            "med_Q_rel_pct": float(100.0 * np.median(errs_q_rel)),
            "med_B3_rel_pct": float(100.0 * np.median(errs_b3_rel)),
            "med_vec_col_rms_pct": float(100.0 * np.median(errs_vec_col_rms)),
        })

    return {"frequency_hz": f_hz, "sigma_state": sigma, "n_trials": n_trials, "rows": rows}


def run_remedies_sweep() -> dict:
    """Compare baseline 5+1 vs 6+1 (2 staggered grid diagonal states), wider resistor span,
    and unequal per-state integration time allocation under BOTH fixed per-state noise and EQUAL total budget!"""
    ns = [4, 8, 16, 32, 64]
    f_hz = 425e6
    sigma_ref = 1e-4  # reference per-state noise for 6 equal states -> total budget corresponds to T_tot = 6
    n_trials = 15

    # Equal total budget: sum_k t_k = T_tot = 6.0 (so for 6 equal states, t_k = 1.0 => sigma_k = sigma_ref).
    # For K states with weights w_k (sum w_k = 1), t_k = T_tot * w_k => sigma_k = sigma_ref / sqrt(T_tot * w_k).
    t_tot = 6.0

    configs = [
        # (name, k_diag, r_scalar, r_min, r_max, weights_mode)
        ("5+1_baseline_eq", 1, 220.0, 148.0, 650.0, "equal"),
        ("5+1_opt_time", 1, 220.0, 148.0, 650.0, "opt_5p1"),
        ("6+1_grid_sameR_eq", 2, 220.0, 148.0, 650.0, "equal"),
        ("6+1_grid_sameR_opt", 2, 220.0, 148.0, 650.0, "opt_6p1"),
        ("5+1_wideR_eq", 1, 50.0, 25.0, 350.0, "equal"),
        ("6+1_grid_wideR_eq", 2, 50.0, 25.0, 350.0, "equal"),
        ("6+1_grid_wideR_opt", 2, 50.0, 25.0, 350.0, "opt_6p1"),
        ("7+1_cube_wideR_eq", 3, 50.0, 25.0, 350.0, "equal"),
    ]

    def get_weights(mode: str, k_diag: int) -> list[float]:
        # States order: [W0, W1, W2, W3_0..W3_{k-1}, W4, Wt] -> total K = 4 + k_diag + 1 = 5 + k_diag
        k_tot = 5 + k_diag
        if mode == "equal":
            return [1.0 / k_tot] * k_tot
        if mode == "opt_5p1":
            # Heavy weight on W0, W1, W2 (because P,Q invert Delta_1, Delta_2 with 1/g amplification)
            # and W3 (eigenvector crowding), minimal weight on W4 (discrete sign sync only!), moderate on Wt
            # [W0, W1, W2, W3, W4, Wt]
            raw = np.array([1.8, 1.4, 1.4, 2.6, 0.25, 0.55])
            return (raw / np.sum(raw)).tolist()
        if mode == "opt_6p1":
            # [W0, W1, W2, W3a, W3b, W4, Wt]
            raw = np.array([2.2, 1.6, 1.6, 1.0, 1.0, 0.20, 0.40])
            return (raw / np.sum(raw)).tolist()
        raise ValueError(mode)

    results = {}
    for cfg_name, k_diag, r_sc, r_min, r_max, w_mode in configs:
        weights = get_weights(w_mode, k_diag)
        sigmas_eq_budget = [sigma_ref / np.sqrt(t_tot * w) for w in weights]
        cfg_rows = []
        for n in ns:
            errs_fixed_sigma_clean_tgt = []
            errs_eq_budget_noisy_tgt = []
            errs_noiseless = []
            for tr in range(n_trials):
                seed = 71000 + 100 * n + tr
                prob = make_pcb_problem(n, f_hz, seed, r_scalar=r_sc, r_min=r_min, r_max=r_max)
                rng = np.random.default_rng(seed + 88888)
                n0 = prob["n0"]
                y012, y4 = prob["y012"], prob["y4"]
                if k_diag == 1:
                    y_diags = [prob["y3_single"]]
                elif k_diag == 2:
                    y_diags = make_grid_diagonal_loads(n, f_hz, r_min=r_min, r_max=r_max)
                else:
                    y_diags = make_hadamard_like_diagonal_loads(n, f_hz, k_diag, r_min=r_min, r_max=r_max)

                w012_c = [rf.action(n0, y) for y in y012]
                w_diags_c = [rf.action(n0, y) for y in y_diags]
                w4_c = rf.action(n0, y4)

                # Noiseless check on first trial
                if tr == 0:
                    f0, _ = reciprocal_frame_multi_diag(y012, y_diags, y4, w012_c, w_diags_c, w4_c)
                    errs_noiseless.append(eval_diff_err(f0, prob["wave0"], prob["wave1"], prob["true_diff"]))

                # Draw unit-variance complex symmetric noise realizations (shared across sigma scalings)
                u_noise = [sample_sym_noise(n, 1.0, rng) for _ in range(len(weights))]

                # Mode 1: Fixed per-state sigma = 1e-4, noiseless target (direct comparison to rf_reference_planes.json)
                f_fix, _ = reciprocal_frame_multi_diag(
                    y012, y_diags, y4,
                    [w + sigma_ref * u_noise[i] for i, w in enumerate(w012_c)],
                    [w + sigma_ref * u_noise[3 + i] for i, w in enumerate(w_diags_c)],
                    w4_c + sigma_ref * u_noise[3 + k_diag],
                )
                errs_fixed_sigma_clean_tgt.append(
                    eval_diff_err(f_fix, prob["wave0"], prob["wave1"], prob["true_diff"])
                )

                # Mode 2: Equal total budget (sum t_k = 6) INCLUDING noisy target W_t and noisy anchor W_0!
                w012_eq = [w + sigmas_eq_budget[i] * u_noise[i] for i, w in enumerate(w012_c)]
                w_diags_eq = [w + sigmas_eq_budget[3 + i] * u_noise[3 + i] for i, w in enumerate(w_diags_c)]
                w4_eq = w4_c + sigmas_eq_budget[3 + k_diag] * u_noise[3 + k_diag]
                wt_eq = prob["wave1"] + sigmas_eq_budget[4 + k_diag] * u_noise[4 + k_diag]
                f_eq, _ = reciprocal_frame_multi_diag(y012, y_diags, y4, w012_eq, w_diags_eq, w4_eq)
                errs_eq_budget_noisy_tgt.append(
                    eval_diff_err_noisy_target(f_eq, w012_eq[0], wt_eq, prob["true_diff"])
                )

            cfg_rows.append({
                "n": n,
                "noiseless_dU_err": float(errs_noiseless[0]),
                "fixed_sigma_med_pct": float(100.0 * np.median(errs_fixed_sigma_clean_tgt)),
                "fixed_sigma_p90_pct": float(100.0 * np.percentile(errs_fixed_sigma_clean_tgt, 90)),
                "eq_budget_med_pct": float(100.0 * np.median(errs_eq_budget_noisy_tgt)),
                "eq_budget_p90_pct": float(100.0 * np.percentile(errs_eq_budget_noisy_tgt, 90)),
            })
        results[cfg_name] = {
            "k_diag": k_diag,
            "k_total_states": 5 + k_diag,
            "r_scalar_ohm": r_sc,
            "r_diag_range_ohm": [r_min, r_max],
            "time_weights": weights,
            "rows": cfg_rows,
        }
    return results


def run_loss_and_envelope_sweep() -> dict:
    """Sweep upstream link transmission tau, VNA noise floor sigma, and target differential strength."""
    f_hz = 425e6
    n_trials = 12

    # 1. Upstream link loss tau sweep at n=16 (5+1 baseline vs 6+1 grid wideR)
    tau_rows = []
    for tau in (0.95, 0.80, 0.65, 0.50, 0.35, 0.25):
        e_base, e_grid, sv_den, sv_t = [], [], [], []
        for tr in range(n_trials):
            seed = 81000 + int(tau * 1000) + tr
            p_b = make_pcb_problem(16, f_hz, seed, r_scalar=220.0, r_min=148.0, r_max=650.0, tau_scale=tau)
            p_g = make_pcb_problem(16, f_hz, seed, r_scalar=50.0, r_min=25.0, r_max=350.0, tau_scale=tau)
            rng = np.random.default_rng(seed + 12345)
            sig = 1e-4
            # Baseline 5+1
            w012 = [rf.action(p_b["n0"], y) + sample_sym_noise(16, sig, rng) for y in p_b["y012"]]
            w3 = rf.action(p_b["n0"], p_b["y3_single"]) + sample_sym_noise(16, sig, rng)
            w4 = rf.action(p_b["n0"], p_b["y4"]) + sample_sym_noise(16, sig, rng)
            fb, _ = reciprocal_frame_multi_diag(p_b["y012"], [p_b["y3_single"]], p_b["y4"], w012, [w3], w4)
            e_base.append(eval_diff_err(fb, p_b["wave0"], p_b["wave1"], p_b["true_diff"]))
            sv_den.append(p_b["sv_denom_min"])
            sv_t.append(p_b["sv_T_min"])
            # 6+1 grid wideR
            yd = make_grid_diagonal_loads(16, f_hz, r_min=25.0, r_max=350.0)
            rng2 = np.random.default_rng(seed + 12345)
            w012g = [rf.action(p_g["n0"], y) + sample_sym_noise(16, sig, rng2) for y in p_g["y012"]]
            wdg = [rf.action(p_g["n0"], y) + sample_sym_noise(16, sig, rng2) for y in yd]
            w4g = rf.action(p_g["n0"], p_g["y4"]) + sample_sym_noise(16, sig, rng2)
            fg, _ = reciprocal_frame_multi_diag(p_g["y012"], yd, p_g["y4"], w012g, wdg, w4g)
            e_grid.append(eval_diff_err(fg, p_g["wave0"], p_g["wave1"], p_g["true_diff"]))

        tau_rows.append({
            "tau_scale": tau,
            "insertion_loss_db": float(-20.0 * np.log10(tau)),
            "med_5p1_base_pct": float(100.0 * np.median(e_base)),
            "med_6p1_grid_wide_pct": float(100.0 * np.median(e_grid)),
            "sv_denom_min": float(np.median(sv_den)),
            "sv_T_min": float(np.median(sv_t)),
            "theory_inv_tau2_ratio": float((0.95 / tau) ** 2),
        })

    # 2. 2D Operating Envelope Grid: Port count n x VNA noise floor sigma_state (dB)
    # Compare 5+1 baseline vs 6+1 grid wideR (equal budget)
    env_ns = [4, 8, 16, 32, 64]
    env_snrs_db = [60, 70, 80, 90, 100]  # sigma_ref = 10^(-SNR/20): 1e-3, 3.16e-4, 1e-4, 3.16e-5, 1e-5
    grid_base = []
    grid_remedy = []
    for n in env_ns:
        row_b, row_r = [], []
        for snr_db in env_snrs_db:
            sig_ref = 10.0 ** (-snr_db / 20.0)
            eb, er = [], []
            # Equal budget T_tot = 6
            w_opt = np.array([2.2, 1.6, 1.6, 1.0, 1.0, 0.20, 0.40])
            w_opt = w_opt / np.sum(w_opt)
            sigs_opt = [sig_ref / np.sqrt(6.0 * w) for w in w_opt]
            for tr in range(10):
                seed = 91000 + 100 * n + snr_db + tr
                p_b = make_pcb_problem(n, f_hz, seed, r_scalar=220.0, r_min=148.0, r_max=650.0)
                p_g = make_pcb_problem(n, f_hz, seed, r_scalar=50.0, r_min=25.0, r_max=350.0)
                rng = np.random.default_rng(seed + 44444)
                u_n = [sample_sym_noise(n, 1.0, rng) for _ in range(7)]

                # 5+1 baseline (equal budget, noisy target)
                w012 = [rf.action(p_b["n0"], y) + sig_ref * u_n[i] for i, y in enumerate(p_b["y012"])]
                w3 = rf.action(p_b["n0"], p_b["y3_single"]) + sig_ref * u_n[3]
                w4 = rf.action(p_b["n0"], p_b["y4"]) + sig_ref * u_n[4]
                wt = p_b["wave1"] + sig_ref * u_n[5]
                fb, _ = reciprocal_frame_multi_diag(p_b["y012"], [p_b["y3_single"]], p_b["y4"], w012, [w3], w4)
                eb.append(eval_diff_err_noisy_target(fb, w012[0], wt, p_b["true_diff"]))

                # 6+1 grid wideR opt-time (equal budget, noisy target)
                yd = make_grid_diagonal_loads(n, f_hz, r_min=25.0, r_max=350.0)
                w012g = [rf.action(p_g["n0"], y) + sigs_opt[i] * u_n[i] for i, y in enumerate(p_g["y012"])]
                wdg = [rf.action(p_g["n0"], y) + sigs_opt[3 + i] * u_n[3 + i] for i, y in enumerate(yd)]
                w4g = rf.action(p_g["n0"], p_g["y4"]) + sigs_opt[5] * u_n[5]
                wtg = p_g["wave1"] + sigs_opt[6] * u_n[6]
                fg, _ = reciprocal_frame_multi_diag(p_g["y012"], yd, p_g["y4"], w012g, wdg, w4g)
                er.append(eval_diff_err_noisy_target(fg, w012g[0], wtg, p_g["true_diff"]))

            row_b.append(float(100.0 * np.median(eb)))
            row_r.append(float(100.0 * np.median(er)))
        grid_base.append(row_b)
        grid_remedy.append(row_r)

    # 3. Target differential signal strength sweep at n=16 (425 MHz PCB, sigma=1e-4, equal budget)
    target_strength_rows = []
    for alpha in (0.02, 0.05, 0.10, 0.25, 0.50, 1.00):
        eb, er, e_ora, sig_norms = [], [], [], []
        for tr in range(12):
            seed = 95000 + int(alpha * 1000) + tr
            rng_d = np.random.default_rng(seed)
            p_b = make_pcb_problem(16, f_hz, seed, r_scalar=220.0, r_min=148.0, r_max=650.0)
            p_g = make_pcb_problem(16, f_hz, seed, r_scalar=50.0, r_min=25.0, r_max=350.0)
            # Scale differential target perturbation smoothly: target = u + alpha * (target_0 - u)
            du_scaled = alpha * p_b["true_diff"]
            upstream = rf.up_fixture(f_hz, 16)
            w1_scaled = rf.action(upstream, p_b["u"] + du_scaled)
            sig_norms.append(float(linalg.norm(w1_scaled - p_b["wave0"])))
            rng = np.random.default_rng(seed + 77777)
            sig_ref = 1e-4
            u_n = [sample_sym_noise(16, 1.0, rng) for _ in range(7)]

            # Oracle frame + noisy W0, Wt
            e_ora.append(eval_diff_err_noisy_target(p_b["n0"], p_b["wave0"] + sig_ref * u_n[0], w1_scaled + sig_ref * u_n[5], du_scaled))

            # 5+1 baseline eq budget
            w012 = [rf.action(p_b["n0"], y) + sig_ref * u_n[i] for i, y in enumerate(p_b["y012"])]
            w3 = rf.action(p_b["n0"], p_b["y3_single"]) + sig_ref * u_n[3]
            w4 = rf.action(p_b["n0"], p_b["y4"]) + sig_ref * u_n[4]
            wt = w1_scaled + sig_ref * u_n[5]
            fb, _ = reciprocal_frame_multi_diag(p_b["y012"], [p_b["y3_single"]], p_b["y4"], w012, [w3], w4)
            eb.append(eval_diff_err_noisy_target(fb, w012[0], wt, du_scaled))

            # 6+1 grid wideR opt eq budget
            w_opt = np.array([2.2, 1.6, 1.6, 1.0, 1.0, 0.20, 0.40])
            sigs_opt = [sig_ref / np.sqrt(6.0 * w / np.sum(w_opt)) for w in w_opt]
            yd = make_grid_diagonal_loads(16, f_hz, r_min=25.0, r_max=350.0)
            w012g = [rf.action(p_g["n0"], y) + sigs_opt[i] * u_n[i] for i, y in enumerate(p_g["y012"])]
            wdg = [rf.action(p_g["n0"], y) + sigs_opt[3 + i] * u_n[3 + i] for i, y in enumerate(yd)]
            w4g = rf.action(p_g["n0"], p_g["y4"]) + sigs_opt[5] * u_n[5]
            wtg = w1_scaled + sigs_opt[6] * u_n[6]
            fg, _ = reciprocal_frame_multi_diag(p_g["y012"], yd, p_g["y4"], w012g, wdg, w4g)
            er.append(eval_diff_err_noisy_target(fg, w012g[0], wtg, du_scaled))

        target_strength_rows.append({
            "alpha": alpha,
            "med_raw_sig_norm": float(np.median(sig_norms)),
            "med_oracle_dU_pct": float(100.0 * np.median(e_ora)),
            "med_5p1_base_dU_pct": float(100.0 * np.median(eb)),
            "med_6p1_grid_wide_dU_pct": float(100.0 * np.median(er)),
        })

    # 4. Pre-characterization load tolerance sweep at n=16 and n=64 (noiseless + sigma=1e-4)
    tol_rows = []
    for n in (16, 64):
        for tol_pct in (0.0, 0.1, 0.2, 0.5, 1.0, 2.0):
            eb_c, er_c, eb_n, er_n = [], [], [], []
            for tr in range(10):
                seed = 97000 + 100 * n + int(tol_pct * 100) + tr
                p_b = make_pcb_problem(n, f_hz, seed, r_scalar=220.0, r_min=148.0, r_max=650.0)
                p_g = make_pcb_problem(n, f_hz, seed, r_scalar=50.0, r_min=25.0, r_max=350.0)
                rng = np.random.default_rng(seed + 33333)
                tol = tol_pct / 100.0

                def perturb_load(y_mat):
                    if tol == 0.0:
                        return y_mat
                    # Independent per-entry reciprocal multiplicative perturbation on nonzero entries
                    mask = (np.abs(y_mat) > 1e-12)
                    p = rng.normal(0.0, tol, size=y_mat.shape) + 1j * rng.normal(0.0, tol * 0.3, size=y_mat.shape)
                    p = sym(p)
                    return np.where(mask, y_mat * (1.0 + p), 0.0)

                # Perturbed TRUE physical loads vs NOMINAL declared loads
                # Keep Y1, Y2 proportional scalar perturbation + per-port mismatch?
                # Realistic pre-char error: independent resistor/parasitic error on each state.
                # Note: structured solver assumes Y1=gI, Y2=2gI; per-port tolerance breaks proportionality!
                y012_true_b = [p_b["y012"][0], perturb_load(p_b["y012"][1]), perturb_load(p_b["y012"][2])]
                y3_true_b = perturb_load(p_b["y3_single"])
                y4_true_b = perturb_load(p_b["y4"])
                w012_cb = [rf.action(p_b["n0"], y) for y in y012_true_b]
                w3_cb = rf.action(p_b["n0"], y3_true_b)
                w4_cb = rf.action(p_b["n0"], y4_true_b)

                fb_c, _ = reciprocal_frame_multi_diag(p_b["y012"], [p_b["y3_single"]], p_b["y4"], w012_cb, [w3_cb], w4_cb)
                eb_c.append(eval_diff_err(fb_c, p_b["wave0"], p_b["wave1"], p_b["true_diff"]))

                sig = 1e-4
                w012_nb = [w + sample_sym_noise(n, sig, rng) for w in w012_cb]
                w3_nb = w3_cb + sample_sym_noise(n, sig, rng)
                w4_nb = w4_cb + sample_sym_noise(n, sig, rng)
                fb_n, _ = reciprocal_frame_multi_diag(p_b["y012"], [p_b["y3_single"]], p_b["y4"], w012_nb, [w3_nb], w4_nb)
                eb_n.append(eval_diff_err(fb_n, p_b["wave0"], p_b["wave1"], p_b["true_diff"]))

                # 6+1 grid wideR
                yd_nom = make_grid_diagonal_loads(n, f_hz, r_min=25.0, r_max=350.0)
                y012_true_g = [p_g["y012"][0], perturb_load(p_g["y012"][1]), perturb_load(p_g["y012"][2])]
                yd_true_g = [perturb_load(y) for y in yd_nom]
                y4_true_g = perturb_load(p_g["y4"])
                w012_cg = [rf.action(p_g["n0"], y) for y in y012_true_g]
                wd_cg = [rf.action(p_g["n0"], y) for y in yd_true_g]
                w4_cg = rf.action(p_g["n0"], y4_true_g)

                fg_c, _ = reciprocal_frame_multi_diag(p_g["y012"], yd_nom, p_g["y4"], w012_cg, wd_cg, w4_cg)
                er_c.append(eval_diff_err(fg_c, p_g["wave0"], p_g["wave1"], p_g["true_diff"]))

                w012_ng = [w + sample_sym_noise(n, sig, rng) for w in w012_cg]
                wd_ng = [w + sample_sym_noise(n, sig, rng) for w in wd_cg]
                w4_ng = w4_cg + sample_sym_noise(n, sig, rng)
                fg_n, _ = reciprocal_frame_multi_diag(p_g["y012"], yd_nom, p_g["y4"], w012_ng, wd_ng, w4_ng)
                er_n.append(eval_diff_err(fg_n, p_g["wave0"], p_g["wave1"], p_g["true_diff"]))

            tol_rows.append({
                "n": n, "tol_pct": tol_pct,
                "med_5p1_noiseless_pct": float(100.0 * np.median(eb_c)),
                "med_6p1_noiseless_pct": float(100.0 * np.median(er_c)),
                "med_5p1_noisy_pct": float(100.0 * np.median(eb_n)),
                "med_6p1_noisy_pct": float(100.0 * np.median(er_n)),
            })

    # 5. Diagnose 6 GHz PCB resonance sign-flip failure explicitly
    freq_6g_diag = []
    for n in (4, 16, 32, 64):
        flips_base, flips_grid = 0, 0
        e_base, e_oracle_sign, cut_val = [], [], []
        for tr in range(10):
            seed = 99000 + 100 * n + tr
            prob = make_pcb_problem(n, 6e9, seed)
            rng = np.random.default_rng(seed + 11111)
            n0 = prob["n0"]
            y012, y3, y4 = prob["y012"], prob["y3_single"], prob["y4"]
            cut_val.append(rf.exact_cut(y4))
            w012_n = [rf.action(n0, y) + sample_sym_noise(n, 1e-4, rng) for y in y012]
            w3_n = rf.action(n0, y3) + sample_sym_noise(n, 1e-4, rng)
            w4_n = rf.action(n0, y4) + sample_sym_noise(n, 1e-4, rng)
            fb, _ = reciprocal_frame_multi_diag(y012, [y3], y4, w012_n, [w3_n], w4_n)
            # Oracle signs check
            p_t, q_t = prob["oracle_pq"]
            v_t = prob["oracle_vec"]
            g_diag_t = right_solve(np.linalg.solve(v_t, p_t), v_t.T)
            v0_t = v_t @ np.diag(np.sqrt(-2.0 * np.diag(g_diag_t)))
            ratios = np.sum(np.conj(v0_t) * prob["e_true"], axis=0) / np.sum(np.abs(v0_t) ** 2, axis=0)
            osigns = np.where(np.real(ratios) >= 0, 1.0, -1.0)
            if osigns[0] < 0:
                osigns = -osigns
            # Compare against sign sync with true eigenvectors vs noisy eigenvectors
            f_os, _ = reciprocal_frame_multi_diag(y012, [y3], y4, w012_n, [w3_n], w4_n, oracle_signs=osigns)
            eb_v = eval_diff_err(fb, prob["wave0"], prob["wave1"], prob["true_diff"])
            eos_v = eval_diff_err(f_os, prob["wave0"], prob["wave1"], prob["true_diff"])
            e_base.append(eb_v)
            e_oracle_sign.append(eos_v)
            if eb_v > 0.80 and eos_v < 0.80:
                flips_base += 1

            # Check 6+1 grid wideR at 6 GHz PCB (same 12 mm ring!)
            p_g = make_pcb_problem(n, 6e9, seed, r_scalar=50.0, r_min=25.0, r_max=350.0)
            yd = make_grid_diagonal_loads(n, 6e9, r_min=25.0, r_max=350.0)
            rng2 = np.random.default_rng(seed + 11111)
            w012g = [rf.action(p_g["n0"], y) + sample_sym_noise(n, 1e-4, rng2) for y in p_g["y012"]]
            wdg = [rf.action(p_g["n0"], y) + sample_sym_noise(n, 1e-4, rng2) for y in yd]
            w4g = rf.action(p_g["n0"], p_g["y4"]) + sample_sym_noise(n, 1e-4, rng2)
            fg, _ = reciprocal_frame_multi_diag(p_g["y012"], yd, p_g["y4"], w012g, wdg, w4g)
            if eval_diff_err(fg, p_g["wave0"], p_g["wave1"], p_g["true_diff"]) > 0.80:
                flips_grid += 1

        freq_6g_diag.append({
            "n": n,
            "ring_cut_abs_y2": float(np.median(cut_val)),
            "med_5p1_base_6GHz_pct": float(100.0 * np.median(e_base)),
            "med_5p1_oracle_signs_6GHz_pct": float(100.0 * np.median(e_oracle_sign)),
            "sign_flip_failures_5p1_of_10": flips_base,
            "sign_flip_failures_6p1_grid_wide_of_10": flips_grid,
        })

    return {
        "tau_sweep_n16": tau_rows,
        "envelope_grid": {
            "ns": env_ns,
            "snrs_db": env_snrs_db,
            "med_dU_pct_5p1_baseline_eq_budget": grid_base,
            "med_dU_pct_6p1_grid_wideR_opt_eq_budget": grid_remedy,
        },
        "target_strength_sweep_n16": target_strength_rows,
        "tolerance_sweep": tol_rows,
        "freq_6GHz_pcb_diagnostic": freq_6g_diag,
    }


def summarize_archived_evidence() -> dict:
    """Pull key operating-envelope anchor points from archived rf_reference_planes.json, W1, and V3."""
    rf_rows = json.load(open(RF_DIR / "rf_reference_planes.json"))
    v3_data = json.load(open(V3_DIR / "v3_reciprocal_solver_results.json"))

    # RF PCB 6 GHz sign-flip diagnostic
    rf_6g_pcb = [r for r in rf_rows if r["mode"] == "pcb" and r["frequency_hz"] == 6e9]
    rf_425m_pcb = [r for r in rf_rows if r["mode"] == "pcb" and r["frequency_hz"] == 425e6]

    # W1 summary: 5Plus1_DiffAdmittance across n=4,8,16,32, tol=0..2%, snr=30,40,50 dB, panel=ideal vs pad50_via20
    w1_slices = []
    with open(W1_CSV) as f:
        for r in csv.DictReader(f):
            if r["method"] in ("5Plus1_DiffAdmittance", "4Plus1_PureResistive", "PerPort_Refresh") and r["drift_pct"] == "1":
                if r["panel"] in ("ideal", "pad50_via20") and r["snr_db"] in ("40", "50"):
                    w1_slices.append({
                        "n": int(r["n"]),
                        "panel": r["panel"],
                        "tol_pct": float(r["tol_pct"]),
                        "snr_db": int(r["snr_db"]),
                        "method": r["method"],
                        "HeldoutDUT_RelErr_W_p50_pct": float(r["HeldoutDUT_RelErr_W_p50"]) * 100.0 if r["HeldoutDUT_RelErr_W_p50"] else None,
                        "RelErr_dU_p50_pct": float(r["RelErr_dU_p50"]) * 100.0 if r["RelErr_dU_p50"] else None,
                    })

    return {
        "rf_pcb_425MHz_by_n": {
            str(n): float(100.0 * np.median([r["noise_calibrated_delta_error"] for r in rf_425m_pcb if r["n"] == n]))
            for n in (2, 4, 16, 32, 64)
        },
        "rf_pcb_6GHz_by_n": {
            str(n): float(100.0 * np.median([r["noise_calibrated_delta_error"] for r in rf_6g_pcb if r["n"] == n]))
            for n in (2, 4, 16, 32, 64)
        },
        "v3_scaling_ring_b1": v3_data["scaling_ring_b1"],
        "v3_stress_n16_b1": v3_data["stress_n16_b1"],
        "w1_key_slices_count": len(w1_slices),
        "w1_key_slices": w1_slices,
    }


def main():
    t0 = perf_counter()
    print("[WS4] Running Step 1: n=4..64 error decomposition...", flush=True)
    decomp = run_decomposition_sweep()
    print("  Decomposition summary (425 MHz PCB, sigma=1e-4):")
    for r in decomp["rows"]:
        print(
            f"    n={r['n']:2d}: full={r['med_full_dU_pct']:6.2f}% | "
            f"step1(P,Q)={r['med_step1_PQ_only_dU_pct']:5.2f}% | "
            f"step2(B3 eig)={r['med_step2_B3_eig_only_dU_pct']:6.2f}% | "
            f"step4(Ring)={r['med_step4_ring_only_dU_pct']:4.2f}% (flips={r['step4_sign_flips']}) | "
            f"oracle_tgt={r['med_oracle_frame_noisy_tgt_dU_pct']:4.2f}% | "
            f"vec_rms={r['med_vec_col_rms_pct']:5.2f}% | gap={r['min_label_gap']:.4f}"
        )

    print("\n[WS4] Running Step 2: Remedies sweep (5+1 vs 6+1 grid, wideR, unequal time)...", flush=True)
    remedies = run_remedies_sweep()
    for name, d in remedies.items():
        s = ", ".join(f"n={r['n']}:{r['fixed_sigma_med_pct']:.2f}%({r['eq_budget_med_pct']:.2f}%)" for r in d["rows"])
        print(f"    {name:22s}: {s}")

    print("\n[WS4] Running Step 3: Upstream loss tau sweep & 2D Operating Envelope grid...", flush=True)
    env = run_loss_and_envelope_sweep()
    for r in env["tau_sweep_n16"]:
        print(
            f"    tau={r['tau_scale']:.2f} ({r['insertion_loss_db']:5.2f} dB): "
            f"5+1={r['med_5p1_base_pct']:6.2f}%, 6+1_grid_wide={r['med_6p1_grid_wide_pct']:5.2f}%, "
            f"sv_T={r['sv_T_min']:.4f}, theory_ratio={r['theory_inv_tau2_ratio']:.2f}x"
        )

    print("\n  Target strength sweep (n=16, 425 MHz, eq budget):")
    for r in env["target_strength_sweep_n16"]:
        print(
            f"    alpha={r['alpha']:.2f} (|dW|={r['med_raw_sig_norm']:.4f}): "
            f"oracle={r['med_oracle_dU_pct']:5.2f}%, 5+1={r['med_5p1_base_dU_pct']:6.2f}%, "
            f"6+1_grid_wide={r['med_6p1_grid_wide_dU_pct']:5.2f}%"
        )
    print("\n  Tolerance sweep (425 MHz, sigma=1e-4):")
    for r in env["tolerance_sweep"]:
        print(
            f"    n={r['n']:2d}, tol={r['tol_pct']:3.1f}%: "
            f"5+1(clean/noisy)={r['med_5p1_noiseless_pct']:6.2f}%/{r['med_5p1_noisy_pct']:6.2f}%, "
            f"6+1_grid(clean/noisy)={r['med_6p1_noiseless_pct']:5.2f}%/{r['med_6p1_noisy_pct']:5.2f}%"
        )
    print("\n  6 GHz PCB resonance diagnostic:")
    for r in env["freq_6GHz_pcb_diagnostic"]:
        print(
            f"    n={r['n']:2d}: cut={r['ring_cut_abs_y2']:.4f}, 5+1={r['med_5p1_base_6GHz_pct']:6.2f}%, "
            f"5+1(oracle_sign)={r['med_5p1_oracle_signs_6GHz_pct']:6.2f}%, "
            f"flips_5+1={r['sign_flip_failures_5p1_of_10']}/10, flips_6+1={r['sign_flip_failures_6p1_grid_wide_of_10']}/10"
        )

    print("\n[WS4] Summarizing archived RF, W1, V3 evidence...", flush=True)
    archived = summarize_archived_evidence()

    payload = {
        "metadata": {
            "workstream": "WS4_P1_3_Envelope_and_n64_Scaling",
            "elapsed_s": round(perf_counter() - t0, 2),
        },
        "decomposition_425MHz_pcb": decomp,
        "remedies_425MHz_pcb": remedies,
        "loss_and_envelope": env,
        "archived_anchors": archived,
    }
    out_path = WS4_DIR / "ws4_n64_scaling_and_envelope.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[WS4] Saved {out_path} in {payload['metadata']['elapsed_s']}s!")


if __name__ == "__main__":
    main()
