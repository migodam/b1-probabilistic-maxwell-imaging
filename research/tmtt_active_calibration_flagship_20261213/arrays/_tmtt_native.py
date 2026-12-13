"""Parent reference algorithms. Only required definitions copied with project provenance."""
import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment
# .artifacts/active_calibration_v3_20261203/test_reciprocal_solver.py
def optimal_ring_sign_sync(m4: np.ndarray, y4: np.ndarray) -> tuple[np.ndarray, dict]:
    """Exact O(n) globally optimal discrete Z_2 sign synchronization on a Ring graph."""
    n = m4.shape[0]
    taus = np.ones(n, dtype=int)
    margins = np.zeros(n, dtype=float)
    for k in range(n):
        nxt = (k + 1) % n
        score = float(np.real(m4[k, nxt] * np.conj(y4[k, nxt]) + m4[nxt, k] * np.conj(y4[nxt, k])))
        taus[k] = 1 if score >= 0.0 else -1
        margins[k] = abs(score)

    raw_parity = int(np.prod(taus))
    flipped_edge = -1
    if raw_parity == -1:
        flipped_edge = int(np.argmin(margins))
        taus[flipped_edge] *= -1

    signs = np.ones(n, dtype=float)
    for k in range(n - 1):
        signs[k + 1] = signs[k] * taus[k]

    return signs, {
        "raw_parity": raw_parity,
        "flipped_edge": flipped_edge,
        "min_margin": float(np.min(margins)),
    }


def general_graph_sign_sync(m4: np.ndarray, y4: np.ndarray) -> tuple[np.ndarray, dict]:
    n = m4.shape[0]
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(y4[i, j]) > 1e-8]
    is_ring = (len(edges) == n) and all(abs(y4[k, (k + 1) % n]) > 1e-8 for k in range(n))
    if is_ring and n >= 3:
        return optimal_ring_sign_sync(m4, y4)

    w_sync = np.zeros((n, n), dtype=float)
    for i, j in edges:
        s_ij = float(np.real(m4[i, j] * np.conj(y4[i, j]) + m4[j, i] * np.conj(y4[j, i])))
        w_sync[i, j] = s_ij
        w_sync[j, i] = s_ij

    eigvals, eigvecs = np.linalg.eigh(w_sync)
    signs = np.where(eigvecs[:, -1] >= 0.0, 1.0, -1.0)
    if signs[0] < 0:
        signs = -signs
    for _ in range(5 * n):
        gains = -2.0 * signs * (w_sync @ signs)
        best_i = int(np.argmax(gains))
        if gains[best_i] > 1e-12:
            signs[best_i] *= -1.0
        else:
            break
    if signs[0] < 0:
        signs = -signs
    return signs, {"n_edges": len(edges), "spectral_gap": float(eigvals[-1] - eigvals[-2]) if n >= 2 else 0.0}


# .artifacts/port_maxwell_20261203/report_v3/ws4_envelope_and_audit/ws4_run_analysis.py
def sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def inv(a: np.ndarray) -> np.ndarray:
    return linalg.solve(a, np.eye(len(a), dtype=complex), check_finite=False)


def right_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return linalg.solve(b.T, a.T, check_finite=False).T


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
    return np.block([[a_n, b_n], [c_n, e_mat]]), dict(sync_info, signs=signs)
