"""Two-port mirror-pair replication with finite current apertures in 3D.

The dyadic pulse Galerkin kernel is shared with the preceding open/PEC study.
Geometry, material, electrical ports, load solve and scores are built here.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve


ROOT = Path(__file__).resolve().parents[2]
KERNEL_SOURCE = ROOT / "research/port_maxwell_vector_20261206/pilot_open_pec.py"
SPEC = importlib.util.spec_from_file_location("port_dyadic_vie", KERNEL_SOURCE)
vie = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vie)

PARITY = np.array([1., -1., 1.])
P2 = np.diag([1., -1.])
WIDTHS = (0.104, 0.127)
MODES = np.eye(3)[:2]
R_LOCAL = 0.24
R_REFERENCE = 1.0
G_HIDDEN = 0.70 + 0j
BRIDGES = np.array([0.0 + 0j, 0.30 + 0.35j, 0.37 - 0.27j])
MATERIAL_CENTER = vie.TARGET_CENTER + np.array([0.008, 0, -0.002])
SEMIAXES = np.array([0.110, 0.105, 0.102])
SIGNS = (-1, 1)
LAYOUTS = {
    "near": np.array([[-0.09, 0., 0.550], [0.10, 0., 0.590]]),
    "mid": np.array([[-0.09, 0., 0.710], [0.10, 0., 0.750]]),
}


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), np.finfo(float).tiny))


def medium(cells, h, sign, quadrature):
    abscissae, weights = vie.gauss01(quadrature)
    offsets, weight = vie.tensor_rule(h * (abscissae - 0.5), weights)
    xyz = ((cells[:, None] + offsets[None, :] - MATERIAL_CENTER) / SEMIAXES)
    radius2 = np.sum(xyz**2, axis=2)
    # Smooth compact ellipsoidal profile, skew in x and z but even in y.
    profile = np.maximum(1 - radius2, 0) ** 2 * (1 + 0.12 * xyz[..., 0] + 0.10 * xyz[..., 2])
    contrast = np.array([[12 + .09j, sign * 4.2, 0.7], [sign * 4.2, 8 + .08j, 0.0], [0.7, 0.0, 5 + .07j]])
    rho = profile @ weight
    return rho, rho[:, None, None] * contrast


def aperture_data(cells, h, order, pec, sites):
    columns = []
    for k, width in enumerate(WIDTHS):
        block = vie.background_green(cells, sites[k:k + 1], h, width, order, pec)
        columns.append(block[:, 0] @ MODES[k])
    b = np.stack(columns, axis=-1).reshape(-1, 2)
    coupling = np.empty((2, 2), complex)
    for k, width in enumerate(WIDTHS):
        for j, src_width in enumerate(WIDTHS):
            if k == j:
                direct = vie.cube_self(width, order + 2)
            else:
                separation = sites[k] - sites[j]
                direct = vie.average_green(separation, width, src_width, order)
            if pec:
                displacement = sites[k] - sites[j] * vie.REFLECTION
                direct += vie.average_green(displacement, width, src_width, order) * vie.IMAGE
            coupling[k, j] = MODES[k] @ direct @ MODES[j]
    z_local = np.diag(R_LOCAL + 1j * coupling.diagonal().imag)
    return b, z_local - coupling, z_local, coupling


def cross_loading(u, bridge, hidden=G_HIDDEN):
    v_q = -(u[1, 0] - bridge) / (u[1, 1] + bridge + hidden)
    return np.array([1, v_q])


def loaded_direct(mat, b, c, z, bridge, hidden=G_HIDDEN):
    n = len(mat)
    block = np.empty((n + 3, n + 3), complex)
    block[:n, :n] = mat
    block[:n, n:n + 2] = -b
    block[:n, -1] = 0
    block[n:n + 2, :n] = c
    block[n:n + 2, n:n + 2] = z
    block[n:n + 2, -1] = [0, -1]
    block[-1, :n] = 0
    block[-1, n:] = [0, 1, bridge + hidden]
    rhs = np.zeros(n + 3, complex)
    rhs[n:] = [1, 0, bridge]
    sol = solve(block, rhs, check_finite=False)
    return sol[:n], sol[n:n + 2], np.array([1, sol[-1]]), rel(block @ sol, rhs)


def mirrored(e, n):
    shape = e.shape
    return (e.reshape(n, n, n, 3)[:, ::-1] * PARITY).reshape(shape)


def volume_grid(n, order):
    h = vie.WIDTH / n
    indices = np.indices((n,) * 3).reshape(3, -1).T
    cells = (indices - (n - 1) / 2) * h + vie.TARGET_CENTER
    rho, _ = medium(cells, h, 0, order)
    active = rho > 1e-10
    return h, indices, cells, rho, active


def assemble_material(g_body, cells, h, sign, order, active):
    _, chi = medium(cells, h, sign, order)
    x = -1j * vie.OMEGA * chi[active]
    mat = -g_body.copy()
    for i, inverse_block in enumerate(np.linalg.inv(x)):
        pos = slice(3 * i, 3 * i + 3)
        mat[pos, pos] += inverse_block
    return mat, chi


def calc(n, order, keep_fields):
    start = time.perf_counter()
    records, control = {}, {}
    h, indices, cells, rho, active = volume_grid(n, order)
    dof = np.repeat(active, 3)
    ij = np.ix_(dof, dof)
    for pec in (False, True):
        environment = "pec" if pec else "open"
        assembly_start = time.perf_counter()
        g = vie.restricted_vie(indices, h, order, pec)
        g_body = g[ij]
        g_reciprocity = rel(g.T, g)
        ports = {layout: aperture_data(cells, h, order, pec, sites) for layout, sites in LAYOUTS.items()}
        assembly_elapsed = time.perf_counter() - assembly_start
        for sign in (*SIGNS, 0):
            build_start = time.perf_counter()
            mat, chi = assemble_material(g_body, cells, h, sign, order, active)
            rhs = np.concatenate([p[0][dof] for p in ports.values()], axis=1)
            t_solve = time.perf_counter()
            fixed_current_field = solve(mat, rhs, check_finite=False)
            solve_elapsed = time.perf_counter() - t_solve
            solve_residual = rel(mat @ fixed_current_field, rhs)
            prepare_elapsed = t_solve - build_start
            for i, (layout, (b, z, zlocal, coupling)) in enumerate(ports.items()):
                use = slice(2 * i, 2 * i + 2)
                j_ii = fixed_current_field[:, use]
                c = -h**3 * b[dof].T
                dz = c @ j_ii
                eye = np.eye(len(z))
                t_circuit = time.perf_counter()
                ub = solve(z, eye)
                empty_elapsed = time.perf_counter() - t_circuit
                t_circuit = time.perf_counter()
                ut = solve(z + dz, eye)
                da = -ut @ dz @ ub
                a_elapsed = time.perf_counter() - t_circuit
                t_circuit = time.perf_counter()
                dc = -ub @ dz @ ub
                c_elapsed = time.perf_counter() - t_circuit
                st = np.eye(2) - 2 * R_REFERENCE * np.linalg.inv(z + dz + R_REFERENCE * np.eye(2))
                label = f"{environment}_{layout}"
                record = {
                    "z_b": z, "z_local": zlocal, "coupling": coupling, "u_target": ut,
                    "u_no_feedback": ub + dc, "d_z": dz, "chi": chi,
                    "summary": {
                        "fixed_current_vie_residual": solve_residual,
                        "g_reciprocity_residual": g_reciprocity,
                        "u_reciprocity_residual": rel(ut.T, ut),
                        "z_background_cross_amplitude": float(abs(z[1, 0])),
                        "u_cross_amplitude": float(abs(ut[1, 0])),
                        "z_target_min_hermitian_eigenvalue": vie.passive_min(z + dz),
                        "maximum_full_wave_singular_value": float(np.linalg.norm(st, 2)),
                        "delta_u_feedback_omission_relative": rel(dc, da),
                        "absolute_u_feedback_omission": float(np.linalg.norm(ut - ub - dc)),
                        "assembly_seconds_each_background": assembly_elapsed,
                        "material_system_seconds_per_sign_and_background": prepare_elapsed,
                        "solve_A_and_C_shared_fixed_current_seconds_per_sign_and_background": solve_elapsed,
                        "shared_empty_port_step_seconds_per_layout": empty_elapsed,
                        "A_loaded_port_step_seconds_per_layout": a_elapsed,
                        "C_unloaded_port_step_seconds_per_layout": c_elapsed,
                    },
                }
                if keep_fields:
                    states_e, states_j, states_i, states_v, states_c_e = [], [], [], [], []
                    g_active = g[:, dof]
                    for bridge in BRIDGES:
                        v = cross_loading(ut, bridge)
                        i_port = ut @ v
                        j = j_ii @ i_port
                        e = b @ i_port + g_active @ j
                        j_complete = np.zeros(len(b), complex)
                        j_complete[dof] = j
                        states_e.append(e.reshape(-1, 3))
                        states_j.append(j_complete.reshape(-1, 3))
                        states_i.append(i_port)
                        states_v.append(v)
                        c_voltage = cross_loading(ub + dc, bridge)
                        c_background_drive = ub @ c_voltage
                        e_c = b @ c_background_drive + g_active @ (j_ii @ c_background_drive)
                        states_c_e.append(e_c.reshape(-1, 3))
                    record.update({"bridge_e": np.stack(states_e), "bridge_j": np.stack(states_j),
                                   "bridge_v": np.stack(states_v), "bridge_i": np.stack(states_i),
                                   "bridge_e_no_feedback": np.stack(states_c_e)})
                    if layout == "near":
                        j_ref, i_ref, v_ref, block_residual = loaded_direct(mat, b[dof], c, z, BRIDGES[1])
                        record["summary"].update({
                            "bridge_direct_coupled_block_residual": block_residual,
                            "bridge_direct_current_difference": rel(record["bridge_j"][1].reshape(-1)[dof], j_ref),
                            "bridge_direct_port_current_difference": rel(record["bridge_i"][1], i_ref),
                            "bridge_direct_voltage_difference": rel(record["bridge_v"][1], v_ref),
                            "bridge_direct_E_difference": rel(record["bridge_e"][1].reshape(-1), b @ i_ref + g_active @ j_ref),
                        })
                if sign == 0:
                    control[label] = record
                else:
                    records[(label, sign)] = record
    grid = {"n": n, "order": order, "h": h, "cell_centers": cells, "profile": rho, "support_mask": active,
            "wall_seconds": time.perf_counter() - start}
    return records, control, grid


def report(fine, coarse, zero, fine_grid, coarse_grid, labels):
    masks = fine_grid["support_mask"]
    rows = {}
    for label in labels:
        minus, plus = [fine[(label, sign)] for sign in SIGNS]
        a, b = minus["u_target"], plus["u_target"]
        exact_mirror = rel(a, P2 @ b @ P2)
        diagonal_gap = np.linalg.norm(np.diag(a - b)) / np.linalg.norm(a - b)
        bridge_rows = []
        for idx, y in enumerate(BRIDGES):
            m, p = minus["bridge_e"][idx], plus["bridge_e"][idx]
            m_mirror, p_mirror = mirrored(m, fine_grid["n"]), mirrored(p, fine_grid["n"])
            c = plus["bridge_e_no_feedback"][idx]
            control = zero[label]["bridge_e"][idx]
            bridge_rows.append({
                "bridge": [y.real, y.imag],
                "mirror_E_residual_or_gap_in_support": rel(m[masks], p_mirror[masks]),
                "mirror_E_residual_or_gap_in_positive_direction": rel(p[masks], m_mirror[masks]),
                "opposite_branch_fixed_coordinate_E_error_in_support": rel(m[masks], p[masks]),
                "zero_tensor_fixed_coordinate_E_error_in_support": rel(control[masks], p[masks]),
                "C_E_error_in_support_for_positive_branch": rel(c[masks], p[masks]),
                "known_bridge_vq_gap": float(abs(plus["bridge_v"][idx, 1] - minus["bridge_v"][idx, 1])),
                "known_bridge_vq_positive": [plus["bridge_v"][idx, 1].real, plus["bridge_v"][idx, 1].imag],
            })
        rows[label] = {
            "fine_mirror_residual": exact_mirror,
            "fine_same_parity_gap_fraction": float(diagonal_gap),
            "fine_cross_difference_abs": float(abs(a[1, 0] - b[1, 0])),
            "fine_off_diagonal_branch_gap_fro": float(np.linalg.norm(a - b)),
            "fine_minus": minus["summary"], "fine_plus": plus["summary"],
            "zero_cross_amplitude": zero[label]["summary"]["u_cross_amplitude"],
            "loaded_field": bridge_rows,
            "fine_to_coarse_u_plus_abs": float(np.linalg.norm(coarse[(label, 1)]["u_target"] - b)),
            "fine_to_coarse_delta_u_plus_relative": rel(coarse[(label, 1)]["u_target"] - np.linalg.inv(coarse[(label, 1)]["z_b"]), b - np.linalg.inv(plus["z_b"])),
            "fine_to_coarse_cross_relative": float(abs(coarse[(label, 1)]["u_target"][1, 0] - b[1, 0]) / abs(b[1, 0])),
            "fine_to_coarse_cross_phase_deg": float(np.angle(coarse[(label, 1)]["u_target"][1, 0] / b[1, 0], deg=True)),
        }
    return rows


def hidden_holdout(output, n, order=7):
    start = time.perf_counter()
    bridge = BRIDGES[1]
    hidden = 1.60 + 0j
    h, indices, cells, rho, active = volume_grid(n, order)
    dof = np.repeat(active, 3)
    g = vie.restricted_vie(indices, h, order, pec=True)
    g_body = g[np.ix_(dof, dof)]
    g_active = g[:, dof]
    b, z, _, _ = aperture_data(cells, h, order, pec=True, sites=LAYOUTS["near"])
    c = -h**3 * b[dof].T
    assembly_seconds = time.perf_counter() - start
    records = []
    audit = {}
    for sign, label in zip(SIGNS, ("pec_near_minus", "pec_near_plus")):
        branch_start = time.perf_counter()
        mat, chi = assemble_material(g_body, cells, h, sign, order, active)
        direct_start = time.perf_counter()
        j, i, v, direct_residual = loaded_direct(mat, b[dof], c, z, bridge, hidden)
        direct_seconds = time.perf_counter() - direct_start
        check_start = time.perf_counter()
        fixed_current = solve(mat, b[dof], check_finite=False)
        dz = c @ fixed_current
        _, u, _, _ = vie.schur_data(z, dz)
        v_ref = cross_loading(u, bridge, hidden)
        i_ref = u @ v_ref
        j_ref = fixed_current @ i_ref
        e_ref = b @ i_ref + g_active @ j_ref
        schur_seconds = time.perf_counter() - check_start
        j_complete = np.zeros(len(b), complex)
        j_complete[dof] = j
        e = b @ i + g_active @ j
        yin = i[0] + bridge * (v[0] - v[1])
        gamma = (1 - R_REFERENCE * yin) / (1 + R_REFERENCE * yin)
        records.append((label, sign, i, v, yin, gamma, e.reshape(-1, 3), j_complete.reshape(-1, 3), u, chi))
        audit[label] = {
            "coupled_direct_residual": direct_residual,
            "hidden_kcl_abs": float(abs(i[1] + (bridge + hidden) * v[1] - bridge)),
            "direct_vs_schur_v_rel": rel(v, v_ref),
            "direct_vs_schur_i_rel": rel(i, i_ref),
            "direct_vs_schur_j_rel": rel(j, j_ref),
            "direct_vs_schur_e_rel": rel(e, e_ref),
            "direct_vs_schur_y_in_abs": float(abs(yin - (i_ref[0] + bridge * (1 - v_ref[1])))),
            "direct_loaded_solve_seconds": direct_seconds,
            "fixed_current_and_schur_verification_seconds": schur_seconds,
            "branch_wall_seconds": time.perf_counter() - branch_start,
        }
    simulation_seconds = time.perf_counter() - start
    names = ("ids", "branch_sign", "i_port", "v_port", "y_in", "reflection", "e_field", "j_field", "u_target", "chi")
    data = {name: np.array(value) for name, value in zip(names, zip(*records))}
    nodes, weights = vie.gauss01(order)
    offsets, _ = vie.tensor_rule(h * (nodes - 0.5), weights)
    data.update({"cell_centers": cells, "subcell_coordinates": cells[:, None, :] + offsets[None, :, :],
                 "support_mask": active, "profile": rho, "bridge_admittance": bridge,
                 "hidden_load_admittance": hidden, "reference_impedance": R_REFERENCE,
                 "n": n, "cell_width": h})
    np.savez_compressed(output / "vector_hidden_holdout.npz", **data)
    if any(item["direct_vs_schur_e_rel"] > 1e-11 or item["hidden_kcl_abs"] > 1e-11 for item in audit.values()):
        raise ArithmeticError("direct and eliminated held-state estimates disagree")
    dy = data["y_in"][1] - data["y_in"][0]
    dvq = data["v_port"][1, 1] - data["v_port"][0, 1]
    k = data["u_target"][1, 1, 0]
    denominator = data["u_target"][1, 1, 1] + bridge + hidden
    old_vq = np.array([cross_loading(u, bridge)[1] for u in data["u_target"]])
    old_input = np.array([u[0] @ np.array([1, vq]) + bridge * (1 - vq) for u, vq in zip(data["u_target"], old_vq)])
    e_minus, e_plus = data["e_field"]
    summary = {
        "archive": "vector_hidden_holdout.npz",
        "source": "Fresh simultaneous 3D solution for J and both finite-mode port currents and the unknown hidden voltage. Independent Schur check using a separately solved fixed-current body response.",
        "layout": "PEC near, original apertures, volume, material branches and quadrature",
        "g_hidden": hidden.real, "original_g_hidden": G_HIDDEN.real, "bridge_real_imag": [bridge.real, bridge.imag],
        "ids": data["ids"].tolist(), "y_in_definition": "i_p + y (1-v_q), including known bridge current, for v_p=1",
        "e_j_coordinates": "Pulse-cell average fields, indexed by cell_centers. subcell_coordinates are material quadrature nodes, not separately sampled field locations.",
        "branch_audit": audit, "assembly_seconds": assembly_seconds,
        "simulation_wall_seconds": simulation_seconds, "through_archive_wall_seconds": time.perf_counter() - start,
        "same_bridge_new_g_branch_gap_abs_vq": float(abs(dvq)),
        "same_bridge_old_g_branch_gap_abs_vq": float(abs(old_vq[1] - old_vq[0])),
        "same_bridge_new_g_branch_gap_abs_y_in": float(abs(dy)),
        "same_bridge_old_g_branch_gap_abs_y_in": float(abs(old_input[1] - old_input[0])),
        "same_bridge_new_g_branch_gap_abs_reflection": float(abs(data["reflection"][1] - data["reflection"][0])),
        "same_bridge_new_g_vq_gap_formula_resid_abs": float(abs(dvq + 2 * k / denominator)),
        "same_bridge_new_g_y_in_gap_formula_resid_abs": float(abs(dy - 4 * bridge * k / denominator)),
        "opposite_branch_fixed_coordinate_E_error_in_support": rel(e_minus[active], e_plus[active]),
        "opposite_branch_mirror_E_error_in_support": rel(e_minus[active], mirrored(e_plus, n)[active]),
    }
    (output / "vector_hidden_holdout.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"PEC near held grounding n={n}, g={hidden.real:g} solved in {simulation_seconds:.2f} s", flush=True)


def one_port(u, bridge, hidden):
    voltage = cross_loading(u, bridge, hidden)
    admittance = u[0] @ voltage + bridge * (1 - voltage[1])
    reflection = (1 - R_REFERENCE * admittance) / (1 + R_REFERENCE * admittance)
    return admittance, reflection


def held_anatomy(predictions):
    a, c, a9, c9 = predictions[:4]
    grid = a9 - a
    truncation = c - a
    coarse_truncation = c9 - a9
    grid_norm = np.linalg.norm(grid)
    truncation_norm = np.linalg.norm(truncation)
    coarse_truncation_norm = np.linalg.norm(coarse_truncation)
    gap_grid = abs(grid[1] - grid[0])
    gap_truncation = abs(truncation[1] - truncation[0])
    return {
        "grid_error_l2": float(grid_norm),
        "feedback_truncation_l2": float(truncation_norm),
        "feedback_to_grid_ratio": float(truncation_norm / grid_norm),
        "C_n9_vs_A_refined_l2": float(np.linalg.norm(c9 - a)),
        "grid_and_coarse_truncation_inner_product_cos": float(
            np.vdot(grid, coarse_truncation).real / (grid_norm * coarse_truncation_norm)
        ),
        "grid_error_per_branch": abs(grid).tolist(),
        "feedback_truncation_per_branch": abs(truncation).tolist(),
        "feedback_to_grid_ratio_per_branch": (abs(truncation) / abs(grid)).tolist(),
        "refined_A_branch_gap_abs": float(abs(a[1] - a[0])),
        "refined_C_branch_gap_abs": float(abs(c[1] - c[0])),
        "complex_branch_gap_grid_error_abs": float(gap_grid),
        "complex_branch_gap_feedback_truncation_abs": float(gap_truncation),
        "complex_branch_gap_feedback_to_grid_ratio": float(gap_truncation / gap_grid),
    }


def pec_near_refined(output, reference, n, order):
    start = time.perf_counter()
    with np.load(reference) as old:
        ids = ["pec_near_minus", "pec_near_plus"]
        rows = [list(old["ids"]).index(label) for label in ids]
        z_b_n9 = old["z_b"][rows]
        d_z_n9 = old["d_z_target"][rows]
        u_a_n9_native = old["u_target"][rows]
        u_c_n9_native = old["u_no_feedback"][rows]
    h, indices, cells, _, active = volume_grid(n, order)
    # The image kernel infers the width in z from all represented z slices.
    # Retain a dummy index only for any absent slices, then remove its rows.
    active_indices = indices[active]
    missing_z = np.setdiff1d(indices[:, 2], active_indices[:, 2])
    padding = np.column_stack([np.zeros((len(missing_z), 2), dtype=int), missing_z])
    active_dof = 3 * len(active_indices)
    g_body = vie.restricted_vie(np.concatenate([active_indices, padding]), h, order, pec=True)[:active_dof, :active_dof]
    b, z_b, _, _ = aperture_data(cells[active], h, order, pec=True, sites=LAYOUTS["near"])
    c = -h**3 * b.T
    assembly_seconds = time.perf_counter() - start
    states = [
        ("bridge_y1_h070", BRIDGES[1], 0.70),
        ("bridge_y2_h070", BRIDGES[2], 0.70),
        ("bridge_y1_h160", BRIDGES[1], 1.60),
    ]
    d_z, u_a, u_c, u_a_n9, u_c_n9 = [], [], [], [], []
    audit = {}
    for i, (sign, label) in enumerate(zip(SIGNS, ids)):
        branch_start = time.perf_counter()
        mat, _ = assemble_material(g_body, cells, h, sign, order, active)
        current = solve(mat, b, check_finite=False)
        dz = c @ current
        ub, a, _, dc = vie.schur_data(z_b, dz)
        _, a9, _, dc9 = vie.schur_data(z_b, d_z_n9[i])
        d_z.append(dz)
        u_a.append(a)
        u_c.append(ub + dc)
        u_a_n9.append(a9)
        u_c_n9.append(ub + dc9)
        _, bridge, hidden = states[-1]
        j_direct, i_direct, v_direct, direct_residual = loaded_direct(mat, b, c, z_b, bridge, hidden)
        reference_v = cross_loading(a, bridge, hidden)
        reference_i = a @ reference_v
        direct_y = i_direct[0] + bridge * (1 - v_direct[1])
        audit[label] = {
            "fixed_current_volume_residual": rel(mat @ current, b),
            "alt_ground_direct_loaded_residual": direct_residual,
            "alt_ground_direct_vs_schur_j_relative": rel(j_direct, current @ reference_i),
            "alt_ground_direct_vs_schur_yin_abs": float(abs(direct_y - one_port(a, bridge, hidden)[0])),
            "wall_seconds": time.perf_counter() - branch_start,
        }
    d_z, u_a, u_c, u_a_n9, u_c_n9 = [np.asarray(x) for x in (d_z, u_a, u_c, u_a_n9, u_c_n9)]
    model_ids = ["A_refined", "C_refined", "A_n9_same_z_b", "C_n9_same_z_b", "A_n9_native", "C_n9_native"]
    u_models = np.array([u_a, u_c, u_a_n9, u_c_n9, u_a_n9_native, u_c_n9_native])
    predictions = np.array([
        [[one_port(u, y, hidden) for u in model] for label, y, hidden in states] for model in u_models
    ])
    simulation_seconds = time.perf_counter() - start
    result = {
        "archive": "vector_pec_near_refined.npz",
        "mesh": n, "quadrature_order": order, "active_cubical_pulses": len(active_indices),
        "active_unknowns": active_dof, "assembly_seconds": assembly_seconds,
        "simulation_wall_seconds": simulation_seconds, "branch_audit": audit,
        "z_b_refined_vs_n9_relative": rel(np.broadcast_to(z_b, z_b_n9.shape), z_b_n9),
        "bare_d_z_refined_vs_n9_rel_by_branch": [rel(a, b) for a, b in zip(d_z_n9, d_z)],
        "material_scope": "Same analytic y-even ellipsoidal profile, PEC-near apertures, unit reference impedance and passive electrical contract. Each mesh uses independently assembled Galerkin pulses.",
        "ground_and_phase_contract": "A uses full target feedback. C uses the same empty matrix and fixed-current body response and removes feedback from the state equation. All reported errors below use the refined empty Z_b for both mesh levels.",
        "held_states": {
            label: {"bridge_real_imag": [y.real, y.imag], "hidden_admittance": hidden,
                    "input_admittance": held_anatomy(predictions[:, k, :, 0]),
                    "reflected_wave": held_anatomy(predictions[:, k, :, 1])}
            for k, (label, y, hidden) in enumerate(states)
        },
    }
    np.savez_compressed(
        output / "vector_pec_near_refined.npz", ids=np.array(ids), branch_sign=np.array(SIGNS),
        z_b=np.broadcast_to(z_b, z_b_n9.shape), d_z=d_z, u_target=u_a, u_no_feedback=u_c,
        z_b_n9=z_b_n9, d_z_n9=d_z_n9, u_target_n9_same_z_b=u_a_n9, u_no_feedback_n9_same_z_b=u_c_n9,
        u_target_n9_native=u_a_n9_native, u_no_feedback_n9_native=u_c_n9_native,
        reference_impedance=R_REFERENCE, model_ids=np.array(model_ids),
        state_ids=np.array([state[0] for state in states]), state_bridges=np.array([state[1] for state in states]),
        state_hidden_loads=np.array([state[2] for state in states]), y_in=predictions[..., 0],
        reflection=predictions[..., 1], n=n, quadrature_order=order,
    )
    (output / "vector_pec_near_refined.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"PEC near refined n={n}, q={order} independently assembled in {simulation_seconds:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = ROOT / ".artifacts/port_maxwell_loaded_parity_20261206/vector"
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--fine", type=int, default=9)
    parser.add_argument("--coarse", type=int, default=6)
    parser.add_argument("--hidden-holdout", action="store_true", help="recompute only the PEC-near pair at alternate hidden grounding")
    parser.add_argument("--pec-near-refined", action="store_true", help="recompute only the PEC-near pair at n=11, q=8")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.hidden_holdout:
        hidden_holdout(output, args.fine)
        return
    if args.pec_near_refined:
        pec_near_refined(output, default_output / "vector_physical.npz", n=11, order=8)
        return
    coarse, _, coarse_grid = calc(args.coarse, 4, False)
    print(f"Coarse n={args.coarse} solved in {coarse_grid['wall_seconds']:.2f} s", flush=True)
    fine, zero, fine_grid = calc(args.fine, 7, True)
    print(f"Fine n={args.fine} solved in {fine_grid['wall_seconds']:.2f} s", flush=True)
    labels = [f"{env}_{layout}" for env in ("open", "pec") for layout in LAYOUTS]
    keys = [(label, sign) for label in labels for sign in SIGNS]
    ids = [f"{label}_{'minus' if sign < 0 else 'plus'}" for label, sign in keys]
    packed = {
        "ids": np.asarray(ids), "layout_ids": np.asarray([label for label, sign in keys]),
        "z_b": np.array([fine[key]["z_b"] for key in keys]),
        "z_b_candidate": np.array([coarse[key]["z_b"] for key in keys]),
        "u_target": np.array([fine[key]["u_target"] for key in keys]),
        "u_candidate": np.array([coarse[key]["u_target"] for key in keys]),
        "u_no_feedback": np.array([fine[key]["u_no_feedback"] for key in keys]),
        "d_z_target": np.array([fine[key]["d_z"] for key in keys]),
        "d_z_candidate": np.array([coarse[key]["d_z"] for key in keys]),
        "reference_impedance": np.array(R_REFERENCE),
        "branch_sign": np.array([sign for label, sign in keys]),
        "control_ids": np.asarray(labels), "u_zero": np.array([zero[label]["u_target"] for label in labels]),
        "port_parity": np.diag(P2),
    }
    np.savez_compressed(output / "vector_physical.npz", **packed)
    fields = {name: np.array([fine[key][name] for key in keys]) for name in (
        "bridge_e", "bridge_j", "bridge_v", "bridge_i", "bridge_e_no_feedback", "chi"
    )}
    fields.update({"ids": packed["ids"], "control_ids": packed["control_ids"],
                   "e_zero": np.array([zero[label]["bridge_e"] for label in labels]),
                   "bridge_admittance": BRIDGES, "hidden_load_admittance": G_HIDDEN,
                   "cell_centers": fine_grid["cell_centers"], "support_mask": fine_grid["support_mask"],
                   "profile": fine_grid["profile"], "n": fine_grid["n"]})
    np.savez_compressed(output / "vector_fields.npz", **fields)
    summary = {
        "physical_contract": "Four paired conditions and one analytic ellipsoidal support. Same y-even profile, reciprocal tensor Delta epsilon_xy = +/-4.2 profile; both material branches, and a transverse-zero material control. PEC at z=0 or open; mirror plane y=0. No scalar data or previous matter/port responses reused.",
        "model_limitations": "Same pulse Galerkin dyadic engine across independently assembled meshes, deterministic synthetic finite current modes with tuned series self reactance chosen solely in the empty environment, infinite lateral PEC extent, no antenna CAD or measured data.",
        "units": {"vacuum_wavelength": 1, "omega": vie.OMEGA, "epsilon_background_real_imag": [vie.EB.real, vie.EB.imag], "mu": 1, "time": "exp(-i omega t)"},
        "aperture": {"widths": WIDTHS, "sites": {k: x.tolist() for k, x in LAYOUTS.items()}, "passive_series_R": R_LOCAL,
                     "modes": "Port p: x-directed normalized cube pulse. Port q: y-directed normalized cube pulse."},
        "target": {"center": MATERIAL_CENTER.tolist(), "semiaxes": SEMIAXES.tolist(), "mirror_basis": [1, -1, 1]},
        "fine": {k: fine_grid[k] for k in ("n", "order", "h", "wall_seconds")},
        "coarse": {k: coarse_grid[k] for k in ("n", "order", "h", "wall_seconds")},
        "fields": {"archive": "vector_fields.npz", "mesh": "fine", "bridge_e_j": "(record, bridge, cell with xyz flattening, component xyz)",
                   "bridge_voltage_and_current": "(record, bridge, physical p/q port)", "bridge_admittances_real_imag": [[v.real, v.imag] for v in BRIDGES],
                   "hidden_admittance_real_imag": [G_HIDDEN.real, G_HIDDEN.imag], "solve": "v_p=1, i_q+(y+g)v_q=y"},
        "port_arrays": {"archive": "vector_physical.npz", "ordered_branch_sign": [-1, 1], "u_target": "bare total fine U", "u_candidate": "bare total independently assembled coarse U from this branch", "u_no_feedback": "bare fine Ub + C small-loop delta computed using same fine Zb, B, C and G"},
        "layouts": report(fine, coarse, zero, fine_grid, coarse_grid, labels),
    }
    (output / "vector_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
