"""Full-vector cubical pulse Galerkin VIE for open and single-PEC-plane backgrounds.

Run with Python + NumPy, SciPy and Matplotlib. Fields follow exp(-i omega t),
mu=1, with all lengths measured in vacuum wavelengths. The antenna model is
four impressed/reciprocal electric-current modes and a passive series network.
"""

import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import platform
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import __version__ as scipy_version
from scipy.linalg import solve


OMEGA = 2 * np.pi
EB = 1 + 0.01j
K2 = OMEGA**2 * EB
KB = np.sqrt(K2)
EYE = np.eye(3)
REFLECTION = np.array([1, 1, -1])
IMAGE = -REFLECTION
WIDTH = 0.24
TARGET_CENTER = np.array([0., 0., 0.28])
APERTURE = 0.16
GAPS = (0.12, 0.25, 0.75)
PORT_XY = np.array([[-0.10, -0.035], [0.10, 0.035]])
LOCAL_R = 0.25
WAVE_R = 1.0


def green(delta):
    """Ordinary-kernel part of the physical current-to-electric-field dyadic."""
    r = np.linalg.norm(delta, axis=-1)
    if np.any(r == 0):
        raise ValueError("evaluate the contact term through the cubical self integral")
    u = delta / r[..., None]
    uu = u[..., :, None] * u[..., None, :]
    pref = 1j * OMEGA * np.exp(1j * KB * r) / (4 * np.pi * r)
    near = (1j * KB / r - 1 / r**2) / K2
    return pref[..., None, None] * (EYE - uu + near[..., None, None] * (EYE - 3 * uu))


@lru_cache(maxsize=None)
def gauss01(order):
    nodes, weights = leggauss(order)
    return 0.5 * (nodes + 1), 0.5 * weights


def tensor_rule(nodes, weights):
    xyz = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 3)
    return xyz, np.prod(np.stack(np.meshgrid(weights, weights, weights, indexing="ij"), axis=-1), axis=-1).ravel()


def difference_density(coord, test, source):
    if min(test, source) == 0:
        return np.full_like(coord, 1 / max(test, source))
    radius = (test + source) / 2
    return np.minimum(np.maximum(radius - np.abs(coord), 0), min(test, source)) / (test * source)


def panels(test, source):
    radius = (test + source) / 2
    core = abs(test - source) / 2
    breaks = np.unique([-radius, -core, core, radius])
    return list(zip(breaks[:-1], breaks[1:]))


@lru_cache(maxsize=None)
def regular_pair_rule(test, source, order):
    if test == source == 0:
        return np.zeros((1, 3)), np.ones(1)
    nodes, weights = gauss01(order)
    x = np.concatenate([a + (b - a) * nodes for a, b in panels(test, source)])
    w = np.concatenate([(b - a) * weights for a, b in panels(test, source)])
    return tensor_rule(x, w * difference_density(x, test, source))


def duffy_box(corner, opposite, order):
    """Split into three Duffy charts by largest normalized displacement."""
    uvw, w = tensor_rule(*gauss01(order))
    displacement = opposite - corner
    r = uvw[:, 0]
    local = np.stack([r, r * uvw[:, 1], r * uvw[:, 2]], axis=-1)
    offsets = np.concatenate([corner + np.roll(local, i, axis=1) * displacement for i in range(3)])
    weights = np.tile(w * r**2 * np.prod(np.abs(displacement)), 3)
    return offsets, weights


def touching_pair(delta, h, order):
    total = np.zeros((3, 3), complex)
    unit, w0 = gauss01(order)
    for bounds in product(panels(h, h), repeat=3):
        lo, hi = np.asarray(bounds).T
        corner = -delta
        if np.all((np.isclose(corner, lo, atol=1e-14) | np.isclose(corner, hi, atol=1e-14))):
            opposite = np.where(np.isclose(corner, lo, atol=1e-14), hi, lo)
            u, w = duffy_box(corner, opposite, order)
        else:
            loc, w = tensor_rule(unit, w0)
            u = lo + loc * (hi - lo)
            w = w * np.prod(hi - lo)
        density = np.prod(difference_density(u, h, h), axis=-1)
        total += np.einsum("q,qij->ij", w * density, green(delta + u))
    return total


def cube_self(h, order):
    # Distribution identity tr[(I + Hess/k²)g] = 2g - delta/k².
    # The cubical pair-weight average is scalar by octahedral symmetry.
    u, w = duffy_box(np.zeros(3), np.full(3, h), order)
    r = np.linalg.norm(u, axis=-1)
    density = np.prod(difference_density(u, h, h), axis=-1)
    avg_g = 8 * np.sum(w * density * np.exp(1j * KB * r) / (4 * np.pi * r))
    return (1j * OMEGA / 3) * (2 * avg_g - 1 / (K2 * h**3)) * EYE


def average_green(delta, test, source, order):
    """Smooth pair average, for disjoint strictly separated cubes or points."""
    deltas = np.asarray(delta)
    flat = deltas.reshape(-1, 3)
    offsets, weights = regular_pair_rule(test, source, order)
    result = np.empty((len(flat), 3, 3), complex)
    batch = max(1, 32_768 // len(weights))
    for start in range(0, len(flat), batch):
        u = flat[start:start + batch, None, :] + offsets[None, :, :]
        result[start:start + batch] = np.einsum("q,nqij->nij", weights, green(u))
    return result.reshape(deltas.shape[:-1] + (3, 3))


def background_green(recv, source, recv_width, source_width, order, pec):
    result = average_green(recv[:, None] - source[None, :], recv_width, source_width, order)
    if pec:
        result += average_green(
            recv[:, None] - source[None, :] * REFLECTION, recv_width, source_width, order
        ) * IMAGE
    return result


def restricted_vie(indices, h, order, pec):
    # Translation-invariant direct part. Sign-flips as well as the tensor pair
    # quadrature preserve reciprocity before the global solve.
    offsets = indices[:, None] - indices[None, :]
    abs_offsets, inverse = np.unique(np.abs(offsets).reshape(-1, 3), axis=0, return_inverse=True)
    touch = np.max(abs_offsets, axis=1) <= 1
    direct = np.empty((len(abs_offsets), 3, 3), complex)
    direct[~touch] = average_green(h * abs_offsets[~touch], h, h, order)
    for i in np.flatnonzero(touch):
        if abs_offsets[i].any():
            direct[i] = touching_pair(h * abs_offsets[i], h, order + 2)
        else:
            direct[i] = cube_self(h, order + 2)
    signs = np.where(offsets < 0, -1, 1)
    blocks = direct[inverse].reshape(offsets.shape[:-1] + (3, 3))
    blocks *= signs[..., :, None] * signs[..., None, :]
    if pec:
        image = indices[:, None] - indices[None, :] * REFLECTION
        image[..., 2] -= len(np.unique(indices[:, 2])) - 1
        image[..., :2] = np.abs(image[..., :2])
        unique, pick = np.unique(image.reshape(-1, 3), axis=0, return_inverse=True)
        displacements = h * unique + np.array([0., 0., 2 * TARGET_CENTER[2]])
        reflected = average_green(displacements, h, h, order)[pick].reshape(blocks.shape)
        signs[..., 2] = 1
        blocks += reflected * (signs[..., :, None] * signs[..., None, :]) * IMAGE
    return (h**3 * blocks.transpose(0, 2, 1, 3)).reshape(3 * len(indices), 3 * len(indices))


def geometry(gap):
    z = TARGET_CENTER[2] + WIDTH / 2 + gap + APERTURE / 2
    return np.column_stack([PORT_XY, np.full(2, z)])


def port_columns(blocks):
    # Array order is [site 1 x, site 1 y, site 2 x, site 2 y].
    return blocks[..., :2].transpose(0, 2, 1, 3).reshape(3 * len(blocks), 4)


def aperture_impedance(sites, order, pec):
    field = np.empty((2, 2, 3, 3), complex)
    field[0, 0] = field[1, 1] = cube_self(APERTURE, order + 2)
    field[0, 1] = field[1, 0] = average_green(sites[0] - sites[1], APERTURE, APERTURE, order)
    if pec:
        field += average_green(sites[:, None] - sites[None, :] * REFLECTION, APERTURE, APERTURE, order) * IMAGE
    coupling = field[..., :2, :2].transpose(0, 2, 1, 3).reshape(4, 4)
    # Each physical target gap/layout has the same local resistor; the ideal
    # series reactance at this frequency cancels only the empty diagonal.
    local = np.diag(LOCAL_R + 1j * np.diag(coupling).imag)
    return local - coupling, local, coupling


def probe_points():
    # Both sets are independent of the target and displaced laterally from the
    # complete antenna cluster. Different radii/coordinates for fit and test.
    phi = np.arange(32) * np.pi * (3 - np.sqrt(5))
    direction_z = -0.78 + 1.56 * (np.arange(32) + 0.5) / 32
    direction_xy = np.sqrt(1 - direction_z**2)
    fit = np.stack([0.29 * direction_xy * np.cos(phi), 0.29 * direction_xy * np.sin(phi), 0.17 * direction_z], axis=-1)
    test = np.stack([0.245 * direction_xy * np.cos(phi + 0.39), 0.245 * direction_xy * np.sin(phi + 0.39), 0.25 * direction_z], axis=-1)
    return fit, test


def dipole_fit(sites, order, pec):
    fit, test = (p + sites.mean(axis=0) for p in probe_points())
    finite_fit = port_columns(background_green(fit, sites, 0., APERTURE, order, pec))
    point_fit = port_columns(background_green(fit, sites, 0., 0., order, pec))
    moment = np.sum((point_fit.conj() * finite_fit).real, axis=0) / np.sum(abs(point_fit)**2, axis=0)
    finite_test = port_columns(background_green(test, sites, 0., APERTURE, order, pec))
    point_test = port_columns(background_green(test, sites, 0., 0., order, pec))
    return moment, fit, test, relative(point_fit * moment, finite_fit), relative(point_test * moment, finite_test)


def materials():
    theta = np.deg2rad(32)
    phi = np.deg2rad(24)
    xy = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    xz = np.array([[np.cos(phi), 0, -np.sin(phi)], [0, 1, 0], [np.sin(phi), 0, np.cos(phi)]])
    rot = xy @ xz
    return {
        "weak": rot @ np.diag([0.20 + 0.005j, 0.14 + 0.005j, 0.09 + 0.005j]) @ rot.T,
        "strong": rot @ np.diag([9.0 + 0.18j, 3.5 + 0.10j, 2.0 + 0.06j]) @ rot.T,
    }


def norm(x):
    return float(np.linalg.norm(x))


def relative(predicted, reference):
    return norm(predicted - reference) / max(norm(reference), np.finfo(float).tiny)


def mat_left(tensor, rhs):
    return np.einsum("ij,njk->nik", tensor, rhs.reshape(-1, 3, rhs.shape[-1])).reshape(rhs.shape)


def material_system(g, chi):
    # J = X (B i + G J), X = -i omega (epsilon-epsilon_b I).
    x = -1j * OMEGA * chi
    n = g.shape[0] // 3
    mat = -g.copy()
    inverse_x = np.linalg.inv(x)
    for offset in range(n):
        sl = slice(3 * offset, 3 * offset + 3)
        mat[sl, sl] += inverse_x
    return mat


def schur_data(zb, dz):
    identity = np.eye(len(zb))
    ub = solve(zb, identity)
    ut = solve(zb + dz, identity)
    delta_full = -ut @ dz @ ub
    delta_open = -ub @ dz @ ub
    return ub, ut, delta_full, delta_open


def passive_min(z):
    return float(np.linalg.eigvalsh((z + z.conj().T) / 2).min())


def forward_metrics(g, zb, dz, dz_point, current, b, cm, chi, monitor_finite, monitor_body):
    eye = np.eye(4)
    ub, ut, da, dc = schur_data(zb, dz)
    _, _, db, _ = schur_data(zb, dz_point)
    ub_r, ut_r, da_r, dc_r = schur_data(zb + WAVE_R * eye, dz)
    _, _, db_r, _ = schur_data(zb + WAVE_R * eye, dz_point)
    sa, sc, sb = [-2 * WAVE_R * d for d in (da_r, dc_r, db_r)]
    k = ub @ dz
    x = -1j * OMEGA * chi
    ja, jc = current @ ut, current @ ub
    ea, ec = mat_left(np.linalg.inv(x), ja), mat_left(np.linalg.inv(x), jc)
    monitor_a = monitor_finite @ da + monitor_body @ ja
    monitor_c = monitor_body @ jc
    cross = np.array([0, 1, 0, 1])[:, None] != np.array([0, 1, 0, 1])[None, :]
    cross_site = np.array([0, 0, 1, 1])[:, None] != np.array([0, 0, 1, 1])[None, :]
    port_residual = relative(zb @ ut + cm @ ja, eye)
    vie_residual = relative(ea, b @ ut + g @ ja)
    mask_xy_norm = norm(da[cross])
    metrics = {
        "loop_norm_U": float(np.linalg.norm(k, 2)),
        "loop_sigma_min_IplusK_U": float(np.linalg.svd(eye + k, compute_uv=False)[-1]),
        "C_vs_A_U_rel": relative(dc, da),
        "C_vs_A_U_abs": norm(dc - da),
        "C_vs_A_U_rel_from_identity": norm(k @ da) / norm(da),
        "B_vs_A_U_rel": relative(db, da),
        "A_U_norm": norm(da),
        "A_U_xy_fraction": mask_xy_norm / norm(da),
        "C_vs_A_U_xy_rel": relative(dc[cross], da[cross]),
        "C_vs_A_U_intersite_rel": relative(dc[cross_site], da[cross_site]),
        "C_vs_A_S_rel": relative(sc, sa),
        "C_vs_A_S_abs": norm(sc - sa),
        "B_vs_A_S_rel": relative(sb, sa),
        "loaded_loop_norm": float(np.linalg.norm(ub_r @ dz, 2)),
        "C_vs_A_body_E_rel": relative(ec, ea),
        "C_vs_A_monitor_E_rel": relative(monitor_c, monitor_a),
        "C_vs_A_monitor_E_abs": norm(monitor_c - monitor_a),
        "A_monitor_deltaE_norm": norm(monitor_a),
        "A_monitor_deltaE_to_empty_E": norm(monitor_a) / norm(monitor_finite @ ub),
        "A_body_E_rms": norm(ea) / np.sqrt((ea.size // 3)),
        "A_absorbed_power_per_vol": float(np.vdot(ea, mat_left(OMEGA * (EB.imag * EYE + chi.imag) / 2, ea)).real / (ea.shape[0] / 3)),
        "body_Z_min_Hermitian_eigenvalue": passive_min(zb + dz),
        "body_S_full_max_sv": float(np.linalg.norm(eye - 2 * WAVE_R * ut_r, 2)),
        "coupled_port_residual": port_residual,
        "coupled_vie_residual": vie_residual,
        "schur_vs_deltaY_subtraction_rel": relative(da, ut - ub),
        "DZ_reciprocity_rel": relative(dz.T, dz),
        "A_U_reciprocity_rel": relative(da.T, da),
    }
    arrays = {
        "DZ": dz, "DZ_point": dz_point, "U_background": ub, "U_target": ut,
        "A_deltaU": da, "C_deltaU": dc, "B_deltaU": db,
        "A_deltaS": sa, "C_deltaS": sc, "B_deltaS": sb,
        "A_E": ea.reshape(-1, 3, 4), "C_E": ec.reshape(-1, 3, 4),
        "A_J": ja.reshape(-1, 3, 4), "C_J": jc.reshape(-1, 3, 4),
        "A_monitor_deltaE": monitor_a.reshape(-1, 3, 4), "C_monitor_deltaE": monitor_c.reshape(-1, 3, 4),
    }
    return metrics, arrays


def gap_name(gap):
    return f"g{round(gap * 100):02d}"


def run_mesh(n, order, gaps, out):
    start = time.perf_counter()
    h = WIDTH / n
    inds = np.indices((n, n, n)).reshape(3, -1).T
    cells = (inds - (n - 1) / 2) * h + TARGET_CENTER
    cases = {}
    arrays = {"cell_centers": cells, "n": n, "width": WIDTH}
    for pec in (False, True):
        background = "pec" if pec else "open"
        kernel_start = time.perf_counter()
        g = restricted_vie(inds, h, order, pec)
        reciprocity = relative(g.T, g)
        kernel_seconds = time.perf_counter() - kernel_start
        layout = {}
        for gap in gaps:
            port_start = time.perf_counter()
            sites = geometry(gap)
            b = port_columns(background_green(cells, sites, h, APERTURE, order, pec))
            cm = -h**3 * b.T
            zb, zloc, coupling = aperture_impedance(sites, order, pec)
            moment, fit, test, point_fit_error, point_test_error = dipole_fit(sites, order, pec)
            pt = port_columns(background_green(cells, sites, h, 0., order, pec)) * moment
            cpt = -h**3 * pt.T
            monitor = TARGET_CENTER + np.array([[0.47, 0.0, 0], [0.0, -0.45, 0.07], [-0.36, 0.35, -0.12], [0.30, 0.37, 0.18]])
            monitor_b = port_columns(background_green(monitor, sites, 0., APERTURE, order, pec))
            monitor_g = h**3 * background_green(monitor, cells, 0., h, order, pec).transpose(0, 2, 1, 3).reshape(3 * len(monitor), 3 * len(cells))
            wall_tangential_rel = None
            if pec:
                wall = np.array([[-0.25, -0.11, 0.], [0.08, 0.10, 0.], [0.43, 0.30, 0.]])
                g_wall = background_green(wall, sites, 0., APERTURE, order, True)
                wall_tangential_rel = norm(g_wall[..., :2, :]) / norm(g_wall)
            rms = relative(pt, b)
            layout[gap] = (b, cm, pt, cpt, zb, monitor_b, monitor_g)
            case = f"{background}_{gap_name(gap)}"
            cases[case] = {
                "background": background, "gap": gap, "aperture_pair_seconds": time.perf_counter() - port_start,
                "G_reciprocity_rel": reciprocity, "G_seconds_per_background": kernel_seconds,
                "Z_background_reciprocity_rel": relative(zb.T, zb),
                "Z_background_min_Hermitian_eigenvalue": passive_min(zb),
                "Z_background_condition": float(np.linalg.cond(zb)),
                "PEC_wall_tangential_rel": wall_tangential_rel,
                "point_fit_rel": point_fit_error, "point_held_out_empty_field_rel": point_test_error,
                "point_target_cell_empty_field_rel": rms,
                "point_moment": moment.tolist(),
                "materials": {},
            }
            arrays.update({f"{case}__{key}": value for key, value in {
                "sites": sites, "Z_background": zb, "Z_local": zloc, "antenna_coupling": coupling,
                "calibration_fit_probes": fit, "calibration_test_probes": test, "monitor": monitor,
                "B_finite": b.reshape(-1, 3, 4), "B_point": pt.reshape(-1, 3, 4),
            }.items()})
        for name, chi in materials().items():
            mat_start = time.perf_counter()
            mat = material_system(g, chi)
            rhs = np.concatenate([value for gap in gaps for value in (layout[gap][0], layout[gap][2])], axis=1)
            currents = solve(mat, rhs, assume_a="gen", check_finite=False)
            residual = relative(mat @ currents, rhs)
            material_solve_time = time.perf_counter() - mat_start
            for i, gap in enumerate(gaps):
                case = f"{background}_{gap_name(gap)}"
                b, cm, pt, cpt, zb, monitor_b, monitor_g = layout[gap]
                cur = currents[:, i * 8:i * 8 + 4]
                cur_point = currents[:, i * 8 + 4:i * 8 + 8]
                metrics, data = forward_metrics(g, zb, cm @ cur, cpt @ cur_point, cur, b, cm, chi, monitor_b, monitor_g)
                metrics["material_solve_seconds_all_gaps"] = material_solve_time
                metrics["fixed_current_material_batch_residual"] = residual
                if name == "strong" and gap == gaps[0]:
                    ub = data["U_background"]
                    j_direct = solve(mat + b @ ub @ cm, b @ ub, check_finite=False)
                    metrics["voltage_state_direct_vs_schur_current_rel"] = relative(
                        j_direct, data["A_J"].reshape(j_direct.shape)
                    )
                cases[case]["materials"][name] = metrics
                arrays.update({f"{case}__{name}__{key}": value for key, value in data.items()})
            arrays[f"contrast__{name}"] = chi
    filename = f"pilot_open_pec_n{n}_q{order}.npz"
    np.savez_compressed(out / filename, **arrays)
    return {"n": n, "pair_quadrature_order": order, "h": h, "unknowns": 3 * n**3,
            "npz": filename, "wall_seconds": time.perf_counter() - start, "cases": cases}


def mesh_compare(rows, out):
    comparisons = []
    for row, ref in zip(rows[:-1], rows[1:]):
        errors = {}
        with np.load(out / row["npz"]) as a, np.load(out / ref["npz"]) as b:
            for case, detail in row["cases"].items():
                for name in detail["materials"]:
                    k = f"{case}__{name}__"
                    errors[k.rstrip("_")] = {name: relative(a[k + name], b[k + name]) for name in (
                        "DZ", "A_deltaU", "B_deltaU", "A_deltaS", "A_monitor_deltaE"
                    )}
        comparisons.append({"first": row["npz"], "second_reference": ref["npz"], "paired": errors})
    return comparisons


def background_compare(row, out):
    comparisons = {}
    with np.load(out / row["npz"]) as arrays:
        for case, detail in row["cases"].items():
            if detail["background"] != "open":
                continue
            for name in detail["materials"]:
                arm = f"{gap_name(detail['gap'])}__{name}"
                pec_dz = arrays[f"pec_{arm}__DZ"]
                open_dz = arrays[f"open_{arm}__DZ"]
                pec_case = f"pec_{gap_name(detail['gap'])}"
                open_case = f"open_{gap_name(detail['gap'])}"
                z_open = arrays[f"{open_case}__Z_background"]
                z_pec_fixed_local = arrays[f"{open_case}__Z_local"] - arrays[f"{pec_case}__antenna_coupling"]
                _, _, a_common_z, c_common_z = schur_data(z_open, pec_dz)
                _, _, a_fixed_local, c_fixed_local = schur_data(z_pec_fixed_local, pec_dz)
                comparisons[arm] = {
                    "relative_to_open": {k: relative(arrays[f"pec_{arm}__{k}"], arrays[f"open_{arm}__{k}"]) for k in ("DZ", "A_deltaU", "A_deltaS")},
                    "C_vs_A_U_rel_PEC_open_local_reactance": relative(c_fixed_local, a_fixed_local),
                    "C_vs_A_U_rel_PEC_imposed_open_Zb": relative(c_common_z, a_common_z),
                    "PEC_open_local_reactance_Zb_min_Hermitian_eigenvalue": passive_min(z_pec_fixed_local),
                    "PEC_imposed_open_Zb_PEC_DZ_min_Hermitian_eigenvalue": passive_min(z_open + pec_dz),
                    "PEC_DZ_norm_relative_to_open": norm(pec_dz) / norm(open_dz),
                }
    return comparisons


def make_figure(row, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(10.8, 6.8))
    metrics = [("C_vs_A_U_rel", "Feedback omission, voltage (%)"), ("C_vs_A_S_rel", "Feedback omission, power wave (%)"),
               ("B_vs_A_U_rel", "Calibrated point mismatch, voltage (%)"), ("C_vs_A_body_E_rel", "Feedback omission, internal field (%)")]
    for ax, (key, title) in zip(axes.flat, metrics):
        for bg, color in (("open", "#276797"), ("pec", "#b14535")):
            for name, line, marker in (("weak", "--", "s"), ("strong", "-", "o")):
                pts = [(case["gap"], 100 * case["materials"][name][key]) for case in row["cases"].values() if case["background"] == bg]
                gap, value = zip(*pts)
                ax.plot(gap, value, linestyle=line, color=color, marker=marker, label=f"{bg.upper()} · {name}")
        if key == "B_vs_A_U_rel":
            ax.set_ylim(bottom=0)
        else:
            ax.set_yscale("log")
        ax.set_xticks(GAPS)
        ax.set_xlabel("Aperture-to-target gap (vacuum wavelengths)")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", which="major", alpha=0.22)
    axes[0, 0].legend(frameon=False, fontsize=9, ncol=2)
    fig.savefig(out / "pilot_open_pec_feedback.png", dpi=165)
    plt.close(fig)

    with np.load(out / row["npz"]) as arrays:
        n = row["n"]
        fig, axes = plt.subplots(2, 3, layout="constrained", figsize=(10.2, 5.65))
        fields = [np.linalg.norm(arrays[f"{env}_g12__strong__A_E"][..., 0], axis=-1).reshape((n,) * 3) for env in ("open", "pec")]
        width = WIDTH / 2
        planes = [(0, (-width, width, -width, width), "yz", "y", "z"), (1, (-width, width, -width, width), "xz", "x", "z"), (2, (-width, width, -width, width), "xy", "x", "y")]
        vmax = max(np.max(f) for f in fields)
        for i, (field, env) in enumerate(zip(fields, ("Open", "PEC"))):
            for j, (axis, lim, plane, x, y) in enumerate(planes):
                image = axes[i, j].imshow(field.take(n // 2, axis=axis).T, origin="lower", extent=lim, cmap="viridis", vmin=0, vmax=vmax)
                axes[i, j].set_title(f"{env} · {plane} section")
                axes[i, j].set_xlabel(f"{x} relative to center")
                axes[i, j].set_ylabel(f"{y} relative to center")
        fig.colorbar(image, ax=axes, label="|E| under unit voltage on site 1x")
        fig.savefig(out / "pilot_open_pec_fields.png", dpi=165)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--meshes", nargs="+", default=["4:5", "6:5", "8:5", "8:8"], help="space-separated N:quadrature-order pairs")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in args.meshes:
        n, q = map(int, item.split(":"))
        if n < 2 or q < 2:
            parser.error("mesh width and quadrature order must be integers of at least 2")
        rows.append(run_mesh(n, q, GAPS, out))
        print(f"n={n} q={q}: {rows[-1]['wall_seconds']:.2f} s", flush=True)
    result = {
        "study": "Deterministic 3D forward feedback ablation with a reciprocal fixed finite current-mode aperture",
        "material_tensor_settings": 2,
        "independent_target_geometries": 1,
        "material_provenance": "New analytical cuboid tensor phantoms from this runner. No training, physical observations, noise, inverse fit or prior exposure. Weak/strong share geometry; gaps, environments, discretizations and calibration are repeated settings.",
        "limitations": "Same Galerkin VIE family across meshes. Perfect infinite half-space plane, unimodal impressed finite current distribution per physical port, ideal series network, no CAD, hardware, independently measured excitation, finite PEC backplate or closed cavity. Model ablations only.",
        "normalization": {"time_convention": "exp(-i omega t)", "omega": OMEGA, "mu": 1,
            "epsilon_background_real_imag": [EB.real, EB.imag], "length_unit": "vacuum wavelength",
            "target_center": TARGET_CENTER.tolist(), "target_width": WIDTH, "port_support_width": APERTURE,
            "port_centers_xy": PORT_XY.tolist(), "gap_definition": "antenna cube's nearest face vertically above existing target top face; projections overlap",
            "gaps": GAPS, "PEC_plane": "z=0 with image diag(-1,-1,+1)", "port_order": ["site 1x", "site 1y", "site 2x", "site 2y"],
            "local_passive_R": LOCAL_R, "wave_term_R": WAVE_R,
            "background_tuning": "Cancel empty diagonal reactive antenna coupling per layout, at the single operating frequency; all three arms share the resulting exact Z_b.",
            "wall_controls": "Physically keep the open local series circuit on the PEC aperture, or algebraically impose the entire open Z_b with PEC propagation and PEC D_Z. The latter is a diagnostic port intervention.",
            "A": "Finite pulse aperture as source and reciprocal receiver, exact feedback",
            "B": "Site-center point dipoles with real moments from empty-field fit, exact feedback, A's Z_b and target-plus-background VIE",
            "C": "A's finite aperture, exact Z_b and fixed-current scattering; state feedback term removed",
            "voltage_delta": "U_t-U_b with unit ideal voltage drive", "wave_delta": "S_t-S_b, S=I-2R0(Z+R0I)^-1",
            "monitor": "Four off-target vector sample points; A includes changed antenna irradiation and volume scatter; C uses fixed background antenna drive and open-loop target scatter."},
        "quadrature": "Galerkin volume testing and source averaging; one-dimensional difference trapezoid or triangle; tensor Gauss panels; cubical distribution self from exact dyadic trace identity; Duffy charts for every touching singular panel.",
        "runtime": {"platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy_version},
        "meshes": rows, "mesh_and_quadrature_comparisons": mesh_compare(rows, out),
        "finest_background_comparison": background_compare(rows[-1], out),
    }
    (out / "pilot_open_pec_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    make_figure(rows[-1], out)


if __name__ == "__main__":
    main()
