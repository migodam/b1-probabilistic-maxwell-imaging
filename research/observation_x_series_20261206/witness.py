"""Paired finite-dimensional mechanism checks for the observation-driven X series.

Run from an Inv_SLAM checkout with NumPy, SciPy, Matplotlib and the original
SRAP vector module's CPU dependency (PyTorch):
  Gaussian/.venv_nn/bin/python research/observation_x_series_20261206/witness.py
"""
import os

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS"):
    os.environ[setting] = "1"
os.environ["SRAP_DEVICE"] = "cpu"

import argparse
from collections import Counter
import importlib.util
import json
import platform
from pathlib import Path
import sys
from time import perf_counter, process_time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
from scipy import linalg as la

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
N_FIT = 8
INITIAL_AMPLITUDES = np.array([.02, .01, .005, .0025])
PASSIVE_AMPLITUDES = INITIAL_AMPLITUDES / 4
DIRECTION = np.array([.65 + .12j, -.50 + .15j, .40 - .10j])
ANCHOR = np.array([4.0 + .30j, 2.70 + .25j, 5.0 + .45j])
SEED = 20261206
NOISE_LEVEL = 1e-3


def im_h(a):
    return (a - a.conj().T) / (2j)


def lo(a):
    return float(la.eigvalsh(a, subset_by_index=[0, 0])[0])


def rel(a, scale):
    return float(la.norm(a) / la.norm(scale))


def pairs(a):
    return np.column_stack((a.real, a.imag)).tolist()


def geometry(dimension):
    k = 2 * np.pi
    if dimension == 2:
        source_angles = np.array([.11, 1.46, 2.78, 4.0, 5.36])
        rx_angles = np.r_[np.linspace(.15, 1.65, N_FIT), [2.11, 3.23, 4.37, 5.63]]
        rx_dirs = np.column_stack((np.cos(rx_angles), np.sin(rx_angles)))
        rx_positions = .9 * rx_dirs
        rx_pols = rx_dirs[:, ::-1] * [-1, 1]
        n, side = 4, .60
        sys.path.insert(0, str(RESEARCH / "base_polarization_20261202"))
        from coarse import Coarse

        model = Coarse("TE", n, side, k, source_angles, rx_positions, rx_pols,
                       quadrature="disk")
        x, y = np.meshgrid(model.axis, model.axis, indexing="xy")
        points = np.column_stack((x.ravel(), y.ravel()))
        sources = np.column_stack((np.cos(source_angles), np.sin(source_angles)))
        src_pols = sources[:, ::-1] * [-1, 1]
        return dict(points=points, grid_n=n, grid_side=side, green=model._dense_green,
                    incident=model.B, receiver=model.S, receive_positions=rx_positions,
                    receive_polarizations=rx_pols, source_directions=sources,
                    source_polarizations=src_pols, self_term=model.self_term,
                    operator="base_polarization_20261202/coarse.py; equal-area disk source integration")

    source = RESEARCH / "srap_cie_array_study_20261121" / "vector" / "physics.py"
    spec = importlib.util.spec_from_file_location("srap_x_series_physics", source)
    srap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srap)
    n, side = 3, srap.WIDTH
    h = side / n
    points = (np.indices((n,) * 3).reshape(3, -1).T - (n - 1) / 2) * h
    ball_radius = (3 * h**3 / (4 * np.pi)) ** (1 / 3)
    z = k * ball_radius
    ball_integral = h**3 * 3 * (np.sin(z) - z * np.cos(z)) / z**3
    # Tr(k²g I + Hess g) = 2 k²g - delta. The sphere self block is
    # isotropic; k² int_ball g = exp(iz)(1-iz)-1.
    self_term = (2 * np.expm1(1j * z) - 2j * z * np.exp(1j * z) - 1) / 3
    disp = points[:, None] - points[None, :]
    diag = np.arange(len(points))
    disp[diag, diag] = [1, 0, 0]
    blocks = ball_integral * srap.green(disp)
    blocks[diag, diag] = self_term * np.eye(3)
    green = blocks.transpose(0, 2, 1, 3).reshape(3 * len(points), -1)

    source_positions, source_pols = srap.ports(5, "hemi", .18)
    sources = -source_positions / .9
    source_pols = source_pols[:, 0]
    incident = (source_pols.T[None, :, :] * np.exp(
        1j * k * (points @ sources.T))[:, None, :]).reshape(3 * len(points), -1)
    rx_positions, rx_pols = srap.ports(12, "hemi", .63)
    rx_pols = rx_pols[:, 0]
    receiver = ball_integral * np.einsum(
        "ri,rnij->rnj", rx_pols, srap.green(rx_positions[:, None] - points[None, :])
    ).reshape(len(rx_positions), -1)
    return dict(points=points, grid_n=n, grid_side=side, green=green, incident=incident,
                receiver=receiver, receive_positions=rx_positions, receive_polarizations=rx_pols,
                source_directions=sources, source_polarizations=source_pols,
                self_term=self_term, operator="srap_cie_array_study_20261121/vector/physics.py green and hemi ports; exact equal-volume sphere source integration")


def contraction(green, recv, x, depolarization):
    identity = np.eye(len(x))
    a = identity + np.diag(x * depolarization)
    c = x[:, None] * (green + depolarization * identity)
    defect = a @ a.conj().T - c @ c.conj().T
    material_loss = np.diag(x.imag) + x[:, None] * im_h(green) * x.conj()[None, :]
    threshold = float(la.eigvalsh(-defect, 2 * material_loss)[-1])
    t = max(.25, 1.25 * threshold + .001)
    dark = la.null_space(recv)
    rows = {}
    for tag, shift in (("no_shift", 0.), ("depolarization", depolarization),
                       ("negative_imaginary", depolarization - 1j * t)):
        aa = identity + np.diag(x * shift)
        cc = x[:, None] * (green + shift * identity)
        direct_defect = aa @ aa.conj().T - cc @ cc.conj().T
        kk = la.solve(aa, cc)
        compressed = dark.conj().T @ kk @ dark
        rows[tag] = {
            "minimum_defect_eigenvalue": lo(direct_defect),
            "rho": float(max(abs(la.eigvals(kk)))),
            "norm": float(la.svdvals(kk)[0]),
            "dark_rho": float(max(abs(la.eigvals(compressed)))),
            "dark_norm": float(la.svdvals(compressed)[0]),
            "dark_visible_leakage_norm": float(la.svdvals(kk @ dark - dark @ compressed)[0]),
        }
        if tag == "negative_imaginary":
            rows[tag]["defect_identity_relative_error"] = rel(
                direct_defect - (defect + 2 * t * material_loss), direct_defect
            )
    return t, {
        "minimum_anchor_material_loss": float(min(x.imag)),
        "green_minimum_im_h_eigenvalue": lo(im_h(green)),
        "minimum_e_eigenvalue": lo(material_loss),
        "critical_t_generalized_eigenvalue": threshold,
        "dark_definition": "Euclidean orthogonal compression V_a^H K V_a, range(V_a)=ker S_fit",
        "dark_dimension": dark.shape[1],
        "shift_rule": "t=max(0.25, 1.25*lambda_max(-D,2E)+0.001)",
        "t": t,
        "rows": rows,
    }


def radius_bound(left, bridge, drive, sigma_min):
    """Evaluate the majorant in the three disjoint region coordinates."""
    a = la.svdvals(left)[0] * la.norm(drive)
    c = la.svdvals(bridge)[0]
    mu = 1 / sigma_min
    theta = mu * a
    z_star = 1 / (np.sqrt(1 + theta) + np.sqrt(theta)) ** 2
    return {"a": float(a), "c": float(c), "mu": float(mu),
            "theta": float(theta), "certified_data_radius": float(z_star / (c * mu))}


def experiment(dimension, amplitudes, id_suffix=""):
    start_wall, start_cpu = perf_counter(), process_time()
    model = geometry(dimension)
    green, incident, receiver = (model[key] for key in ("green", "incident", "receiver"))
    points = model["points"]
    full = len(green)
    fit, held = receiver[:N_FIT], receiver[N_FIT:]
    ident = np.eye(full)
    depolarization = 1 / dimension
    region = (points[:, 0] >= 0).astype(int)
    # The third material is a single known cell at the positive grid corner.
    region[-1] = 2
    basis = np.eye(3)[np.repeat(region, dimension)]
    x0 = basis @ ANCHOR
    t, certificate = contraction(green, fit, x0, depolarization)
    shift = depolarization - 1j * t
    transition = green + shift * ident
    r0 = x0 / (1 + x0 * shift)

    cost = Counter()

    def physical(x):
        cost["original_forward_solves"] += 1
        cost["original_forward_rhs"] += incident.shape[1]
        rhs = x[:, None] * incident
        mat = ident - x[:, None] * green
        current = la.solve(mat, rhs)
        return receiver @ current, rel(mat @ current - rhs, rhs)

    baseline, baseline_residual = physical(x0)
    Z = la.solve(ident - r0[:, None] * transition, ident)
    cost["anchor_resolvent_solves"] += 1
    cost["anchor_resolvent_rhs"] += full
    j0 = Z @ (r0[:, None] * incident)
    psi0 = incident + transition @ j0
    left = fit @ Z
    bridge = transition @ Z

    def word(*increments):
        cost[f"a{len(increments)}_calls"] += 1
        f = psi0
        for vector in reversed(increments[1:]):
            f = bridge @ ((basis @ vector)[:, None] * f)
        return (left @ ((basis @ increments[0])[:, None] * f)).ravel()

    A1 = np.column_stack([word(v) for v in np.eye(3)])
    held_left = held @ Z
    A1_held = np.column_stack([
        (held_left @ (column[:, None] * psi0)).ravel() for column in basis.T
    ])
    cost["held_tangent_evaluations"] += basis.shape[1]
    u, sigma, vh = la.svd(A1, full_matrices=False)
    cost["chart_svds"] += 1
    radius_comparison = None
    if not id_suffix:
        unshifted = la.solve(ident - x0[:, None] * green, ident)
        cost["radius_control_resolvent_solves"] += 1
        cost["radius_control_resolvent_rhs"] += full
        control_left = fit @ unshifted
        control_drive = incident + green @ j0
        control_tangent = np.column_stack([
            (control_left @ (column[:, None] * control_drive)).ravel() for column in basis.T
        ])
        control_u, control_sigma, _ = la.svd(control_tangent, full_matrices=False)
        cost["chart_svds"] += 1
        control = radius_bound(control_left, green @ unshifted, control_drive, control_sigma[-1])
        shifted = radius_bound(left, bridge, psi0, sigma[-1])
        radius_comparison = {
            "coordinate_contract": "same three physical regions, same anchor and full-rank data range, separate Euclidean coefficient norms",
            "data_projector_difference_frobenius": float(la.norm(
                u @ u.conj().T - control_u @ control_u.conj().T)),
            "unshifted_X": control, "shifted_R": shifted,
            "shifted_to_unshifted_certificate_ratio": (
                shifted["certified_data_radius"] / control["certified_data_radius"]),
        }
    rng = np.random.default_rng(SEED + dimension)
    charts = {}
    arrays = {
        key: value for key, value in model.items() if isinstance(value, np.ndarray)
    }
    arrays.update(region=region, anchor_x=x0, anchor_y=baseline, A1=A1, U=u,
                  A1_held=A1_held, singular_values=sigma, Vh=vh, amplitude=amplitudes,
                  direction=DIRECTION)
    truth = []
    for amp in amplitudes:
        r = r0 + basis @ (amp * DIRECTION)
        x = r / (1 - shift * r)
        y, residual = physical(x)
        truth.append((x, y, residual))
    arrays["truth_x"] = np.stack([item[0] for item in truth])
    arrays["truth_y"] = np.stack([item[1] for item in truth])
    scoring_noise = rng.standard_normal(baseline[:N_FIT].shape) + 1j * rng.standard_normal(
        baseline[:N_FIT].shape
    )
    scoring_noise /= la.norm(scoring_noise)
    delta_noise_norm = NOISE_LEVEL * la.norm((truth[0][1] - baseline)[:N_FIT])
    noise = delta_noise_norm * scoring_noise
    arrays["noise_fit"] = noise
    arrays["largest_amplitude_noisy_y_fit"] = truth[0][1][:N_FIT] + noise

    for rank in (2, 3):
        ur, sr, vhr = u[:, :rank], sigma[:rank], vh[:rank]
        lift = (vhr.conj().T / sr) @ ur.conj().T
        rows = []
        for amp, (x_true, y_true, true_residual) in zip(amplitudes, truth, strict=True):
            delta = (y_true - baseline)[:N_FIT].ravel()
            r1 = lift @ delta
            r2 = -lift @ word(r1, r1)
            r3 = -lift @ (word(r1, r2) + word(r2, r1) + word(r1, r1, r1))
            approximations = []
            for order, inc in enumerate(np.cumsum([r1, r2, r3], axis=0), 1):
                r_hat = r0 + basis @ inc
                x_hat = r_hat / (1 - shift * r_hat)
                pred, physical_residual = physical(x_hat)
                delta_error = pred - y_true
                increment_error = x_hat - x_true
                approximations.append({
                    "order": order,
                    "retained_projected_absolute_residual": float(la.norm(ur.conj().T @ delta_error[:N_FIT].ravel())),
                    "fit_absolute_residual": float(la.norm(delta_error[:N_FIT])),
                    "held_rx_absolute_residual": float(la.norm(delta_error[N_FIT:])),
                    "all_rx_absolute_residual": float(la.norm(delta_error)),
                    "fit_relative_to_data_increment": rel(delta_error[:N_FIT], delta),
                    "held_rx_relative_to_data_increment": rel(delta_error[N_FIT:], (y_true - baseline)[N_FIT:]),
                    "all_rx_relative_to_data_increment": rel(delta_error, y_true - baseline),
                    "absolute_material_error": float(la.norm(increment_error)),
                    "material_error_relative_to_perturbation": rel(increment_error, x_true - x0),
                    "minimum_candidate_material_loss": float(min(x_hat.imag)),
                    "relative_original_equation_residual": physical_residual,
                    "local_increment_propagator_norm": float(la.svdvals(
                        (basis @ inc)[:, None] * bridge)[0]),
                })
            arrays[f"rank{rank}_a{amp:g}_increments"] = np.stack([r1, r2, r3])
            rows.append({"a": float(amp), "true_relative_original_equation_residual": true_residual,
                         "true_minimum_material_loss": float(min(x_true.imag)),
                         "approximations": approximations})
        slope_fields = ("retained_projected_absolute_residual", "fit_absolute_residual",
                        "held_rx_absolute_residual", "all_rx_absolute_residual", "absolute_material_error")
        slopes = {
            field: [float(np.polyfit(np.log(amplitudes), np.log(
                [item["approximations"][order][field] for item in rows]), 1)[0])
                for order in range(3)]
            for field in slope_fields
        }
        noise_directions = {
            "strongest_mode": u[:, 0],
            "weakest_mode": u[:, -1],
            "seeded_direction": scoring_noise.ravel(),
        }
        noise_rows = {
            tag: {
                "unit_input_gain_in_region_coefficients": float(la.norm(lift @ direction)),
                "eta_lift_norm_in_region_coefficients": float(la.norm(lift @ (delta_noise_norm * direction))),
            } for tag, direction in noise_directions.items()
        }
        excluded = DIRECTION - lift @ (A1 @ DIRECTION)
        material_rate = (basis @ DIRECTION) / (1 - shift * r0)**2
        excluded_material_rate = (basis @ excluded) / (1 - shift * r0)**2
        all_tangent = np.vstack((A1, A1_held))
        relative_limits = {
            "fit": rel(A1 @ excluded, A1 @ DIRECTION),
            "held": rel(A1_held @ excluded, A1_held @ DIRECTION),
            "all": rel(all_tangent @ excluded, all_tangent @ DIRECTION),
            "material": rel(excluded_material_rate, material_rate),
        }
        charts[str(rank)] = {"policy": "keep the largest singular modes at the anchor",
                             "records": rows, "absolute_residual_loglog_slopes": slopes,
                             "noise_linearized": noise_rows,
                             "analytic_relative_error_limits_as_a_to_zero": relative_limits}

    # Reciprocity of the discretized material T operator, in the same weights
    # for all cells, is independent of the choice of external illumination.
    response = la.solve(ident - x0[:, None] * green, np.diag(x0))
    cost["reciprocity_solves"] += 1
    cost["reciprocity_rhs"] += full
    certificate.update(
        green_transpose_relative_error=rel(green - green.T, green),
        anchor_tmatrix_transpose_relative_error=rel(response - response.T, response),
        anchor_shifted_vs_original_data_relative_error=rel(receiver @ j0 - baseline, baseline),
        anchor_original_equation_relative_residual=baseline_residual,
    )
    result = {
        "label": "2D TE" if dimension == 2 else "3D vector",
        "observation_id": f"odx20261206_synthetic_{dimension}d_known3_samegrid{id_suffix}",
        "generator": "this witness; synthetic mechanism specified before execution",
        "data_exposure": "Known geometry, anchor and material-region indicators. Fit and held receivers share an object, forward grid, and illuminations. The synthetic held data are used for reporting only.",
        "material_prior": "three known isotropic complex scalar regions; no spatial discovery or ground-truth-based online selection",
        "physical_path": "R(a)=R0+a sum_j dir_j M_j; material X=R(I-BR)^(-1)",
        "independent_forward_meaning": "direct solve of the original unshifted VIE on the same discrete operator; receiver holdout is excluded from A1 and every estimated coefficient",
        "dimension": dimension,
        "number_of_independent_material_paths": 1,
        "grid_n": model["grid_n"],
        "grid_side_wavelengths": model["grid_side"],
        "cell_count": len(points),
        "current_unknown_count": full,
        "operator": model["operator"],
        "self_term_per_component_re_im": [model["self_term"].real, model["self_term"].imag],
        "quasistatic_depolarization": depolarization,
        "source_count": incident.shape[1],
        "fit_receiver_count": len(fit),
        "held_receiver_count": len(held),
        "region_cell_counts": np.bincount(region).tolist(),
        "anchor_chi_re_im": pairs(ANCHOR),
        "path_direction_re_im": pairs(DIRECTION),
        "shift_certificate": certificate,
        "chart_singular_values": sigma.tolist(),
        "chart_condition_number": float(sigma[0] / sigma[-1]),
        "rank3_inverse_radius_comparison": radius_comparison,
        "seed": SEED + dimension,
        "noise_level_relative_to_largest_clean_fit_increment": NOISE_LEVEL,
        "noise_frobenius_norm": float(delta_noise_norm),
        "charts": charts,
        "cost": {
            "counts": dict(cost), "cpu_s": process_time() - start_cpu,
            "wall_s": perf_counter() - start_wall,
            "stop": "completed all prescribed amplitudes, both fixed charts, and all three orders; no iterations or early stops",
        },
    }
    return result, arrays


def figure(results, output):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.9), layout="constrained")
    colors = ["#3B7097", "#BC5E38", "#3C7E6A"]
    for row, result in enumerate(results):
        shifts = result["shift_certificate"]["rows"]
        ax = axes[row, 0]
        x = np.arange(3)
        tags = ["no_shift", "depolarization", "negative_imaginary"]
        for offset, name, label, marker in ((-.19, "rho", r"$\rho(K)$", "o"),
                                            (-.06, "norm", r"$\|K\|_2$", "s"),
                                            (.07, "dark_rho", r"$\rho(V_a^H K V_a)$", "D"),
                                            (.20, "dark_norm", r"$\|V_a^H K V_a\|_2$", "^")):
            ax.plot(x + offset, [shifts[tag][name] for tag in tags], marker=marker,
                    linestyle="none", label=label)
        ax.axhline(1, c="0.3", lw=1, ls="--")
        ax.set(xticks=x, xticklabels=["None", "$1/d$", "$1/d-it$"],
               ylabel=f'{result["label"]}  ·  spectral values')
        if row == 0:
            ax.set_title("Exact shift and dark compression")
            ax.legend(frameon=False, fontsize=8, ncols=2)

        records = result["charts"]["2"]["records"]
        amplitude = [entry["a"] for entry in records]
        for col, field, title in [
            (1, "retained_projected_absolute_residual", "Rank 2 · retained fit projection"),
            (2, "held_rx_absolute_residual", "Held receiver residual"),
        ]:
            ax = axes[row, col]
            for order, color in enumerate(colors):
                values = [record["approximations"][order][field] for record in records]
                label = f"Order {order + 1}" if col == 1 else f"Order {order + 1}, rank 2"
                ax.loglog(amplitude, values, marker="o", color=color, label=label)
                if col == 2:
                    full_records = result["charts"]["3"]["records"]
                    full_values = [record["approximations"][order][field] for record in full_records]
                    ax.loglog(amplitude, full_values, marker="s", color=color, linestyle=":",
                              label=f"Order {order + 1}, rank 3")
            ax.set(ylabel="Absolute residual",
                   xlabel="Material path amplitude a" if row == 1 else "")
            ax.set_xticks(amplitude, labels=[f"{a:g}" for a in amplitude])
            ax.xaxis.set_minor_formatter(NullFormatter())
            if row == 0:
                ax.set_title(title)
                ax.legend(frameon=False, fontsize=8, ncols=2 if col == 2 else 1)
        for ax in axes[row]:
            ax.grid(alpha=.18, which="major")
    fig.savefig(output, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started_wall, started_cpu = perf_counter(), process_time()
    results, rejected, common_arrays = [], [], {}
    for dimension in (2, 3):
        old_result, old_arrays = experiment(dimension, INITIAL_AMPLITUDES, "_rejected_initial_scan")
        rejected.append(old_result)
        common_arrays.update({
            f"rejected_d{dimension}_{key}": value for key, value in old_arrays.items()
        })
        result, arrays = experiment(dimension, PASSIVE_AMPLITUDES)
        losses = [
            loss for chart in result["charts"].values() for item in chart["records"]
            for loss in [item["true_minimum_material_loss"],
                         *(row["minimum_candidate_material_loss"] for row in item["approximations"])]
        ]
        if min(losses) <= 0:
            raise ArithmeticError(f"Nonpassive primary path or candidate for dimension {dimension}")
        results.append(result)
        common_arrays.update({f"d{dimension}_{key}": value for key, value in arrays.items()})
    figure(results, args.out / "witness_mechanism.png")
    np.savez_compressed(args.out / "witness_arrays.npz", **common_arrays)
    payload = {
        "scope": "one synthetic material path per dimension; wavelength 1; exp(-i omega t); dense complex128; no measured or continuum validation",
        "hypotheses": ["negative imaginary split shift can certify Euclidean contraction at the frozen anchor",
                       "local inverse truncation orders 1/2/3 leave projected residual orders 2/3/4",
                       "discarded chart directions can leave first-order full-data and material errors"],
        "devices": {"processor": platform.processor(), "machine": platform.machine(),
                    "platform": platform.platform(), "numpy": np.__version__, "blas_threads": 1},
        "timing_scope": "Assembly, operator calls, both scans, figure, and NPZ writing; excludes top-level imports and final JSON write.",
        "process_cpu_s": process_time() - started_cpu,
        "wall_s": perf_counter() - started_wall,
        "models": results,
        "rejected_initial_amplitude_scan": {
            "reason": "The R path left the passive physical X domain at larger amplitudes. The primary scan uses the same anchor, direction, and amplitude ratios with all amplitudes reduced by a factor of four. Geometry, masks, charts, and material basis are shared.",
            "models": rejected,
        },
    }
    (args.out / "witness_results.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
