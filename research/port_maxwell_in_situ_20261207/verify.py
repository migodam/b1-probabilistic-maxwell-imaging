"""Numerical checks of the new series-plane and noise-design results.

The matrices are deterministic reciprocal synthetic networks. This script
does not load the prior benchmarks or solve the proposed TE and 3-D trials.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, cholesky, eigvalsh, solve_triangular, sqrtm


def symmetric_basis(n):
    row, col = np.triu_indices(n)
    basis = np.zeros((len(row), n, n))
    basis[np.arange(len(row)), row, col] = 1
    basis[np.arange(len(row)), col, row] = 1
    return basis


def pack(matrix):
    row, col = np.triu_indices(matrix.shape[-1])
    values = matrix[..., row, col].ravel()
    return np.r_[values.real, values.imag]


def wave(q, k, y):
    return k @ np.linalg.solve(y + q, k.T) - k @ k.T / 2


def chart_tangent(q, k, inputs):
    n = q.shape[0]
    basis = symmetric_basis(n)
    identity = np.eye(n * n).reshape(-1, n, n)
    row, col = np.triu_indices(n)
    blocks = []
    for y in inputs:
        left = k @ np.linalg.inv(q + y)
        d_q = -left @ basis @ left.T
        d_k = identity @ left.T
        columns = np.concatenate((basis, d_q, d_k + d_k.transpose(0, 2, 1)))
        blocks.append(columns[:, row, col].T)
    jac = np.concatenate(blocks)
    return np.block([[jac.real, -jac.imag], [jac.imag, jac.real]])


def series(y, s):
    return np.linalg.solve(np.eye(len(y)) + y @ s, y)


def delta_admittance(z, s):
    return np.linalg.inv(z + s) - np.linalg.inv(z)


def recover_columns(u, subspace, load):
    s = subspace @ load @ subspace.T
    delta = series(u, s) - u
    compressed = subspace.T @ delta @ subspace
    eig, vectors = np.linalg.eigh(load)
    half = (vectors * np.sqrt(eig)) @ vectors.T
    compressed = half @ compressed @ half
    root = sqrtm(np.eye(len(load)) - 4 * np.linalg.inv(compressed))
    z = half @ (root - np.eye(len(load))) @ half / 2
    w = np.linalg.inv(z)
    return -delta @ subspace @ np.linalg.solve(w, np.linalg.inv(load) + w)


def check_series_topology():
    u = np.array([[1.3 + .2j, -.11 + .09j, .13],
                  [-.11 + .09j, .9 - .12j, .12 - .07j],
                  [.13, .12 - .07j, 1.1 + .15j]])
    modes = np.eye(3)
    first = modes[:, :2]
    second = modes[:, 2:]
    load1 = np.array([[.46, -.08], [-.08, .65]])
    load2 = np.array([[.72]])
    cols = np.column_stack((recover_columns(u, first, load1),
                            recover_columns(u, second, load2)))
    changed = u + (.16 - .07j) * (second @ second.T)
    short_rank_load = first @ load1 @ first.T
    missing = (series(u, short_rank_load) - u) - (series(changed, short_rank_load) - changed)
    q = np.eye(3) + u + .4 * np.eye(3)
    k = np.sqrt(2) * np.eye(3)
    old_tail = .4 * np.eye(3)
    alternate_tail = old_tail + u - changed
    shallow = series(u + old_tail, short_rank_load) - (u + old_tail)
    shallow_alt = series(changed + alternate_tail, short_rank_load) - (changed + alternate_tail)
    deep = series(u, np.eye(3)) - u
    deep_alt = series(changed, np.eye(3)) - changed
    result = {
        "port_column_relative_error": float(np.linalg.norm(cols - u) / np.linalg.norm(u)),
        "missing_direction_delta_difference": float(np.linalg.norm(missing)),
        "shallow_raw_wave_difference": float(np.linalg.norm(wave(q, k, shallow) - wave(q, k, shallow_alt))),
        "deep_raw_wave_difference": float(np.linalg.norm(wave(q, k, deep) - wave(q, k, deep_alt))),
        "alternative_tail_min_conductance": float(np.linalg.eigvalsh(alternate_tail.real)[0]),
    }
    assert result["port_column_relative_error"] < 1e-12
    assert result["missing_direction_delta_difference"] < 1e-12
    assert result["shallow_raw_wave_difference"] < 1e-12
    assert result["deep_raw_wave_difference"] > 1e-3
    assert result["alternative_tail_min_conductance"] > 0
    return result


def check_load_selection():
    maximum = 2.3
    real_margin = .31
    s_threshold = np.hypot(real_margin, maximum) - real_margin
    reactive = np.sqrt(maximum**2 - real_margin**2)
    z = np.diag([real_margin + 1j * reactive, real_margin - 1j * reactive])
    contraction = z @ np.linalg.inv(z + s_threshold * np.eye(2))
    off_diagonal = np.array([[0, 1], [1, 0]])
    input_change = off_diagonal - contraction.T @ off_diagonal @ contraction
    tight_amplification = np.linalg.norm(off_diagonal) / np.linalg.norm(input_change)

    endpoint = 8.0
    ratio = endpoint / (1 + np.sqrt(2) * (1 + endpoint))
    weight1 = (1 + ratio)**2 / ratio / (endpoint - ratio)
    weight2 = (1 + endpoint)**2 / endpoint / (endpoint - ratio)
    profiled = (np.sqrt(2) + (1 + np.sqrt(2)) / endpoint)**2 - 1
    assert abs(tight_amplification - 2) < 1e-12
    assert abs(profiled - (weight1 + weight2)) < 1e-12
    return {
        "normalized_threshold": float(s_threshold / maximum),
        "exact_inverse_amplification_at_threshold": float(tight_amplification),
        "upper_level_over_M": endpoint,
        "lower_level_over_M": float(ratio),
        "lower_integration_fraction": float(weight1 / (weight1 + weight2)),
        "two_level_standard_deviation_over_reference": float(profiled),
    }


def covariance_metrics(z, q, k, standards, loads, compensation):
    inputs = np.array([delta_admittance(z, s) + h for s, h in zip(loads, compensation)])
    anchor_r = np.linalg.qr(chart_tangent(q, k, standards), mode="r")
    predicted_tangent = chart_tangent(q, k, inputs)
    d = len(predicted_tangent)
    calibration = solve_triangular(anchor_r.T, predicted_tangent.T, lower=True).T / 2
    covariance = np.eye(d) + calibration @ calibration.T
    basis = symmetric_basis(len(z)).astype(complex)
    physics = []
    u = np.linalg.inv(z)
    for s, x in zip(loads, inputs):
        v = np.linalg.inv(z + s)
        left = k @ np.linalg.inv(q + x)
        physics.append(-left @ (u @ basis @ u - v @ basis @ v) @ left.T)
    jac = np.stack(physics, axis=1)
    jac = np.array([pack(tangent) for tangent in np.r_[jac, 1j * jac]]).T
    whitened = solve_triangular(cholesky(covariance, lower=True), jac, lower=True)
    upper = np.linalg.qr(whitened, mode="r")
    covariance_root = solve_triangular(upper, np.eye(len(upper)))
    receiver_upper = np.linalg.qr(jac, mode="r")
    receiver_root = solve_triangular(receiver_upper, np.eye(len(receiver_upper)))
    z_covariance = covariance_root @ covariance_root.T
    z_receiver_covariance = receiver_root @ receiver_root.T
    z_factor = np.sqrt(eigvalsh(z_covariance, z_receiver_covariance)[-1])
    return {
        "wave_rms_factor": float(np.sqrt(np.mean(np.diag(covariance)))),
        "wave_worst_direction_factor": float(np.sqrt(np.linalg.eigvalsh(covariance)[-1])),
        "z_standard_deviation_per_real_wave_noise": float(np.linalg.norm(covariance_root) / np.sqrt(len(upper))),
        "z_worst_direction_calibration_factor": float(z_factor),
    }


def check_compensation():
    nominal = np.array([[.26 + .065j, .023 + .021j], [.023 + .021j, .36 - .07j]])
    perturbation = np.array([[.20 + .09j, -.03 + .06j], [-.03 + .06j, -.13 - .045j]])
    eye = np.eye(2)
    bridge = np.array([1., -1.])
    standards = np.array([0 * eye, eye, 2 * eye, np.diag([.47, 1.55]),
                          .65 * eye + .47 * np.outer(bridge, bridge)])
    loads = np.array([.51 * eye, 1.63 * eye])
    compensation = np.array([target - delta_admittance(nominal, s)
                             for target, s in zip(standards[:2], loads)])
    minimum_conductance = min(np.linalg.eigvalsh(y.real)[0] for y in compensation)
    assert minimum_conductance > 0
    k = np.sqrt(2) * np.diag([.79 * np.exp(.22j), .66 * np.exp(-.28j)])
    samples = []
    for value in np.linspace(-.65, .65, 53):
        z = nominal + value * perturbation
        assert np.linalg.eigvalsh(z.real)[0] > 0
        q = eye + np.linalg.inv(z) + np.array([[.14, -.035], [-.035, .19]])
        samples.append({
            "relative_nominal_impedance_error": float(np.linalg.norm(z - nominal) / np.linalg.norm(nominal)),
            "perturbation_scale": float(value),
            "series_only": covariance_metrics(z, q, k, standards, loads, np.zeros_like(compensation)),
            "compensated_series": covariance_metrics(z, q, k, standards, loads, compensation),
        })
    at_nominal = samples[len(samples) // 2]
    assert at_nominal["compensated_series"]["wave_worst_direction_factor"] <= np.sqrt(1.25) + 1e-12
    assert at_nominal["compensated_series"]["z_worst_direction_calibration_factor"] <= np.sqrt(1.25) + 1e-12
    return {
        "anchor_repeats_per_state": 4,
        "series_repeats_per_state": 1,
        "minimum_compensation_conductance": float(minimum_conductance),
        "nominal": at_nominal,
        "samples": samples,
    }


def check_loaded_tangent():
    rng = np.random.default_rng(9715)
    n, p = 15, 3
    mass = np.diag(np.repeat(np.linspace(.6, 1.4, 5), 3))
    half = np.sqrt(mass)
    h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    green = np.linalg.solve(half, ((h + h.T) / 100) @ half)
    x = block_diag(*[np.diag([.25, .34, .22]) + .06j * np.eye(3)] * 5)
    tensor = np.array([[.10 + .01j, .023j, .04], [.023j, .07, -.033], [.04, -.033, -.06]])
    dx = block_diag(*[v * tensor for v in np.linspace(.2, .7, 5)])
    b = (rng.normal(size=(n, p)) + 1j * rng.normal(size=(n, p))) / 15
    c = -b.T @ mass
    b0 = np.diag([1.4 + .1j, 1.1 + .18j, 1.2 - .2j])

    def field(coefficient):
        x_now = x + coefficient * dx
        operator = np.eye(n) - x_now @ green
        current = np.linalg.solve(operator, x_now @ b)
        return b0 + c @ current, b + green @ current, operator

    z, e, operator = field(0.)
    dz = -e.T @ mass @ dx @ e
    dz_direct = c @ np.linalg.solve(operator, dx @ e)
    u = np.linalg.inv(z)
    tail = .16 * np.eye(p)
    q = 1.14 * np.eye(p) + u + tail
    k = 1.15 * np.eye(p)
    vector = np.array([1., 0., -1.])
    bridge = (.2 + .35j) * np.outer(vector, vector)
    proximal = np.diag([.4, .1, .08])
    distal = np.diag([.25, .35, .6])
    shunt = .12 * np.eye(p)

    def network(zx, tangent=None):
        ux = np.linalg.inv(zx)
        y_deep = series(ux + bridge, distal)
        y_near = series(y_deep + tail, proximal)
        d = y_near + shunt - ux - tail
        if tangent is None:
            return wave(q, k, d)
        du = -ux @ tangent @ ux
        le = np.linalg.inv(np.eye(p) + (ux + bridge) @ distal)
        ln = np.linalg.inv(np.eye(p) + (y_deep + tail) @ proximal)
        dd = ln @ le @ du @ le.T @ ln.T - du
        left = k @ np.linalg.inv(q + d)
        return -left @ dd @ left.T

    computed = network(z, dz)
    step = 2e-5
    difference = (network(field(step)[0]) - network(field(-step)[0])) / (2 * step)
    error = np.linalg.norm(computed - difference) / np.linalg.norm(computed)
    relative = np.linalg.norm(dz - dz_direct) / np.linalg.norm(dz)
    assert error < 3e-8
    assert relative < 2e-13
    return {"loaded_raw_wave_centered_difference_relative_error": float(error),
            "reciprocal_tangent_relative_error": float(relative)}


def make_figure(report, output):
    import matplotlib.pyplot as plt

    samples = report["compensation"]["samples"]
    x = np.array([v["perturbation_scale"] for v in samples])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1))
    metrics = ["wave_worst_direction_factor", "z_standard_deviation_per_real_wave_noise"]
    labels = ["Worst-direction raw-wave noise factor", "RMS impedance error per unit receiver noise"]
    for ax, metric, label in zip(axes, metrics, labels):
        for key, name, color in [("series_only", "Series only", "#a94232"),
                                 ("compensated_series", "Series + known shunt", "#236d83")]:
            ax.plot(x, [v[key][metric] for v in samples], color=color, linewidth=2.3, label=name)
        ax.axvline(0, color="#737e85", linewidth=.8, linestyle=":")
        ax.grid(alpha=.21)
        ax.set(xlabel="Impedance perturbation scale", ylabel=label, yscale="log")
    axes[0].axhline(2, color="#465159", linestyle="--", linewidth=1, label="Factor of 2")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(pad=1.3)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"series_topology": check_series_topology(), "load_selection": check_load_selection(),
              "compensation": check_compensation(), "loaded_tangent": check_loaded_tangent()}
    (args.output / "numerical_results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    make_figure(report, args.output / "noise_design.png")
    print(json.dumps({**report, "compensation": report["compensation"]["nominal"]}, indent=2))


if __name__ == "__main__":
    main()
