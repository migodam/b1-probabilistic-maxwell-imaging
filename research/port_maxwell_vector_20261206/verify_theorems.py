#!/usr/bin/env python3
"""Reproduce three analytic diagnostics for polarization and reciprocal ports.

The ellipse exposes direction-dependent electrostatic shielding. The periodic
ladder makes the polarization cut compete with cuts within both rings. A
reciprocal resistive two-port tests how port feedback changes odd sensitivity.
The calculations use NumPy over closed-form models and include an adjoint
check, without full-wave or bench observations. Matplotlib is optional when
running with --skip-plot.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def ellipse_response(contrast):
    """Area-normalized principal-axis response for an ellipse with a:b = 3:1."""
    lx, ly = 0.25, 0.75
    return contrast / (1 + contrast * lx), contrast / (1 + contrast * ly)


def ellipse_check():
    contrast = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
    in_plane_x, in_plane_y = ellipse_response(contrast)
    np.testing.assert_allclose([in_plane_x[4], in_plane_y[4]], [2.0, 1.0])
    return {
        "semiaxes_ratio_a_to_b": [3, 1],
        "depolarization_factors_xy": [0.25, 0.75],
        "chi": contrast.tolist(),
        "m_tm_axial_leading": contrast.tolist(),
        "m_te_x": in_plane_x.tolist(),
        "m_te_y": in_plane_y.tolist(),
        "m_te_x_over_m_te_y_at_chi_4": float(in_plane_x[4] / in_plane_y[4]),
    }


def periodic_cut(m, q, cross_weight):
    ring_weight = (1 - (q - 1) * cross_weight) / 2
    return np.minimum.reduce([
        m * (q - 1) * cross_weight**2,
        2 * ring_weight**2 + (q - 1) * cross_weight**2,
        2 * q * ring_weight**2,
    ])


def cut_edge_counts(num_vertices, edges):
    """Enumerate all cuts up to complement, fixing the last vertex outside."""
    masks = np.arange(1, 1 << (num_vertices - 1), dtype=np.uint64)
    shifts = np.arange(num_vertices, dtype=np.uint64)
    side = (masks[:, None] >> shifts) & 1
    starts, stops = np.array(edges).T
    return side[:, starts] != side[:, stops]


def ring_edges(num_vertices, offset=0):
    return [(offset + j, offset + (j + 1) % num_vertices) for j in range(num_vertices)]


def ladder_optimum(m):
    # The middle branch is convex, so its maximum is at one of its crossings.
    crossings = np.array([1 / (1 + np.sqrt(2 * (m - 1))), 1 / (1 + np.sqrt(2))])
    candidates = periodic_cut(m, 2, crossings)
    best = int(np.argmax(candidates))
    return {
        "m": m,
        "c_over_b": float(crossings[best]),
        "kappa_cut_over_b_squared": float(candidates[best]),
        "first_crossing_c_over_b": float(crossings[0]),
        "second_crossing_c_over_b": float(crossings[1]),
        "first_crossing_kappa_over_b_squared": float(candidates[0]),
        "second_crossing_kappa_over_b_squared": float(candidates[1]),
    }


def verify_periodic_cuts(q, sizes):
    checks = []
    for m in sizes:
        ring = [edge for layer in range(q) for edge in ring_edges(m, offset=layer * m)]
        across = [
            (j + lhs * m, j + rhs * m)
            for j in range(m) for lhs in range(q) for rhs in range(lhs + 1, q)
        ]
        crossed = cut_edge_counts(q * m, ring + across)
        ring_counts = crossed[:, :len(ring)].sum(axis=1)
        cross_counts = crossed[:, len(ring):].sum(axis=1)
        degree_across = q - 1
        # Sample the entire allowed fraction of budget spent on cross edges.
        cross_fractions = np.unique([
            0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0,
            degree_across / (degree_across + np.sqrt(2 * (m - 1) * degree_across)),
            degree_across / (degree_across + np.sqrt(2)),
        ])
        cross_weights = cross_fractions / degree_across
        ring_weights = (1 - cross_fractions) / 2
        all_cut_costs = (
            ring_counts[:, None] * ring_weights**2 + cross_counts[:, None] * cross_weights**2
        )
        enumerated = all_cut_costs.min(axis=0)
        expected = periodic_cut(m, q, cross_weights)
        np.testing.assert_allclose(enumerated, expected, rtol=0, atol=1e-14)
        checks.append({
            "m": m,
            "cuts_up_to_complement": len(crossed),
            "c_over_b": cross_weights.tolist(),
            "enumerated_kappa_over_b_squared": enumerated.tolist(),
            "max_absolute_formula_error": float(np.max(np.abs(enumerated - expected))),
        })
    return checks


def graph_checks():
    ring_checks = []
    for n in range(3, 9):
        # Exact equal incident budgets force uniform weights for odd n and
        # permit alternating weights for even n.
        first_weight = np.linspace(0, 1, 33) if n % 2 == 0 else np.array([0.5])
        weights = np.stack([first_weight, 1 - first_weight], axis=1)[:, np.arange(n) % 2]
        np.testing.assert_allclose(weights + np.roll(weights, 1, axis=1), 1)
        cost = (cut_edge_counts(n, ring_edges(n)) @ (weights**2).T).min(axis=0)
        np.testing.assert_allclose(cost, 2 * np.minimum(first_weight, 1 - first_weight)**2)
        ring_checks.append({
            "n": n,
            "weight_allocations_checked": len(first_weight),
            "max_kappa_over_b_squared": float(cost.max()),
        })

    # The first-crossing value is increasing from m=6 onward. Differentiating
    # m/(1+sqrt(2(m-1)))^2 gives positive slope when sqrt(2(m-1)) > 2.
    optimums = [ladder_optimum(m) for m in (3, 4, 5, 6, 7, 8, 32, 64)]
    for optimum in optimums:
        if optimum["m"] >= 6:
            assert optimum["first_crossing_kappa_over_b_squared"] > (
                optimum["second_crossing_kappa_over_b_squared"]
            )
    return {
        "per_mode_amplitude_budget_b": 1,
        "ladder": "Two cycle graphs of length m with one rung per corresponding vertex pair",
        "ladder_ring_edge_amplitude_a": "(1-c)/2",
        "ladder_cut_formula": "min(m*c**2, 2*a**2+c**2, 4*a**2)",
        "ladder_exhaustive_checks": verify_periodic_cuts(2, range(3, 8)),
        "ladder_optimums": optimums,
        "ladder_integer_threshold_for_first_crossing_optimum": 6,
        "complete_graph_at_each_site_q_layers": "a=(1-(q-1)*c)/2",
        "complete_graph_at_each_site_cut_formula": "min(m*(q-1)*c**2, 2*a**2+(q-1)*c**2, 2*q*a**2)",
        "three_layer_exhaustive_checks": verify_periodic_cuts(3, range(3, 6)),
        "single_cycle_equal_incident_budget_checks": ring_checks,
    }


def port_checks():
    z_background = np.diag([2.0, 3.0])
    u_background = np.linalg.inv(z_background)
    h = 0.4
    step = 1e-5
    output = []
    for name, shift in (("enhanced", -0.25), ("suppressed", 0.25)):
        diag_update = shift * z_background.diagonal()
        even_impedances = z_background.diagonal() + diag_update

        def states(t):
            update = np.diag(diag_update) + np.array([[0.0, t * h], [t * h, 0.0]])
            loaded = z_background + update
            delta_u = np.linalg.inv(loaded) - u_background
            delta_u_no_feedback = -u_background @ update @ u_background
            return update, loaded, delta_u, delta_u_no_feedback

        worst_identity_error = 0.0
        worst_parity_error = 0.0
        for t in (0.0, 0.25, 0.5, 1.0):
            update, loaded, delta_u, no_feedback = states(t)
            negative_u = states(-t)[2]
            expected_feedback = -(u_background @ update) @ delta_u
            identity_error = delta_u - no_feedback - expected_feedback
            parity_error = delta_u - np.diag([1, -1]) @ negative_u @ np.diag([1, -1])
            np.testing.assert_allclose(loaded, loaded.T, rtol=0, atol=1e-14)
            np.testing.assert_allclose(identity_error, 0, rtol=0, atol=1e-14)
            np.testing.assert_allclose(parity_error, 0, rtol=0, atol=1e-14)
            worst_identity_error = max(worst_identity_error, float(np.max(np.abs(identity_error))))
            worst_parity_error = max(worst_parity_error, float(np.max(np.abs(parity_error))))

        at_pos_step, at_neg_step = states(step), states(-step)
        exact_slope = -h / np.prod(even_impedances)
        no_feedback_slope = -h / np.linalg.det(z_background)
        finite_diff_slope = (at_pos_step[2][0, 1] - at_neg_step[2][0, 1]) / (2 * step)
        finite_diff_no_feedback = (at_pos_step[3][0, 1] - at_neg_step[3][0, 1]) / (2 * step)
        expected_ratio = 1 / np.prod(1 + diag_update / z_background.diagonal())
        np.testing.assert_allclose(finite_diff_slope, exact_slope, rtol=1e-10, atol=0)
        np.testing.assert_allclose(finite_diff_no_feedback, no_feedback_slope, rtol=1e-10, atol=0)
        np.testing.assert_allclose(exact_slope / no_feedback_slope, expected_ratio, atol=1e-14)

        # Affine interpolation of the two positive definite endpoint matrices
        # preserves passivity for the full real interval [-1, 1].
        min_eigenvalue = min(np.linalg.eigvalsh(states(t)[1])[0] for t in (-1, 1))
        assert min_eigenvalue > 0
        output.append({
            "response": name,
            "d_z_diagonal": diag_update.tolist(),
            "smallest_loaded_resistance_eigenvalue_over_t_in_minus1_to_1": float(min_eigenvalue),
            "co_delta_u_diagonal_at_t_plus_and_minus_1": states(1)[2].diagonal().tolist(),
            "cross_delta_u_at_t_plus_1": float(states(1)[2][0, 1]),
            "cross_delta_u_at_t_minus_1": float(states(-1)[2][0, 1]),
            "cross_derivative_at_zero": float(exact_slope),
            "cross_derivative_no_feedback_at_zero": float(no_feedback_slope),
            "cross_derivative_finite_difference": float(finite_diff_slope),
            "cross_derivative_no_feedback_finite_difference": float(finite_diff_no_feedback),
            "derivative_ratio": float(expected_ratio),
            "max_feedback_identity_absolute_error": worst_identity_error,
            "max_parity_absolute_error": worst_parity_error,
        })
    assert output[0]["derivative_ratio"] > 1 > output[1]["derivative_ratio"]
    return {
        "basis": "even, odd reflection parity",
        "z_background": z_background.tolist(),
        "d_z_cross_term": "t*h",
        "h": h,
        "finite_difference_step": step,
        "cases": output,
    }


def adjoint_check():
    """Check a reciprocal complex block with weights, masks and a raw-wave LFT."""
    rng = np.random.default_rng(20261206)

    def complex_draw(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    scale = np.sqrt(np.linspace(0.6, 1.4, 6))
    metric = np.diag(scale**2)
    density = 0.04 * complex_draw((6, 3))
    drive = density / scale[:, None]
    receive = -drive.T @ metric
    normalized_green = 0.07 * complex_draw((6, 6))
    normalized_green = (normalized_green + normalized_green.T) / 2
    open_green = normalized_green * scale[None, :] / scale[:, None]
    z_background = np.diag([0.9 + 0.1j, 1.0 - 0.2j, 1.4 + 0.3j])
    u_background = np.linalg.inv(z_background)
    drive_v = drive @ u_background
    receive_v = -u_background @ receive
    green_v = open_green - drive @ u_background @ receive
    x = -1j * np.linspace(0.2, 0.7, 6)
    direction = rng.normal(size=6)
    direction /= np.linalg.norm(direction)
    delta_x = -1j * direction[:, None]
    white = np.diag([1.1, 1.25, 0.75, 2.0])
    rows, cols = np.array([0, 0, 1, 2]), np.array([0, 2, 1, 2])
    wave_offset = np.diag([-0.10, 0.13, 0.20]).astype(np.complex128)
    wave_c = np.diag([0.3 + 0.1j, 0.5, -0.6j])
    wave_a = np.eye(3) + wave_offset @ wave_c
    y = 0.01 * complex_draw((len(rows),))

    def evaluate(material):
        a = np.eye(6) - material[:, None] * green_v
        j = np.linalg.solve(a, material[:, None] * drive_v)
        admittance = receive_v @ j
        right = np.linalg.inv(np.eye(3) + wave_c @ admittance)
        wave = (wave_a @ admittance + wave_offset) @ right
        return a, j, wave, right

    a, j, wave, right = evaluate(x)
    electric = drive_v + green_v @ j
    left = wave_a - wave @ wave_c

    def observed_tangent(current):
        tangent = left @ receive_v @ current @ right
        return white @ tangent[rows, cols]

    def observed_adjoint(test):
        full = np.zeros((3, 3), dtype=np.complex128)
        full[rows, cols] = white.conj().T @ test
        return receive_v.conj().T @ left.conj().T @ full @ right.conj().T

    h, z = complex_draw((6, 3)), complex_draw((len(rows),))
    test_left = np.vdot(observed_tangent(h), z)
    test_right = np.vdot(h, observed_adjoint(z))
    dot_error = abs(test_left - test_right) / (abs(test_left) + abs(test_right))
    residual = white @ (wave[rows, cols] - y)
    lam = np.linalg.solve(a.conj().T, observed_adjoint(residual))
    derivative = np.vdot(lam, delta_x * electric).real
    tangent_j = np.linalg.solve(a, delta_x * electric)
    tangent_derivative = np.vdot(residual, observed_tangent(tangent_j)).real

    def loss(material):
        predicted = evaluate(material)[2][rows, cols]
        return np.linalg.norm(white @ (predicted - y))**2 / 2

    steps = [1e-2, 1e-3, 1e-4, 1e-5]
    fd_errors = [
        abs(
            (loss(x - 1j * step * direction) - loss(x + 1j * step * direction)) / (2 * step)
            - derivative
        )
        for step in steps
    ]
    reciprocity_error = np.linalg.norm(receive_v @ j - (receive_v @ j).T)
    np.testing.assert_allclose(derivative, tangent_derivative, rtol=1e-12, atol=1e-14)
    assert dot_error < 1e-12 and reciprocity_error < 1e-12 and min(fd_errors) < 1e-10
    return {
        "complex_dot_relative_error": float(dot_error),
        "material_jvp_vjp_absolute_error": float(abs(derivative - tangent_derivative)),
        "admittance_reciprocity_absolute_error": float(reciprocity_error),
        "centered_fd_steps": steps,
        "centered_fd_absolute_errors": fd_errors,
    }


def save_figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#243045",
        "axes.edgecolor": "#617085",
        "grid.color": "#dce3ec",
        "legend.frameon": False,
    })
    fig, (ellipse_ax, graph_ax) = plt.subplots(1, 2, figsize=(11.2, 4.0), layout="constrained")
    contrast = np.linspace(0, 8, 401)
    response_x, response_y = ellipse_response(contrast)
    ellipse_ax.plot(contrast, contrast, "--", color="#485568", label=r"TM axial leading term $\chi$")
    ellipse_ax.plot(contrast, response_x, lw=2.1, color="#146178", label=r"TE, long axis $L_x=1/4$")
    ellipse_ax.plot(contrast, response_y, lw=2.1, color="#a33e32", label=r"TE, short axis $L_y=3/4$")
    ellipse_ax.set(title="Quasi-static 3:1 ellipse", xlabel=r"Susceptibility $\chi$",
                   ylabel="Area-normalized response", xlim=(0, 8), ylim=(0, 8.4))
    ellipse_ax.legend(loc="upper left")

    cross_weights = np.linspace(0, 1, 1001)
    colors = {8: "#a33e32", 32: "#146178", 64: "#664da2"}
    graph_ax.axhline(0.5, color="#485568", ls="--", label="Uniform single ring")
    for m in (64, 32, 8):
        optimum = ladder_optimum(m)
        graph_ax.plot(cross_weights, periodic_cut(m, 2, cross_weights), lw=2,
                      label=fr"Ladder, $m={m}$", color=colors[m])
        graph_ax.scatter(optimum["c_over_b"], optimum["kappa_cut_over_b_squared"],
                         s=35, color=colors[m], edgecolors="white", linewidths=0.8, zorder=5)
    graph_ax.set(title="Periodic dual-polarization ladder", xlabel=r"Relative rung amplitude $c/b$",
                 ylabel=r"Minimum cut $\kappa_{\mathrm{cut}}/b^2$", xlim=(0, 1), ylim=(0, 0.55))
    graph_ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.65))

    for axis in (ellipse_ax, graph_ax):
        axis.grid(axis="y", linewidth=0.8)
        axis.set_axisbelow(True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--skip-plot", action="store_true", help="Run checks without Matplotlib.")
    args = parser.parse_args()
    results = {
        "scope": "Analytic reference models and finite algebra checks, without full-wave or bench data.",
        "ellipse": ellipse_check(),
        "graph": graph_checks(),
        "reciprocal_two_port": port_checks(),
        "weighted_raw_wave_adjoint": adjoint_check(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "theorem_checks.json"
    result_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result_path)
    if not args.skip_plot:
        figure_path = args.output_dir / "vector_port_diagnostics.png"
        save_figure(figure_path)
        print(figure_path)


if __name__ == "__main__":
    main()
