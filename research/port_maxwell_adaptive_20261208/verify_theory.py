"""Replay the port-matrix identities and, optionally, the recorded pilot decisions."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import eigvalsh, sqrtm


SEED = 7001
SIZES = (2, 3, 5)
MARGINS = (0.01, 0.1, 1.0, 4.0)


def herm(matrix):
    return (matrix + matrix.conj().T) / 2


def port_checks():
    rng = np.random.default_rng(SEED)
    checks = poisson_integral_check()
    checked_roots = 0
    checked_pairs = 0
    worst_root_fraction = 0.0
    worst_scalar_error = 0.0
    worst_tail_error = 0.0
    smallest_guard_margin = math.inf
    smallest_commutator = math.inf
    for n in SIZES:
        eye = np.eye(n)
        series_root = np.diag(np.linspace(0.8, 1.3, n)) + 0.08 * np.ones((n, n))
        series = series_root @ series_root
        for m in MARGINS:
            bound = (math.sqrt(m + 1) - math.sqrt(m)) ** 2 / (2 * m + 1)
            y = math.sqrt(m * (m + 1) + (2 * m + 1) * math.sqrt(m * (m + 1)))
            scalar_z = m + 1j * y
            attained = (1 / (1 + scalar_z) - 1 / scalar_z).real
            worst_scalar_error = max(worst_scalar_error, abs(attained - bound))
            for draw in range(130):
                h = rng.normal(size=(n, n))
                b = rng.normal(size=(n, n))
                z = m * eye + h @ h.T + 1j * (b + b.T)
                physical_z = series_root @ z @ series_root
                physical_d = np.linalg.inv(physical_z + series) - np.linalg.inv(physical_z)
                observed = eigvalsh(herm(physical_d), np.linalg.inv(series))[-1]
                smallest_guard_margin = min(smallest_guard_margin, bound - observed)
                commutator = np.linalg.norm(physical_z @ series - series @ physical_z)
                smallest_commutator = min(smallest_commutator, commutator)
                checked_pairs += 1
                if draw % 3:
                    continue
                delta = np.linalg.inv(z + eye) - np.linalg.inv(z)
                noise = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
                noise = 1e-7 * (noise + noise.T)
                measured = delta + noise
                inverse = np.linalg.inv(measured)
                root = np.asarray(sqrtm(eye - 4 * inverse), dtype=np.complex128)
                a = eigvalsh(herm(root))[0]
                inv_norm = np.linalg.norm(inverse, 2)
                error = np.linalg.norm(noise, 2)
                if inv_norm * error >= 1 or a <= 0:
                    continue
                q = 4 * inv_norm**2 * error / (1 - inv_norm * error)
                if q >= a * a:
                    continue
                radius = 0.5 * q / (a + math.sqrt(a * a - q))
                observed_error = np.linalg.norm((root - eye) / 2 - z, 2)
                worst_root_fraction = max(worst_root_fraction, observed_error / radius)
                checked_roots += 1
        l1, l2 = rng.uniform(0.1, 0.8, 2)
        h = rng.normal(size=(n, n))
        k1 = eye + h @ h.T
        h = rng.normal(size=(n, n))
        k2 = eye + h @ h.T
        coupling = l1 * k1 + l2 * k2
        tail_info = l1**2 * k1 + l2**2 * k2
        fisher = k1 + k2 - coupling @ np.linalg.solve(tail_info, coupling)
        covariance = (l2**2 * np.linalg.inv(k1) + l1**2 * np.linalg.inv(k2)) / (l1 - l2) ** 2
        worst_tail_error = max(worst_tail_error, np.linalg.norm(fisher @ covariance - eye))

    checks.update(
        seed=SEED, matrix_sizes=SIZES, dissipation_margins=MARGINS,
        noncommuting_impedance_series_pairs=checked_pairs,
        minimum_zs_minus_sz_frobenius=smallest_commutator,
        minimum_guard_minus_generalized_eigenvalue=smallest_guard_margin,
        max_scalar_attainment_error=worst_scalar_error,
        root_perturbations_meeting_bound_hypotheses=checked_roots,
        max_root_error_divided_by_bound=worst_root_fraction,
        max_free_tail_fisher_times_covariance_minus_identity=worst_tail_error,
    )
    assert smallest_guard_margin >= -1e-11 and smallest_commutator > 1e-9
    assert worst_scalar_error < 1e-12 and 0 < checked_roots and worst_root_fraction < 1
    assert worst_tail_error < 1e-9
    return checks


def poisson_integral_check():
    eye = np.eye(3)
    z = np.array([[1 + 2j, 0.25 - 0.71j, -0.23j], [0.25 - 0.71j, 1.8 + 0.94j, 0.4j],
                  [-0.23j, 0.4j, 1.24 - 0.8j]])
    v = z - 0.5 * eye

    def kernel(t):
        return herm(np.linalg.inv(v + 1j * t * eye)) / np.pi

    differences = []
    for shift in (0.5, 1.0, 1.5, 2.9):
        reconstructed, _ = quad_vec(lambda t: kernel(t) / (shift - 1j * t),
                                    -np.inf, np.inf, epsabs=1e-11)
        differences.append(np.linalg.norm(reconstructed - np.linalg.inv(v + shift * eye)))
    assert max(differences) < 1e-12
    return {"matrix_poisson_integral_max_error": max(differences)}


def schedule(n, decision_seconds=0.0):
    rho = 0.112 / 0.143
    elapsed = 16.0
    switch_time = 0.035 + n * 0.005
    net_all = elapsed - 8 * switch_time
    net_fine = net_all - 0.12 * elapsed
    available = net_fine - decision_seconds
    factor = math.sqrt((1 + rho) * net_all / available) if available > 0 else None
    return {
        "ports": n, "programmed_seconds": elapsed, "oracle_net_integration": net_all,
        "fine_net_without_decision": net_fine, "conditional_exact_snap_bound": math.sqrt(1 + rho),
        "equal_wall_exact_snap_bound": factor,
        "max_extra_seconds_for_sufficient_1p5_bound": net_fine - net_all * (1 + rho) / 2.25,
    }


def stats(values):
    return dict(zip(("minimum", "median", "maximum"), map(float, np.percentile(values, [0, 50, 100]))))


def check_shunts(z, series, loads, anchors, stored, summary):
    from network import SHUNT_STEP, series_delta, shunt_bank

    for j, resistance in enumerate(series):
        delta = series_delta(z, resistance)
        for i, anchor in enumerate(loads):
            target = anchor - delta
            nearest_grid = SHUNT_STEP * (np.round(target.real / SHUNT_STEP)
                                          + 1j * np.round(target.imag / SHUNT_STEP))
            lower = np.linalg.norm(target - nearest_grid)
            actual = shunt_bank(target)
            selected = (i == anchors[j])
            if selected:
                if np.max(np.abs(actual - stored[j])) > 1e-12:
                    raise ValueError("Stored shunt differs from the programming rule")
                actual = stored[j]
            distance = np.linalg.norm(target - actual)
            attained = bool(distance <= lower + 1e-10)
            summary["all_candidates"] += 1
            summary["all_at_lower_bound"] += int(attained)
            if selected:
                summary["selected_settings"] += 1
                summary["selected_at_lower_bound"] += int(attained)


def replay_decisions(directory):
    from network import Chart, calibrate, choose_compensations, positive_series_root

    rows = []
    shunt_distances = {}
    for filename in sorted(directory.glob("*.npz")):
        with np.load(filename, allow_pickle=False) as packet:
            ideal, loads, series = (packet[key] for key in ("ideal_loads", "actual_loads", "series"))
            n = series.shape[1]
            previous = packet["background_map"]
            pilots, loaded = packet["pilot_waves"], packet["pilot_loaded"]
            fixed, saved = packet["compensation"][1:3]
            z_fixed = packet["z_background"][:, :n, :n]
            z_adaptive = packet["pilot_impedance"]
            sigma, fine_sigma = float(packet["pilot_sigma"]), packet["precise_sigma"][2]
            reports = json.loads(str(packet["reports"]))
        for f, report in enumerate(reports):
            prior = Chart.from_matrix(previous[f])
            started = perf_counter()
            chart, _ = calibrate(ideal, loads, pilots[f], sigma, prior)
            fit_end = perf_counter()
            fallback = False
            try:
                z = positive_series_root(chart.inverse(loaded[f]) - fixed[f, 1], series[1])
                chosen, _ = choose_compensations(z, series, loads, chart, fine_sigma[0], fine_sigma[5:])
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                fallback = True
                chosen = fixed[f]
            elapsed = perf_counter() - started
            difference = float(np.max(np.abs(chosen - saved[f])))
            match = (fallback == (report["pilot_fallback"] is not None) and difference < 1e-12)
            row = {
                "observation": filename.stem, "frequency": report["frequency"], "ports": n,
                "recorded_pilot_and_simulated_wave_seconds": report["pilot_wall_seconds"],
                "coarse_wave_calibration_seconds": fit_end - started,
                "root_and_shunt_selection_seconds": elapsed - (fit_end - started),
                "replayed_decision_seconds": elapsed, "fallback": fallback,
                "matched_saved_selection": match, "max_compensation_difference": difference,
                "equal_wall_exact_snap_bound": schedule(n, elapsed)["equal_wall_exact_snap_bound"],
            }
            rows.append(row)
            for name, z, anchors, settings in (
                    ("fixed", z_fixed[f], report["fixed_design"]["anchors"], fixed[f]),
                    ("adaptive", z_adaptive[f], report["adaptive_design"]["anchors"], saved[f])):
                summary = shunt_distances.setdefault(f"{n}_{name}", {
                    "all_candidates": 0, "all_at_lower_bound": 0,
                    "selected_settings": 0, "selected_at_lower_bound": 0,
                })
                check_shunts(z, series, loads, anchors, settings, summary)
    if not rows:
        raise ValueError(f"No saved pilot observations in {directory}")
    groups = {}
    for n in sorted({row["ports"] for row in rows}):
        group = [row for row in rows if row["ports"] == n]
        groups[str(n)] = {
            "observed_frequency_records": len(group),
            "matching_settings": sum(row["matched_saved_selection"] for row in group),
            "fallback_records": sum(row["fallback"] for row in group),
            "recorded_pilot_plus_simulation_seconds": stats([row["recorded_pilot_and_simulated_wave_seconds"] for row in group]),
            "replayed_decision_seconds": stats([row["replayed_decision_seconds"] for row in group]),
            "equal_wall_exact_snap_bound": stats([row["equal_wall_exact_snap_bound"] for row in group]),
        }
    return {"groups": groups, "frobenius_distance_to_programmed_shunts": shunt_distances, "records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legal", type=Path, help="replay the saved pilot waves in this directory")
    parser.add_argument("--output", type=Path, help="write the results to this JSON file")
    args = parser.parse_args()
    results = {"port_matrix_checks": port_checks(), "timing_model": [schedule(6), schedule(8)]}
    if args.legal:
        results["pilot_decision_replay"] = replay_decisions(args.legal)
    output = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
