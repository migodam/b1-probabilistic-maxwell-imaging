"""Two-shunt impedance lifting and common exact-state TM material inversion."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

from common_dir5 import HERE, WORKSPACE, limit_threads, save_npz, write_json

limit_threads()

import numpy as np
from scipy.linalg import sqrtm
from scipy.optimize import minimize

from rf_data import ACQUISITIONS, GAIN2, R

sys.path.insert(0, str(WORKSPACE / "research/mimo_invfree_cie_20261201"))
from inverse_physics import CurrentOperator
sys.path.pop(0)

ARMS = ("one_nominal", "one_offdiag", "two_50", "two_15", "three", "one_oracle")
SMOOTH = 1e-4
NOMINAL_SERIES = 9.0 + 1j


class BudgetReached(Exception):
    """Finished the common CPU prefix before the optimizer could finish."""


def reciprocal(matrix):
    return (matrix + matrix.T) / 2


def convert_waves(raw):
    r = raw.shape[-1]
    ident = np.eye(r)
    incident = 1 / np.sqrt(r * len(raw))
    s = raw / incident
    response = [R * (2 * np.linalg.solve(ident - state, ident) - ident) for state in s]
    return [reciprocal(state) for state in response], s


def shunted(antenna, g):
    return np.linalg.solve(np.eye(len(antenna)) + g * antenna, antenna)


def lift_impedance(diff, g):
    """Closed-form branch from the strictly accretive reciprocal antenna model."""
    discriminant = diff @ diff + 4 / g * diff
    return reciprocal((diff + np.asarray(sqrtm(discriminant), dtype=np.complex128)) / 2)


def recover(public, arm, true_drift=None):
    acquisition = arm if arm in ("two_50", "two_15", "three") else "one"
    measured_a, s = convert_waves(public[f"{acquisition}_power_waves"])
    count = len(measured_a[0])
    aperture = np.ones((count, count), dtype=bool)
    factors = []
    if acquisition == "one":
        if arm == "one_oracle":
            if true_drift is None:
                raise ValueError("The drift oracle requires its separate input")
            d = true_drift
        elif arm == "one_offdiag":
            np.fill_diagonal(aperture, False)
            d = np.zeros((count, count), complex)
        else:
            d = np.eye(count) * NOMINAL_SERIES
        estimate = measured_a[0] - d
    else:
        roots = []
        for loaded, state in zip(measured_a[1:], ACQUISITIONS[acquisition][1:], strict=True):
            g = float(public["conductances"][state])
            h = measured_a[0] - loaded
            antenna = lift_impedance(h, g)
            residual = np.linalg.norm(antenna - shunted(antenna, g) - h) / max(np.linalg.norm(h), 1e-30)
            t = np.linalg.solve(np.eye(count) + g * antenna, np.eye(count))
            norm_t = float(np.linalg.norm(t, 2))
            bound = 1 / (1 - norm_t**2) if norm_t < 1 else None
            factors.append(dict(g_S=g, equation_relative_defect=float(residual),
                                z_sensitivity_per_impedance_diff=bound, norm_T=norm_t,
                                reciprocal_sqrt_schur=count))
            roots.append(antenna)
        # Both estimates use the same open shot. The average is intentionally
        # a fixed, transparent three-state control with correlated noise.
        estimate = np.mean(roots, axis=0)
        d = measured_a[0] - estimate
    wave_gain = [float(2 * R * np.linalg.norm(np.linalg.solve(np.eye(count) - wave, np.eye(count)), 2)**2)
                 for wave in s]
    return estimate, aperture, d, dict(shunt_diagnostics=factors, wave_at_Z_norm_bounds_ohm=wave_gain,
                                     waves_to_z_system_solves=len(s), reference_bound_system_solves=len(s),
                                     acquired_states=len(s), source_shots=len(s) * count,
                                     normalized_total_incident_energy=1.0,
                                     antenna_min_dissipation=float(np.linalg.eigvalsh(
                                         (estimate + estimate.conj().T) / 2).min()))


def roughness(chi):
    side = round(np.sqrt(chi.size))
    patch = chi.reshape(side, side)
    dx, dy = np.diff(patch, axis=1), np.diff(patch, axis=0)
    grad = np.zeros_like(patch)
    grad[:, :-1] -= dx
    grad[:, 1:] += dx
    grad[:-1, :] -= dy
    grad[1:, :] += dy
    gamma = SMOOTH / len(chi)
    return float(gamma * (np.sum(dx**2) + np.sum(dy**2))), 2 * gamma * grad.ravel()


def solve_material(public, target, keep, deadline, iteration_max):
    side = int(public["side"])
    z_air = public["known_antenna_air"]
    model = CurrentOperator(side, float(public["domain_width"]), float(public["k"]), public["positions"],
                            rtol=2e-9, max_fft_iterations=10)
    denominator = (0.1 * np.linalg.norm(z_air)) ** 2
    snapshots = []
    best = None

    def objective(chi):
        nonlocal best
        if best is not None and process_time() >= deadline:
            raise BudgetReached
        feedback, tf = model.state(chi)
        antenna = z_air - 1j * GAIN2 * feedback
        residual = np.where(keep, antenna - target, 0)
        error = float(np.linalg.norm(residual)**2 / denominator)
        prior, gradient_prior = roughness(chi)
        value = error + prior
        grad = model.pullback(tf, 2j * GAIN2 * residual / denominator) + gradient_prior
        if best is not None and process_time() >= deadline:
            raise BudgetReached
        snapshots.append([value, error, prior, model.last_residual, process_time()])
        if best is None or value < best[0]:
            best = (value, chi.copy(), antenna.copy())
        return value, grad

    start = process_time()
    try:
        res = minimize(objective, np.zeros(side**2), jac=True, method="L-BFGS-B",
                       bounds=[(0, 20)] * side**2,
                       options=dict(maxiter=iteration_max, maxfun=2 * iteration_max, maxls=16,
                                    ftol=1e-11, gtol=2e-8))
        stop = str(res.message)
        iterations = int(res.nit)
    except BudgetReached:
        stop = "CPU prefix"
        iterations = None
    if best is None:
        raise RuntimeError("No qualified material evaluation")
    value, chi, calculated = best
    trace = np.asarray(snapshots)
    trace[:, -1] -= start
    return chi.reshape(side, side), calculated, trace, dict(
        stop=stop, material_iterations=iterations, accepted_evaluations=len(snapshots),
        selected_objective=value, max_physical_state_defect=model.max_relative_residual,
        counts=dict(model.count), prior_coefficient=SMOOTH,
        material_only_cpu_s=process_time() - start,
    )


def data_from(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def run_case(spec):
    path, out, oracle, seconds, maxiter, arms = spec
    case = path.stem
    rows = []
    # Rotate arm order within a case and each named noise view.
    shift = sum(case.encode()) % len(arms)
    for arm in arms[shift:] + arms[:shift]:
        target_path = out / case / f"{arm}.npz"
        receipt_path = target_path.with_suffix(".json")
        if target_path.exists() and receipt_path.exists():
            old = json.loads(receipt_path.read_text())
            if old["cpu_budget_s"] != seconds or old["iteration_cap"] != maxiter:
                raise RuntimeError(f"Incompatible paid prefix in {receipt_path}")
            rows.append(old)
            continue
        wall, cpu = perf_counter(), process_time()
        public = data_from(path)
        true_drift = None
        if arm == "one_oracle":
            if oracle is None:
                raise ValueError("Use --oracle with the isolated true-drift directory for this arm")
            true_drift = data_from(oracle / f"{case.rsplit('__', 1)[0]}.npz")["known_true_drift"]
        recover_wall, recover_cpu = perf_counter(), process_time()
        z, keep, d, rf = recover(public, arm, true_drift)
        rf["recovery_wall_s"] = perf_counter() - recover_wall
        rf["recovery_cpu_s"] = process_time() - recover_cpu
        chi, prediction, history, fit = solve_material(public, z, keep, cpu + seconds, maxiter)
        save_npz(target_path, material=chi, antenna_lifted=z, mask=keep, drift_lifted=d,
                 antenna_model=prediction, objective_trace=history)
        data = dict(observation=case, arm=arm, cpu_budget_s=seconds, iteration_cap=maxiter,
                    dtype="complex128/float64", processor="Apple Mac CPU", rf=rf, fit=fit,
                    wall_s=perf_counter() - wall, cpu_s=process_time() - cpu)
        write_json(receipt_path, data)
        rows.append(data)
    return case, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=HERE / "rf_inputs/public")
    parser.add_argument("--out", type=Path, default=HERE / "rf_online")
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--cpu", type=float, default=3)
    parser.add_argument("--maxiter", type=int, default=44)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS[:-1])
    args = parser.parse_args()
    files = sorted(args.public.glob("*.npz"))
    jobs = [(path, args.out, args.oracle, args.cpu, args.maxiter, tuple(args.arms)) for path in files]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for case, rows in pool.map(run_case, jobs):
            message = " ".join(f"{r['arm']}={r['fit']['accepted_evaluations']}" for r in rows)
            print(case, message, flush=True)


if __name__ == "__main__":
    main()
