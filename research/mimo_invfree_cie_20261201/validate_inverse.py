"""Implementation-side numerical self-checks on an analytic development fixture."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.special import hankel1

from inverse_methods import ARMS, Fit
from native_cie import NativeModel
from run_inverse import OPTIONS, run_arm


def fixture(side=32, probes=16):
    theta = 2 * np.pi * (np.arange(probes) + 0.5) / probes
    position = 1.48 * np.column_stack([np.cos(theta), np.sin(theta)])
    distance = np.linalg.norm(position[:, None, :] - position, axis=2)
    np.fill_diagonal(distance, 1)
    k = 2 * np.pi * 400e6 / 3e8
    goo = 0.25j * hankel1(0, k * distance)
    np.fill_diagonal(goo, 0.25j)
    coupling = np.full(probes, np.sqrt(0.07))
    launch = 1 / np.sqrt(probes)
    data = dict(
        observation_id="analytic_debug", object_id="analytic_debug", coarse_side=side,
        domain_width=2.0, wavenumber=k, port_positions=position, Goo=goo,
        d_nominal=np.full(probes, -0.060j), raw_obs=np.eye(probes, dtype=complex),
        rx_coupling=coupling, incident_amplitude=launch, raw_sigma=0.03 / probes,
        noise_fraction=0.03,
    )
    model = Fit(data, "blind", OPTIONS)
    axes = model.current.centers
    x = 2.1 * np.exp(-8 * ((axes[:, 0] + 0.23)**2 + (axes[:, 1] - 0.15)**2))
    d = 0.16 * np.cos(2 * theta) - 1j * (0.051 + 0.02 * np.sin(theta)**2)
    h, _ = model.current.state(x)
    signal, _ = model.response(goo + h, d)
    rng = np.random.default_rng(8324)
    noise = (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)) / np.sqrt(2)
    data["raw_obs"] = signal + data["raw_sigma"] * noise
    return data, x, d, signal


def validate():
    public, x, d, signal = fixture(12, 8)
    rng = np.random.default_rng(9271)
    results = {}
    strict = dict(OPTIONS, current_rtol=2e-12, profile_pgtol=2e-11, profile_sweeps=35)
    for arm in ARMS:
        fit = Fit(public, arm, strict, d)
        q = fit.starting_point()
        q[:fit.n] = 0.25 + 0.5 * x
        if arm == "raw_profile":
            fit.profile_d = d.copy()
        direction = rng.normal(size=len(q))
        direction /= np.linalg.norm(direction)
        f, g, audit, d_estimate, *_ = fit.evaluate(q)
        step = 5e-5
        before = fit.evaluate(q - step * direction)[0]
        after = fit.evaluate(q + step * direction)[0]
        analytical = float(g @ direction)
        difference = (after - before) / (2 * step)
        error = abs(analytical - difference) / max(abs(analytical), abs(difference), 1e-9)
        results[arm] = dict(analytical=analytical, finite_difference=difference,
                            relative_gradient_difference=error, audit=audit)
        # The B direction is an inexact envelope and only graduates once the
        # independent projected-calibration stationarity audit is satisfactory.
        tolerance = 2e-2 if arm == "raw_profile" else 2e-4
        if error > tolerance:
            raise AssertionError(f"{arm} gradient relative error {error} above {tolerance}")
    fit = Fit(public, "blind", OPTIONS)
    h, total = fit.current.state(x)
    tau = fit.current.coeff * x / (1 - fit.current.coeff * x * fit.current.diagonal)
    rhs = tau[:, None] * fit.current.illumination
    exact_current = fit.current.direct_solve(tau, rhs)
    feedback_error = np.linalg.norm(h - fit.current.illumination.T @ exact_current) / np.linalg.norm(h)
    results["fft_direct_feedback_relative_error"] = float(feedback_error)
    if feedback_error > 1e-7:
        raise AssertionError(f"FFT/direct feedback relative difference {feedback_error}")
    clean = dict(public, raw_obs=signal)
    for arm in ("implicit", "implicit_gls", "explicit"):
        fit = Fit(clean, arm, OPTIONS)
        _, _, audit, recovered, *_ = fit.evaluate(x)
        results[f"noiseless_{arm}_d_absolute_max"] = float(np.max(abs(recovered - d)))
        results[f"noiseless_{arm}_raw_fit"] = audit["raw_relative_fit"]
        if np.max(abs(recovered - d)) > 1e-8:
            raise AssertionError(f"Noiseless {arm} did not eliminate d")
    fixed_fit = Fit(clean, "oracle", OPTIONS, d)
    adapted = NativeModel(fixed_fit, d, lambda *_: None)
    native_green = adapted.green.apply(np.eye(fixed_fit.n, dtype=complex))
    native_current = solve(np.eye(fixed_fit.n) - x[:, None] * native_green,
                           x[:, None] * adapted.E, check_finite=False)
    predicted = adapted.background + adapted.S @ native_current
    raw_error = np.linalg.norm(predicted - signal) / np.linalg.norm(signal)
    u = rng.normal(size=adapted.E.shape) + 1j * rng.normal(size=adapted.E.shape)
    v = rng.normal(size=adapted.E.shape) + 1j * rng.normal(size=adapted.E.shape)
    ga, gb = np.vdot(u, adapted.green.apply(v)), np.vdot(adapted.green.adjoint(u), v)
    adjoint_error = abs(ga - gb) / max(abs(ga), abs(gb), 1e-9)
    results["native_fixed_load_schur_raw_relative_error"] = float(raw_error)
    results["native_effective_green_adjoint_relative_error"] = float(adjoint_error)
    if raw_error > 1e-7 or adjoint_error > 1e-12:
        raise AssertionError(f"Native adapter physics: {raw_error=}, {adjoint_error=}")
    return results


def benchmark(seconds, output):
    results = {}
    for probes in (16, 24):
        public, _, d, _ = fixture(32, probes)
        for arm in ARMS:
            start = perf_counter()
            info, arrays = run_arm(public, arm, OPTIONS, seconds, d)
            small = {k: info[k] for k in (
                "status", "selected", "stop_reason", "optimizer_iterations", "budget_checks",
                "physics_counts", "method_counts", "wall_seconds", "cpu_seconds",
            )}
            results[f"r{probes}_{arm}"] = small
            print(probes, arm, info["status"], info["optimizer_iterations"],
                  round(perf_counter() - start, 3),
                  info["selected"] and round(info["selected"]["raw_relative_fit"], 5), flush=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--benchmark", type=Path)
    p.add_argument("--seconds", type=float, default=1.2)
    args = p.parse_args()
    result = validate()
    args.audit.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({arm: result[arm]["relative_gradient_difference"] for arm in ARMS}))
    if args.benchmark:
        benchmark(args.seconds, args.benchmark)


if __name__ == "__main__":
    main()
