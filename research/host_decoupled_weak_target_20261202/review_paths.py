"""Offline replay for material paths, physical descent and frozen projection checks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from review_fine import CASES, HERE, PRIOR, VIEWS, DenseTM, norm


def feature_weights(truth):
    feature = truth["feature_fraction"]
    surround = truth["annulus_fraction"]
    weights = feature / feature.sum() - surround / surround.sum()
    return weights, float(weights @ truth["chi_true"])


def event(trace):
    trace = np.asarray(trace, dtype=float)
    if trace.ndim != 1 or not np.all(np.isfinite(trace)):
        raise ValueError("The event scorer requires a finite one-dimensional path")
    possible = np.flatnonzero(trace >= .5)
    onset = int(possible[0]) if len(possible) else None
    erased = None
    if onset is not None:
        lost = (trace[:-2] < .25) & (trace[1:-1] < .25) & (trace[2:] < .25)
        indices = np.flatnonzero(lost & (np.arange(len(lost)) > onset))
        erased = int(indices[0]) if len(indices) else None
    return {
        "first_at_least_0p5": onset, "first_three_below_0p25": erased,
        "max": float(trace.max()), "last": float(trace[-1]),
    }


def real_ports(array):
    """Euclidean embedding that keeps every receiver-source phase."""
    array = np.asarray(array)
    return np.r_[array.real.ravel(), array.imag.ravel()]


class AuditWaves:
    def __init__(self, n, width, k, tx, rx):
        self.discrete = DenseTM(n, width, k, tx, rx, square=False)
        self.size = n * n
        ids = np.arange(self.size)
        self.green = self.discrete.green(ids, ids)
        self.eye = np.eye(self.size)

    def audit(self, chi):
        chi = np.asarray(chi, float).ravel()
        active = np.flatnonzero(chi)
        incident = self.discrete.incident
        port = self.discrete.port
        if not len(active):
            return np.zeros((port.shape[0], incident.shape[1]), complex), incident, port.T, np.zeros_like(incident)
        gg = self.green[np.ix_(active, active)]
        restricted = self.eye[:len(active), :len(active)] - gg * chi[active]
        factor = lu_factor(restricted, check_finite=False)
        rhs = np.column_stack((incident, port.T))
        internal = lu_solve(factor, rhs[active], check_finite=False)
        response = rhs + self.green[:, active] @ (chi[active, None] * internal)
        response[active] = internal
        e_tx, e_rx = np.split(response, [incident.shape[1]], axis=1)
        current = chi[:, None] * e_tx
        return port[:, active] @ current[active], e_tx, e_rx, current

    def port_only(self, chi):
        chi = np.asarray(chi, float).ravel()
        active = np.flatnonzero(chi)
        if not len(active):
            return np.zeros((self.discrete.port.shape[0], self.discrete.incident.shape[1]), complex)
        restricted = self.eye[:len(active), :len(active)] - self.green[np.ix_(active, active)] * chi[active]
        factor = lu_factor(restricted, check_finite=False)
        e_tx = lu_solve(factor, self.discrete.incident[active], check_finite=False)
        return self.discrete.port[:, active] @ (chi[active, None] * e_tx)


def tangent(direction, tx_response, rx_response):
    return rx_response.T @ (direction[:, None] * tx_response)


def frozen_projection_guard(model, chi, directions, online_basis, observed, sigma, online_direction=None,
                            step=1e-4, shrink=None):
    """Recompute port-space operator, its local directional derivative and leakage."""
    prediction, tx, rx, _ = model.audit(chi)
    scale = np.sqrt(2) / sigma
    directions = np.asarray(directions, dtype=float)
    host = np.column_stack([scale * real_ports(tangent(u, tx, rx)) for u in directions.T])
    basis = np.asarray(online_basis, dtype=float)
    if basis.shape[0] != host.shape[0]:
        raise ValueError("Projection and host columns must use the public whitened real port dimension")
    rank = basis.shape[1]
    shrink = np.ones(rank) if shrink is None else np.asarray(shrink, dtype=float)
    if shrink.shape != (rank,) or not np.all((shrink >= 0) & (shrink <= 1)):
        raise ValueError("Projection shrink factors require one element in [0,1] per vector")

    def project(data):
        strengths = shrink if data.ndim == 1 else shrink[:, None]
        return data - basis @ (strengths * (basis.T @ data))

    retained = basis @ (basis.T @ host)
    residual = scale * real_ports(prediction - observed)
    orth_error = norm(basis.T @ basis - np.eye(basis.shape[1]))
    spectral_identity = project(project(residual)) - project(residual)
    spectral_identity -= basis @ (shrink * (shrink - 1) * (basis.T @ residual))
    retained_relative = norm(project(retained)) / max(norm(retained), np.finfo(float).tiny)
    retained_expected = basis @ ((1 - shrink[:, None]) * (basis.T @ host))
    if online_direction is None:
        rng = np.random.default_rng(276147)
        online_direction = rng.standard_normal(np.shape(chi))
    direction = np.asarray(online_direction, dtype=float).ravel()
    length = norm(direction)
    if not length:
        raise ValueError("Projection derivative check requires a nonzero material direction")
    direction /= length
    raw_tan = scale * real_ports(tangent(direction, tx, rx))
    projected_tan = project(raw_tan)
    fd = []
    for h in (step, step / 2, step / 4):
        pp = model.port_only(chi + h * direction)
        pm = model.port_only(chi - h * direction)
        dp = scale * real_ports(pp - pm) / (2*h)
        fp = project(scale * real_ports(pp - observed))
        fm = project(scale * real_ports(pm - observed))
        fd.append({
            "h": h, "raw_relative_l2_error": norm(dp - raw_tan) / max(norm(raw_tan), np.finfo(float).tiny),
            "projected_absolute_error_scaled_by_raw_tangent": norm((fp - fm) / (2*h) - projected_tan) /
                max(norm(raw_tan), np.finfo(float).tiny),
            "projected_scalar_derivative_error": float(abs(
                (np.dot(fp, fp) - np.dot(fm, fm)) / (4*h) - np.dot(project(residual), projected_tan))),
        })
    return {
        "rank": rank, "host_column_count": int(host.shape[1]),
        "basis_orthonormal_l2_error": orth_error, "projector_spectral_identity_on_residual": norm(spectral_identity),
        "retained_subspace_leakage": retained_relative,
        "retained_subspace_leakage_error": norm(project(retained)-retained_expected) /
            max(norm(retained), np.finfo(float).tiny),
        "residual_noise_trace": float(host.shape[0] - np.sum(2 * shrink - shrink**2)),
        "all_host_column_leakage": norm(project(host)) / max(norm(host), np.finfo(float).tiny),
        "projection_spectrum": np.linalg.svd(host, compute_uv=False).tolist(),
        "recomputed_raw_whitened_residual_norm": norm(residual),
        "recomputed_projected_whitened_residual_norm": norm(project(residual)),
        "direction_raw_derivative_norm": norm(raw_tan),
        "direction_projected_derivative_norm": norm(projected_tan),
        "finite_difference": fd,
    }


def evidence_for_prior(prior):
    comparisons = {}
    with (prior / "results" / "erasure.csv").open() as source:
        published_events = {(r["case"], r["aperture"], r["method"]): r for r in csv.DictReader(source)}
    with (prior / "results" / "gradients.csv").open() as source:
        published_signs = {(r["case"], r["aperture"], r["method"], int(r["step"]), r["gradient"]): float(r["descent_weak_unit"])
                           for r in csv.DictReader(source) if r["gradient"].startswith("physical_")}
    events, traces, signs = [], [], []
    for case in CASES:
        with np.load(prior / "data" / "private" / f"{case}.npz", allow_pickle=False) as archive:
            truth = dict(archive)
        weights, amplitude = feature_weights(truth)
        direction = truth["feature_fraction"] / norm(truth["feature_fraction"])
        strong = truth["strong_fraction"]
        weak_air = truth["feature_fraction"] + truth["cavity_fraction"]
        bg = np.maximum(0, 1 - strong - weak_air)
        for view in ("full", "half"):
            with np.load(prior / "data" / "public" / f"{case}__{view}.npz", allow_pickle=False) as source:
                target = source["Y"]
                model = AuditWaves(int(source["n"]), float(source["width"]), float(source["k"]),
                                   source["tx_angles"], source["rx_xy"])
            denom = norm(target)**2
            ids = VIEWS[view]
            for run in sorted((prior / "runs").glob(f"{case}__{view}__*.npz")):
                method = run.stem.rsplit("__", 1)[-1]
                with np.load(run, allow_pickle=False) as archive:
                    materials = archive["chi"]
                trace = materials @ weights / amplitude
                history = event(trace)
                old = published_events[case, view, method]
                for our_key, saved_key in (("first_at_least_0p5", "appearance_step"), ("first_three_below_0p25", "erasure_step")):
                    # The publication intentionally hides event indices for its one-shot BP.
                    if method != "born":
                        expected = None if old[saved_key] == "" else int(old[saved_key])
                        assert history[our_key] == expected, (case, view, method, history, old)
                identity = {"case": case, "view": view, "method": method}
                events.append({**identity, **history, "method_status_in_prior": old["status"]})
                traces.extend({**identity, "step": t, "prominence": float(x)} for t, x in enumerate(trace))
                checkpoints = set(i for i in (1, 10, 50, 200) if i < len(materials))
                for t in (history["first_at_least_0p5"], history["first_three_below_0p25"]):
                    if t is not None:
                        checkpoints.update((max(0, t - 1), t))
                for t in sorted(checkpoints):
                    chi = materials[t]
                    prediction, e_tx, e_rx, current = model.audit(chi)
                    dy = tangent(direction, e_tx, e_rx)
                    rt = model.discrete.port
                    components = {
                        "physical_total": prediction - target,
                        "physical_strong_residual": rt @ (strong[:, None] * current) - truth["Y_strong"][ids],
                        "physical_weak_air_residual": rt @ (weak_air[:, None] * current) - truth["Y_weak"][ids],
                        "physical_background_residual": rt @ (bg[:, None] * current),
                        "physical_noise_residual": truth["Y_clean"][ids] - target,
                    }
                    for component, delta in components.items():
                        descent = -2 * np.vdot(dy, delta).real / denom
                        expected = published_signs.get((case, view, method, t, component))
                        if expected is not None:
                            assert np.isclose(descent, expected, atol=2e-11, rtol=1e-8), (case, view, method, t, component)
                        signs.append({**identity, "saved_material_step": t, "component": component,
                                      "recomputed_descent": float(descent), "published_descent": expected,
                                      "absolute_error": None if expected is None else float(abs(descent-expected))})
    known = [r["absolute_error"] for r in signs if r["absolute_error"] is not None]
    comparisons.update(replayed_paths=len(events), material_states_scored=len(traces),
                       published_signed_scalars_compared=len(known), max_absolute_sign_number_error=max(known),
                       event_step_signed_scalars_new=sum(r["published_descent"] is None for r in signs))
    return comparisons, events, traces, signs


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    summary, events, traces, signs = evidence_for_prior(args.prior)
    for label, rows in (("events", events), ("trace", traces), ("signs", signs)):
        write_table(args.results / f"review_prior_{label}.csv", rows)
    (args.results / "review_prior_paths.json").write_text(json.dumps(summary, indent=2) + "\n")
