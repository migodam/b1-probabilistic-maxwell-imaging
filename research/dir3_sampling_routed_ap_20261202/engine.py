"""Common online controls, sampling init, and source-grouped routed Soft-Visible CIE."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from time import perf_counter, process_time
from typing import Callable

import numpy as np
from scipy import linalg
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, gmres
from threadpoolctl import threadpool_limits

from router import (ap_step, fourier_mask, from_fourier, graph_blocks,
                    project_weak, propagation_modes, receiver_space, to_fourier)
from samplers import SAMPLERS, compress_indicator, sampling_maps

# Locate the published implementation from either the experiment or its release.
for ancestor in Path(__file__).resolve().parents:
    if (ancestor / "research/tm_information_boundary_20261202/baseline_methods.py").is_file():
        sys.path.insert(0, str(ancestor))
        break
from research.tm_information_boundary_20261202.baseline_methods import _readout

ARMS = ("soft_cie", "hard_cie", "nie", "som", "dbim", "air_pr_reset", "init_pr_reset",
        "init_no_ap", "air_ap", "init_ap")
DIAGNOSTIC_ARMS = ("air_ap_control",)
TINY = np.finfo(float).tiny


@dataclass
class TrainingObservation:
    """One original-frequency receiver-by-source training view of the inverse grid."""

    S: np.ndarray
    E: np.ndarray
    Y: np.ndarray
    mask: np.ndarray
    green: Callable
    green_adjoint: Callable
    shape: tuple
    bounds: tuple = (0.0, 4.0)
    loss: float = 0.0
    physical: Callable | None = None
    noise_radius: float | None = None

    def __post_init__(self):
        self.S, self.E = (np.asarray(array, dtype=complex) for array in (self.S, self.E))
        self.mask = np.asarray(self.mask, dtype=bool)
        data = np.asarray(self.Y, dtype=complex)
        if self.E.ndim != 2 or self.S.ndim != 2 or len(self.shape) != 2 or np.prod(self.shape) != self.E.shape[0]:
            raise ValueError("E and S must share the declared two-dimensional inverse grid")
        if self.S.shape[1] != self.E.shape[0] or data.shape != (len(self.S), self.E.shape[1]) or data.shape != self.mask.shape:
            raise ValueError("S, E, Y, and mask have inconsistent acquisition dimensions")
        if not np.all(self.mask.any(axis=0)) or not np.all(self.mask.any(axis=1)):
            raise ValueError("The online view must contain only active training sources and receivers")
        self.Y = np.where(self.mask, data, 0)
        if not self.bounds[0] == 0 or not np.isfinite(self.bounds[1]) or self.bounds[1] <= 0:
            raise ValueError("The common material box must include air at its lower endpoint")
        if (not np.isfinite(self.loss) or self.loss < 0 or not np.isfinite(self.Y).all()
                or not np.isfinite(self.E).all() or not np.isfinite(self.S).all()):
            raise ValueError("The training view has nonfinite entries or invalid loss")
        if self.noise_radius is not None and (not np.isfinite(self.noise_radius) or self.noise_radius < 0):
            raise ValueError("Invalid training noise radius")


@dataclass(frozen=True)
class EngineSettings:
    max_steps: int = 72
    audit_stride: int = 6
    receiver_cutoff: float = 0.10
    pr_reset_stride: int = 16
    betas: tuple = (2.0, 1.0, 0.5)
    fourier_radii: tuple = (3, 6, 10)
    nie_betas: tuple = (6.0, 2.0, 0.5)
    route_rank: int = 12
    route_eigen_fraction: float = 0.01
    route_eig_tolerance: float = 1e-6
    route_eig_iterations: int = 120
    route_setup_wall_fraction: float = 0.30
    ap_scale: float = 6.0
    support_fraction: float = 0.25
    support_floor_relative: float = 0.20
    lsm_regularization: float = 0.10
    amplitude_pairs: tuple = ((0.08, 0.0), (0.24, 0.0), (0.50, 0.0), (0.08, 0.18))
    calibration_wall_fraction: float = 0.30
    calibration_wall_cap: float = 2.0
    init_min_relative_gain: float = 1e-6
    solve_rtol: float = 1e-8
    solve_max_steps: int = 160
    dbim_steps: int = 16
    dbim_inner_steps: int = 12
    dbim_backtracks: int = 5
    dbim_damping: float = 0.02


@dataclass
class EngineResult:
    raw_m: np.ndarray
    selected_m: np.ndarray
    raw_data: np.ndarray
    raw_native_data: np.ndarray
    selected_data: np.ndarray
    training_relative_sse: float
    history: list
    stop: str
    elapsed_cpu: float
    elapsed_wall: float
    counts: dict
    updates: int
    selected_step: int
    candidate_m: np.ndarray
    candidate_data: np.ndarray
    candidate_steps: np.ndarray
    candidate_cpu: np.ndarray
    candidate_wall: np.ndarray
    candidate_rel_sse: np.ndarray
    initializer: dict


@dataclass
class _State:
    current: np.ndarray
    total: np.ndarray
    data: np.ndarray
    error: float


class _WallLimit(Exception):
    pass


class _PhysicalFailure(Exception):
    pass


def _power(x, axis=None):
    return np.sum(abs(x) ** 2, axis=axis)


class _Timer:
    def __init__(self, budget, started_at):
        self.start = perf_counter() if started_at is None else started_at
        self.cpu = process_time()
        self.budget = budget
        self.deadline = self.start + budget
        self.local_deadline = self.deadline
        self.counts = Counter()
        self.history = []

    def wall(self):
        return perf_counter() - self.start

    def log(self, **fields):
        self.history.append(dict(wall_s=self.wall(), cpu_s=process_time() - self.cpu, **fields))

    def check(self):
        if perf_counter() >= self.local_deadline:
            raise _WallLimit


class _Physical:
    """Original frequency VIE and exact discrete derivatives on training ports."""

    def __init__(self, observation, settings, timer):
        self.observation = observation
        self.settings = settings
        self.timer = timer
        self.z = 1 + 1j * observation.loss
        self.receiver_star = observation.S.conj().T.copy()

    def green(self, x):
        self.timer.counts["green_rhs"] += x.shape[1]
        return self.observation.green(x)

    def green_adjoint(self, x):
        self.timer.counts["green_adjoint_rhs"] += x.shape[1]
        return self.observation.green_adjoint(x)

    def receive(self, x):
        self.timer.counts["port_forward_rhs"] += x.shape[1]
        return np.where(self.observation.mask, self.observation.S @ x, 0)

    def receive_adjoint(self, y):
        self.timer.counts["port_adjoint_rhs"] += y.shape[1]
        return self.receiver_star @ np.where(self.observation.mask, y, 0)

    def _solve(self, contrast, rhs, adjoint=False, rtol=None):
        """Batched BiCGSTAB with true residual verification and GMRES recovery."""
        settings = self.settings
        rtol = settings.solve_rtol if rtol is None else rtol
        self.timer.counts["physical_linear_calls"] += 1
        self.timer.counts["physical_adjoint_rhs" if adjoint else "physical_forward_rhs"] += rhs.shape[1]
        support = np.flatnonzero(contrast)
        if not support.size or not np.any(rhs):
            return rhs.copy(), 0.0
        # For a direct solve the inactive current is the unchanged RHS. For
        # the adjoint the coupled unknown is instead contrast*adjoint_current.
        if adjoint:
            def apply(x):
                return x - self.green_adjoint(contrast.conj() * x)
            solve_rhs = rhs
        else:
            outside = rhs.copy()
            outside[support] = 0
            solve_rhs = rhs[support].copy()
            if np.any(outside):
                solve_rhs += contrast[support] * self.green(outside)[support]
            def apply(x):
                embedded = np.zeros((contrast.shape[0], x.shape[1]), dtype=complex)
                embedded[support] = x
                return x - contrast[support] * self.green(embedded)[support]

        target = 0.2 * rtol * np.sqrt(_power(solve_rhs, axis=0))
        shadow = solve_rhs.copy()
        residual = shadow.copy()
        out = np.zeros_like(residual)
        p = np.zeros_like(residual)
        v = np.zeros_like(residual)
        rho_old = alpha = omega = np.ones(rhs.shape[1], dtype=complex)

        def dot(left, right):
            return np.sum(left.conj() * right, axis=0)

        def safe(x):
            return np.where(abs(x) > TINY, x, 1)

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for _ in range(settings.solve_max_steps):
                active = _power(residual, axis=0) > target ** 2
                if not np.any(active):
                    break
                self.timer.check()
                self.timer.counts["physical_bicgstab_batches"] += 1
                rho = dot(shadow, residual)
                beta = (rho / safe(rho_old)) * (alpha / safe(omega))
                p = np.where(active, residual + beta * (p - omega * v), 0)
                v = apply(p)
                alpha = np.where(active, rho / safe(dot(shadow, v)), 0)
                remaining = residual - alpha * v
                out += alpha * p
                polish = _power(remaining, axis=0) > target ** 2
                if not np.any(polish):
                    break
                t = apply(np.where(polish, remaining, 0))
                omega = np.where(polish, dot(t, remaining) / safe(dot(t, t)), 0)
                out += omega * remaining
                residual = remaining - omega * t
                rho_old = rho
        defect = apply(out) - solve_rhs
        denom = np.maximum(np.sqrt(_power(solve_rhs, axis=0)), TINY)
        errors = np.sqrt(_power(defect, axis=0)) / denom
        failed = np.flatnonzero(~np.isfinite(errors) | (errors > rtol))
        for col in failed:
            self.timer.check()
            n = len(solve_rhs)
            self.timer.counts["physical_gmres_rhs"] += 1

            def operation(x):
                self.timer.check()
                self.timer.counts["physical_gmres_matvecs"] += 1
                return apply(x[:, None])[:, 0]

            matrix = LinearOperator((n, n), matvec=operation, dtype=complex)
            initial = out[:, col] if errors[col] < 1 else None
            out[:, col], status = gmres(matrix, solve_rhs[:, col], x0=initial,
                                        rtol=rtol / 5, atol=0, restart=min(n, 70), maxiter=10)
            errors[col] = np.linalg.norm(operation(out[:, col]) - solve_rhs[:, col]) / denom[col]
            if status or not errors[col] <= rtol:
                raise _PhysicalFailure(f"Original-frequency Krylov solve did not certify RHS {col}")
        if adjoint:
            return out, float(np.max(errors, initial=0))
        result = rhs.copy()
        result[support] = out
        return result, float(np.max(errors, initial=0))

    def state(self, m, rtol=None):
        self.timer.check()
        obs = self.observation
        contrast = self.z * m[:, None]
        self.timer.counts["physical_state_calls"] += 1
        if not np.any(m):
            return _State(np.zeros_like(obs.E), obs.E, np.zeros_like(obs.Y), 0.0)
        rhs = contrast * obs.E
        j, _ = self._solve(contrast, rhs, rtol=rtol)
        total = obs.E + self.green(j)
        error = _power(j - contrast * total, axis=0) ** 0.5 / np.maximum(_power(rhs, axis=0) ** 0.5, TINY)
        error = float(np.max(error, initial=0))
        limit = self.settings.solve_rtol if rtol is None else rtol
        if not np.isfinite(error) or error > limit:
            raise _PhysicalFailure(f"Original VIE defect {error:g} exceeds {limit:g}")
        data = self.receive(j)
        if obs.physical is not None:
            self.timer.counts["external_physical_audits"] += 1
            data, external_error = obs.physical(m)
            data = np.where(obs.mask, data, 0)
            error = max(error, float(external_error)) if np.isfinite(external_error) else np.inf
            if error > limit:
                raise _PhysicalFailure(f"Independent original VIE defect {error:g} exceeds {limit:g}")
        return _State(j, total, data, error)

    def jvp(self, m, state, change):
        contrast = self.z * m[:, None]
        dj, _ = self._solve(contrast, self.z * state.total * change[:, None])
        return self.receive(dj)

    def jtp(self, m, state, data):
        adjoint, _ = self._solve(self.z * m[:, None], self.receive_adjoint(data), adjoint=True)
        return np.sum((adjoint.conj() * self.z * state.total).real, axis=1)


@dataclass
class _Candidate:
    material: np.ndarray
    data: np.ndarray
    step: int
    relative_sse: float
    wall: float
    cpu: float


class _Audit:
    def __init__(self, physical, timer):
        self.physical = physical
        self.timer = timer
        self.norm = max(float(_power(physical.observation.Y)), TINY)
        n = physical.observation.E.shape[0]
        air = np.zeros(n)
        self.candidates = []
        self.best = None
        self.air = self.add(air, physical.state(air), 0, "air")
        if self.air is None:
            raise _WallLimit

    def relative_sse(self, state):
        return float(_power(state.data - self.physical.observation.Y) / self.norm)

    def add(self, m, state, step, label, *, eligible=True):
        obs = self.physical.observation
        sse = self.relative_sse(state)
        candidate = _Candidate(m.copy(), state.data.copy(), step, sse, self.timer.wall(),
                               process_time() - self.timer.cpu)
        lower, upper = obs.bounds
        on_time = candidate.wall <= self.timer.budget
        certified = (np.isfinite(sse) and np.isfinite(m).all() and np.min(m) >= lower
                     and np.max(m) <= upper and state.error <= self.physical.settings.solve_rtol)
        within = on_time and certified and eligible
        self.timer.log(event="physical_audit", step=step, label=label, train_relative_sse=sse,
                       linear_error=state.error, candidate_wall_s=candidate.wall,
                       physically_certified=bool(certified), within_wall_budget=bool(on_time),
                       eligible=bool(within))
        if within:
            self.candidates.append(candidate)
            if self.best is None or sse < self.best.relative_sse:
                self.best = candidate
            return candidate
        return None

    def finish(self, raw_m, raw_data, native_data, stop, updates, initializer):
        chosen = self.best
        timed = self.candidates
        return EngineResult(
            raw_m.copy(), chosen.material, raw_data.copy(), native_data.copy(), chosen.data,
            chosen.relative_sse, self.timer.history, stop, process_time() - self.timer.cpu,
            self.timer.wall(), dict(self.timer.counts), updates, chosen.step,
            np.stack([x.material for x in timed]), np.stack([x.data for x in timed]),
            np.array([x.step for x in timed]), np.array([x.cpu for x in timed]),
            np.array([x.wall for x in timed]), np.array([x.relative_sse for x in timed]),
            initializer,
        )


def _verify_seed(m, state, audit, physical, settings, timer):
    """Corroborate strict air improvement, with a bound on small active systems."""
    obs = physical.observation
    support = np.flatnonzero(m)
    norm_y = np.sqrt(audit.norm)
    max_residual = np.sqrt(audit.air.relative_sse * (1 - settings.init_min_relative_gain))
    if support.size <= 144:
        # Independently build just the active Green block via impulse responses.
        # Bound current error using an approximate inverse X and ||I-AX||_inf.
        from scipy.linalg import lu_factor, lu_solve

        restricted = np.empty((support.size, support.size), dtype=complex)
        for start in range(0, support.size, 48):
            timer.check()
            stop = min(support.size, start + 48)
            cols = np.arange(start, stop)
            impulses = np.zeros((len(m), len(cols)), dtype=complex)
            impulses[support[cols], np.arange(len(cols))] = 1
            restricted[:, cols] = physical.green(impulses)[support]
        contrast = physical.z * m[support, None]
        identity = np.eye(support.size)
        system = identity - contrast * restricted
        factors = lu_factor(system, check_finite=False)
        rhs = contrast * obs.E[support]
        current = lu_solve(factors, rhs, check_finite=False)
        inverse = lu_solve(factors, identity, check_finite=False)
        timer.counts["calibration_dense_replays"] += 1
        roundoff = 32 * np.finfo(float).eps * support.size
        inverse_norm = np.linalg.norm(inverse, ord=np.inf)
        inverse_error = (np.linalg.norm(identity - system @ inverse, ord=np.inf)
                         + roundoff * (1 + np.linalg.norm(system, ord=np.inf) * inverse_norm))
        if inverse_error < 1:
            current_residual = np.max(abs(system @ current - rhs), axis=0)
            current_residual += roundoff * (np.linalg.norm(system, ord=np.inf)
                                             * np.max(abs(current), axis=0) + np.max(abs(rhs), axis=0))
            current_error = inverse_norm * current_residual / (1 - inverse_error)
            ports = obs.S[:, support]
            y_replay = np.where(obs.mask, ports @ current, 0)
            port_norm = np.sum(abs(ports), axis=1)[:, None]
            port_error = np.where(obs.mask, port_norm * (current_error + roundoff
                                                          * np.max(abs(current), axis=0)), 0)
            error_bound = np.linalg.norm(port_error) / norm_y
            residual = np.linalg.norm(y_replay - obs.Y) / norm_y
            consistency = np.linalg.norm(y_replay - state.data) / norm_y
            bound = residual + error_bound
            if bound < max_residual and consistency < max(8 * settings.solve_rtol, 4 * error_bound):
                return state, dict(verification="active_dense_backward_bound", forward_error_bound=error_bound,
                                   res_upper_bound=bound, replay_relative_disagreement=consistency)
            return None, dict(verification="active_dense_bound_rejected", forward_error_bound=error_bound,
                              res_upper_bound=bound, replay_relative_disagreement=consistency)

    replay = physical.state(m, rtol=settings.solve_rtol / 100)
    consistency = np.linalg.norm(replay.data - state.data) / norm_y
    residual = np.sqrt(audit.relative_sse(replay))
    envelope = max(4 * consistency, 8 * settings.solve_rtol)
    if consistency <= 8 * settings.solve_rtol and residual + envelope < max_residual:
        return replay, dict(verification="tight_resolve_numerical_corroboration",
                            replay_relative_disagreement=consistency, numerical_margin=envelope)
    return None, dict(verification="tight_resolve_rejected", replay_relative_disagreement=consistency,
                      numerical_margin=envelope)


def _calibrate(audit, physical, settings, timer):
    """Run frozen scalar proposals and keep only physical, strict air improvements."""
    obs = physical.observation
    began, cpu = perf_counter(), process_time()
    timer.local_deadline = min(timer.deadline, began + settings.calibration_wall_cap,
                               began + settings.calibration_wall_fraction * timer.budget)
    summary = dict(status="air", indicator_maps={}, support_maps={}, calibrated_m={},
                   calibrated_rel_sse={}, trials=[], calibrated_wall={})
    air = np.zeros(obs.E.shape[0])
    best_m, best_state = air, None
    shapes = {}
    candidates = {}
    try:
        timer.check()
        maps, metrics = sampling_maps(obs.S, obs.E, obs.Y, obs.mask,
                                      lsm_regularization=settings.lsm_regularization)
        summary.update(metrics, indicator_maps=maps)
        for name, values in maps.items():
            pattern = compress_indicator(values, obs.shape, support_fraction=settings.support_fraction,
                                         floor_relative=settings.support_floor_relative)
            core = np.where(pattern >= 0.80, pattern, 0.0)
            shapes[name] = pattern, core
            summary["support_maps"][name] = pattern
        # Interleave the methods so each map can receive a nonzero full-wave trial.
        for amplitude, component in settings.amplitude_pairs:
            for name in SAMPLERS:
                timer.check()
                pattern, core = shapes[name]
                if not np.any(pattern):
                    continue
                m = np.clip(obs.bounds[1] * (amplitude * pattern + component * core), *obs.bounds)
                record = dict(sampler=name, amplitude_fraction=amplitude, second_fraction=component,
                              support_pixels=int(np.count_nonzero(m)), started_wall_s=timer.wall())
                summary["trials"].append(record)
                try:
                    state = physical.state(m)
                except _PhysicalFailure as error:
                    record.update(status="solve_failed", detail=str(error), wall_s=timer.wall())
                    continue
                sse = audit.relative_sse(state)
                record.update(status="audited", train_relative_sse=sse, wall_s=timer.wall())
                audit.add(m, state, 0, "sampler_" + name, eligible=False)
                if sse >= audit.air.relative_sse * (1 - settings.init_min_relative_gain):
                    record["status"] = "air_gate_rejected"
                    continue
                previous = candidates.get(name)
                if previous is None or sse < previous[0]:
                    candidates[name] = (sse, m, state, record)
    except _WallLimit:
        summary["proposal_budget_reached"] = True
        if summary["trials"] and summary["trials"][-1].get("status") is None:
            summary["trials"][-1].update(status="solve_timed_out", wall_s=timer.wall())

    # Keep room for verification even when the proposal loop takes its prefix.
    timer.local_deadline = min(timer.deadline, began + 1.5 * settings.calibration_wall_cap,
                               began + 1.5 * settings.calibration_wall_fraction * timer.budget)
    try:
        for name, (_, m, state, record) in sorted(candidates.items(), key=lambda item: item[1][0]):
            timer.check()
            try:
                corroborated, evidence = _verify_seed(m, state, audit, physical, settings, timer)
            except _PhysicalFailure as error:
                record.update(status="verification_failed", detail=str(error))
                continue
            record.update(evidence)
            if corroborated is None:
                record["status"] = "air_gate_rejected_after_replay"
                continue
            candidate = audit.add(m, corroborated, 0, "qualified_sampler_" + name)
            if candidate is None:
                continue
            sse = candidate.relative_sse
            record.update(status="qualified", verified_train_relative_sse=sse,
                          verified_wall_s=candidate.wall)
            summary["calibrated_m"][name] = m
            summary["calibrated_rel_sse"][name] = sse
            summary["calibrated_wall"][name] = candidate.wall
            if best_state is None or sse < audit.relative_sse(best_state):
                best_m, best_state = m, corroborated
                summary.update(status="qualified", selected_sampler=name, selected_rel_sse=sse)
    except _WallLimit:
        summary["verification_budget_reached"] = True
    finally:
        timer.local_deadline = timer.deadline
    summary.update(calibration_wall_s=perf_counter() - began, calibration_cpu_s=process_time() - cpu,
                   finite_candidate_count=sum("train_relative_sse" in record for record in summary["trials"]))
    timer.log(event="calibration_summary", status=summary["status"],
              map_wall_s=summary.get("map_wall_s"), calibration_wall_s=summary["calibration_wall_s"],
              finite_candidate_count=summary["finite_candidate_count"],
              selected_sampler=summary.get("selected_sampler"), selected_rel_sse=summary.get("selected_rel_sse"))
    return best_m, best_state, summary


def _embed_seed_current(current, anchor, shape, frequency_mask, groups, timer):
    """Orthogonally project onto JD + span(V, P_N F) in the first CIE stage."""
    delta = current - anchor
    injected = np.empty_like(delta)
    for group in groups:
        cols, visible = group.cols, group.visible
        local = delta[:, cols]
        hidden = group.weak(local)
        coeff = to_fourier(hidden, shape, frequency_mask)
        overlap = to_fourier(visible, shape, frequency_mask)
        u, singular, _ = linalg.svd(overlap, full_matrices=False, check_finite=False)
        eigen = 1 - singular ** 2
        inverse = np.zeros(len(eigen))
        np.divide(1, eigen, out=inverse, where=eigen > 1e-8)
        coeff += u @ ((inverse - 1)[:, None] * (u.conj().T @ coeff))
        hidden_injected = group.weak(from_fourier(coeff, shape, frequency_mask))
        injected[:, cols] = local - hidden + hidden_injected
        timer.counts["seed_embedding_fft_rhs"] += 2 * len(cols) + visible.shape[1]
    projected = anchor + injected
    timer.log(event="sampling_current_embedding",
              seed_affine_delta_relative_error=float(np.linalg.norm(projected - current)
                                                     / max(np.linalg.norm(delta), TINY)))
    return projected


def _coordinates(values, shape, frequency_mask, groups, soft, timer):
    """Pack per-source coordinates, using zero padding for variable visible ranks."""
    weak = project_weak(values, groups)
    if frequency_mask is None:
        return weak
    coeff = to_fourier(weak, shape, frequency_mask)
    timer.counts["current_fft_rhs"] += values.shape[1]
    if not soft:
        return coeff
    nc = len(coeff)
    padded = np.zeros((nc + max(g.visible.shape[1] for g in groups), coeff.shape[1]), dtype=complex)
    padded[:nc] = coeff
    for group in groups:
        rank = group.visible.shape[1]
        padded[nc:nc + rank, group.cols] = group.visible.conj().T @ values[:, group.cols]
    return padded


def _pushforward(coeff, shape, frequency_mask, groups, soft, timer):
    if frequency_mask is None:
        return coeff
    nc = np.count_nonzero(frequency_mask)
    current = project_weak(from_fourier(coeff[:nc], shape, frequency_mask), groups)
    timer.counts["current_fft_rhs"] += coeff.shape[1]
    if soft:
        for group in groups:
            rank = group.visible.shape[1]
            current[:, group.cols] += group.visible @ coeff[nc:nc + rank, group.cols]
    return current


def _pr_update(gradient, previous_g, previous_direction):
    direction = -gradient
    if previous_g is not None:
        pr = np.maximum(0, np.sum((gradient.conj() * (gradient - previous_g)).real, axis=0)
                        / np.maximum(_power(previous_g, axis=0), TINY))
        direction += pr * previous_direction
        bad = np.sum((gradient.conj() * direction).real, axis=0) >= 0
        direction[:, bad] = -gradient[:, bad]
    return direction


def _material(current, total, bounds, z, weights, beta, method):
    if method != "nie" or z != 1:
        return _readout(current, total, *bounds, z, weights, beta)
    # NIE uses the material variable eta = beta*m/(1 + beta*m).
    modified_incident = total + beta * current
    numerator = beta * np.sum((modified_incident.conj() * current).real * weights, axis=1)
    denominator = np.sum(abs(modified_incident) ** 2 * weights, axis=1)
    upper = beta * bounds[1] / (1 + beta * bounds[1])
    eta = np.clip(numerator / np.maximum(denominator, TINY), 0, upper)
    return np.clip(eta / (beta * (1 - eta)), *bounds)


def _route(groups, physical, settings, timer, diagnostic):
    begin, cpu = perf_counter(), process_time()
    timer.local_deadline = min(timer.deadline, begin + settings.route_setup_wall_fraction * timer.budget)
    n = physical.observation.E.shape[0]
    modes = [np.empty((n, 0), dtype=complex) for _ in groups]
    rng = np.random.default_rng(15373)
    completed = 0
    try:
        for index, group in enumerate(groups):
            route = propagation_modes(group, physical, settings, timer)
            rank = route.shape[1]
            if diagnostic and rank:
                random = rng.normal(size=(n, rank)) + 1j * rng.normal(size=(n, rank))
                route, _ = np.linalg.qr(group.weak(random))
            modes[index] = route
            completed += 1
    except _WallLimit:
        timer.counts["route_setup_time_limit"] += 1
    finally:
        timer.local_deadline = timer.deadline
    timer.log(event="route_setup", completed_groups=completed, mask_groups=len(groups),
              participating_sources=sum(len(g.cols) for g, basis in zip(groups, modes) if basis.shape[1]),
              ranks=[basis.shape[1] for basis in modes], diagnostic_random_weak=diagnostic,
              setup_wall_s=perf_counter() - begin, setup_cpu_s=process_time() - cpu)
    return modes


def _run_current(method, m, start_state, audit, physical, settings, timer, *, reset, routed, diagnostic):
    obs = physical.observation
    raw_m, raw_state = m.copy(), start_state
    native_data = start_state.data.copy()
    raw_native_data = native_data.copy()
    updates = 0
    is_cie = method != "som"
    soft = method == "soft_cie"
    port_power = _power(obs.Y, axis=0)
    wd = 1 / np.maximum(port_power, max(float(np.mean(port_power)) * 1e-15, TINY))
    ws = 1 / np.maximum(_power(obs.E, axis=0), TINY)
    stop = "update_limit"
    try:
        anchor, groups = receiver_space(obs, settings.receiver_cutoff, timer)
        current = anchor
        if np.any(m):
            first_mask = fourier_mask(obs.shape, settings.fourier_radii[0])
            current = _embed_seed_current(start_state.current, anchor, obs.shape, first_mask, groups, timer)
        total = obs.E + physical.green(current)
        native_data = physical.receive(current)
        if np.any(m):
            timer.log(event="sampling_embedded_state", auxiliary_relative_sse=float(_power(native_data - obs.Y) / audit.norm),
                      state_relative_error=float(np.linalg.norm(current - physical.z * m[:, None] * total)
                                                 / max(np.linalg.norm(current), TINY)))
        stage, frequency_mask, previous_g, previous_direction = -1, None, None, None
        modes, blocks = None, None
        for step in range(1, settings.max_steps + 1):
            timer.check()
            next_stage = min(len(settings.betas) - 1, len(settings.betas) * (step - 1) // settings.max_steps)
            if next_stage != stage:
                stage = next_stage
                schedule = settings.nie_betas if method == "nie" else settings.betas
                beta = schedule[stage] if is_cie else None
                radius = settings.fourier_radii[stage] if is_cie else None
                frequency_mask = fourier_mask(obs.shape, radius) if is_cie else None
                previous_g = previous_direction = None
                blocks = None
                timer.log(event="current_stage", step=step, stage=stage, beta=beta,
                          current_space=method, fourier_radius=radius,
                          fourier_columns=int(np.count_nonzero(frequency_mask)) if is_cie else None)
            if step > 1:
                a = physical.z * m[:, None]
                multiplier = abs(beta / (1 + beta * a)) ** 2 if is_cie else 1
                weighted_state = ws * multiplier
                residual = current - a * total
                v = weighted_state * residual
                full_gradient = (physical.receive_adjoint(wd * (native_data - obs.Y)) + v
                                 - physical.green_adjoint(a.conj() * v))
                gradient = _coordinates(full_gradient, obs.shape, frequency_mask, groups, soft, timer)
                direction = _pr_update(gradient, previous_g, previous_direction)
                dj = _pushforward(direction, obs.shape, frequency_mask, groups, soft, timer)
                dq = physical.green(dj)
                dy = physical.receive(dj)
                slope = np.sum((gradient.conj() * direction).real, axis=0)
                curvature = _power(dy, axis=0) * wd + np.sum(weighted_state * abs(dj - a * dq) ** 2, axis=0)
                lengths = -slope / np.maximum(curvature, TINY)
                current += dj * lengths
                total += dq * lengths
                native_data += dy * lengths
                previous_g, previous_direction = gradient, direction
                timer.counts["pr_updates"] += 1

            m = _material(current, total, obs.bounds, physical.z, ws, beta, method)
            event_reset = reset and step % settings.pr_reset_stride == 0
            if event_reset:
                previous_g = previous_direction = None
                timer.counts["periodic_pr_resets"] += 1
                timer.log(event="periodic_pr_reset", step=step, stage=stage, paired_ap=routed)
            if routed and event_reset:
                if modes is None:
                    modes = _route(groups, physical, settings, timer, diagnostic)
                timer.check()
                if blocks is None:
                    began, cpu = perf_counter(), process_time()
                    blocks = graph_blocks(groups, modes, frequency_mask, physical, settings, timer)
                    timer.log(event="routed_graph_setup", stage=stage, step=step,
                              graph_ranks=[b.basis.shape[1] for b in blocks],
                              setup_wall_s=perf_counter() - began, setup_cpu_s=process_time() - cpu)
                began, cpu = perf_counter(), process_time()
                dj, dq, fraction = ap_step(current, total, physical.z * m, blocks, settings.ap_scale)
                dy = physical.receive(dj)
                current += dj
                total += dq
                native_data += dy
                m = _material(current, total, obs.bounds, physical.z, ws, beta, method)
                timer.counts["ap_steps"] += 1
                timer.log(event="routed_ap", step=step, stage=stage, reset_also=True,
                          state_to_route_fraction=fraction,
                          injected_current_l2=float(np.linalg.norm(dj)),
                          injected_field_l2=float(np.linalg.norm(dq)),
                          aperture_leakage_relative=float(np.linalg.norm(dy) / np.sqrt(audit.norm)),
                          ap_wall_s=perf_counter() - began, ap_cpu_s=process_time() - cpu,
                          active_groups=len(blocks))

            updates = step
            if not np.isfinite(m).all() or not np.isfinite(native_data).all():
                stop = "nonfinite_native_update"
                break
            timer.log(event="current_iteration", step=step, stage=stage,
                      auxiliary_relative_sse=float(_power(native_data - obs.Y) / audit.norm),
                      shared_material_error=float(np.linalg.norm(current - physical.z * m[:, None] * total)
                                                  / max(np.linalg.norm(current), TINY)))
            stage_boundary = step == settings.max_steps or next_stage != (
                min(len(settings.betas) - 1, len(settings.betas) * step // settings.max_steps))
            if step == 1 or step % settings.audit_stride == 0 or stage_boundary or event_reset:
                try:
                    state = physical.state(m)
                except _PhysicalFailure as error:
                    timer.counts["physical_audit_failures"] += 1
                    timer.log(event="physical_audit_failure", step=step, error=str(error))
                    continue
                checkpoint = audit.add(m, state, step, "current_checkpoint")
                if checkpoint is not None:
                    raw_m, raw_state, raw_native_data = m.copy(), state, native_data.copy()
    except _WallLimit:
        stop = "wall_budget"
    return raw_m, raw_state.data, raw_native_data, stop, updates


def _run_dbim(m, state, audit, physical, settings, timer):
    """Damped exact JVP/JTP subproblem with original-frequency backtracking."""
    lower, upper = physical.observation.bounds
    obs = physical.observation
    mean_weight = np.mean((abs(obs.S) ** 2).T @ obs.mask * abs(obs.E) ** 2)
    nsource = obs.E.shape[1]
    damping = settings.dbim_damping * max(mean_weight * nsource / audit.norm, TINY)
    scale = max(damping / settings.dbim_damping, TINY)
    updates = 0
    stop = "update_limit"
    norm_y = np.sqrt(audit.norm)
    try:
        for step in range(1, settings.dbim_steps + 1):
            timer.check()
            residual = (state.data - obs.Y) / norm_y

            def subproblem(dm):
                timer.check()
                tangent = physical.jvp(m, state, dm) / norm_y
                error = residual + tangent
                value = (_power(error) + damping * _power(dm)) / (2 * scale)
                gradient = (physical.jtp(m, state, error) / norm_y + damping * dm) / scale
                return value, gradient

            solution = minimize(subproblem, np.zeros_like(m), method="L-BFGS-B", jac=True,
                                bounds=list(zip(lower - m, upper - m)),
                                options=dict(maxiter=settings.dbim_inner_steps,
                                             maxfun=4 * settings.dbim_inner_steps, ftol=1e-12, gtol=1e-8))
            baseline = float(_power(residual))
            delta = physical.jvp(m, state, solution.x) / norm_y
            prediction = baseline - float(_power(residual + delta))
            timer.log(event="dbim_subproblem", step=step, predicted_gain=prediction,
                      tangent_iterations=int(solution.nit), tangent_evaluations=int(solution.nfev),
                      tangent_stop=str(solution.message), damping=damping)
            if not np.isfinite(prediction) or prediction <= 1e-12 * max(baseline, TINY):
                stop = "linear_no_descent"
                break
            for trial in range(settings.dbim_backtracks + 1):
                length = 2.0 ** -trial
                proposal_m = np.clip(m + length * solution.x, lower, upper)
                try:
                    proposal_state = physical.state(proposal_m)
                except _PhysicalFailure as error:
                    timer.counts["physical_audit_failures"] += 1
                    timer.log(event="dbim_audit_failure", step=step, trial=trial, error=str(error))
                    continue
                gain = baseline - audit.relative_sse(proposal_state)
                accepted = gain > 1e-10 * max(baseline, TINY)
                audited = audit.add(proposal_m, proposal_state, step, "dbim_trial", eligible=accepted)
                timer.log(event="dbim_trial", step=step, trial=trial, length=length,
                          gain=gain, accepted=audited is not None)
                if audited is not None:
                    m, state = proposal_m, proposal_state
                    updates += 1
                    break
            else:
                stop = "original_frequency_backtracking_failed"
                break
    except _WallLimit:
        stop = "wall_budget"
    except _PhysicalFailure as error:
        stop = "dbim_tangent_not_certified"
        timer.log(event=stop, detail=str(error))
    return m, state.data, state.data, stop, updates


def run_arm(observation, arm, *, budget_seconds, settings=EngineSettings(), started_at=None):
    """Return raw and selected on-time original-frequency candidates using only Y."""
    aliases = {"air_no_ap": "soft_cie"}
    arm = aliases.get(arm, arm)
    if arm not in (*ARMS, *DIAGNOSTIC_ARMS):
        raise ValueError(f"Unrecognized online arm {arm!r}")
    if not np.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("The wall deadline must be finite and positive")
    if (settings.max_steps < 1 or settings.audit_stride < 1 or settings.pr_reset_stride < 1
            or not settings.betas or len(settings.betas) != len(settings.fourier_radii)
            or len(settings.betas) != len(settings.nie_betas)
            or any(b < a for a, b in zip(settings.fourier_radii, settings.fourier_radii[1:]))):
        raise ValueError("Invalid shared CIE schedule")
    timer = _Timer(budget_seconds, started_at)
    with threadpool_limits(limits=1, user_api="blas"):
        physical = _Physical(observation, settings, timer)
        audit = _Audit(physical, timer)
        air = audit.air.material
        air_state = _State(np.zeros_like(observation.E), observation.E, audit.air.data, 0.0)
        m, state = air, air_state
        initializer = dict(status="not_requested")
        if arm in ("init_pr_reset", "init_no_ap", "init_ap"):
            m, seeded_state, initializer = _calibrate(audit, physical, settings, timer)
            if seeded_state is not None:
                state = seeded_state
        if arm == "dbim":
            result = _run_dbim(m, state, audit, physical, settings, timer)
        else:
            reset = arm in ("air_pr_reset", "init_pr_reset", "air_ap", "init_ap", "air_ap_control")
            routed = arm in ("air_ap", "init_ap", "air_ap_control")
            method = arm if arm in ("hard_cie", "nie", "som") else "soft_cie"
            result = _run_current(method, m, state, audit, physical, settings, timer,
                                  reset=reset, routed=routed, diagnostic=arm == "air_ap_control")
        return audit.finish(*result, initializer)


def run_sampling(observation, *, budget_seconds, settings=EngineSettings(), started_at=None):
    """Evaluate the four quantitative initializers without later CIE updates."""
    timer = _Timer(budget_seconds, started_at)
    with threadpool_limits(limits=1, user_api="blas"):
        physical = _Physical(observation, settings, timer)
        audit = _Audit(physical, timer)
        m, state, initializer = _calibrate(audit, physical, settings, timer)
        data = audit.air.data if state is None else state.data
        return audit.finish(m, data, data, "sampling_calibrated", 0, initializer)


def run_common_corrector(observation, start_m, *, budget_seconds, steps=3,
                         settings=EngineSettings(), started_at=None):
    """A separately timed, optionally applied, common physical correction."""
    timer = _Timer(budget_seconds, started_at)
    with threadpool_limits(limits=1, user_api="blas"):
        settings = replace(settings, dbim_steps=steps)
        physical = _Physical(observation, settings, timer)
        audit = _Audit(physical, timer)
        material = np.asarray(start_m, dtype=float).reshape(-1)
        if (len(material) != observation.E.shape[0] or not np.isfinite(material).all()
                or np.min(material) < observation.bounds[0] or np.max(material) > observation.bounds[1]):
            raise ValueError("Correction requires an admissible original-frequency material")
        state = physical.state(material)
        checkpoint = audit.add(material, state, 0, "common_corrector_start")
        if checkpoint is None:
            raise _WallLimit
        audit.best = checkpoint
        audit.candidates = [checkpoint]
        result = _run_dbim(material, state, audit, physical, settings, timer)
        return audit.finish(*result, dict(status="common_corrector"))
