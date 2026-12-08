"""Competing inverse backends on one sealed training packet and physical rig."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter, process_time

# Set before importing numerical libraries. The study runner is sequential.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.fft import ifftn
from scipy.linalg import qr, svd
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits

from backend_models import MaterialPrior, STUDY, make_bands, source_modules


METHODS = ("dbim", "tsom", "fft_tsom", "shifted")
JOINT = ("immediate_joint", "fisher_joint")
FIXED_SPLIT = ("native_five", "known_rf_matched", "oracle")
SCALES = (1., .5, .25, .125, .0625)
SPLIT_RANKS = (32, 72, 128)
BETAS = (.8, .4, .2)
STATE_WEIGHT = 24000.


class Deadline(Exception):
    pass


@dataclass
class Clock:
    seconds: float
    start: float = field(default_factory=perf_counter)
    cpu: float = field(default_factory=process_time)

    def elapsed(self):
        return perf_counter() - self.start

    def check(self):
        if self.elapsed() >= self.seconds:
            raise Deadline


def square_norm(a):
    return np.vdot(a, a).real


def sym(a):
    return .5 * (a + a.swapaxes(-1, -2))


class Objective:
    def __init__(self, bands, observation, clock):
        self.bands, self.observation, self.clock = bands, observation, clock
        self.waves = np.asarray(observation.wave, dtype=complex)
        sigma = np.asarray(observation.sigma, dtype=float)
        if self.waves.ndim != 3 or self.waves.shape[0] != len(bands):
            raise ValueError("Expected train waves indexed by band, state, then reciprocal sample")
        self.rows = self.waves.size
        self.sigma = np.broadcast_to(sigma.reshape(len(bands), -1, 1), self.waves.shape)
        self.normalization = self.sigma * np.sqrt(self.rows)
        self.low, self.high = bands[0].low, bands[0].high
        self.prior = MaterialPrior(bands[0].material_shape, len(self.low), self.rows)
        self.state_calls = 0
        self.tangent_calls = 0
        self.trace = []
        self.snapshots = []
        self.snapshot_times = []
        self.best = None

    def trial(self, material, earlier=None):
        packed = []
        for k, band in enumerate(self.bands):
            self.clock.check()
            previous = None if earlier is None else earlier[1][k][1]
            state = band.state(material, previous)
            if band.model in ("drop_feedback", "drop_cross"):
                delta, _ = band.active_increment(state[0])
                prediction, _ = self.observation.predict_admittance_band(k, delta)
            else:
                prediction, _ = self.observation.predict_band(k, state[0])
            self.state_calls += 1
            r = (prediction - self.waves[k]) / self.normalization[k]
            packed.append((r.ravel(), state, prediction))
        residual, states, predictions = map(tuple, zip(*packed, strict=True))
        residual = np.concatenate(residual)
        total = .5 * square_norm(residual) + self.prior.evaluate(material)
        self.clock.check()
        if not np.isfinite(total):
            raise ArithmeticError("Nonfinite forward objective")
        return float(total), states, residual, predictions

    def audit(self, material, result, iteration, **extra):
        entry = {"iteration": iteration, "wall_s": self.clock.elapsed(),
                 "objective": result[0], "train_rms_sigma": float(np.linalg.norm(result[2])),
                 "largest_state_residual": max(float(state[2]) for state in result[1]), **extra}
        improved = self.best is None or result[0] < self.best[1][0]
        if improved and entry["wall_s"] <= self.clock.seconds:
            self.best = (material.copy(), result)
            self.snapshots.append(material.copy())
            self.snapshot_times.append(entry["wall_s"])
        entry["selected"] = improved and entry["wall_s"] <= self.clock.seconds
        self.trace.append(entry)

    def tangent(self, material, result):
        derivatives = []
        for k, (band, state) in enumerate(zip(self.bands, result[1], strict=True)):
            self.clock.check()
            dz = band.jacobian(material, state)
            if band.model in ("drop_feedback", "drop_cross"):
                delta, du = band.active_increment(state[0], dz)
                _, wave_jac = self.observation.predict_admittance_band(k, delta, tangent=du)
            else:
                _, wave_jac = self.observation.predict_band(k, state[0], dz)
            derivatives.append((wave_jac / self.normalization[k][..., None]).reshape(-1, len(self.low)))
            self.tangent_calls += 1
        gradients = np.concatenate(derivatives, axis=0)
        return np.r_[gradients.real, gradients.imag]


def dbim_fit(objective, material, initial, iterations):
    damping = .012
    accepted = True
    result = initial
    for step in range(1, iterations + 1):
        objective.clock.check()
        if accepted:
            jac = objective.tangent(material, result)
            residual = np.r_[result[2].real, result[2].imag]
            _, prior_grad, prior_hess = objective.prior.evaluate(material, derivative=True)
            grad = jac.T @ residual + prior_grad
            active = (((material <= objective.low + 1e-11) & (grad > 0))
                      | ((material >= objective.high - 1e-11) & (grad < 0)))
            free = np.flatnonzero(~active)
            if not len(free) or np.linalg.norm(grad[free], np.inf) < 2e-6:
                return "projected gradient tolerance"
            jf = jac[:, free].copy()
            tangent_prior = prior_hess[free][:, free]
            diag = np.sum(jf * jf, axis=0) + tangent_prior.diagonal()
        shift = damping * np.maximum(diag, 1e-6)

        def normal(v):
            return jf.T @ (jf @ v) + tangent_prior @ v + shift * v

        matrix = LinearOperator((len(free),) * 2, matvec=normal, dtype=float)
        m = LinearOperator(matrix.shape, matvec=lambda v: v / (diag + shift), dtype=float)
        direction, cg_info = cg(matrix, -grad[free], M=m, rtol=.045, atol=0., maxiter=42,
                                callback=lambda _: objective.clock.check())
        proposed = material.copy()
        proposed[free] += direction
        proposed = np.clip(proposed, objective.low, objective.high)
        if np.linalg.norm(proposed - material) < 1e-8:
            return "projected step tolerance"
        try:
            trial = objective.trial(proposed, result)
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as error:
            damping *= 8.
            accepted = False
            objective.trace.append({"iteration": step, "wall_s": objective.clock.elapsed(),
                                    "selected": False, "rejected_state": str(error)})
            if damping >= 1e5:
                return "repeated state failures"
            continue
        objective.audit(proposed, trial, step, damping=damping, cg_info=int(cg_info))
        accepted = trial[0] < result[0]
        if accepted:
            material, result = proposed, trial
            damping = max(damping / 2.5, 1e-5)
        else:
            damping *= 7.
            if damping >= 1e5:
                return "damped step stalled"
    return "iteration limit"


def receiver_split(receiver):
    left, singular, right_h = svd(receiver, full_matrices=False, check_finite=False)
    if singular[0] < 1e-30 or len(singular) < 2:
        raise ArithmeticError("Receiver has no resolvable split")
    energy_rank = int(np.searchsorted(np.cumsum(singular**2) / square_norm(singular), .99) + 1)
    reliable = int(np.count_nonzero(singular >= .06 * singular[0]))
    rank = min(max(energy_rank, min(10, reliable)), reliable, 12, len(singular)-1)
    return left[:, :rank], singular[:rank], right_h[:rank].conj().T


def one_sided_rsvd(band, rank, clock):
    """Leading right singular current directions from the matrix-free Green operator."""
    rng = np.random.default_rng(251643)
    width = min(band.dof, rank + 12)
    v = rng.normal(size=(band.dof, width)) + 1j * rng.normal(size=(band.dof, width))
    clock.check()
    q, _ = qr(band.apply_green_adjoint(v), mode="economic", check_finite=False)
    for _ in range(2):
        clock.check()
        left, _ = qr(band.apply_green(q), mode="economic", check_finite=False)
        q, _ = qr(band.apply_green_adjoint(left), mode="economic", check_finite=False)
    clock.check()
    _, leading, right = svd(band.apply_green(q), full_matrices=False, check_finite=False)
    clock.check()
    return q @ right[:rank].conj().T, leading[:rank]


def fourier_basis(band, rank):
    axes = [np.fft.fftfreq(n) * n for n in band.grid_shape]
    angular = sorted(product(*axes), key=lambda f: (float(np.dot(f, f)), tuple(f)))
    number = min(len(angular), int(np.ceil(rank / band.components)))
    frequency = np.rint(np.asarray(angular[:number])).astype(int)
    frequency %= np.asarray(band.grid_shape)
    coefficients = np.zeros((number,) + band.grid_shape, complex)
    coefficients[(np.arange(number), *frequency.T)] = 1.
    axes = tuple(range(1, coefficients.ndim))
    waves = ifftn(coefficients, axes=axes, norm="ortho", workers=1).reshape(number, band.spatial).T
    waves = (waves[:, None, :, None] * np.eye(band.components)[None, :, None, :])
    return band.spatial_write(waves.reshape(band.spatial, band.components, -1))[..., :rank]


def local_matrix(band, matrix, fields):
    return band.spatial_write(np.einsum("vij,vjp->vip", matrix, band.spatial_read(fields), optimize=True))


@dataclass(frozen=True)
class CurrentPhase:
    basis: np.ndarray
    image: np.ndarray
    receiver: np.ndarray
    remaining_receiver_ratio: float


@dataclass(frozen=True)
class CurrentGeometry:
    left: np.ndarray
    singular: np.ndarray
    visible: np.ndarray
    phases: dict[int, CurrentPhase]


def projected_current_modes(band, method, visible, clock):
    largest = min(SPLIT_RANKS[-1], band.dof - visible.shape[1])
    if method == "tsom":
        raw_modes, _ = one_sided_rsvd(band, largest, clock)
    else:
        raw_modes = fourier_basis(band, largest)
    return raw_modes - visible @ (visible.conj().T @ raw_modes)


def current_phase(band, modes, rank):
    count = min(rank, modes.shape[1])
    q, r = qr(modes[:, :count], mode="economic", check_finite=False)
    # A regular port array can remove an exactly visible Fourier direction
    # from the projected basis. Retain only the nonzero directions.
    _, sigma, vh = svd(r, full_matrices=False, check_finite=False)
    keep = sigma > 1e-9 * sigma[0]
    basis = q @ ((r @ vh[keep].conj().T) / sigma[keep])
    image = band.apply_green(basis)
    receiver = band.rx @ basis
    return CurrentPhase(basis, image, receiver, float(np.linalg.norm(receiver) / np.linalg.norm(band.rx)))


def prepare_current_geometry(band, method, clock, split=None):
    """Construct only band geometry, without a material or an observation."""
    left, singular, visible = receiver_split(band.rx) if split is None else split
    projected = projected_current_modes(band, method, visible, clock)
    phases = {}
    for rank in SPLIT_RANKS:
        phase = current_phase(band, projected, rank)
        for values in (phase.basis, phase.image, phase.receiver):
            values.flags.writeable = False
        phases[rank] = phase
    for values in (left, singular, visible):
        values.flags.writeable = False
    return CurrentGeometry(left, singular, visible, phases)


class SplitBand:
    """Deterministic current plus a bank of receiver-projected ambiguous modes."""

    def __init__(self, objective, k, method, geometry=None):
        self.objective, self.k = objective, k
        self.band = objective.bands[k]
        self.size = self.band.nport
        self.geometry = geometry
        if geometry is None:
            left, sing, self.visible = receiver_split(self.band.rx)
        else:
            left, sing, self.visible = geometry.left, geometry.singular, geometry.visible
        decoded = objective.observation.native_increment_band(k)
        self.offset = self.visible @ ((left.conj().T @ decoded) / sing[:, None])
        self.field_offset = self.band.drive + self.band.apply_green(self.offset)
        self.weight = STATE_WEIGHT / (len(objective.bands) * self.size)
        self.weight /= np.maximum(np.sum(abs(self.band.drive)**2, axis=0), 1e-30)
        if geometry is None:
            self.projected_modes = projected_current_modes(self.band, method, self.visible, objective.clock)
        self.basis = None
        self.current = self.offset.copy()
        self.field = self.field_offset.copy()
        self.tangent = np.eye(self.size**2, dtype=complex).reshape(-1, self.size, self.size)

    def phase(self, rank):
        phase = (current_phase(self.band, self.projected_modes, rank) if self.geometry is None
                 else self.geometry.phases[rank])
        self.basis, self.green_basis, self.port_basis = phase.basis, phase.image, phase.receiver
        self.coeff = self.basis.conj().T @ (self.current - self.offset)
        self.current = self.offset + self.basis @ self.coeff
        self.field = self.field_offset + self.green_basis @ self.coeff
        return {"ambiguous_rank": self.basis.shape[1],
                "receiver_deterministic_rank": self.visible.shape[1],
                "remaining_receiver_ratio": phase.remaining_receiver_ratio}

    def shifted(self, material, beta):
        if beta == 0.:
            return None
        return np.linalg.inv(np.eye(self.band.components) + beta * self.band.material_matrix(material))

    def residual(self, current, tangent=False):
        delta = sym(self.band.rx @ current)
        wave, jac = self.objective.observation.predict_admittance_band(
            self.k, delta, tangent=self.tangent if tangent else None)
        scale = self.objective.normalization[self.k]
        residual = ((wave - self.objective.waves[self.k]) / scale).ravel()
        normalized = None if jac is None else (jac / scale[..., None]).reshape(-1, jac.shape[-1])
        return residual, normalized

    def update_current(self, material, beta):
        self.objective.clock.check()
        band = self.band
        residual, data_jac = self.residual(self.current, tangent=True)
        defect = self.current - band.material_apply(material, self.field)
        state_jac = self.basis - band.material_apply(material, self.green_basis)
        shift = self.shifted(material, beta)
        if shift is not None:
            defect = local_matrix(band, shift, defect)
            state_jac = local_matrix(band, shift, state_jac)

        def data_pull(value):
            return self.port_basis.conj().T @ sym((data_jac.conj().T @ value).reshape(self.size, self.size))

        state_h = state_jac.conj().T.copy()
        gradient = state_h @ (defect * self.weight) + data_pull(residual)
        diag = np.maximum(np.sum(abs(state_jac)**2, axis=0)[:, None] * self.weight, 1e-12)

        def normal(vector):
            coeff = vector.reshape(self.coeff.shape)
            local = state_h @ ((state_jac @ coeff) * self.weight)
            direction = data_jac @ sym(self.port_basis @ coeff).ravel()
            return (local + data_pull(direction)).ravel()

        n = self.coeff.size
        jac = LinearOperator((n, n), matvec=normal, dtype=complex)
        preconditioner = LinearOperator((n, n), matvec=lambda v: v / diag.ravel(), dtype=complex)
        update, _ = cg(jac, -gradient.ravel(), M=preconditioner, atol=0., rtol=2e-4, maxiter=7,
                       callback=lambda _: self.objective.clock.check())
        move = update.reshape(self.coeff.shape)
        state_increment = state_jac @ move
        increment = self.basis @ move
        ref_cost = square_norm(residual) + np.sum(abs(defect)**2 * self.weight)
        for step in SCALES:
            self.objective.clock.check()
            candidate = self.current + step * increment
            trial_residual, _ = self.residual(candidate)
            cost = square_norm(trial_residual) + np.sum(abs(defect + step * state_increment)**2 * self.weight)
            if cost <= ref_cost:
                self.coeff += step * move
                self.current = candidate
                self.field += step * (self.green_basis @ move)
                return float(np.linalg.norm(step * increment) / max(np.linalg.norm(self.current), 1e-30))
        return 0.

    def material_objective(self, material, beta):
        band = self.band
        defect = self.current - band.material_apply(material, self.field)
        if beta == 0.:
            error = defect
            field = self.field
            covector = error * self.weight
        else:
            inv = self.shifted(material, beta)
            error = local_matrix(band, inv, defect)
            field = self.field + beta * error
            covector = local_matrix(band, inv.conj().transpose(0, 2, 1), error * self.weight)
        return .5 * np.sum(abs(error)**2 * self.weight), -band.material_gradient(material, field, covector)

    def excluded_current(self, material, state):
        exact = self.band.exact_current(material, state)
        projected = self.visible @ (self.visible.conj().T @ exact)
        projected += self.basis @ (self.basis.conj().T @ exact)
        squared = square_norm(exact)
        return None if squared == 0 else float(square_norm(exact - projected) / squared)


def split_fit(objective, material, initial, method, iterations, geometry=None):
    if geometry is None:
        geometry = (None,) * len(objective.bands)
    split = [SplitBand(objective, k, method, entry) for k, entry in enumerate(geometry)]
    phase_rows = []
    for iteration in range(1, iterations + 1):
        objective.clock.check()
        # The three stages use the same nested dimensions and audit schedule.
        phase = min((iteration - 1) // 4, len(SPLIT_RANKS) - 1)
        beta = BETAS[phase] if method == "shifted" else 0.
        if phase == len(phase_rows):
            phases = [entry.phase(SPLIT_RANKS[phase]) for entry in split]
            phase_rows.append(phases)
        changes = [entry.update_current(material, beta) for entry in split]

        def material_loss(candidate):
            objective.clock.check()
            value, gradient, _ = objective.prior.evaluate(candidate, derivative=True)
            for entry in split:
                f, g = entry.material_objective(candidate, beta)
                value += f
                gradient += g
            return value, gradient

        update = minimize(material_loss, material, method="L-BFGS-B", jac=True,
                          bounds=list(zip(objective.low, objective.high, strict=True)),
                          options={"maxiter": 7, "maxls": 12, "gtol": 1e-7, "ftol": 1e-9})
        material = update.x
        try:
            trial = objective.trial(material, initial)
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as error:
            objective.trace.append({"iteration": iteration, "wall_s": objective.clock.elapsed(),
                                    "selected": False, "rejected_state": str(error)})
            continue
        fractions = [entry.excluded_current(material, state)
                     for entry, state in zip(split, trial[1], strict=True)]
        objective.audit(material, trial, iteration, beta=beta, coefficient_step=changes,
                        current_energy_excluded=fractions, basis=phase_rows[-1])
        initial = trial
    return "iteration limit"


def load_3d_metadata(case):
    src = STUDY / "em" / "qualified" / "legal" / f"{case}.npz"
    with np.load(src, allow_pickle=False) as data:
        return {key: data[key].item() for key in ("gap", "loss", "reference", "fixed_tuner")}


def load_backend_observation(case, regime, front, directory):
    from rf_observation import load_observation

    if front == "known_rf_matched":
        measured = load_observation(case, regime, "native_five", directory=directory)
        known = load_observation(case, regime, "oracle", directory=directory)
        # The methods differ in RF information only. Keep exactly the same
        # target samples and dwell-dependent receiver variance as Fixed GLS.
        return replace(known, wave=measured.wave, sigma=measured.sigma)
    key = "native_five" if front in JOINT else front
    return load_observation(case, regime, key, directory=directory)


def fit_case(case, regime, front, method, seconds, iterations, out, te_grid, pec_grid,
             model="full", rf_directory=None, prepared=None, band_bank=None, geometry=None, timing=None):
    name = f"{case}__{regime}__{front}__{model}__{method}"
    out = Path(out)
    record, data = out / f"{name}.json", out / f"{name}.npz"
    if record.exists():
        saved = json.loads(record.read_text())
        if (saved["budget_s"], saved["iteration_limit"], saved["grid"]) != (
                seconds, iterations, te_grid if case.startswith("TEWB") else pec_grid):
            raise ValueError(f"Incompatible existing fit {record}; use another output directory")
        if saved.get("timing_protocol", "cold_basis") != ("geometry_cached" if timing is not None else "cold_basis"):
            raise ValueError(f"Use separate output directories for cold and geometry-cached fits: {record}")
        if data.exists() or saved["status"] in ("calibration failed", "no candidate"):
            return saved
    out.mkdir(parents=True, exist_ok=True)
    preparation = perf_counter()
    try:
        observation = load_backend_observation(case, regime, front, rf_directory) if prepared is None else prepared
    except ValueError as error:
        if "was not calibrated" not in str(error):
            raise
        result = {"mother": case, "regime": regime, "calibration": front, "method": method, "model": model,
                  "status": "calibration failed", "stop": "calibration failed", "error": str(error),
                  "budget_s": seconds, "iteration_limit": iterations, "wall_s": 0., "paid_candidate_s": None,
                  "cpu_s": 0., "grid": te_grid if case.startswith("TEWB") else pec_grid,
                  "setup_wall_s": perf_counter() - preparation}
        temporary = record.with_suffix(".partial.json")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(record)
        return result
    is_te = case.startswith("TEWB")
    rig = None if is_te or band_bank is not None else load_3d_metadata(case)
    bands = make_bands(case, observation.z_background, te_grid, pec_grid, rig, model) if band_bank is None else band_bank
    setup_s = perf_counter() - preparation
    clock = Clock(seconds)
    def counters():
        counts = Counter()
        for band in bands:
            counts.update(band.interaction_counts)
        return counts

    prior_counts = counters()
    objective = Objective(bands, observation, clock)
    material = np.zeros_like(objective.low)
    status, detail = "fit", None
    try:
        if front in JOINT:
            from backend_joint import joint_fit

            stop = joint_fit(objective, material, iterations, fisher=front == "fisher_joint")
        else:
            initial = objective.trial(material)
            objective.audit(material, initial, 0)
            if method == "dbim":
                stop = dbim_fit(objective, material, initial, iterations)
            else:
                stop = split_fit(objective, material, initial, method, iterations, geometry)
    except Deadline:
        stop = "wall limit"
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as error:
        status, stop, detail = "failed", "solver error", f"{type(error).__name__}: {error}"
    result = {"mother": case, "regime": regime, "calibration": front, "method": method,
              "model": model, "status": status if objective.best is not None else "no candidate",
              "stop": stop, "error": detail, "budget_s": seconds, "iteration_limit": iterations,
              "wall_s": clock.elapsed(), "setup_wall_s": setup_s, "fixed_calibration_wall_s": float(observation.seconds),
              "cpu_s": process_time() - clock.cpu, "state_calls": objective.state_calls,
              "reciprocal_tangent_calls": objective.tangent_calls,
              "grid": te_grid if is_te else pec_grid, "chart": "33×33" if is_te else "normalized",
              "history": objective.trace, "interaction_work": dict(counters() - prior_counts),
              "timing_protocol": "cold_basis" if timing is None else "geometry_cached"}
    if timing is not None:
        result["geometry_preparation"] = timing
    result["science_observation_protocol"] = "native_five" if front in JOINT or front == "known_rf_matched" else front
    result["science_sigma"] = objective.sigma[:, :, 0].tolist()
    if objective.best is not None:
        candidate, selected = objective.best
        result["paid_candidate_s"] = objective.snapshot_times[-1]
        result["training_rms_sigma"] = float(np.linalg.norm(selected[2]))
        arrays = dict(material=candidate, train_wave=np.asarray(selected[3]),
                      trace_material=np.asarray(objective.snapshots), trace_seconds=objective.snapshot_times)
        if len(selected) > 4:
            arrays["fit_chart"] = np.asarray(selected[4])
        temporary = data.with_suffix(".partial.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(data)
    temporary = record.with_suffix(".partial.json")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(record)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--regimes", nargs="+", default=("R1", "R2", "R3"))
    parser.add_argument("--fronts", nargs="+", default=("native_five",))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--models", nargs="+", default=("full",),
                        choices=("full", "point", "drop_long", "drop_feedback", "drop_cross"))
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--te-grid", type=int, default=64)
    parser.add_argument("--pec-grid", type=int, default=10)
    parser.add_argument("--rf-directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds <= 0 or args.iterations <= 0:
        parser.error("Positive wall budget and iteration limit are required")
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot
    reserve_mac_memory_slot("Paper 1 inverse backends")
    with threadpool_limits(limits=1):
        for case, regime, front in product(args.cases, args.regimes, args.fronts):
            count = int(case[-2:]) % len(args.methods)
            order = args.methods[count:] + args.methods[:count]
            for model, method in product(args.models, order):
                if ((model == "drop_long" and not case.startswith("TEWB"))
                        or (model == "drop_cross" and case.startswith("TEWB"))):
                    continue
                if method != "dbim" and (model != "full" or front not in FIXED_SPLIT):
                    raise ValueError("Current splitting needs the full field model and a fixed invertible raw map")
                if front in JOINT and model != "full":
                    raise ValueError("Joint calibration comparisons use the full port model")
                result = fit_case(case, regime, front, method, args.seconds, args.iterations, args.out,
                                  args.te_grid, args.pec_grid, model, args.rf_directory)
                print(case, regime, front, model, method, result["stop"],
                      result.get("training_rms_sigma"), round(result["wall_s"], 2), flush=True)


if __name__ == "__main__":
    main()
