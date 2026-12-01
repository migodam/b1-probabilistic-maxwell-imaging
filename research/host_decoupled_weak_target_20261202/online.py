"""Training-port-only linearization and trust steps for disk-pulse TM inversion."""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve, svd
from scipy.linalg.blas import dsyrk
from scipy.ndimage import binary_dilation, gaussian_filter, generate_binary_structure, label


HERE = Path(__file__).resolve().parent
TM_SOURCE = HERE.parent / "tm_scattering_pathology_20261202"
if str(TM_SOURCE) not in sys.path:
    sys.path.insert(0, str(TM_SOURCE))

from baselines import run_method  # noqa: E402
from physics import CoarseTM  # noqa: E402


@dataclass
class Reading:
    model: CoarseTM
    measured: np.ndarray
    noise_sigma: float
    path: Path


def load_reading(path):
    """Read only the fields needed for a training-port solve."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as pack:
        geometry = {key: pack[key] for key in ("n", "width", "k", "tx_angles", "rx_xy")}
        measured = np.asarray(pack["Y"], dtype=np.complex128)
        sigma = float(pack["noise_sigma"])
        noise_relative = float(pack["noise_relative"])
    if measured.shape != (len(geometry["rx_xy"]), len(geometry["tx_angles"])):
        raise ValueError(f"Training port geometry and Y disagree in {path}")
    if not np.isfinite(measured).all() or not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"Expected finite training measurements and positive noise sigma in {path}")
    model = CoarseTM(int(geometry["n"]), float(geometry["width"]), float(geometry["k"]),
                     geometry["tx_angles"], geometry["rx_xy"])
    model.noise_sigma = sigma
    model.noise_relative = noise_relative
    return Reading(model, measured, sigma, path)


def real_whiten(values, noise_sigma):
    """Sigma is the RMS complex noise per channel, so each real part has variance sigma²/2."""
    scale = np.sqrt(2.0) / noise_sigma
    return scale * np.concatenate((values.real, values.imag), axis=0)


class TrainingProblem:
    """Shared material and exact states on one or more independently whitened port packs."""

    def __init__(self, readings):
        self.readings = tuple(readings)
        if not self.readings:
            raise ValueError("A training problem requires at least one public port pack")
        self.side = self.readings[0].model.n
        self.size = self.side**2
        width = self.readings[0].model.width
        if any(reading.model.n != self.side or reading.model.width != width
               for reading in self.readings):
            raise ValueError("A shared material requires the same material grid in every pack")
        self.port_count = sum(reading.measured.size for reading in self.readings)
        self.full_wave_calls = self.jacobian_calls = 0

    def state(self, chi):
        self.full_wave_calls += len(self.readings)
        ports = []
        fields = []
        residual_blocks = []
        for reading in self.readings:
            pred, _, field = reading.model.forward(chi)
            ports.append(pred)
            fields.append(field)
            residual_blocks.append(real_whiten((pred - reading.measured).ravel(), reading.noise_sigma))
        return tuple(ports), tuple(fields), np.concatenate(residual_blocks)

    def jacobian(self, chi, fields):
        self.jacobian_calls += len(self.readings)
        result = np.empty((2 * self.port_count, self.size), dtype=float, order="F")
        offset = 0
        for reading, field in zip(self.readings, fields):
            jacobian = reading.model.jacobian(chi, field).reshape(-1, self.size)
            count = reading.measured.size
            scale = np.sqrt(2.0) / reading.noise_sigma
            result[offset:offset + count] = scale * jacobian.real
            result[offset + count:offset + 2 * count] = scale * jacobian.imag
            offset += 2 * count
        return result

    def cost(self):
        return (
            self.full_wave_calls, self.jacobian_calls,
            sum(reading.model.state_factorizations for reading in self.readings),
            sum(reading.model.state_rhs for reading in self.readings),
        )


COST_COLUMNS = ("forward_calls", "jacobian_calls", "state_factorizations", "state_rhs")


@dataclass
class HostBasis:
    vectors: np.ndarray
    singular: np.ndarray
    shrink: np.ndarray
    rows: int

    def apply(self, value):
        if not self.shrink.size:
            return value
        coefficients = self.vectors.T @ value
        if value.ndim == 2:
            coefficients *= self.shrink[:, None]
        else:
            coefficients *= self.shrink
        return value - self.vectors @ coefficients

    def noise_variance(self, direction):
        covariance_factor = self.apply(direction)
        return float(covariance_factor @ covariance_factor)

    @property
    def noise_trace(self):
        return float(self.rows - np.sum(2 * self.shrink - self.shrink**2))

    @property
    def rank(self):
        return self.shrink.size


def make_host_basis(host_jacobian, scheme, *, rtol, atol, host_damping):
    """Return P with residual and Jacobian transformed by the same operator.

    The ridge scheme uses the square root of the nuisance-profiled metric.
    """
    rows, cols = host_jacobian.shape
    identity = HostBasis(np.empty((rows, 0)), np.empty(0), np.empty(0), rows)
    if scheme == "identity" or not cols:
        return identity
    vectors, singular, _ = svd(host_jacobian, full_matrices=False, check_finite=False)
    if scheme == "hard":
        numerical_floor = max(rtol, max(rows, cols) * np.finfo(float).eps) * singular[0]
        chosen = (singular >= atol) & (singular > numerical_floor)
        shrink = np.ones(int(chosen.sum()))
    elif scheme == "ridge":
        chosen = singular > 0.0
        shrink = 1.0 - np.sqrt(host_damping / (singular[chosen]**2 + host_damping))
    else:
        raise ValueError(f"Unknown host suppression operator {scheme!r}")
    return HostBasis(np.asfortranarray(vectors[:, chosen]), singular, shrink, rows)


def damped_direction(matrix, residual, damping):
    """Solve min 0.5 ||r + A p||² + 0.5 lambda ||p||²."""
    rows, cols = matrix.shape
    if not cols:
        return np.empty(0)
    if rows < cols:
        gram = dsyrk(1.0, matrix, trans=0, lower=1)
        gram.flat[::rows + 1] += damping
        dual = cho_solve(cho_factor(gram, lower=True, overwrite_a=True, check_finite=False),
                        residual, check_finite=False)
        return -(matrix.T @ dual)
    grad = matrix.T @ residual
    gram = dsyrk(1.0, matrix, trans=1, lower=1)
    gram.flat[::cols + 1] += damping
    return cho_solve(cho_factor(gram, lower=True, overwrite_a=True, check_finite=False),
                     -grad, check_finite=False)


def squared_norm(value):
    flat = np.ravel(value, order="K")
    return float(flat @ flat)


METHODS = ("host_projected", "host_identity", "joint_gn")
DIAGNOSTIC_COLUMNS = (
    "host_threshold", "host_fraction", "host_columns", "weak_columns", "projection_rank",
    "projected_noise_df", "projected_residual_norm2", "aggregate_weak_retention",
    "aggregate_host_retention", "weak_direction_retention", "weak_direction_d",
    "template_alignment_z", "original_predicted_gain", "original_actual_gain", "original_actual_gain_z",
    "projected_predicted_gain", "projected_actual_gain", "original_gain_ratio",
    "alpha", "damping", "damping_relative", "host_spectrum_max", "host_spectrum_cutoff",
    "projector_orthogonality_error", "cauchy_fallback",
)


@dataclass(frozen=True)
class Settings:
    warm_steps: int = 8
    chi_upper: float = 6.0
    host_smooth: float = 0.75
    host_threshold: float = 0.85
    host_relative_threshold: float = 0.55
    host_percentile: float = 98.0
    host_min_component: int = 5
    host_min_fraction: float = 0.008
    host_max_fraction: float = 0.45
    host_mode_amplitude: float = 0.25
    host_singular_cutoff: float = 1.0
    max_removed_fraction: float = 0.5
    minimum_weak_retention: float = 0.15
    noise_ratio_gate: float = 1.25
    minimum_template_z: float = 3.5
    weak_limit: float = 0.25
    host_limit: float = 0.5
    damping_relative: float = 0.02
    minimum_gain_ratio: float = 0.05
    armijo: float = 1e-4
    trial_alphas: tuple = (1.0, 0.5, 0.25, 0.125, 0.0625)


def adaptive_host(chi, side, settings):
    smoothed = gaussian_filter(chi.reshape(side, side), settings.host_smooth, mode="nearest")
    threshold = max(settings.host_threshold,
                    settings.host_relative_threshold * np.percentile(smoothed, settings.host_percentile))
    groups, count = label(smoothed >= threshold, structure=generate_binary_structure(2, 2))
    sizes = np.bincount(groups.ravel(), minlength=count + 1)
    sizes[0] = 0
    core = sizes[groups] >= settings.host_min_component
    halo = binary_dilation(core, structure=generate_binary_structure(2, 1))
    fraction = float(halo.mean())
    valid = settings.host_min_fraction <= fraction <= settings.host_max_fraction
    return core.ravel(), halo.ravel(), threshold, fraction, valid


def profiled_linear_metrics(basis, weak, host, residual):
    projected_weak = basis.apply(weak)
    projected_residual = basis.apply(residual)
    weak_retention = np.sqrt(squared_norm(projected_weak) / max(squared_norm(weak), np.finfo(float).tiny))
    host_retention = (np.sqrt(squared_norm(basis.apply(host)) / squared_norm(host))
                      if squared_norm(host) else 0.0)
    return projected_weak, projected_residual, weak_retention, host_retention


def fit_delta(matrix, residual, damping, chi, limit, upper):
    raw_direction = damped_direction(matrix, residual, damping)
    scale = max(1.0, float(np.max(np.abs(raw_direction), initial=0.0)) / limit)
    bounded_direction = np.clip(chi + raw_direction / scale, 0.0, upper) - chi
    gradient = matrix.T @ residual
    if float(gradient @ bounded_direction) < 0.0:
        return raw_direction, bounded_direction, False
    grad_scale = float(np.max(np.abs(gradient), initial=0.0))
    if not grad_scale:
        return raw_direction, bounded_direction, False
    cauchy = np.clip(chi - limit * gradient / grad_scale, 0.0, upper) - chi
    curvature = squared_norm(matrix @ cauchy) + damping * squared_norm(cauchy)
    if curvature:
        cauchy *= np.clip(-float(gradient @ cauchy) / curvature, 0.0, 1.0)
    return raw_direction, cauchy, True


def actual_step(problem, chi, delta, matrix, residual, basis, settings):
    """Common projected-box line search against the exact original-wave residual."""
    derivative = matrix @ delta
    slope = float(residual @ derivative)
    curvature = squared_norm(derivative)
    if not np.isfinite(slope) or slope >= 0.0:
        return None, [], "not_original_descent"
    initial_loss = 0.5 * squared_norm(residual)
    initial_projected_loss = 0.5 * squared_norm(basis.apply(residual))
    trials = []
    for alpha in settings.trial_alphas:
        tangent_residual = residual + alpha * derivative
        predicted = -alpha * slope - 0.5 * alpha**2 * curvature
        projected_predicted = initial_projected_loss - 0.5 * squared_norm(basis.apply(tangent_residual))
        if predicted <= 0.0:
            trials.append((alpha, predicted, np.nan, projected_predicted, np.nan, "no_linear_gain"))
            continue
        proposed = np.clip(chi + alpha * delta, 0.0, settings.chi_upper)
        try:
            state = problem.state(proposed)
            actual = initial_loss - 0.5 * squared_norm(state[2])
            projected_actual = initial_projected_loss - 0.5 * squared_norm(basis.apply(state[2]))
        except (np.linalg.LinAlgError, RuntimeError, FloatingPointError):
            trials.append((alpha, predicted, np.nan, projected_predicted, np.nan, "state_solve_error"))
            continue
        if np.isfinite(actual) and actual >= max(-settings.armijo * alpha * slope,
                                                 settings.minimum_gain_ratio * predicted):
            trials.append((alpha, predicted, actual, projected_predicted, projected_actual, "accepted"))
            return (proposed, state), trials, "accepted"
        trials.append((alpha, predicted, actual, projected_predicted, projected_actual, "no_nonlinear_gain"))
    return None, trials, "line_search_rejected"


def direction_metrics(basis, delta, matrix, residual):
    direction = matrix @ delta
    projected = basis.apply(direction)
    raw_norm = np.sqrt(squared_norm(direction))
    projected_norm = np.sqrt(squared_norm(projected))
    noise_sd = np.sqrt(basis.noise_variance(projected))
    z = (-float(projected @ basis.apply(residual)) / noise_sd if noise_sd else 0.0)
    return projected_norm / raw_norm if raw_norm else 0.0, projected_norm, z


def run_online(problem, method, steps=200, settings=Settings()):
    """Run the frozen alternating schedule and preserve the full path."""
    from dataclasses import asdict
    from time import perf_counter, process_time

    if method not in METHODS or steps < 1:
        raise ValueError(f"Unknown method or invalid step count: {method!r}, {steps}")
    clock, cpu = perf_counter(), process_time()
    size, rows = problem.size, 2 * problem.port_count
    measured_count = [r.measured.size for r in problem.readings]
    block_slices = np.split(np.arange(rows), 2 * np.cumsum(measured_count)[:-1])
    data_norms = [squared_norm(real_whiten(r.measured.ravel(), r.noise_sigma)) for r in problem.readings]
    eye = make_host_basis(np.empty((rows, 0)), "identity", rtol=0.0, atol=0.0, host_damping=0.0)
    chi = np.zeros(size, dtype=float)
    state = problem.state(chi)
    warm_steps = min(settings.warm_steps, steps)
    first = problem.readings[0]
    warm = (run_method(first.model, first.measured, "cie_hard", warm_steps) if warm_steps else None)
    warm_wall = perf_counter() - clock
    warm_cpu = process_time() - cpu

    material = np.empty((steps + 1, size), dtype=float)
    white_residual = np.empty((steps + 1, rows), dtype=float)
    field_error = np.empty((steps + 1, len(block_slices)), dtype=float)
    cumulative_cost = np.empty((steps + 1, len(COST_COLUMNS)), dtype=np.int64)
    wall_seconds = np.empty(steps + 1)
    cpu_seconds = np.empty(steps + 1)
    warm_health = np.full(steps + 1, np.nan)
    raw_update = np.zeros((steps, size))
    proposed_update = np.zeros((steps, size))
    actual_update = np.zeros((steps, size))
    host_core = np.zeros((steps, size), dtype=bool)
    host_mask = np.zeros_like(host_core)
    update_mask = np.zeros_like(host_core)
    gradient = np.full((steps, size), np.nan)
    projected_gradient = np.full_like(gradient, np.nan)
    host_spectrum = np.full((steps, min(rows, size)), np.nan)
    diagnostics = np.full((steps, len(DIAGNOSTIC_COLUMNS)), np.nan)
    trial_columns = ("alpha", "original_predicted_gain", "original_actual_gain",
                     "projected_predicted_gain", "projected_actual_gain")
    trial_metrics = np.full((steps, len(settings.trial_alphas), len(trial_columns)), np.nan)
    trial_status = np.full((steps, len(settings.trial_alphas)), "", dtype="U24")
    phase = np.full(steps, "", dtype="U16")
    decision = np.full(steps, "", dtype="U30")

    def save_state(index):
        material[index] = chi
        white_residual[index] = state[2]
        field_error[index] = [np.sqrt(squared_norm(state[2][block]) / norm)
                              for block, norm in zip(block_slices, data_norms)]
        cumulative_cost[index] = problem.cost()
        wall_seconds[index] = perf_counter() - clock
        cpu_seconds[index] = process_time() - cpu

    save_state(0)
    jacobian = None
    if warm is not None:
        warm_health[:warm_steps + 1] = warm["native_objective"]
        # Strictly replay the warm materials for physical measurements. The
        # costs appear at each checkpoint but the results do not select warm states.
        for index in range(1, warm_steps + 1):
            updated = warm["chi"][index].copy()
            actual_update[index - 1] = updated - chi
            chi, state = updated, problem.state(updated)
            phase[index - 1] = "hard_cie_warm"
            decision[index - 1] = "warm_native"
            save_state(index)
        # The CIE warm prefix ran as an immutable block before its physical
        # replay. Prefix CPU/wall include only warm work completed by index.
        warm_wall_after, warm_cpu_after = warm["wall_seconds"], warm["cpu_seconds"]
        wall_seconds[:warm_steps + 1] -= warm_wall_after[-1] - warm_wall_after
        cpu_seconds[:warm_steps + 1] -= warm_cpu_after[-1] - warm_cpu_after

    for index in range(warm_steps + 1, steps + 1):
        offset = index - 1
        core, host, threshold, fraction, host_valid = adaptive_host(chi, problem.side, settings)
        host_core[offset], host_mask[offset] = core, host
        weak_slot = (index - warm_steps) % 2 == 1
        is_weak = method != "joint_gn" and host_valid and weak_slot
        is_host = method != "joint_gn" and host_valid and not weak_slot
        phase[offset] = "weak" if is_weak else "host" if is_host else "joint"
        if method != "joint_gn" and not host_valid:
            phase[offset] = "joint_fallback"
        allowed = ~host if is_weak else host if is_host else np.ones(size, dtype=bool)
        update_mask[offset] = allowed
        values = dict(host_threshold=threshold, host_fraction=fraction, host_columns=int(host.sum()),
                      weak_columns=int((~host).sum()), damping_relative=settings.damping_relative)

        def stamp(status):
            decision[offset] = status
            for column, name in enumerate(DIAGNOSTIC_COLUMNS):
                if name in values:
                    diagnostics[offset, column] = values[name]
            save_state(index)

        residual = state[2]
        if is_weak and squared_norm(residual) <= settings.noise_ratio_gate * residual.size:
            stamp("low_training_discrepancy")
            continue

        if jacobian is None:
            jacobian = problem.jacobian(chi, state[1])
        gradient[offset] = jacobian.T @ residual
        damping = settings.damping_relative * max(
            float(np.einsum("ij,ij->j", jacobian, jacobian).max()), np.finfo(float).tiny,
        )
        values["damping"] = damping
        subset = np.asfortranarray(jacobian[:, allowed])
        host_jacobian = settings.host_mode_amplitude * jacobian[:, host] if is_weak else np.empty((rows, 0))
        basis = (make_host_basis(host_jacobian, "hard", rtol=0.0, atol=settings.host_singular_cutoff,
                                 host_damping=damping)
                 if is_weak and method == "host_projected" else eye)
        fit_matrix, fit_residual, weak_retention, host_retention = profiled_linear_metrics(
            basis, subset, host_jacobian, residual,
        )
        projected_gradient[offset] = jacobian.T @ basis.apply(fit_residual)
        if basis.rank:
            orthogonality = basis.vectors.T @ basis.vectors - np.eye(basis.rank)
            values["projector_orthogonality_error"] = float(np.max(np.abs(orthogonality)))
        if basis.singular.size:
            host_spectrum[offset, :basis.singular.size] = basis.singular
            values["host_spectrum_max"] = basis.singular[0]
            values["host_spectrum_cutoff"] = settings.host_singular_cutoff
        values.update(projection_rank=basis.rank, projected_noise_df=basis.noise_trace,
                      projected_residual_norm2=squared_norm(fit_residual),
                      aggregate_weak_retention=weak_retention, aggregate_host_retention=host_retention)
        if basis.rank > settings.max_removed_fraction * rows:
            stamp("excess_removed_modes")
            continue
        if is_weak and weak_retention < settings.minimum_weak_retention:
            stamp("low_weak_retention")
            continue
        limit = settings.weak_limit if is_weak else settings.host_limit
        raw, bounded, cauchy = fit_delta(
            fit_matrix, fit_residual, damping, chi[allowed], limit, settings.chi_upper,
        )
        values["cauchy_fallback"] = int(cauchy)
        raw_update[offset, allowed] = raw
        proposed_update[offset, allowed] = bounded
        retention, d, z = direction_metrics(basis, bounded, subset, residual)
        values.update(weak_direction_retention=retention, weak_direction_d=d, template_alignment_z=z)
        if is_weak and z < settings.minimum_template_z:
            stamp("weak_template_below_floor")
            continue

        candidate, trials, status = actual_step(
            problem, chi, proposed_update[offset], jacobian, residual, basis, settings,
        )
        for trial, (*numbers, trial_decision) in enumerate(trials):
            trial_metrics[offset, trial] = numbers
            trial_status[offset, trial] = trial_decision
        if candidate is not None:
            updated, new_state = candidate
            actual_update[offset] = updated - chi
            alpha, predicted, actual, proj_predicted, proj_actual, _ = trials[-1]
            actual_signal = np.sqrt(squared_norm(new_state[2] - residual))
            values.update(alpha=alpha, original_predicted_gain=predicted, original_actual_gain=actual,
                          original_actual_gain_z=actual / actual_signal if actual_signal else 0.0,
                          projected_predicted_gain=proj_predicted, projected_actual_gain=proj_actual,
                          original_gain_ratio=actual / predicted)
            chi, state = updated, new_state
            jacobian = None
        stamp(status)

    return dict(
        chi=material, pre_chi=material[:-1], white_residual=white_residual,
        pre_white_residual=white_residual[:-1], relative_field_error=field_error,
        native_objective=0.5 * np.einsum("ij,ij->i", white_residual, white_residual),
        warm_native_objective=warm_health,
        wall_seconds=wall_seconds, cpu_seconds=cpu_seconds,
        cost_columns=np.array(COST_COLUMNS), cost=cumulative_cost,
        raw_update=raw_update, proposed_update=proposed_update, accepted_update=actual_update,
        host_core=host_core, host_mask=host_mask, update_mask=update_mask, host_singular=host_spectrum,
        pre_white_gradient=gradient, pre_projected_white_gradient=projected_gradient, diagnostics=diagnostics,
        diagnostic_columns=np.array(DIAGNOSTIC_COLUMNS), phase=phase, decision=decision,
        trial_metrics=trial_metrics, trial_columns=np.array(trial_columns), trial_status=trial_status,
        info=dict(method=method, steps=steps, warm_steps=warm_steps, warm_setup_wall_s=warm_wall,
                  warm_setup_cpu_s=warm_cpu, wall_seconds=perf_counter() - clock,
                  cpu_seconds=process_time() - cpu, stop_reason="fixed_steps",
                  settings=asdict(settings), **dict(zip(COST_COLUMNS, problem.cost()))),
    )
