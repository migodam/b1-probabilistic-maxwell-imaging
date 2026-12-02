"""Matched scalar-TM phaseless inverse scattering on one real material grid."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter, process_time

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.linalg import lu_factor, lu_solve, svd
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import hankel1, j1


ARMS = ("phaseless_csi", "phaseless_dbim", "phaseless_hard_cie",
        "phaseless_som", "phaseless_soft_cie", "coherent_dbim", "reference_dbim",
        "reference2_dbim", "phaseless_soft_cie_amplitude")
JOINT_ARMS = {"phaseless_csi", "phaseless_hard_cie", "phaseless_som", "phaseless_soft_cie",
              "phaseless_soft_cie_amplitude"}
TINY = np.finfo(float).tiny


def abs2(x):
    return x.real**2 + x.imag**2


def real_inner(a, b, axis=None):
    return (a.real * b.real + a.imag * b.imag).sum(axis=axis)


def stencil(n, side, k, convention):
    """Equal-area disk self term with disk-averaged or midpoint off-diagonals."""
    h = side / n
    a = h / np.sqrt(np.pi)
    offsets = h * np.arange(1 - n, n)
    radius = np.hypot(offsets[:, None], offsets)
    radius[n - 1, n - 1] = h
    if convention == "disk":
        weight = 0.5j * np.pi * k * a * j1(k * a)
    elif convention == "midpoint":
        weight = 0.25j * (k * h)**2
    else:
        raise ValueError(f"Unknown Green convention {convention!r}")
    kernel = weight * hankel1(0, k * radius)
    kernel[n - 1, n - 1] = 0.5j * np.pi * k * a * hankel1(1, k * a) - 1
    return kernel


def recover_reference(base_power, reference_power, reference_field, mask):
    """Recover the total complex field from two offset-power differences."""
    first, second = reference_field[:, mask]
    first_delta, second_delta = (reference_power[:, mask] - base_power[mask]
                                 - abs2(reference_field[:, mask])) / 2
    determinant = first.real * second.imag - second.real * first.imag
    if np.any(np.abs(determinant) <= 1e-12 * np.maximum(abs(first * second), TINY)):
        raise ValueError("The two complex measurement references are degenerate")
    real = (first_delta * second.imag - second_delta * first.imag) / determinant
    imag = (first.real * second_delta - second.real * first_delta) / determinant
    result = np.zeros(base_power.shape, complex)
    result[mask] = real + 1j * imag
    return result


def recover_bounded_reference(power, axis, a, c, mask):
    """Two power states at ±a+ic with a predeclared signal envelope below c."""
    first, second = power[:, mask]
    if min(a, c) <= 0:
        raise ValueError("Reference offsets a and c must be positive")
    real = (first - second) / (4 * a)
    radicand = (first + second) / 2 - a*a - real*real
    phase = np.broadcast_to(axis, mask.shape)[mask]
    if not np.allclose(np.abs(phase), 1, rtol=1e-9, atol=1e-9):
        raise ValueError("Reference axis must be unit modulus")
    result = np.zeros(mask.shape, complex)
    result[mask] = phase * (real + 1j * (-c + np.sqrt(np.maximum(0, radicand))))
    return result, int(np.count_nonzero(radicand < 0))


@dataclass
class Physics:
    chi: np.ndarray
    field: np.ndarray
    scattered: np.ndarray
    lu: tuple | None
    linear_error: float


class Band:
    def __init__(self, data, tag, arm, counts):
        def get(name, default=None):
            key = tag + name
            return data[key] if key in data else default

        self.n = int(get("n"))
        self.size = self.n**2
        self.side = float(get("side"))
        self.k = float(get("k"))
        if self.n < 2 or not np.isfinite(self.side * self.k) or min(self.side, self.k) <= 0:
            raise ValueError(f"{tag} requires positive sampling, width and wave number")
        self.receiver = np.asarray(get("G_sensor"), complex)
        self.full_incident = np.asarray(get("incident"), complex)
        self.mask = np.asarray(get("train"), bool)
        self.offset = np.asarray(get("offset"), complex)
        self.active_rows = np.flatnonzero(self.mask.any(axis=1))
        if not self.active_rows.size:
            raise ValueError(f"{tag} needs at least one training source")
        self.training = self.mask[self.active_rows]
        self.receiver_active = (self.receiver if self.receiver.ndim == 2
                                else self.receiver[self.active_rows])
        self.incident = self.full_incident[:, self.active_rows]
        self.active_offset = self.offset[self.active_rows]
        self.n_sources, self.n_receivers = self.training.shape
        if (self.mask.shape != self.offset.shape
                or self.full_incident.shape != (self.size, self.mask.shape[0])
                or self.receiver.shape[-2:] != (self.n_receivers, self.size)
                or self.receiver.ndim not in (2, 3)
                or (self.receiver.ndim == 3 and self.receiver.shape[0] != self.mask.shape[0])
                or not np.all(np.isfinite(self.offset))):
            raise ValueError(f"{tag} measurement or operator shape mismatch")
        self.counts = counts
        self.counts["train_ports"] += int(self.training.sum())
        self.counts["train_sources"] += self.n_sources
        self.noise = float(get("noise_relative", 0.10))
        self.mode = "power"
        self.power_audit_input = "ordinary_training_power"
        if arm == "coherent_dbim":
            target = np.asarray(get("coherent"), complex)
            self.mode = "coherent"
            power = np.asarray(get("power"), float)
        elif arm == "reference_dbim":
            self.mode = "coherent"
            base = get("ref_base_power")
            power = np.asarray(get("power") if base is None else base, float)
            self.power_audit_input = "reference_zero_setting_power"
            target = recover_reference(power, np.asarray(get("ref_power"), float),
                                       np.asarray(get("ref_field"), complex), self.mask)
            self.counts["reference_receiver_shots"] += 3 * int(self.training.sum())
        elif arm == "reference2_dbim":
            self.mode = "coherent"
            target, invalid = recover_bounded_reference(
                np.asarray(get("ref_two_power"), float), np.asarray(get("ref_two_axis"), complex),
                float(get("ref_two_a")), float(get("ref_two_c")), self.mask)
            self.counts["reference_receiver_shots"] += 2 * int(self.training.sum())
            self.counts["reference_negative_radicands_clipped"] += invalid
            power = abs2(target)
            self.power_audit_input = "power_implied_by_two_setting_decode"
        else:
            power = np.asarray(get("power"), float)
        if (power.shape != self.mask.shape or not np.isfinite(power[self.mask]).all()
                or (power[self.mask] < 0).any() or np.any(power[~self.mask] != 0)):
            raise ValueError(f"{tag} must hold finite nonnegative training powers only")
        self.power = power[self.active_rows]
        self.power_weight = 1 / max(float(abs2((power - abs2(self.offset))[self.mask]).sum()),
                                    0.01 * float(abs2(power[self.mask]).sum()), TINY)
        if self.mode == "coherent":
            if (target.shape != self.mask.shape or not np.all(np.isfinite(target[self.mask]))
                    or np.any(target[~self.mask] != 0)):
                raise ValueError(f"{tag} must hold finite coherent training fields only")
            self.coherent = np.where(self.training, target[self.active_rows] - self.active_offset, 0)
            self.weight = 1 / max(float(abs2(self.coherent).sum()), TINY)
        else:
            self.weight = self.power_weight

        kernel = get("kernel")
        if kernel is None:
            kernel = stencil(self.n, self.side, self.k, str(get("green_convention", "disk")))
        if kernel.shape != (2 * self.n - 1,) * 2:
            raise ValueError(f"{tag} kernel must be the centered Toeplitz stencil")
        if not np.allclose(kernel, kernel[::-1, ::-1], atol=1e-13, rtol=1e-11):
            raise ValueError(f"{tag} requires a reciprocal spatial Green stencil")
        offsets = np.arange(1 - self.n, self.n)
        pad = next_fast_len(2 * self.n - 1)
        embedded = np.zeros((pad, pad), complex)
        embedded[np.ix_(offsets % pad, offsets % pad)] = kernel
        self.spectrum = fft2(embedded, workers=1)
        self.spectrum_h = self.spectrum.conj()
        self.counts["fft_transforms"] += 1
        y, x = np.divmod(np.arange(self.size), self.n)
        self.dense_green = np.asfortranarray(
            kernel[y[:, None] - y + self.n - 1, x[:, None] - x + self.n - 1])
        self.state_weight = 1 / max(float(abs2(self.incident).sum()), TINY)

    def green(self, fields, adjoint=False):
        pad = self.spectrum.shape
        planes = np.ascontiguousarray(fields.T).reshape(-1, self.n, self.n)
        spectrum = self.spectrum_h if adjoint else self.spectrum
        padded = fft2(planes, s=pad, axes=(-2, -1), workers=1)
        physical = ifft2(padded * spectrum, axes=(-2, -1), workers=1)
        self.counts["green_calls"] += 1
        self.counts["fft_transforms"] += 2 * planes.shape[0]
        return physical[:, :self.n, :self.n].reshape(-1, self.size).T

    def ports(self, current, active=True):
        receiver = self.receiver_active if active else self.receiver
        self.counts["port_forward"] += 1
        if receiver.ndim == 2:
            return current.T @ receiver.T
        return np.einsum("srp,ps->sr", receiver, current, optimize=True)

    def ports_adjoint(self, residual):
        self.counts["port_adjoint"] += 1
        if self.receiver_active.ndim == 2:
            return (residual @ self.receiver_active.conj()).T
        return np.einsum("srp,sr->ps", self.receiver_active.conj(), residual, optimize=True)

    def physical(self, chi, active=True):
        """Full-wave audit at the original frequency, including equation residual."""
        matrix = np.array(-self.dense_green * chi[None, :], order="F")
        np.fill_diagonal(matrix, np.diag(matrix) + 1)
        incident = self.incident if active else self.full_incident
        lu = lu_factor(matrix, overwrite_a=True, check_finite=False)
        self.counts["lu_factorizations"] += 1
        self.counts["state_solves"] += 1
        if not active:
            self.counts["full_aperture_audits"] += 1
        u = self.linear(lu, incident)
        current = chi[:, None] * u
        scattered = self.ports(current, active=active)
        residual = u - self.green(current) - incident
        error_by_source = abs2(residual).sum(axis=0) / np.maximum(abs2(incident).sum(axis=0), TINY)
        linear_error = float(np.sqrt(error_by_source.max()))
        if not np.isfinite(linear_error) or linear_error > 1e-8 or not np.isfinite(scattered).all():
            raise FloatingPointError(f"Unqualified discrete Maxwell state at k={self.k}: {linear_error:.4g}")
        return Physics(chi, u, scattered, lu, linear_error)

    def linear(self, lu, rhs, transpose=False):
        self.counts["linear_calls"] += 1
        self.counts["linear_rhs"] += rhs.shape[1]
        return lu_solve(lu, np.array(rhs, order="F"), trans=int(transpose), check_finite=False)

    def residual(self, scattered, power_only=False):
        if self.mode == "power" or power_only:
            return np.where(self.training, abs2(scattered + self.active_offset) - self.power, 0)
        return np.where(self.training, scattered - self.coherent, 0)

    def objective(self, scattered, power_only=False):
        weight = self.power_weight if power_only else self.weight
        return 0.5 * weight * float(abs2(self.residual(scattered, power_only)).sum())

    def project_power(self, scattered):
        """Training-amplitude projection used only for a legal current initializer."""
        field = scattered + self.active_offset
        phase = np.divide(field, np.abs(field), out=np.ones_like(field), where=abs(field) > TINY)
        return np.where(self.training, np.sqrt(self.power) * phase - self.active_offset, 0)

    def jacobian(self, physics, direction):
        self.counts["exact_jvp"] += 1
        # Symmetric G: B=I-diag(chi)G=(I-G diag(chi))^T.
        dj = self.linear(physics.lu, physics.field * direction[:, None], transpose=True)
        ds = self.ports(dj)
        if self.mode == "power":
            ds = 2 * (ds * (physics.scattered + self.active_offset).conj()).real
        return np.where(self.training, ds, 0)

    def adjoint(self, physics, residual):
        self.counts["exact_vjp"] += 1
        active_residual = np.where(self.training, residual, 0)
        if self.mode == "power":
            active_residual = 2 * active_residual * (physics.scattered + self.active_offset)
        sensor_adjoint = self.ports_adjoint(active_residual)
        current_adjoint = self.linear(physics.lu, sensor_adjoint.conj()).conj()
        return real_inner(physics.field, current_adjoint, axis=1)


def prior(chi, n, strength):
    material = chi.reshape(n, n)
    derivative = np.zeros_like(material)
    value = 0.0
    for lo, hi in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        difference = material[hi] - material[lo]
        soft = np.sqrt(difference**2 + 0.01**2)
        weight = strength / difference.size
        value += weight * float((difference**2 + soft - 0.01).sum())
        slope = weight * (2 * difference + difference / soft)
        derivative[hi] += slope
        derivative[lo] -= slope
    return value, derivative.ravel()


def initial_material(n):
    """Weak nearly uniform illumination of a box, shared by every route."""
    axis = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(axis, axis, indexing="xy")
    return (0.15 + 0.01 * (np.cos(np.pi * x) + np.cos(np.pi * y))).ravel()


def exact_power_line(field, delta_field, state, delta_state, power, mask, w_data, w_state):
    """Minimize the actual quartic loss on a separate real line for each source."""
    residual = np.where(mask, abs2(field) - power, 0)
    first = np.where(mask, 2 * (field.conj() * delta_field).real, 0)
    second = np.where(mask, abs2(delta_field), 0)
    q4 = 0.5 * w_data * abs2(second).sum(axis=1)
    q3 = w_data * (first * second).sum(axis=1)
    q2 = 0.5 * (w_data * (first**2 + 2 * residual * second).sum(axis=1)
                + w_state * abs2(delta_state).sum(axis=0))
    q1 = (w_data * (residual * first).sum(axis=1)
          + w_state * real_inner(state, delta_state, axis=0))
    steps = np.zeros(len(q1))
    for source, (a, b, c, d) in enumerate(zip(q4, q3, q2, q1)):
        coefficients = np.asarray([4*a, 3*b, 2*c, d])
        normalizer = max(np.max(np.abs(coefficients)), TINY)
        roots = np.roots(np.trim_zeros(coefficients / normalizer, trim="f"))
        real_roots = roots.real[np.abs(roots.imag) <= 1e-8 * (1 + abs(roots.real))]
        options = np.r_[0.0, real_roots]
        change = (((a * options + b) * options + c) * options + d) * options
        acceptable = np.where(np.isfinite(change), change, np.inf)
        steps[source] = options[np.argmin(acceptable)]
    return steps


class SensorSubspaces:
    """Per-training-mask SVD; no common receiver subspace is presumed."""

    def __init__(self, band, starting_field):
        self.groups = []
        self.band = band
        self.pinned = np.zeros((band.size, band.n_sources), complex)
        phase_target = band.project_power(starting_field)
        unique_masks, inverse = np.unique(band.training, axis=0, return_inverse=True)
        groups = ([np.flatnonzero(inverse == index) for index in range(len(unique_masks))]
                  if band.receiver_active.ndim == 2
                  else [np.array([source]) for source in range(band.n_sources)])
        self.ranks = []
        for sources in groups:
            mask = band.training[sources[0]]
            receiver = (band.receiver_active if band.receiver_active.ndim == 2
                        else band.receiver_active[sources[0]])
            left, spectrum, right_h = svd(receiver[mask], full_matrices=False,
                                          check_finite=False)
            cutoff = max(band.noise, 1e-3)
            rank = int(np.count_nonzero(spectrum > cutoff * spectrum[0]))
            visible = np.ascontiguousarray(right_h[:rank].conj().T)
            visible_h = np.ascontiguousarray(right_h[:rank])
            if rank:
                coefficients = left[:, :rank].conj().T @ phase_target[sources][:, mask].T
                self.pinned[:, sources] = visible @ (coefficients / spectrum[:rank, None])
            self.groups.append((sources, visible, visible_h))
            self.ranks.append((sources.tolist(), rank))
            band.counts["receiver_svd"] += 1

    def visible(self, current):
        result = np.empty_like(current)
        for sources, visible, visible_h in self.groups:
            result[:, sources] = visible @ (visible_h @ current[:, sources])
        self.band.counts["svd_projection_calls"] += 1
        return result


def fourier_projection(current, band, corner):
    planes = np.ascontiguousarray(current.T).reshape(-1, band.n, band.n)
    transformed = fft2(planes, axes=(-2, -1), norm="ortho", workers=1)
    if 2 * corner < band.n:
        transformed[:, corner:-corner, :] = 0
        transformed[:, :, corner:-corner] = 0
    band.counts["fourier_projections"] += 1
    band.counts["fft_transforms"] += 2 * band.n_sources
    return ifft2(transformed, axes=(-2, -1), norm="ortho", workers=1).reshape(planes.shape[0], -1).T


def current_direction(gradient, previous_gradient, previous_direction):
    if previous_gradient is None:
        return -gradient
    dot = real_inner(gradient, gradient - previous_gradient, axis=0)
    norm = abs2(previous_gradient).sum(axis=0)
    coefficient = np.maximum(0.0, dot / np.maximum(norm, TINY))
    direction = -gradient + previous_direction * coefficient
    return np.where(real_inner(direction, gradient, axis=0) < 0, direction, -gradient)


def material_readout(chi, currents, fields, bands, beta, bound, prior_strength):
    """Shared real box readout, including the weak material prior."""
    size = chi.size
    normal = np.zeros(size)
    target = np.zeros(size)
    for current, field, band in zip(currents, fields, bands):
        if beta is not None:
            field = field + beta * current
            current = beta * current
        weight = band.state_weight / len(bands)
        normal += weight * abs2(field).sum(axis=1)
        target += weight * real_inner(field, current, axis=1)
    unconstrained = target / np.maximum(normal, TINY)

    def value_gradient(material):
        if beta is None:
            coefficient = material
            derivative = 1.0
        else:
            coefficient = beta * material / (1 + beta * material)
            derivative = beta / (1 + beta * material)**2
        difference = coefficient - unconstrained
        regularizer, gradient = prior(material, bands[0].n, prior_strength)
        value = regularizer + 0.5 * float(normal @ difference**2)
        return value, gradient + normal * difference * derivative, derivative

    if beta is None:
        proposal = np.clip(unconstrained, 0, bound)
    else:
        coefficient = np.clip(unconstrained, 0, beta * bound / (1 + beta * bound))
        proposal = coefficient / (beta * (1 - coefficient))
    best, gradient, derivative = value_gradient(chi)
    candidate, candidate_gradient, candidate_derivative = value_gradient(proposal)
    if candidate < best:
        chi, best, gradient, derivative = proposal, candidate, candidate_gradient, candidate_derivative
    for _ in range(3):
        hessian = normal * derivative**2 + 500 * prior_strength / size + 1e-9
        for scale in (1.0, 0.25, 0.0625):
            proposal = np.clip(chi - scale * gradient / hessian, 0, bound)
            candidate, candidate_gradient, candidate_derivative = value_gradient(proposal)
            if candidate < best:
                chi, best, gradient, derivative = proposal, candidate, candidate_gradient, candidate_derivative
                break
    return chi


class Run:
    def __init__(self, bands, arm, counts, cpu_budget, bound, prior_strength, starts):
        self.bands = bands
        self.arm = arm
        self.counts = counts
        self.cpu_budget = cpu_budget
        self.bound = bound
        self.prior_strength = prior_strength
        self.wall_start, self.cpu_start = starts
        self.trace = []
        self.selection_key = float("inf")
        self.selected = None
        self.linear_error_max = 0.0

    def elapsed(self):
        return process_time() - self.cpu_start

    def expired(self):
        return self.elapsed() >= self.cpu_budget

    def audit(self, chi):
        physics = [band.physical(chi) for band in self.bands]
        self.linear_error_max = max(self.linear_error_max, *(p.linear_error for p in physics))
        return physics

    def evaluate(self, physics, chi):
        weak_prior, _ = prior(chi, self.bands[0].n, self.prior_strength)
        data = np.mean([band.objective(item.scattered) for band, item in zip(self.bands, physics)])
        power = np.mean([band.objective(item.scattered, power_only=True)
                         for band, item in zip(self.bands, physics)])
        return float(data + weak_prior), float(power), weak_prior

    def consider(self, chi, physics, iteration, native=None):
        objective, power, regularizer = self.evaluate(physics, chi)
        cpu = self.elapsed()
        wall = perf_counter() - self.wall_start
        in_budget = cpu <= self.cpu_budget
        entry = {"iteration": iteration, "selection_objective": objective,
                 "unregularized_power_objective": power, "weak_prior": regularizer,
                 "native_objective": native, "cpu_seconds": cpu, "wall_seconds": wall,
                 "within_cpu_budget": in_budget, "cost": dict(self.counts)}
        self.trace.append(entry)
        if in_budget and objective < self.selection_key:
            self.selection_key = objective
            self.selected = chi.copy()
            self.selected_entry = entry

    def joint(self, chi, initial, maximum, audit_every):
        band_models = self.bands
        subspaces = [SensorSubspaces(band, model.scattered)
                     for band, model in zip(band_models, initial)]
        self.ranks = [subspace.ranks for subspace in subspaces]
        currents = [space.pinned.copy() for space in subspaces]
        fields = [band.incident + band.green(current) for band, current in
                  zip(band_models, currents)]
        scattered = [band.ports(current) for band, current in zip(band_models, currents)]
        lifted_amplitude = self.arm == "phaseless_soft_cie_amplitude"
        prior_family = self.arm in {"phaseless_hard_cie", "phaseless_soft_cie",
                                    "phaseless_soft_cie_amplitude"}
        amplitude_weights = [1 / max(float(band.power[band.training].sum()), TINY)
                             for band in band_models] if lifted_amplitude else []
        memories = [(None, None) for _ in band_models]
        iterations = 0
        stop = "iteration_limit"
        for step in range(1, maximum + 1):
            if self.expired():
                stop = "cpu_budget"
                break
            if step in (1, 21, 51):
                memories = [(None, None) for _ in band_models]
            if step <= 20:
                corner, stage_beta = 4, 8.0
            elif step <= 50:
                corner, stage_beta = 7, 2.0
            else:
                corner, stage_beta = 10, 0.5
            beta = stage_beta if prior_family else None
            multiplier = (1.0 if beta is None else (beta / (1 + beta * chi))[:, None])
            for index, (band, space) in enumerate(zip(band_models, subspaces)):
                current, field, signal = currents[index], fields[index], scattered[index]
                total_port = signal + band.active_offset
                equation = multiplier * (current - chi[:, None] * field)
                if lifted_amplitude:
                    # q=|data| phase(z) is the exact unit-circle phase readout.
                    residual = np.where(band.training, signal - band.project_power(signal), 0)
                    residual_cotangent = amplitude_weights[index] * residual
                    band.counts["latent_phase_updates"] += band.n_sources
                else:
                    residual = band.residual(signal)
                    residual_cotangent = 2 * band.weight * residual * total_port
                state_cotangent = band.state_weight * multiplier * equation
                gradient = (
                    band.ports_adjoint(residual_cotangent)
                    + state_cotangent - band.green(chi[:, None] * state_cotangent, adjoint=True)
                )
                if self.arm == "phaseless_csi":
                    projected = gradient
                elif self.arm == "phaseless_som":
                    projected = fourier_projection(gradient, band, corner)
                else:
                    visible = space.visible(gradient)
                    dark = fourier_projection(gradient - visible, band, corner)
                    projected = dark - space.visible(dark)
                    if self.arm != "phaseless_hard_cie":
                        projected += visible
                direction = current_direction(projected, *memories[index])
                delta_field = band.green(direction)
                delta_signal = band.ports(direction)
                delta_equation = multiplier * (direction - chi[:, None] * delta_field)
                if lifted_amplitude:
                    delta_observed = np.where(band.training, delta_signal, 0)
                    norm = (amplitude_weights[index] * abs2(delta_observed).sum(axis=1)
                            + band.state_weight * abs2(delta_equation).sum(axis=0))
                    slope = (amplitude_weights[index] * real_inner(residual, delta_observed, axis=1)
                             + band.state_weight * real_inner(equation, delta_equation, axis=0))
                    line = -slope / np.maximum(norm, TINY)
                    band.counts["quadratic_lines"] += band.n_sources
                else:
                    line = exact_power_line(total_port, delta_signal, equation, delta_equation,
                                            band.power, band.training, band.weight, band.state_weight)
                    band.counts["quartic_lines"] += band.n_sources
                currents[index] = current + direction * line
                fields[index] = field + delta_field * line
                scattered[index] = signal + delta_signal * line[:, None]
                memories[index] = projected, direction
            chi = material_readout(chi, currents, fields, band_models, beta,
                                   self.bound, self.prior_strength)
            iterations = step
            if step == 1 or step % audit_every == 0 or step == maximum or self.expired():
                multiplier = (1.0 if beta is None else (beta / (1 + beta * chi))[:, None])
                native_band = []
                for index, (band, current, field, signal) in enumerate(
                        zip(band_models, currents, fields, scattered)):
                    if lifted_amplitude:
                        error = np.where(band.training, signal - band.project_power(signal), 0)
                        data_term = 0.5 * amplitude_weights[index] * float(abs2(error).sum())
                    else:
                        data_term = band.objective(signal)
                    state_term = 0.5 * band.state_weight * float(
                        abs2(multiplier * (current - chi[:, None] * field)).sum())
                    native_band.append(data_term + state_term)
                native = np.mean(native_band) + prior(chi, band_models[0].n, self.prior_strength)[0]
                self.consider(chi, self.audit(chi), step, float(native))
        return iterations, stop

    def dbim(self, chi, states, maximum, gn_steps):
        self.ranks = None
        iterations = 0
        stop = "iteration_limit"
        damping_relative = 0.03
        size = chi.size
        for step in range(1, maximum + 1):
            if self.expired():
                stop = "cpu_budget"
                break
            base, _, _ = self.evaluate(states, chi)
            _, prior_gradient = prior(chi, self.bands[0].n, self.prior_strength)
            gradient = prior_gradient.copy()
            diagonal = np.zeros(size)
            count = len(self.bands)
            for band, state in zip(self.bands, states):
                gradient += (band.weight / count) * band.adjoint(
                    state, band.residual(state.scattered))
                sensitivity_weight = band.training.astype(float)
                if band.mode == "power":
                    sensitivity_weight *= 4 * abs2(state.scattered + band.active_offset)
                receiver_magnitude = abs2(band.receiver_active)
                if receiver_magnitude.ndim == 2:
                    undistorted = (sensitivity_weight @ receiver_magnitude).T
                else:
                    undistorted = np.einsum("sr,srp->ps", sensitivity_weight,
                                             receiver_magnitude, optimize=True)
                diagonal += (band.weight / count) * (undistorted * abs2(state.field)).sum(axis=1)
            fixed = ((chi <= 0) & (gradient > 0)) | ((chi >= self.bound) & (gradient < 0))
            projected_gradient = np.where(fixed, 0, gradient)
            if np.max(np.abs(projected_gradient)) <= 1e-9:
                stop = "projected_stationary"
                break
            damping = max(float(np.median(diagonal)) * damping_relative, 1e-9)
            preconditioned_diagonal = diagonal + damping

            def matrix_vector(direction):
                vector = np.where(fixed, 0, direction)
                result = damping * vector
                for band, state in zip(self.bands, states):
                    result += (band.weight / count) * band.adjoint(
                        state, band.jacobian(state, vector))
                return np.where(fixed, direction, result)

            matrix = LinearOperator((size, size), matvec=matrix_vector, dtype=float)
            preconditioner = LinearOperator((size, size),
                                           matvec=lambda x: x / preconditioned_diagonal,
                                           dtype=float)

            def count_inner_iteration(_):
                self.counts["gauss_newton_cg_iterations"] += 1

            direction, status = cg(matrix, -projected_gradient, M=preconditioner,
                                   maxiter=gn_steps, rtol=0.05, callback=count_inner_iteration)
            if status != 0:
                self.counts["gauss_newton_cg_truncated"] += 1
            if not np.all(np.isfinite(direction)) or gradient @ direction >= 0:
                direction = -projected_gradient / preconditioned_diagonal
                self.counts["gauss_newton_diagonal_fallbacks"] += 1
            direction *= min(1.0, 2.0 / max(np.max(np.abs(direction)), TINY))

            improved = False
            for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
                if self.expired():
                    break
                proposal = np.clip(chi + factor * direction, 0, self.bound)
                if np.array_equal(proposal, chi):
                    continue
                self.counts["material_trials"] += 1
                trial = self.audit(proposal)
                objective, _, _ = self.evaluate(trial, proposal)
                if objective < base - 1e-11:
                    chi, states = proposal, trial
                    self.consider(chi, states, step)
                    improved = True
                    break
                self.counts["rejected_material_trials"] += 1
            iterations = step
            if improved:
                damping_relative = max(0.005, damping_relative / 1.5)
            else:
                damping_relative *= 5
            if damping_relative > 100:
                stop = "no_accepted_material_step"
                break
        return iterations, stop


def load_bands(data, arm, counts):
    tags = sorted((key[:-1] for key in data if key.startswith("f") and key.endswith("_k")),
                  key=lambda key: int(key[1:-1]))
    if not tags:
        raise ValueError("No f#_k frequency band keys")
    bands = [Band(data, tag, arm, counts) for tag in tags]
    if len({(band.n, band.side) for band in bands}) != 1:
        raise ValueError("All frequency bands must share one material domain and grid")
    return tags, bands


def solve(data, arm, *, cpu_budget=12, joint_steps=100, dbim_steps=18,
          gn_steps=5, audit_every=5, bound=20.0, prior_strength=1e-4):
    if arm not in ARMS:
        raise ValueError(arm)
    starts = perf_counter(), process_time()
    counts = Counter()
    tags, bands = load_bands(data, arm, counts)
    run = Run(bands, arm, counts, cpu_budget, bound, prior_strength, starts)
    chi = initial_material(bands[0].n)
    initial = run.audit(chi)
    run.consider(chi, initial, 0)
    if run.selected is None:
        raise TimeoutError("The shared starting material audit exceeded the CPU budget")
    if arm in JOINT_ARMS:
        iterations, stop = run.joint(chi, initial, joint_steps, audit_every)
    else:
        iterations, stop = run.dbim(chi, initial, dbim_steps, gn_steps)
    selection_cpu = run.elapsed()
    prediction = {"chi": run.selected.reshape(bands[0].n, bands[0].n)}
    prediction_wall_start = perf_counter()
    for tag, band in zip(tags, bands):
        full_state = band.physical(run.selected, active=False)
        run.linear_error_max = max(run.linear_error_max, full_state.linear_error)
        prediction[tag + "scattered"] = full_state.scattered
        prediction[tag + "total"] = prediction[tag + "scattered"] + band.offset
    info = dict(arm=arm, cpu_budget=cpu_budget, wall_seconds=perf_counter() - starts[0],
                cpu_seconds=process_time() - starts[1], selection_cpu_seconds=selection_cpu,
                full_prediction_wall_seconds=perf_counter() - prediction_wall_start,
                full_prediction_cpu_seconds=process_time() - starts[1] - selection_cpu,
                iterations=iterations, stop=stop, selection=run.selected_entry,
                receiver_svd_ranks=run.ranks, audited=run.trace, counts=dict(counts),
                power_audit_input=[band.power_audit_input for band in bands],
                grid=bands[0].n, side=bands[0].side, k=[band.k for band in bands],
                box=[0.0, bound], prior_strength=prior_strength,
                max_original_equation_relative_residual=run.linear_error_max)
    return prediction, info
