"""Timed real-material 2D TM and TE square-pulse pixel inversions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time

_START = perf_counter()
_CPU_START = process_time()
_THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                  "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":
    for variable in _THREAD_LIMITS:
        os.environ[variable] = "1"

import numpy as np
from scipy import fft, linalg

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from incident import Ports, incident
from observation import Observation
from research.base_polarization_20261202.coarse import _green_2d
from research.base_polarization_20261202.te_operator import _dyadic
from research.subcell_interface_inversion_20261202.pulse_fft import (
    DeadlineExceeded, PulseFFT, PulseState, PulseTangent,
)


METHODS = ("soft_cie", "nie", "dbim")
RESIDUAL_LIMIT = 1e-8
BETAS = (6.0, 2.0, 0.5)
TINY = np.finfo(float).tiny


def power(value, axis=None):
    return np.sum(value.real**2 + value.imag**2, axis=axis)


def real_inner(left, right):
    return np.sum(left.real * right.real + left.imag * right.imag, axis=0)


def grid_size(observation):
    """Freeze the grid by acquisition scale, independent of target and noise."""
    side = observation.roi[1] - observation.roi[0]
    return 40 if side / observation.wavelength > 3.0 else 32


def port_integral(pol, dx, dy, antenna, h, k0):
    """Integrate each outgoing port over its square pixel with tensor Gauss nodes."""
    offset = h / (2 * np.sqrt(3))
    if pol == "TM":
        result = sum(_green_2d(dx + ox, dy + oy, k0)
                     for ox in (-offset, offset) for oy in (-offset, offset))
        return (h*h*k0*k0/4) * result
    result = sum(_dyadic(dx + ox, dy + oy, k0)
                 for ox in (-offset, offset) for oy in (-offset, offset))
    xx, xy, yy = np.moveaxis(result, -1, 0)
    ux, uy = antenna.T
    x = ux[:, None] * xx + uy[:, None] * xy
    y = ux[:, None] * xy + uy[:, None] * yy
    return (h*h/4) * np.stack((x, y), axis=-1).reshape(len(dx), -1)


def make_operator(pol, n, roi, k0, sources, receivers, radial, kind, gains, check=None):
    roi = np.asarray(roi, dtype=float)
    sources, receivers = np.asarray(sources), np.asarray(receivers)
    side = roi[1] - roi[0]
    if not np.isclose(side, roi[3] - roi[2], rtol=0, atol=1e-10):
        raise ValueError("Square-pulse grid requires a square ROI.")
    center = ((roi[0] + roi[1]) / 2, (roi[2] + roi[3]) / 2)
    antenna = np.column_stack((-radial[:, 1], radial[:, 0]))
    operator = PulseFFT(pol, n, side, k0, np.zeros(1),
                        receivers[:1] - center, antenna[:1], check_budget=check)
    axis = (np.arange(n) + 0.5 - n / 2) * operator.h
    x, y = np.meshgrid(axis + center[0], axis + center[1], indexing="xy")
    centers = np.column_stack((x.ravel(), y.ravel()))
    if check is not None:
        check()
    dx, dy = (receivers[:, None, :] - centers[None, :, :]).transpose(2, 0, 1)
    operator.S = np.ascontiguousarray(port_integral(pol, dx, dy, antenna, operator.h, k0))
    geometry = Ports(sources, receivers, pol, source_kind=kind,
                     receiver_directions=antenna, source_gains=gains)
    scalar, gradient, _ = incident(geometry, k0, centers)
    if pol == "TM":
        operator.B = np.ascontiguousarray(scalar)
    else:
        electric = (1j / k0) * np.stack((gradient[..., 1], -gradient[..., 0]), axis=1)
        operator.B = np.ascontiguousarray(electric.reshape(-1, len(sources)))
    return operator


def predict_selected(selected, *, k0, source_coordinates, receiver_points, polarization,
                     source_kind, source_gains=None, roi=None, receiver_directions=None, mask=None):
    """Recompute the selected full epsilon on external finite ports; returns source by receiver."""
    epsilon = np.asarray(selected["epsilon"], dtype=float)
    if epsilon.ndim != 2 or epsilon.shape[0] != epsilon.shape[1]:
        raise ValueError("Selected pixel epsilon must be a square image.")
    roi = selected["roi"] if roi is None else roi
    sources = np.asarray(source_coordinates, dtype=float)
    receivers = np.asarray(receiver_points, dtype=float)
    radial = (receivers / np.linalg.norm(receivers, axis=1, keepdims=True)
              if receiver_directions is None else np.asarray(receiver_directions, dtype=float))
    operator = make_operator(str(polarization).upper(), len(epsilon), roi, float(k0), sources,
                             receivers, radial, str(source_kind), source_gains)
    # Limit FFT workspace for full measured arrays and preserve the same exact audit.
    prediction = np.empty((len(sources), len(receivers)), complex)
    for start in range(0, len(sources), 24):
        batch = slice(start, start + 24)
        p, _, residual = operator._solve_rhs(epsilon.ravel() - 1, operator.B[:, batch])
        if not np.isfinite(residual) or residual > RESIDUAL_LIMIT:
            raise np.linalg.LinAlgError(f"Pixel external-port state residual {residual:.3g}")
        prediction[batch] = (operator.S @ p).T
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Pixel external-port prediction is nonfinite.")
    return prediction if mask is None else np.where(mask, prediction, 0)


@dataclass
class Audit:
    serial: int
    material: np.ndarray
    states: dict
    prediction: dict
    objective: float
    elapsed: float


def save_npz(path, values):
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


class Inversion:
    def __init__(self, observation, method, seconds, output, started, cpu_started):
        self.obs = observation
        self.method = method
        self.seconds = float(seconds)
        self.started, self.cpu_started = started, cpu_started
        self.output = Path(output)
        self.candidates = self.output / "candidates"
        self.candidates.mkdir(parents=True, exist_ok=True)
        if (self.output / "trace.json").exists() or any(self.candidates.iterdir()):
            raise FileExistsError(f"Pixel inversion output already contains a trajectory: {output}")
        self.n = grid_size(observation)
        self.upper = observation.epsilon_bounds[1] - 1
        self.operators = {}
        self.targets = {pol: np.where(observation.masks[pol], value, 0).T
                        for pol, value in observation.measured.items()}
        self.y = observation.metric(observation.measured)
        self.energy = float(power(self.y))
        self.events = []
        self.selected = None
        self.serial = 0

    def clock(self):
        return perf_counter() - self.started

    def check(self):
        if self.clock() >= self.seconds:
            raise DeadlineExceeded

    def event(self, kind, before, **details):
        self.events.append(dict(kind=kind, wall_start_s=before, wall_end_s=self.clock(),
                                cpu_end_s=process_time() - self.cpu_started, **details))

    def setup(self):
        for pol in self.obs.measured:
            self.check()
            before = self.clock()
            self.operators[pol] = make_operator(
                pol, self.n, self.obs.roi, self.obs.k0, self.obs.sources, self.obs.receivers,
                self.obs.receiver_directions, self.obs.source_kind, self.obs.gains[pol], self.check,
            )
            self.event("operator_setup", before, polarization=pol)
        self.check()

    def payload(self, audit):
        values = dict(epsilon=(1 + audit.material).reshape(self.n, self.n), roi=self.obs.roi,
                      k0=self.obs.k0, objective=audit.objective, audit_wall_s=audit.elapsed,
                      eligible=True, selected_audit=audit.serial)
        values.update({f"train_prediction_{pol.lower()}": prediction
                       for pol, prediction in audit.prediction.items()})
        return values

    def audit(self, material, stage, *, warm=None, **details):
        before = self.clock()
        self.check()
        serial = self.serial
        self.serial += 1
        states, predicted, residuals = {}, {}, {}
        reason = None
        if (not np.isfinite(material).all() or np.min(material) < 0
                or np.max(material) > self.upper + 1e-12):
            raise ValueError("Pixel material outside the real epsilon box.")
        if stage == "vacuum":
            predicted = {pol: np.zeros_like(data) for pol, data in self.obs.measured.items()}
            residuals = dict.fromkeys(predicted, 0.0)
        try:
            for pol, operator in self.operators.items():
                self.check()
                seed = None if warm is None or pol not in warm.states else warm.states[pol].p
                state = operator.solve(material, warm=seed)
                states[pol], predicted[pol] = state, state.y.T
                residuals[pol] = float(state.residual) if np.isfinite(state.residual) else None
                if (residuals[pol] is None or state.residual > RESIDUAL_LIMIT
                        or not np.isfinite(predicted[pol]).all()):
                    reason = f"{pol} physical state failed its residual or finiteness check"
                    break
        except DeadlineExceeded:
            reason = "wall_limit_during_state"
        except np.linalg.LinAlgError as error:
            reason = str(error)
        elapsed = self.clock()
        objective = None
        if reason is None:
            residual = self.obs.metric(predicted) - self.y
            objective = 0.5 * float(power(residual)) / max(self.energy, TINY)
            elapsed = self.clock()
            if not np.isfinite(objective):
                objective, reason = None, "nonfinite whitened TRAIN objective"
            elif elapsed > self.seconds:
                reason = "wall_limit_during_state"
        accepted = reason is None
        self.event("physical_audit", before, serial=serial, stage=stage, eligible=accepted,
                   objective=objective, audit_completed_wall_s=elapsed, state_residuals=residuals,
                   reason=reason, **details)
        if not accepted:
            return None
        audit = Audit(serial, material.copy(), states, predicted, objective, elapsed)
        save_npz(self.candidates / f"{serial:04d}.npz", self.payload(audit))
        if self.selected is None or objective < self.selected.objective:
            self.selected = audit
        return audit

    def run(self):
        stop = "schedule_complete"
        try:
            air = self.audit(np.zeros(self.n * self.n), "vacuum", update=0)
            if air is None:
                raise DeadlineExceeded
            self.setup()
            for pol, operator in self.operators.items():
                air.states[pol] = PulseState(air.prediction[pol].T, operator.B,
                                             np.zeros_like(operator.B), 0.0, air.material)
            stop = (run_dbim(self, air) if self.method == "dbim"
                    else run_currents(self, air))
        except DeadlineExceeded:
            stop = "wall_limit"
        return self.finish(stop)

    def finish(self, stop):
        if self.selected is not None:
            save_npz(self.output / "selected.npz", self.payload(self.selected))
        audits = [event for event in self.events
                  if event["kind"] == "physical_audit" and event["eligible"]]
        prefixes = []
        for deadline in sorted({time for time in (10, 20, 30, self.seconds) if time <= self.seconds}):
            prefix = [event for event in audits if event["audit_completed_wall_s"] <= deadline]
            winner = min(prefix, key=lambda event: (event["objective"], event["serial"])) if prefix else None
            prefixes.append(dict(wall_budget_s=deadline, audits=len(prefix),
                                 selected_audit=None if winner is None else winner["serial"],
                                 selected_objective=None if winner is None else winner["objective"],
                                 selected_wall_s=None if winner is None else winner["audit_completed_wall_s"]))
        result = dict(
            method=self.method, polarizations=list(self.obs.measured), wall_budget_s=self.seconds,
            wall_actual_s=self.clock(), cpu_actual_s=process_time() - self.cpu_started, stop=stop,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            epsilon_bounds=list(self.obs.epsilon_bounds), prefixes=prefixes, grid_size=self.n,
            noise_model="per-polarization real component scale and valid TRAIN mask",
            selected_audit=None if self.selected is None else self.selected.serial,
            selected_objective=None if self.selected is None else self.selected.objective,
            selected_wall_s=None if self.selected is None else self.selected.elapsed,
            state_residual_limit=RESIDUAL_LIMIT, pulse_stats={pol: op.stats for pol, op in self.operators.items()},
            events=self.events,
        )
        temporary = self.output / "trace.partial.json"
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(self.output / "trace.json")
        return result


class Current:
    """Sourcewise, mask-specific DPCS plus native projected Fourier currents."""

    def __init__(self, owner, pol):
        self.owner, self.op = owner, owner.operators[pol]
        self.S, self.SH = self.op.S, np.ascontiguousarray(self.op.S.conj().T)
        self.target, self.mask = owner.targets[pol], owner.obs.masks[pol].T
        self.current = np.zeros_like(self.op.B)
        self.groups = []
        source_groups = {}
        for source, mask in enumerate(self.mask.T):
            source_groups.setdefault(mask.tobytes(), []).append(source)
        self.rank_cap = 5 if owner.obs.source_kind == "point" else 15
        for sources in source_groups.values():
            owner.check()
            cols = np.asarray(sources, dtype=int)
            observed = self.mask[:, cols[0]]
            matrix = self.S[observed]
            if not len(matrix):
                continue
            rank = min(self.rank_cap, len(matrix))
            eig, left = linalg.eigh(matrix @ matrix.conj().T,
                                    subset_by_index=(len(matrix) - rank, len(matrix) - 1),
                                    check_finite=False)
            usable = eig > 1e-12 * eig[-1]
            singular, left = np.sqrt(eig[usable]), left[:, usable]
            basis = np.ascontiguousarray((matrix.conj().T @ left) / singular)
            self.current[:, cols] = basis @ (
                (left.conj().T @ self.target[np.ix_(observed, cols)]) / singular[:, None])
            self.groups.append((cols, basis))
        self.shape = (self.op.n, self.op.n, self.op.components, self.op.B.shape[1])
        freq = np.abs(np.rint(fft.fftfreq(self.op.n) * self.op.n)).astype(int)
        self.frequency = np.maximum.outer(freq, freq)
        # Archive native sourcewise state/data relative weights. Scale the material
        # blocks by each polarization's actual per-channel noise energy.
        self.ws = 1 / np.maximum(power(self.op.B, axis=0), TINY)
        observed_energy = power(self.target, axis=0)
        self.wd = np.where(self.mask.any(axis=0),
                           1 / np.maximum(observed_energy, max(float(power(self.target)) * 1e-12, TINY)), 0)
        self.pol_weight = float(power(self.target / owner.obs.sigma[pol])) / max(owner.energy, TINY)
        self.field = self.op.B + self.op.green(self.current)
        self.coefficients = np.zeros_like(self.current)
        self.gradient = self.direction = None

    def complement(self, value):
        target = value.copy()
        for cols, basis in self.groups:
            portion = target[:, cols]
            target[:, cols] = portion - basis @ (basis.conj().T @ portion)
        return target

    def from_fourier(self, value):
        x = fft.ifft2(value.reshape(self.shape), axes=(0, 1), norm="ortho")
        return self.complement(x.reshape(self.current.shape))

    def to_fourier(self, value, radius):
        x = self.complement(value).reshape(self.shape)
        spectrum = fft.fft2(x, axes=(0, 1), norm="ortho")
        spectrum *= (self.frequency <= radius)[..., None, None]
        return spectrum.reshape(self.current.shape)

    def ports(self, value):
        return np.where(self.mask, self.S @ value, 0)

    def step(self, contrast, beta, radius):
        material = np.repeat(contrast, self.op.components)[:, None]
        factor = beta / (1.0 + beta * material)
        data = self.ports(self.current) - self.target
        state = self.current - material * self.field
        weighted = self.ws * factor**2 * state
        adjoint = self.op.green((material * weighted).conj()).conj()
        gradient = self.to_fourier(self.SH @ (self.wd * data) + weighted - adjoint, radius)
        direction = -gradient
        if self.gradient is not None:
            pr = real_inner(gradient, gradient - self.gradient) / np.maximum(
                power(self.gradient, axis=0), TINY)
            direction += self.direction * np.maximum(pr, 0)
            bad = real_inner(gradient, direction) >= 0
            direction[:, bad] = -gradient[:, bad]
        current_delta = self.from_fourier(direction)
        field_delta = self.op.green(current_delta)
        state_delta = factor * (current_delta - material * field_delta)
        curvature = self.wd * power(self.ports(current_delta), axis=0) + self.ws * power(
            state_delta, axis=0)
        step = -real_inner(gradient, direction) / np.maximum(curvature, TINY)
        coefficient_delta = direction * step
        previous_power = power(self.coefficients, axis=0)
        change = (float(np.sqrt(np.mean(power(coefficient_delta, axis=0) / previous_power)))
                  if np.all(previous_power > TINY) else None)
        self.coefficients += coefficient_delta
        self.current += step * current_delta
        self.field += step * field_delta
        self.gradient, self.direction = gradient, direction
        return change

    def modified_material(self, beta):
        reflected = self.field + beta * self.current
        weight = self.pol_weight * self.ws
        numerator = (weight * (reflected.conj() * (beta * self.current)).real)
        denominator = weight * np.abs(reflected)**2
        return (numerator.reshape(self.owner.n**2, -1).sum(axis=1),
                denominator.reshape(self.owner.n**2, -1).sum(axis=1))


def material_prior(material, n, upper):
    """Mean width-normalized smooth and regularized TV used by archived Soft-CIE."""
    image = material.reshape(n, n)
    gradient = np.zeros_like(image)
    value = 0.0
    beta = 1e-4 / (2 * n * (n - 1))
    for d, low, high in (
        (np.diff(image, axis=0) / upper, gradient[:-1], gradient[1:]),
        (np.diff(image, axis=1) / upper, gradient[:, :-1], gradient[:, 1:]),
    ):
        smooth = np.sqrt(d*d + 0.01**2)
        value += beta * np.sum(d*d + smooth - 0.01)
        force = (beta / upper) * (2*d + d/smooth)
        low -= force
        high += force
    return float(value), gradient.ravel()


def material_readout(arms, beta, previous, inv):
    numerator = np.zeros_like(previous)
    denominator = np.zeros_like(previous)
    for arm in arms:
        num, den = arm.modified_material(beta)
        numerator += num
        denominator += den
    maximum_r = beta * inv.upper / (1 + beta * inv.upper)
    r = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > TINY)
    pointwise = np.clip(r, 0, maximum_r)
    if inv.method == "nie":
        return pointwise / (beta * (1 - pointwise))
    # The primary material loss is quadratic in modified contrast. Optimize the
    # archived smooth/TV in physical contrast with the exact chain rule in r.
    def objective(r):
        m = r / (beta * (1 - r))
        prior, prior_gradient = material_prior(m, inv.n, inv.upper)
        return (0.5 * np.sum(denominator * r*r - 2*numerator*r) + prior,
                denominator*r - numerator + prior_gradient / (beta * (1-r)**2))

    out = pointwise
    value, gradient = objective(out)
    scale = 1 / max(float(np.max(denominator)), TINY)
    for _ in range(5):
        for shrink in range(8):
            trial = np.clip(out - (0.5**shrink * scale) * gradient, 0, maximum_r)
            trial_value, trial_gradient = objective(trial)
            if trial_value <= value + 1e-4 * float(gradient @ (trial - out)):
                break
        else:
            break
        if np.array_equal(trial, out):
            break
        out, value, gradient = trial, trial_value, trial_gradient
    return np.clip(out / (beta * (1 - out)), 0, inv.upper)


def run_currents(inv, air):
    before = inv.clock()
    material = np.full(inv.n**2, 0.1)
    last = air
    arms = [Current(inv, pol) for pol in inv.obs.measured]
    inv.event("current_setup", before,
              dpcs_ranks={pol: [int(basis.shape[1]) for _, basis in arm.groups]
                          for pol, arm in zip(inv.obs.measured, arms)},
              per_stage_limit=36, current_pr="sourcewise PR+",
              prior="archive smooth+TV" if inv.method == "soft_cie" else "none")
    radii = (5, 7, 10) if inv.n == 32 else (6, 9, 13)
    for stage, (radius, read_beta) in enumerate(zip(radii, BETAS)):
        before = inv.clock()
        current_beta = BETAS[0] if inv.method == "soft_cie" else read_beta
        delta_threshold = 0.001 if inv.method == "soft_cie" or stage else 0.01
        for arm in arms:
            arm.gradient = arm.direction = None
        stop = "stage_update_cap"
        change = None
        for step in range(1, 37):
            inv.check()
            changes = [arm.step(material, current_beta, radius) for arm in arms]
            material = material_readout(arms, read_beta, material, inv)
            change = (float(np.sqrt(np.mean(np.square(changes))))
                      if all(delta is not None and np.isfinite(delta) for delta in changes) else None)
            hit = step >= 3 and change is not None and change < delta_threshold
            if step in (1, 3, 7, 14, 24, 36) or hit:
                audit = inv.audit(material, "current_continuation", warm=last,
                                  update=step, stage_index=stage, beta_current=current_beta,
                                  beta_material=read_beta, fourier_radius=radius,
                                  coefficient_relative_change_rms=change)
                if audit is not None:
                    last = audit
            if hit:
                stop = "coefficient_relative_change"
                break
        inv.event("current_stage_end", before, stage_index=stage, updates=step, stop=stop,
                  beta_current=current_beta, beta_material=read_beta, fourier_radius=radius,
                  coefficient_relative_change_rms=change, coefficient_delta_threshold=delta_threshold,
                  fourier_columns_per_pol={pol: int(np.count_nonzero(arm.frequency <= radius))
                                           * arm.op.components
                                           for pol, arm in zip(inv.obs.measured, arms)})
    return "schedule_complete"


class DistortedJacobian:
    """Exact discrete Jacobian assembled by forward and reciprocal total fields."""

    def __init__(self, inv, point):
        self.inv = inv
        if any(len(inv.obs.receivers) > 64 for _ in point.states):
            self.blocks = self.factorized(point)
            self.forward, self.adjoint = self.factorized_forward, self.factorized_adjoint
            return
        blocks = self.factorized(point)
        complex_blocks = [tangent.dense().transpose(1, 0, 2)[mask] / sigma
                          for tangent, mask, sigma in blocks]
        stacked = np.concatenate(complex_blocks, axis=0)
        self.matrix = np.ascontiguousarray(np.concatenate((stacked.real, stacked.imag), axis=0))
        self.forward, self.adjoint = self.dense_forward, self.dense_adjoint

    def factorized(self, point):
        blocks = []
        for pol, operator in self.inv.operators.items():
            self.inv.check()
            state = point.states[pol]
            if not np.any(point.material):
                tangent = operator.vacuum_tangent()
            else:
                # Receiver transpose solves are batched for long Fresnel arrays.
                receiver = []
                old_p = operator.last_receiver_p
                parts_p = []
                for start in range(0, operator.S.shape[0], 24):
                    self.inv.check()
                    batch = slice(start, start + 24)
                    seed = None if old_p is None else old_p[:, batch]
                    p, fields, residual = operator._solve_rhs(point.material, operator.S[batch].T,
                                                              warm=seed)
                    if not np.isfinite(residual) or residual > RESIDUAL_LIMIT:
                        raise np.linalg.LinAlgError(f"{pol} pixel transpose residual {residual:.3g}")
                    receiver.append(fields.T)
                    parts_p.append(p)
                operator.last_receiver_p = np.concatenate(parts_p, axis=1)
                tangent = PulseTangent(state.u, np.ascontiguousarray(np.concatenate(receiver, axis=0)),
                                       operator.ncell, operator.components)
            blocks.append((tangent, self.inv.obs.masks[pol], self.inv.obs.sigma[pol]))
        return blocks

    def dense_forward(self, direction):
        return self.matrix @ direction

    def dense_adjoint(self, residual):
        return self.matrix.T @ residual

    def factorized_forward(self, direction):
        flat = np.concatenate([tangent.matvec(direction).T[mask] / sigma
                               for tangent, mask, sigma in self.blocks])
        return np.r_[flat.real, flat.imag]

    def factorized_adjoint(self, residual):
        half = residual.size // 2
        complex_value = residual[:half] + 1j * residual[half:]
        output = np.zeros(self.inv.n**2)
        offset = 0
        for tangent, mask, sigma in self.blocks:
            end = offset + int(np.count_nonzero(mask))
            weight = np.zeros(mask.shape, dtype=complex)
            weight[mask] = complex_value[offset:end] / sigma
            output += tangent.rmatvec(weight.T)
            offset = end
        return output


def linear_step(inv, jac, residual, material):
    """Box-constrained damped Gauss–Newton subproblem solved by projected FISTA."""
    prior = 1e-3
    gradient = jac.adjoint(residual)
    # Actual Jacobian products, fixed/public power seed, checked curvature.
    seed = np.cos(np.arange(material.size) * 1.371)
    seed /= np.linalg.norm(seed)
    for _ in range(6):
        inv.check()
        vector = jac.adjoint(jac.forward(seed))
        estimate = float(np.linalg.norm(vector))
        if estimate <= TINY:
            return material, gradient, 0.0
        seed = vector / estimate
    damping = prior * estimate
    lipschitz = 1.12 * estimate + damping
    x = material.copy()
    accelerated = x.copy()
    momentum = 1.0
    for _ in range(22):
        inv.check()
        base = accelerated - material
        g = gradient + jac.adjoint(jac.forward(base)) + damping * base
        while True:
            trial = np.clip(accelerated - g / lipschitz, 0, inv.upper)
            delta = trial - accelerated
            if power(jac.forward(delta)) + damping * power(delta) <= lipschitz * power(delta) + 1e-24:
                break
            lipschitz *= 2
            inv.check()
        advanced = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        accelerated = trial + (momentum - 1) / advanced * (trial - x)
        x, momentum = trial, advanced
    return x, gradient, damping


def run_dbim(inv, current):
    for iteration in range(1, 40):
        before = inv.clock()
        try:
            jac = DistortedJacobian(inv, current)
        except np.linalg.LinAlgError as error:
            inv.event("jacobian_failure", before, update=iteration, reason=str(error))
            return "distorted_state_unqualified"
        residual = inv.obs.metric(current.prediction) - inv.y
        real_residual = np.r_[residual.real, residual.imag]
        target, gradient, damping = linear_step(inv, jac, real_residual, current.material)
        direction = target - current.material
        slope = float(gradient @ direction) / max(inv.energy, TINY)
        inv.event("dbim_linear_subproblem", before, update=iteration, damping=damping, slope=slope)
        if not np.isfinite(slope) or slope >= -1e-14:
            return "train_stationary_on_tested_direction"
        for attempt in range(9):
            inv.check()
            alpha = 0.5**attempt
            material = np.clip(current.material + alpha*direction, 0, inv.upper)
            candidate = inv.audit(material, "dbim_line_search", warm=current, update=iteration,
                                  line_step=alpha, line_trial=attempt + 1)
            if candidate is not None and candidate.objective <= current.objective + 1e-4*alpha*slope:
                current = candidate
                break
        else:
            return "physical_line_search_exhausted"
    return "update_cap"


def invert(observation, *, mode, method, wall_seconds, output_dir,
           wall_started=None, cpu_started=None):
    started = perf_counter() if wall_started is None else wall_started
    cpu = process_time() if cpu_started is None else cpu_started
    if mode not in ("tm", "dual") or method not in METHODS or not wall_seconds > 0:
        raise ValueError("Need a supported pixel method, polarization mode and positive wall budget.")
    if not isinstance(observation, Observation):
        observation = Observation.read(observation, mode)
    return Inversion(observation, method, wall_seconds, output_dir, started, cpu).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--mode", choices=("tm", "dual"), required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--wall-seconds", type=float, required=True)
    options = parser.parse_args()
    external = os.environ.get("DIR1_CLOCK_START_NS")
    started = _START if external is None else int(external) * 1e-9
    result = invert(options.observation, mode=options.mode, method=options.method,
                    wall_seconds=options.wall_seconds, output_dir=options.output_dir,
                    wall_started=started, cpu_started=0.0)
    print(json.dumps({key: value for key, value in result.items() if key != "events"}), flush=True)


if __name__ == "__main__":
    main()
