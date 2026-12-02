"""PDE inverse metrics for the original, masked FFT-TSOM current quadratic."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import torch


HERE = Path(__file__).resolve().parent
PART2 = HERE / "vendor" / "part2"
if not PART2.is_dir():
    PART2 = HERE.parent / "va_cie_tap_20261201" / "part2_large_scale_engine"
PART1 = HERE / "vendor" / "part1"
if not PART1.is_dir():
    PART1 = PART2.parent / "part1_current_space"
for source in (PART2, PART1):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
import assets  # Add the frozen Helmholtz and disk-cell FFT library paths.
from gpu_solver import current_value_grad, material_update
from physics_avl_cie import _inner, _norm2
from volume_engine import VolumeEngine


@dataclass(frozen=True)
class MetricSettings:
    mode: str = "identity"
    mix: float = 1.
    check_every: int = 8
    max_age: int = 32
    change: float = .15
    policy: str = "cadence"
    pack_rhs: int = 32
    augmented_every: int = 0
    adaptive: bool = False
    restricted_columns: int = 420
    restricted_work: int = 180_000_000
    restricted_fallback: str = "woodbury"
    restricted_coarse: bool = False


def synchronise(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def coeff_delta(increment, previous):
    numerator = _norm2(increment, 0)
    denominator = _norm2(previous, 0)
    return torch.where(numerator == 0, 0, numerator / denominator).mean().sqrt()


class PDEMetric:
    """Full-space approximate inverse, optionally including the measured port rows."""

    def __init__(self, geometry, ports, weights, counts, config):
        self.parameters = dict(geometry)
        self.ports, self.weights = ports, weights
        self.counts, self.config = counts, config
        self.engine = self.ref = self.beta = None
        self.last = self.step = 0
        self.refresh = []
        self.mask = ports.mask if ports.mask is not None else torch.ones_like(ports.Y, dtype=torch.bool)
        self.active = (self.mask.any(0) & (_norm2(ports.Y, 0) > 0))
        self.wd = torch.where(self.active, ports.wd, 0.)
        self.safe_wd = torch.where(self.active, self.wd, 1.)
        self.receiver = None
        if config.mode == "woodbury":
            original = self.mask.detach().cpu().numpy()
            groups = {}
            for i, column in enumerate(original.T):
                groups.setdefault(column.tobytes(), []).append(i)
            self.groups = []
            device = ports.matrix.device
            for columns in groups.values():
                rows = original[:, columns[0]].nonzero()[0]
                if len(rows):
                    self.groups.append((torch.as_tensor(rows, device=device),
                                        torch.as_tensor(columns, device=device)))
            self.union = torch.as_tensor(original.any(axis=1).nonzero()[0], device=device)
            if self.union.numel():
                self.receiver = ports.matrix.index_select(0, self.union)
                index = torch.zeros(ports.matrix.shape[0], dtype=torch.long, device=device)
                index[self.union] = torch.arange(self.union.numel(), device=device)
                self.groups = [(index[rows], columns) for rows, columns in self.groups]

    def _new_engine(self, material):
        if self.engine is not None:
            self.close()
        args = self.parameters
        self.engine = VolumeEngine(
            args["kernel"], args["shape"], self.ref, k=args["k"], side_length=args["length"],
            radius=args["radius"], backend=args.get("backend", "auto"), device=material.device,
            dtype=self.ports.matrix.dtype, reduce_to_support=False,
        )
        self.engine_counts = Counter(self.engine.counts)
        self.counts.update(self.engine_counts)

    def _make(self, material, beta, reason, changes):
        start = perf_counter()
        self.ref = material.clone()
        self.beta = beta
        self.last = self.step
        self.inv_weight = (material + 1. / beta).square()[:, None]
        # P = I for the zero reference and costs no factor.
        if self.config.mode != "weight" and bool(torch.count_nonzero(material)):
            self._new_engine(material)
        elif self.engine is not None:
            self.close()
        self.counts["pcie_metric_updates"] += 1
        self.q = self.blocks = None
        if self.receiver is not None:
            columns = self.receiver.mH
            self.q = torch.cat([self._state(chunk) for chunk in columns.split(self.config.pack_rhs, dim=1)], dim=1)
            gram = self.receiver @ self.q
            gram = (gram + gram.mH) * .5
            self.blocks = []
            for rows, sources in self.groups:
                sub = gram.index_select(0, rows).index_select(1, rows)
                damp = self.weights[sources] / self.safe_wd[sources]
                matrix = sub[None] + damp[:, None, None] * torch.eye(
                    len(rows), dtype=gram.dtype, device=gram.device)
                factors, status = torch.linalg.cholesky_ex(matrix)
                if bool(torch.count_nonzero(status)):
                    # Stable fallback avoids a failed principal system silently changing the objective.
                    self.blocks = None
                    self.counts["pcie_woodbury_fallbacks"] += 1
                    break
                self.counts["pcie_woodbury_cholesky"] += len(sources)
                self.blocks.append((self.q.index_select(1, rows), sources, factors))
            self.counts["pcie_woodbury_setup_receiver_RHS"] += self.receiver.shape[0]
        synchronise(material.device)
        self.refresh.append(dict(step=self.step, reason=reason, changes=changes, wall_s=perf_counter()-start,
                                 setup=None if self.engine is None else self.engine.setup_ledger))

    def _change(self, material, beta):
        # Relative PDE-model perturbation upper bound, from its positive imaginary shift.
        # The measured weight change below is invariant to uniform scales of the current metric.
        current = (material + 1. / beta).reciprocal()
        old_inverse_weight = self.ref + 1. / self.beta
        weight_delta = (current * old_inverse_weight - 1).abs().amax()
        maximum_material_change = (material - self.ref).abs().amax()
        radius, k, length = (self.parameters[x] for x in ("radius", "k", "length"))
        engine = self.engine
        if engine is None:
            from scipy.special import jv
            height, width = self.parameters["shape"]
            shift = (torch.pi * radius**2 * height * width / length**2
                     * (2 * jv(1, k * radius) / (k * radius)) * k**2)
        else:
            shift = engine.shift
        bound = (weight_delta + abs(shift) / (2 * k / length)
                 * (current * (material - self.ref)).abs().amax() * old_inverse_weight.amax())
        # Log the sufficient PDE bound, including when it is too conservative.
        relative = ((material - self.ref).abs() /
                    ((material + self.ref) * .5 + 1. / beta)).amax()
        return dict(zip(("relative_material_inf", "absolute_material_inf", "pde_bound"),
                        map(float, (relative, maximum_material_change, bound))))

    def update(self, material, beta, step=None):
        """Update the metric only. Material, objective, and gradient are never frozen."""
        self.step = self.step+1 if step is None else step
        age = self.step - self.last
        if self.ref is None or beta != self.beta:
            self._make(material, beta, "initial" if self.ref is None else "beta_change", None)
            return
        if age >= self.config.max_age:
            self._make(material, beta, "age", self._change(material, beta))
        elif age >= self.config.check_every and self.config.policy != "cadence":
            changes = self._change(material, beta)
            field = "pde_bound" if self.config.policy == "certificate" else "relative_material_inf"
            if changes[field] > self.config.change:
                self._make(material, beta, field, changes)

    def _state(self, value):
        if self.engine is None:
            return self.inv_weight * value
        a = self.engine.precondition(value, adjoint=True)
        b = self.engine.precondition(self.inv_weight * a)
        self._consume_engine_counts()
        return b

    def _consume_engine_counts(self):
        if self.engine is not None:
            self.counts.update(self.engine.counts - self.engine_counts)
            self.engine_counts = Counter(self.engine.counts)

    def apply(self, value):
        raw = self._state(value)
        if self.blocks is not None:
            result = raw.clone()
            for q, sources, factors in self.blocks:
                selected = value.index_select(1, sources)
                rhs = (q.mH @ selected).T.unsqueeze(-1)
                coefficients = torch.cholesky_solve(rhs, factors).squeeze(-1).T
                revised = raw.index_select(1, sources) - q @ coefficients
                restored = torch.where(self.active[sources], revised, raw.index_select(1, sources))
                result.index_copy_(1, sources, restored)
                self.counts["pcie_woodbury_cholesky_RHS"] += len(sources)
            raw = result
        self.counts["pcie_metric_applications"] += 1
        return raw / self.weights

    def close(self):
        if self.engine is not None:
            self._consume_engine_counts()
            self.engine.close()
            self.engine = None


class CurrentStep:
    """Transport a positive metric into the native synthesis coordinates."""

    def __init__(self, green, ports, weights, geometry, counts, settings):
        self.green, self.ports, self.weights = green, ports, weights
        self.counts, self.settings = counts, settings
        if settings.mode == "identity":
            self.metric = None
        elif settings.mode.startswith("restricted"):
            from pcie_restricted import RestrictedMetric
            self.metric = RestrictedMetric(geometry, green, ports, weights, counts, settings)
        else:
            self.metric = PDEMetric(geometry, ports, weights, counts, settings)
        self.iteration = 0
        self.reset()

    def reset(self):
        self.previous = None
        self.augmentation = None
        self.refresh_iteration = -1
        self.stale = False

    def close(self):
        if self.metric is not None:
            self.metric.close()

    def _transport(self, material, beta, space, gradient):
        if self.settings.mode.startswith("restricted"):
            return self.metric.apply_coeff(space, gradient, material, beta, self.iteration)
        self.metric.update(material, beta, self.iteration)
        return space.adjoint(self.metric.apply(space.apply(gradient)))

    def _exact_subspace(self, direction, dj, de, dd, slope, curvature, gradient,
                        material, beta, space, wd, weight, axis):
        interval = self.settings.augmented_every
        age = self.iteration-self.refresh_iteration
        renew = self.augmentation is None or age >= interval or (
            self.settings.adaptive and age >= max(2, interval//3) and self.stale)
        if renew:
            candidate = -self._transport(material[:, 0], beta, space, gradient)
            scale = _norm2(candidate, axis).sqrt().clamp_min(torch.finfo(material.dtype).tiny)
            candidate = candidate/scale
            current = space.apply(candidate)
            self.augmentation = (candidate, current, self.green.apply(current), self.ports.apply(current))
            self.refresh_iteration = self.iteration
            self.counts["pcie_augmented_basis_refreshes"] += 1
        candidate, j2, e2, d2 = self.augmentation
        original = dj-material*de
        auxiliary = j2-material*e2
        a12 = wd*_inner(dd, d2, 0) + (weight*(original.conj()*auxiliary).real).sum(0)
        a22 = wd*_norm2(d2, 0) + (weight*auxiliary.abs().square()).sum(0)
        if axis is None:
            a12, a22 = a12.sum(), a22.sum()
        g2 = _inner(gradient, candidate, axis)
        tiny = torch.finfo(material.dtype).tiny
        mixing = a12/curvature.clamp_min(tiny)
        remainder_data = d2-dd*mixing
        remainder_state = auxiliary-original*mixing
        orthogonal = wd*_norm2(remainder_data, 0) + (weight*remainder_state.abs().square()).sum(0)
        if axis is None:
            orthogonal = orthogonal.sum()
        g2_orthogonal = g2-mixing*slope
        valid = (orthogonal > 1e-10*a22) & (curvature > tiny)
        second = torch.where(valid, -g2_orthogonal/orthogonal.clamp_min(tiny), 0.)
        second = torch.where(torch.isfinite(second), second, 0.)
        first = torch.where(curvature > tiny, -slope/curvature.clamp_min(tiny), 0.)-mixing*second
        if self.settings.adaptive:
            native_reduction = slope.square()/curvature.clamp_min(tiny)
            added_reduction = -second*g2_orthogonal
            self.stale = bool(added_reduction.sum() < .05*native_reduction.sum())
            self.counts["pcie_augmented_stale_tests"] += 1
        self.counts["pcie_augmented_line_steps"] += 1
        return first*direction+second*candidate, first*dj+second*j2, first*de+second*e2

    def step(self, j, e, material, beta, space, *, sourcewise=True):
        self.iteration += 1
        axis = 0 if sourcewise else None
        tiny = torch.finfo(material.dtype).tiny
        wd = self.ports.wd if self.metric is None else self.metric.wd
        # All registered observations have at least one nonzero observed port per source.
        m = material[:, None]
        weight = (beta/(1 + beta*m)).square()*self.weights
        state = j - m*e
        data = self.ports.residual(j)
        q = weight*state
        gradient = space.adjoint(self.ports.adjoint(wd*data) + q - self.green.adjoint(m*q))
        z = gradient
        if self.metric is not None and not self.settings.augmented_every:
            part = self._transport(material, beta, space, gradient)
            inner = _inner(gradient, part, axis)
            scale = inner / _norm2(gradient, axis).clamp_min(tiny)
            valid = torch.isfinite(scale) & (scale > tiny)
            safe_scale = torch.where(valid, scale, 1.)
            z = torch.where(valid, (1-self.settings.mix)*gradient + self.settings.mix*(part / safe_scale), gradient)
        direction = -z
        if self.previous is not None:
            old_gradient, old_z, old_direction = self.previous
            prev = _inner(old_gradient, old_z, axis).clamp_min(tiny)
            mixing = (_inner(gradient-old_gradient, z, axis) / prev).clamp_min(0)
            trial = direction + old_direction*mixing
            slope = _inner(gradient, trial, axis)
            direction = torch.where(torch.isfinite(slope) & (slope < 0), trial, direction)
        dj = space.apply(direction)
        de = self.green.apply(dj)
        dd = self.ports.apply(dj)
        curvature = wd * _norm2(dd, 0) + (weight * (dj-m*de).abs().square()).sum(0)
        if not sourcewise:
            curvature = curvature.sum()
        slope = _inner(gradient, direction, axis)
        length = torch.where(torch.isfinite(curvature) & (curvature > tiny) & (slope < 0),
                             -slope/curvature.clamp_min(tiny), 0.)
        self.previous = gradient, z, direction
        self.counts["current_PR_steps"] += 1
        if self.settings.augmented_every:
            increment, move_j, move_e = self._exact_subspace(
                direction, dj, de, dd, slope, curvature, gradient, m,
                beta, space, wd, weight, axis)
            return j+move_j, e+move_e, increment
        increment = length*direction
        return j+length*dj, e+length*de, increment


def step_material(j, e, m, beta, weights, lower, upper, reg, counts):
    """Identical original-real-box material block in both FFT-TSOM arms."""
    return material_update(j, e, m, beta, weights, lower, upper, reg, counts, steps=3)
