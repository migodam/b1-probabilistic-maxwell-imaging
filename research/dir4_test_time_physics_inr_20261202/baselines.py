"""Classical inversion candidates using the shared original-frequency audit."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.linalg import eigh
import torch

from baselines_tv import TV


METHODS = ("dbim_tv", "dbim", "soft_cie", "hard_cie", "nie", "som", "soft_cie_900",
           "soft_cie_legacy_900")
START_CONTRAST = 0.1
STAGE_STEPS = 300
AUDIT_STRIDE = 50
NIE_REFERENCE_BETAS = (6.0, 2.0, 0.5)


def _archive():
    """Import the audited Part 1 recurrence and its original numerical kernels."""
    artifact_root = Path(__file__).resolve().parents[2]
    default = artifact_root / "va_cie_tap_20261201" / "part1_current_space"
    part1 = Path(os.environ.get("DIR4_PART1_ENGINE", default)).expanduser().resolve()
    if not part1.is_dir():
        raise FileNotFoundError(f"Part 1 archive is required for current controls: {part1}")
    if str(part1) not in sys.path:
        sys.path.insert(0, str(part1))
    from engine.va_cie import VisibleCurrentSpace
    from gpu_solver import TorchRegularizer, material_update
    from physics_avl_cie import CurrentSpace, current_step, receiver_modes, schedule

    return SimpleNamespace(VisibleCurrentSpace=VisibleCurrentSpace,
                           TorchRegularizer=TorchRegularizer, material_update=material_update,
                           CurrentSpace=CurrentSpace, current_step=current_step,
                           receiver_modes=receiver_modes, schedule=schedule)


def _wall_exhausted(budget):
    """Allow the driver to stop before building another unpaid proposal."""
    return bool(budget()) if callable(budget) else False


class _SharedPorts:
    """Expose receiver-by-source archive calls on the common exact Wave object."""

    def __init__(self, wave):
        self.wave = wave
        self.mask = np.asarray(wave.mask, dtype=bool)
        self.Y = torch.from_numpy(np.ascontiguousarray(np.where(self.mask, wave.goal, 0).T))
        energy = np.sum(np.abs(self.Y.numpy())**2, axis=0)
        fallback = max(float(np.sum(energy)), 1.0)
        inverse_energy = 1.0 / np.where(energy > 0.0, energy, fallback)
        self.wd = torch.from_numpy(np.where(self.mask.any(axis=1), inverse_energy, 0.0))

    def apply(self, current):
        data = self.wave.ports(current.numpy())
        return torch.from_numpy(np.ascontiguousarray(np.where(self.mask, data, 0).T))

    def residual(self, current):
        return self.apply(current) - self.Y

    def adjoint(self, residual):
        data = np.where(self.mask, residual.numpy().T, 0.0)
        return torch.from_numpy(np.ascontiguousarray(self.wave.ports_adjoint(data)))


class _SharedGreen:
    def __init__(self, wave):
        self.wave = wave

    def apply(self, current):
        return torch.from_numpy(np.ascontiguousarray(self.wave.green(current.numpy())))

    def adjoint(self, residual):
        result = self.wave.green(residual.numpy(), adjoint=True)
        return torch.from_numpy(np.ascontiguousarray(result))


class _ArchivePrior:
    """Adapt the common NumPy TV to the archive's material-block updates."""

    def __init__(self, tv):
        self.tv = tv
        self.curvature_bound = tv.curvature_bound

    def value(self, material):
        return torch.from_numpy(np.asarray(self.tv.value(material.numpy())))

    def value_grad(self, material):
        value, gradient = self.tv.value_grad(material.numpy())
        return torch.from_numpy(np.asarray(value)), torch.from_numpy(gradient)


def _observer_groups(receive, mask):
    groups = {}
    for source, column in enumerate(mask.T):
        key = column.tobytes()
        if receive.ndim == 3:
            key = (key, np.ascontiguousarray(receive[source, column]).tobytes())
        groups.setdefault(key, []).append(source)
    return groups.values()


def _deterministic(case, wave, archive, rank, som):
    """Use the actual training submatrix for every shared receiver-mask group."""
    deterministic = np.zeros_like(case.B)
    groups = []
    for source_columns in _observer_groups(wave.s, case.mask):
        cols = np.asarray(source_columns, dtype=int)
        first = cols[0]
        receive = wave.s if wave.s.ndim == 2 else wave.s[first]
        if som:
            rows = np.flatnonzero(case.mask[:, first])
            matrix = receive[rows]
            if not rows.size:
                basis = np.empty((len(case.B), 0), dtype=case.B.dtype)
            else:
                gram = matrix @ matrix.conj().T
                eigenvalues, left = eigh(
                    gram, subset_by_index=(max(0, len(rows) - rank), len(rows) - 1),
                    check_finite=False,
                )
                wave.counts["receiver_Gram_eigh"] += 1
                keep = eigenvalues > 1e-12 * max(float(eigenvalues[-1]), 1e-30)
                singular = np.sqrt(eigenvalues[keep][::-1])
                left = left[:, keep][:, ::-1]
                basis = (matrix.conj().T @ left) / singular
                deterministic[:, cols] = basis @ (
                    (left.conj().T @ case.Y[np.ix_(rows, cols)]) / singular[:, None]
                )
        else:
            subcase = SimpleNamespace(B=case.B[:, cols], S=receive, Y=case.Y[:, cols],
                                      mask=case.mask[:, cols], measured=case.measured)
            initial, subgroups = archive.receiver_modes(subcase, rank, wave.counts)
            deterministic[:, cols] = initial
            basis = subgroups[0][1]
        groups.append((cols, np.ascontiguousarray(basis)))
    return torch.from_numpy(deterministic), groups


class _DarkCurrent:
    """An orthogonal operator for SOM's unrestricted dark current."""

    def __init__(self, groups):
        self.groups = [(torch.from_numpy(cols), torch.from_numpy(basis))
                       for cols, basis in groups if basis.shape[1]]

    def project(self, current):
        dark = current.clone()
        for columns, basis in self.groups:
            part = dark.index_select(1, columns)
            dark.index_copy_(1, columns, part - basis @ (basis.mH @ part))
        return dark


def _som_step(j, field, material, old_gradient, old_direction, *, green, ports, ws, space):
    """Sourcewise PR+ SOM step with exact fixed-material LSIE curvature."""
    m = material[:, None]
    weighted = ws * (j - m * field)
    gradient = space.project(ports.adjoint(ports.wd * ports.residual(j))
                             + weighted - green.adjoint(m * weighted))
    direction = -gradient
    if old_gradient is not None:
        pr = _column_dot(gradient, gradient - old_gradient) / _column_dot(
            old_gradient, old_gradient
        ).clamp_min(torch.finfo(torch.float64).tiny)
        direction = direction + old_direction * pr.clamp_min(0.0)
        direction = torch.where(_column_dot(gradient, direction) < 0.0, direction, -gradient)
    field_delta = green.apply(direction)
    data_delta = ports.apply(direction)
    state_delta = direction - m * field_delta
    curvature = ports.wd * _column_dot(data_delta, data_delta) + ws * _column_dot(state_delta, state_delta)
    length = -_column_dot(gradient, direction) / curvature.clamp_min(torch.finfo(torch.float64).tiny)
    return j + length * direction, field + length * field_delta, gradient, direction, length


def _column_dot(first, second):
    return (first.conj() * second).real.sum(dim=0)


def _current_method(name, wave, report, steps, budget, initial, tv):
    archive = _archive()
    dtype = torch.complex128
    coefficients = None
    previous_space = None
    historical = name == "soft_cie_legacy_900"
    soft = name in ("soft_cie", "soft_cie_900")
    archive_prior = name in ("soft_cie_900", "soft_cie_legacy_900")
    som = name == "som"
    measured = bool(getattr(wave, "measured", False))
    case = SimpleNamespace(B=np.asarray(wave.b), mask=np.asarray(wave.mask).T,
                           Y=np.asarray(wave.goal).T,
                           shape=(wave.n, wave.n), k0=wave.k, roi_L=wave.side,
                           case_id="public_acquisition", measured=measured)
    modes, betas, rank = archive.schedule(case)
    if name == "nie":
        betas = NIE_REFERENCE_BETAS
    if som:
        rank = 5
    begin = report(initial.copy(), 0, stage=-1, method=name, update=0)
    if _wall_exhausted(budget):
        return {"updates": 0, "stop_reason": "wall_limit"}
    j, groups = _deterministic(case, wave, archive, rank, som)
    counts = wave.counts
    ports = _SharedPorts(wave)
    green = _SharedGreen(wave)
    b = torch.from_numpy(np.array(case.B, copy=True, order="C"))
    active = torch.from_numpy(case.mask.any(axis=0))
    ws = torch.where(active, 1.0 / _column_dot(b, b).clamp_min(torch.finfo(torch.float64).tiny), 0.0)
    material = torch.from_numpy(initial.copy())
    deterministic = j
    prior = archive.TorchRegularizer(case.shape) if archive_prior else _ArchivePrior(tv)
    ranks = [0] * case.Y.shape[1]
    for cols, group_basis in groups:
        for column in cols:
            ranks[column] = group_basis.shape[1]
    details = {"method": name, "planned_updates": steps, "updates": 0,
               "stop_reason": "schedule_complete", "receiver_rank_by_source": ranks,
               "receiver_mask_groups": len(groups), "pr": "global" if historical else "sourcewise",
               "native_material_prior": "archived_smooth_and_tv" if archive_prior else "common_dir4_tv",
               "native_schedule": [], "initial_audit_qualified": begin is not None}
    if som:
        space = _DarkCurrent(groups)
        field = b + green.apply(j)
        gradient = direction = None
    for stage, (mode, material_beta) in enumerate(zip(modes, betas)):
        first = stage * STAGE_STEPS
        if first >= steps or _wall_exhausted(budget):
            break
        end = min((stage + 1) * STAGE_STEPS, steps)
        current_beta = material_beta if name == "nie" else betas[0]
        if not som:
            mode = min(mode, wave.n // 2)
            options = dict(device="cpu", dtype=dtype, counts=counts)
            if soft:
                space = archive.VisibleCurrentSpace(case.shape, mode, groups, **options)
            else:
                space = archive.CurrentSpace(case.shape, mode, groups, coefficient=not historical, **options)
            if historical:
                j = space.project(j)
            else:
                if coefficients is None:
                    coefficients = b.new_zeros((0, b.shape[1]))
                coefficients = space.transport(coefficients, previous_space)
                previous_space = space
                j = deterministic + space.apply(coefficients)
            field = b + green.apply(j)
            gradient = direction = None
        stage_row = {"stage": stage, "from_update": first + 1, "through_update": first,
                     "fourier_corner": None if som else mode,
                     "beta_current": None if som else current_beta,
                     "beta_material": None if som else material_beta}
        details["native_schedule"].append(stage_row)
        for index in range(first + 1, end + 1):
            if _wall_exhausted(budget):
                break
            if som:
                j, field, gradient, direction, length = _som_step(
                    j, field, material, gradient, direction, green=green, ports=ports, ws=ws, space=space
                )
            else:
                j, field, gradient, direction, length = archive.current_step(
                    j, field, material, gradient, direction, beta=current_beta, greens=green,
                    ports=ports, weights=ws, space=space, wd=ports.wd, sourcewise=not historical
                )
                if coefficients is not None:
                    coefficients = coefficients + length * direction
            material = archive.material_update(
                j, field, material, None if som else material_beta, ws,
                0.0, wave.chi_max, prior, counts, steps=3
            )
            counts["current_PR_steps"] += 1
            details["updates"] = index
            stage_row["through_update"] = index
            if index % AUDIT_STRIDE == 0 or index == end:
                report(material.numpy().copy(), index, stage=stage, method=name, update=index)
    if details["updates"] != steps:
        details["stop_reason"] = "wall_limit"
    return details


def _conjugate_gradient(apply, rhs, limit=8, relative_tolerance=0.05):
    """Solve the damped linearized direction to a fixed, recorded work limit."""
    solution = np.zeros_like(rhs)
    residual = rhs.copy()
    direction = residual.copy()
    residual_norm2 = float(residual @ residual)
    tolerance2 = relative_tolerance**2 * residual_norm2
    for iteration in range(1, limit + 1):
        image = apply(direction)
        curvature = float(direction @ image)
        if not np.isfinite(curvature) or curvature <= 0.0:
            return solution, iteration, "nonpositive_model_curvature"
        step = residual_norm2 / curvature
        solution += step * direction
        residual -= step * image
        new_norm2 = float(residual @ residual)
        if new_norm2 <= tolerance2:
            return solution, iteration, "relative_linearized_tolerance"
        direction = residual + (new_norm2 / residual_norm2) * direction
        residual_norm2 = new_norm2
    return solution, limit, "linearized_iteration_cap"


def _dbim(name, wave, report, steps, budget, initial, tv):
    """Damped bound-constrained distorted-Born GN, scored on the shared solve."""
    details = {"method": name, "planned_updates": steps, "updates": 0,
               "accepted_updates": 0, "line_trials": 0, "linearized_iterations": 0,
               "rejected_audits": 0, "gradient_fallbacks": 0,
               "stop_reason": "schedule_complete", "native_material_prior": (
                   "common_dir4_tv" if tv.weight else "none"
               ), "linearized_iterations_per_update_cap": 8,
               "linearized_relative_tolerance": 0.05, "update_log": []}
    material = initial.copy()
    state = report(material, 0, stage=-1, method=name, update=0)
    if state is None:
        details["stop_reason"] = "initial_audit_failed"
        return details

    value = wave.loss(state) + (float(tv.value(material)) if tv.weight else 0.0)
    damping_ratio = 0.02
    for update in range(1, steps + 1):
        if _wall_exhausted(budget):
            details["stop_reason"] = "wall_limit"
            break
        gradient = wave.grad(state)
        if tv.weight:
            gradient = gradient + tv.grad(material)
        active = ((material <= 0.0) & (gradient > 0.0)) | (
            (material >= wave.chi_max) & (gradient < 0.0)
        )
        rhs = np.where(active, 0.0, -gradient)
        projected_norm2 = float(rhs @ rhs)
        if not np.isfinite(projected_norm2) or projected_norm2 <= 1e-24:
            details["stop_reason"] = "projected_gradient_small_or_nonfinite"
            break

        regularization_hess = tv.hessian(material) if tv.weight else None

        def tangent(direction):
            return np.where(wave.mask, wave.jvp(state, direction), 0.0)

        image = tangent(rhs)
        norm2 = float(np.vdot(image, image).real) / wave.y2
        data_curvature = norm2 / projected_norm2
        damping = damping_ratio * max(data_curvature, 1e-9)
        tv_curvature = (float(rhs @ regularization_hess(rhs)) / projected_norm2
                        if regularization_hess is not None else 0.0)
        scaled_steepest = 1.0 / max(data_curvature + damping + tv_curvature, 1e-9)

        def normal_action(direction):
            data = wave.vjp(state, tangent(direction)) / wave.y2
            if regularization_hess is not None:
                data = data + regularization_hess(direction)
            return np.where(active, 0.0, data + damping * direction)

        direction, cg_iters, cg_status = _conjugate_gradient(normal_action, rhs)
        wave.counts["dbim_gn_krylov_steps"] += cg_iters
        details["linearized_iterations"] += cg_iters
        details["updates"] = update
        row = dict(update=update, damping=float(damping), linearized_iterations=cg_iters,
                   linearized_stop=cg_status, accepted=False, trials=0)
        details["update_log"].append(row)

        def try_lines(direction, direction_name):
            for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
                if _wall_exhausted(budget):
                    return None
                trial = np.clip(material + scale * direction, 0.0, wave.chi_max)
                change = trial - material
                descent = float(gradient @ change)
                if descent >= 0.0 or not np.isfinite(descent):
                    continue
                row["trials"] += 1
                details["line_trials"] += 1
                result = report(trial, update, stage=0, method=name, update=update,
                                trial=row["trials"], step_scale=scale, direction=direction_name)
                if result is None:
                    details["rejected_audits"] += 1
                    continue
                native = wave.loss(result) + (float(tv.value(trial)) if tv.weight else 0.0)
                if np.isfinite(native) and native < value and native <= value + 1e-4 * descent:
                    return trial, result, native, scale
            return None

        candidate = try_lines(direction, "damped_gauss_newton")
        if candidate is None and not _wall_exhausted(budget):
            details["gradient_fallbacks"] += 1
            candidate = try_lines(scaled_steepest * rhs, "projected_curvature_gradient")
            damping_ratio = min(100.0, 2.0 * damping_ratio)
        elif candidate is not None:
            damping_ratio = (max(0.002, 0.8 * damping_ratio) if candidate[-1] == 1.0
                             else min(100.0, 1.5 * damping_ratio))
        if candidate is not None:
            material, state, value, scale = candidate
            details["accepted_updates"] += 1
            row.update(accepted=True, accepted_scale=scale, native_objective=float(value))
        elif _wall_exhausted(budget):
            details["stop_reason"] = "wall_limit"
            break
        elif damping_ratio >= 100.0:
            details["stop_reason"] = "rejected_at_damping_cap"
            break
    return details


def classical(name, wave, report, *, steps, budget=None):
    """Run a classical arm with a shared paid audit callback.

    `report(chi, step, **metadata)` returns the audited state or None for a
    failed solve. A driver may pass a callable budget that returns True after
    its wall deadline. Exceptions raised by the driver propagate unchanged.
    The caller owns the candidate ledger, checkpoint timestamps and selection.
    """
    if name not in METHODS:
        raise ValueError(f"Unknown classical method {name!r}")
    if steps < 1:
        raise ValueError("The step cap must be positive")
    if name not in ("dbim", "dbim_tv") and steps > 3 * STAGE_STEPS:
        raise ValueError(f"The native current schedule has at most {3 * STAGE_STEPS} steps")
    start = np.clip(getattr(wave, "initial", START_CONTRAST), 0.0, wave.chi_max)
    initial = np.full(wave.n**2, start, dtype=float)
    tv = TV(wave.n, weight=0.0) if name == "dbim" else TV(wave.n)
    if name in ("dbim", "dbim_tv"):
        return _dbim(name, wave, report, steps, budget, initial, tv)
    with torch.no_grad():
        return _current_method(name, wave, report, steps, budget, initial, tv)
