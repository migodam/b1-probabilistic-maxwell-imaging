"""Run paid single-object Part 2 routes with native or affine P-CIE currents."""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from pcie_core import HERE, PART2, CurrentStep, MetricSettings, coeff_delta, step_material, synchronise
from baselines.classical import _current_step as som_current_step, _som_deterministic
from engine.va_cie import VisibleCurrentSpace
from gpu_solver import material_update
from cie_band import HardDiskSpace, estimate_cie_state
from gpu_guard import GPUAvailability, contended_path
from large_data import DOMAIN_SIZE, _atomic_json, _atomic_npz
from multiband_data import VIEWS, cases
from part1_io import read_json
import reconstruct_part2 as original


DEFAULT_PREFIX = PART2 / "results/inverse_r07/shared_1lambda/prefix"
DEFAULT_SETTINGS = PART2 / "FROZEN_INVERSE.json"
DEFAULT_DATA = PART2 / "dataset_multiband"
DEFAULT_METRICS = HERE / "R2_SETTINGS.json"
MAIN_ARMS = ("hard_native", "hard_anchor", "r2_hard_native", "r2_hard_anchor",
             "soft_native", "soft_anchor", "r2_soft_native", "r2_soft_anchor",
             "dbim", "nie", "som")
ARMS = MAIN_ARMS + ("legacy_hard", "legacy_soft", "fft_hard_anchor", "fft_soft_anchor",
                    "r1_hard_anchor", "r1_soft_anchor")
LEGACY = {"legacy_hard": "hard_cie", "legacy_soft": "soft_cie"}
GATE = 1e-3


class SoftDiskSpace(VisibleCurrentSpace):
    """The ROI-restricted dark Fourier synthesis with explicit visible coordinates."""

    def __init__(self, shape, modes, groups, roi, **options):
        super().__init__(shape, modes, groups, **options)
        self.roi = roi[:, None]

    def apply(self, coefficients):
        return self.roi * super().apply(coefficients)

    def adjoint(self, current):
        return super().adjoint(self.roi * current)


class IncrementalBand:
    """One target-frequency auxiliary path in the unchanged circular material ROI."""

    def __init__(self, model, method, entry, metric):
        self.model = model
        self.dtype = getattr(torch, model.settings["pcie_aux_dtype"])
        real_dtype = torch.float64 if self.dtype == torch.complex128 else torch.float32
        self.material = entry.material.to(real_dtype)
        self.upper = model.upper.to(real_dtype)
        self.lower = torch.zeros_like(self.upper)
        self.b = model.b.to(self.dtype)
        self.ports = model.make_ports(self.dtype)
        self.green = type(model.green)(model.kernel, model.shape, model.counts,
                                      device=model.device, dtype=self.dtype)
        self.weights = self.b.abs().square().sum(0).clamp_min(1e-30).reciprocal()
        determined, self.groups = estimate_cie_state(model.band, model.roi, model.counts)
        self.determined = torch.as_tensor(determined, device=model.device, dtype=self.dtype)
        self.warm = entry.current.to(self.dtype)
        self.entry_stage = entry.row["stage"]
        self.sourcewise = method == "nie" or "hard" in method
        self.closed_readout = method == "nie"
        self.use_anchor = method.endswith("_anchor")
        self.space = None
        radius = DOMAIN_SIZE / (model.shape[0] * np.sqrt(np.pi))
        geometry = dict(kernel=model.kernel, shape=model.shape, k=model.band.k, length=DOMAIN_SIZE,
                        radius=radius, backend=model.settings["backend"])
        self.solver = CurrentStep(self.green, self.ports, self.weights, geometry, model.counts, metric)

    def configure(self, stage, material_beta):
        model = self.model
        electrical = model.band.electrical
        mode_scales = (1., 2., np.sqrt(1 + model.upper_scalar))
        modes = min(model.shape[0] // 2, max(5, int(np.ceil(mode_scales[stage] * electrical)) + 1))
        cls = HardDiskSpace if self.sourcewise else SoftDiskSpace
        space = cls(model.shape, modes, self.groups, model.roi, device=model.device,
                    dtype=self.dtype, counts=model.counts)
        first = self.space is None
        if first:
            warm = model.roi[:, None] * self.warm
            reference = space.adjoint(warm - self.determined if self.sourcewise else warm)
            self.absolute_reference = reference if self.use_anchor else torch.zeros_like(reference)
            if self.sourcewise:
                if self.use_anchor:
                    self.origin = self.determined + model.roi[:, None] * (warm - space._visible(warm))
                    empty = warm.new_empty((0, warm.shape[1]))
                    self.coefficients = space.transport(empty, None)
                else:
                    self.origin = self.determined
                    self.coefficients = reference
            elif self.use_anchor:
                self.origin = warm
                empty = warm.new_empty((0, warm.shape[1]))
                self.coefficients = space.transport(empty, None)
            else:
                self.origin = torch.zeros_like(warm)
                self.coefficients = reference
        else:
            self.coefficients = space.transport(self.coefficients, self.space)
            self.absolute_reference = space.transport(self.absolute_reference, self.space)
        self.space = space
        self.recompose()
        self.beta = material_beta
        self.current_beta = material_beta if self.closed_readout else 6.
        self.solver.reset()
        row = dict(stage=stage, Fourier_halfwidth=modes, gamma_rows=len(space.frequencies),
                   eta_rows=getattr(space, "n_eta", 0),
                   sourcewise_pr=self.sourcewise, hard_visible_locked=self.sourcewise,
                   affine_current_anchor=self.use_anchor, anchor_qualification_stage=self.entry_stage,
                   material_beta=material_beta, current_beta=self.current_beta, optical_depth=0.,
                   auxiliary_dtype=str(self.dtype).removeprefix("torch."),
                   gate_reference="transported_native_warm_readout_plus_increment" if self.use_anchor
                   else "native_absolute_coefficients")
        if first:
            norm = torch.linalg.vector_norm(self.warm).clamp_min(1e-30)
            relative_warm_error = torch.linalg.vector_norm(self.current - self.warm) / norm
            defect = self.current - self.material[:, None] * self.field
            rhs = (self.material[:, None] * self.b).norm().clamp_min(1e-30)
            warm_comparison = warm - space._visible(warm) if self.sourcewise else warm
            legal_comparison = self.current - space._visible(self.current) if self.sourcewise else self.current
            outside = ~space.mask
            warm_high = space._fft(warm_comparison) * outside
            legal_high = space._fft(legal_comparison) * outside
            high_norm = warm_high.norm()
            row.update(legal_warm_current_relative_error=float(relative_warm_error),
                       warm_original_state_defect=float(defect.norm() / rhs),
                       original_warm_norm=float(self.warm.norm()),
                       coefficient_unresolved_warm_fraction=float(high_norm / norm),
                       coefficient_unresolved_relative_error=float(
                           (legal_high - warm_high).norm() / high_norm.clamp_min(1e-30))
                       if bool(high_norm > 1e-20) else None)
        return row

    def recompose(self):
        self.current = self.origin + self.space.apply(self.coefficients)
        if self.sourcewise:
            # The exact construction is dark. Remove accumulated binary
            # roundoff in the stored synthesis before physical checkpoints.
            self.current = self.current - self.space._visible(self.current - self.determined)
            self.model.counts["pcie_hard_visible_projection_RHS"] += self.current.shape[1]
        self.field = self.b + self.green.apply(self.current)
        self.model.counts["pcie_affine_resynthesis_RHS"] += self.current.shape[1]

    def visible_error(self):
        if not self.sourcewise:
            return None
        target = self.determined.norm().clamp_min(1e-30)
        return float(self.space._visible(self.current - self.determined).norm() / target)

    def step(self):
        previous = self.coefficients
        self.current, self.field, increment = self.solver.step(
            self.current, self.field, self.material, self.current_beta, self.space,
            sourcewise=self.sourcewise)
        self.coefficients = previous + increment
        if self.closed_readout:
            self.material = material_update(self.current, self.field, self.material, self.beta,
                                            self.weights, self.lower, self.upper,
                                            self.model.reg, self.model.counts, steps=0)
        else:
            self.material = step_material(self.current, self.field, self.material, self.beta,
                                          self.weights, self.lower, self.upper,
                                          self.model.reg, self.model.counts)
        self.model.counts["auxiliary_material_current_steps"] += 1
        n_gamma = len(self.space.frequencies)
        move = increment[:n_gamma]
        local = coeff_delta(move, previous[:n_gamma])
        absolute = (coeff_delta(move, previous[:n_gamma] + self.absolute_reference[:n_gamma])
                    if self.use_anchor else local)
        eta_delta = (coeff_delta(increment[n_gamma:], previous[n_gamma:])
                     if previous.shape[0] > n_gamma else None)
        return absolute, local, eta_delta


class SOMBand:
    """Original rank-five SOM with its full dark complement in the circular ROI."""

    def __init__(self, model, entry):
        self.model = model
        dtype = getattr(torch, model.settings["pcie_aux_dtype"])
        real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
        self.material = entry.material.to(real_dtype)
        self.lower = torch.zeros_like(self.material)
        self.upper = model.upper.to(real_dtype)
        roi = model.roi[:, None]
        b = model.b.to(dtype)
        ports = model.make_ports(dtype)
        greens = type(model.green)(model.kernel, model.shape, model.counts,
                                    device=model.device, dtype=dtype)
        weights = b.abs().square().sum(0).clamp_min(1e-30).reciprocal()
        case = SimpleNamespace(S=model.band.S * roi.detach().cpu().numpy().T,
                               B=model.band.B, Y=model.band.Y, mask=model.band.mask,
                               ns=model.band.nt, n=b.shape[0])
        self.context = SimpleNamespace(case=case, counts=model.counts, device=model.device,
                                       dtype=dtype, ports=ports, green0=greens, wd=ports.wd, ws=weights)
        self.determ, projector, self.ranks, self.groups = _som_deterministic(self.context)
        self.complement = lambda gradient: roi * projector(roi * gradient)
        self.gamma = torch.zeros_like(self.determ)
        self.b = b
        self.field = b + greens.apply(self.determ)
        self.gradient = self.direction = None
        self.entry_stage = entry.row["stage"]

    def configure(self, stage, material_beta):
        return dict(stage=stage, Fourier_halfwidth=None, gamma_rows=self.gamma.shape[0],
                    eta_rows=0, sourcewise_pr=True, hard_visible_locked=True,
                    affine_current_anchor=False, anchor_qualification_stage=self.entry_stage,
                    material_beta=None, current_beta=None, optical_depth=0.,
                    rank_by_source=self.ranks.tolist(), visible_mask_groups=self.groups,
                    restart_at_nominal_stage=False)

    def step(self):
        previous = self.gamma
        self.gamma, self.field, self.gradient, self.direction, _ = som_current_step(
            self.gamma, self.field, self.material, self.gradient, self.direction, context=self.context,
            deterministic=self.determ, complement=self.complement)
        self.material = material_update(self.determ + self.gamma, self.field, self.material, None,
                                        self.context.ws, self.lower, self.upper,
                                        self.model.reg, self.model.counts, steps=3)
        self.model.counts["auxiliary_material_current_steps"] += 1
        self.model.counts["PR_CG_steps"] += 1
        delta = coeff_delta(self.gamma - previous, previous)
        return delta, delta, None

    def recompose(self):
        self.gamma = self.complement(self.gamma)
        self.field = self.b + self.context.green0.apply(self.determ + self.gamma)
        self.model.counts["som_dark_projection_RHS"] += self.gamma.shape[1]

    def visible_error(self):
        fixed = self.determ.norm().clamp_min(1e-30)
        return float((self.gamma - self.complement(self.gamma)).norm() / fixed)


def _to_trace(values):
    return [None if not np.isfinite(value) else float(value)
            for value in torch.stack(values).detach().cpu().tolist()] if values else []


def alternating(model, method, entry, deadline, *, metric, policy):
    if entry is None or deadline - perf_counter() < 1.8 * model.typical_audit():
        model.receipts.append(dict(kind="alternating_not_started", reason="no_paid_entry_or_audit_reserve"))
        return
    route = SOMBand(model, entry) if method == "som" else IncrementalBand(model, method, entry, metric)
    solver = route.solver if isinstance(route, IncrementalBand) else None
    start = perf_counter()
    interval = deadline - start
    if interval <= 0.:
        if solver is not None:
            solver.close()
        return
    audit_every = model.settings["audit_every"]
    try:
        for stage, (beta, fraction) in enumerate(zip((6., 2., .5), (.24, .48, 1.), strict=True)):
            until = start + fraction * interval
            if perf_counter() >= until:
                model.receipts.append(dict(kind="alternating_not_started", stage=stage, reason="stage_deadline"))
                continue
            started = perf_counter()
            telemetry = route.configure(stage, beta)
            telemetry.update(kind="alternating", begun_wall=started - model.started,
                             planned_deadline_wall=until - model.started, coefficient_stop_policy=policy,
                             gate_target=GATE)
            model.receipts.append(telemetry)
            steps, last_audit, gate_step = 0, 0, None
            stop = "wall_clock_or_audit_reserve"
            gamma_deltas, local_deltas, eta_deltas = [], [], []
            for count in range(1, model.settings["auxiliary_steps"] + 1):
                if (count - 1) % 4 == 0:
                    synchronise(model.device)
                    if until - perf_counter() < .90 * model.typical_audit():
                        break
                delta, local_delta, eta = route.step()
                gamma_deltas.append(delta)
                local_deltas.append(local_delta)
                if eta is not None:
                    eta_deltas.append(eta)
                steps = count
                gate_exit = False
                if policy == "gate":
                    gate_exit = bool(delta < GATE)
                    if gate_exit:
                        gate_step = count
                if (steps % audit_every == 0 and until - perf_counter() > 1.50 * model.typical_audit()) or gate_exit:
                    route.recompose()
                    original._consider(model, route, until, f"cie_stage_{stage}_checkpoint_{steps}")
                    last_audit = steps
                if gate_exit:
                    stop = "delta_sqrt_gate"
                    break
            if steps and last_audit != steps:
                route.recompose()
                original._consider(model, route, until, f"cie_stage_{stage}_end")
            if steps == model.settings["auxiliary_steps"] and gate_step is None:
                stop = "update_ceiling"
            actual_gamma = _to_trace(gamma_deltas)
            if gate_step is None:
                gate_step = next((i for i, val in enumerate(actual_gamma, 1)
                                  if val is not None and val < GATE), None)
            telemetry.update(auxiliary_updates=steps, completed_wall=perf_counter() - model.started,
                             exit=stop, first_gate_step=gate_step, gamma_delta=actual_gamma,
                             gamma_delta_abs=actual_gamma, gamma_delta_local=_to_trace(local_deltas),
                             eta_delta=_to_trace(eta_deltas), final_hard_visible_relative_error=route.visible_error())
    finally:
        if solver is not None:
            solver.close()
        synchronise(model.device)
        if solver is not None and solver.metric is not None:
            model.receipts.append(dict(kind="pcie_metric_refresh", rows=solver.metric.refresh,
                                       completed_wall=perf_counter() - model.started))


def reconstruct(data, case, side, schedule, arm, device, seconds, settings, prefix, *, metric, policy):
    """Inject proposals into the original paid-band driver for this serial route."""
    native = original.alternating
    if arm in LEGACY:
        route_method = LEGACY[arm]
    elif arm == "dbim":
        route_method = arm
    else:
        route_method = arm

        def matched(model, method, entry, deadline):
            return alternating(model, method, entry, deadline, metric=metric, policy=policy)

        original.alternating = matched
    try:
        receipt, arrays = original.reconstruct(data, case, side, schedule, route_method,
                                               device, seconds, settings, prefix)
    finally:
        original.alternating = native
    receipt.update(method=arm, pcie_method_revision="abs_gamma_v1", coefficient_stop_policy=(policy if arm not in (*LEGACY, "dbim") else "inherited"),
                   metric=metric.__dict__,
                   prefix_device=prefix[0]["device"], prefix_backend=prefix[0]["settings"]["backend"])
    return receipt, arrays


def read_archived_prefix(root, case, frozen, *, development):
    """Read the frozen legal 1λ inception and validate its receipt and payload."""
    target = (root / "prefix" if (root / "prefix").is_dir() else root) / case.id
    receipt = read_json(target.with_suffix(".json"))
    if receipt["observation"] != case.id or receipt["side"] != 24:
        raise ValueError(f"Invalid archived prefix identity or grid for {case.id}")
    if not development and (receipt["settings"] != dict(frozen, backend="cudss")
                            or receipt["device"] != "cuda"):
        raise ValueError(f"Archived prefix is outside the frozen RTX/cuDSS contract for {case.id}")
    chosen = receipt["selected_index"]
    event, = [row for row in receipt["events"] if row.get("array_index") == chosen]
    if not (event["qualified"] and event["selected_in_time"]):
        raise ValueError(f"Unqualified archived 1λ inception for {case.id}")
    with np.load(target.with_suffix(".npz"), allow_pickle=False) as raw:
        arrays = {key: raw[key] for key in ("material", "original_current", "prediction",
                                            "candidate_materials", "candidate_prediction")}
    if (arrays["material"].shape != (24 * 24,) or arrays["original_current"].shape != (24 * 24, 12)
            or arrays["prediction"].shape != (16, 12)
            or not np.array_equal(arrays["material"], arrays["candidate_materials"][chosen])
            or not np.array_equal(arrays["prediction"], arrays["candidate_prediction"][chosen])):
        raise ValueError(f"Invalid archived 1λ payload for {case.id}")
    return receipt, arrays


def _metric_for(arm, settings, base, fallback):
    if arm.startswith("r1_"):
        return MetricSettings("woodbury", augmented_every=8, check_every=16,
                              max_age=48, change=.45, policy="empirical")
    if not arm.startswith(("r2_", "fft_")):
        return MetricSettings()
    geometry = arm.split("_")[1]
    metric_key = "r2_fft8" if arm.startswith("fft_") else base
    metric = settings[f"{metric_key}_{geometry}"]
    return metric if fallback is None else replace(metric, restricted_fallback=fallback)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", "--online", type=Path, default=DEFAULT_DATA)
    p.add_argument("--prefix-root", "--prefix", type=Path, default=DEFAULT_PREFIX)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cohort", choices=("development", "main", "fresh", "exposed"), required=True)
    p.add_argument("--case", nargs="+")
    p.add_argument("--views", nargs="+")
    p.add_argument("--sides", nargs="+", type=int)
    p.add_argument("--scales", nargs="+", type=int)
    p.add_argument("--schedules", nargs="+", choices=("dense", "sparse"), default=("dense", "sparse"))
    p.add_argument("--methods", nargs="+", choices=ARMS, default=MAIN_ARMS)
    p.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    p.add_argument("--metric-settings", type=Path, default=DEFAULT_METRICS)
    p.add_argument("--r2-base", default="r2_fd8")
    p.add_argument("--r2-fallback", choices=("state", "woodbury", "identity"))
    p.add_argument("--policy", choices=("fixed", "gate"), default="fixed")
    p.add_argument("--seconds", type=float)
    p.add_argument("--points-per-wavelength", type=int)
    p.add_argument("--aux-dtype", choices=("complex64", "complex128"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--backend", choices=("scipy", "cudss"), default="cudss")
    p.add_argument("--exclusive", action="store_true")
    args = p.parse_args()
    development = args.cohort == "development"
    if not development and (args.seconds is not None or args.points_per_wavelength is not None
                            or args.device != "cuda" or args.backend != "cudss"):
        p.error("Formal routes use the original frozen RTX/cuDSS windows and discretization")
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0):
        p.error("Specify a positive finite time budget")
    if args.points_per_wavelength is not None and (not development or args.points_per_wavelength < 2):
        p.error("Development grid override must be at least two points per wavelength")
    setup = read_json(args.settings)
    frozen = setup["settings"]
    settings = dict(original.DEFAULTS, **frozen)
    settings["backend"] = args.backend
    settings["pcie_aux_dtype"] = args.aux_dtype or ("complex64" if development else "complex128")
    if args.points_per_wavelength is not None:
        settings["points_per_wavelength"] = args.points_per_wavelength
    metrics = ({key: MetricSettings(**value) for key, value in read_json(args.metric_settings).items()}
               if any(a.startswith(("r2_", "fft_")) for a in args.methods) else {})
    chosen = tuple(case for case in cases(args.cohort)
                   if (not args.case or case.id in args.case)
                   and (not args.scales or case.scale in args.scales))
    views = [(case, side) for case in chosen for side in VIEWS[case.scale]
             if (not args.views or f"{case.scale}:{side}" in args.views)
             and (not args.sides or side in args.sides)]
    if not views:
        p.error("No legal inherited case/view combination was selected")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    monitor = GPUAvailability(device.type == "cuda")
    loaded = {}
    try:
        for case, side in views:
            if case.id not in loaded:
                start = perf_counter()
                prefix = read_archived_prefix(args.prefix_root, case, frozen, development=development)
                loaded[case.id] = (prefix, perf_counter() - start)
            prefix, read_seconds = loaded[case.id]
            budget = float(args.seconds if args.seconds is not None else
                           setup["seconds_by_view"][f"{case.scale}:{side}"])
            routes = tuple(product(args.schedules, args.methods))
            offset = (case.index + side) % len(routes)
            for schedule, arm in (*routes[offset:], *routes[:offset]):
                target = args.out / case.id / f"{side}sq" / schedule / arm
                reference, payload = target.with_suffix(".json"), target.with_suffix(".npz")
                metric = _metric_for(arm, metrics, args.r2_base, args.r2_fallback)
                if reference.is_file():
                    known = read_json(reference)
                    expected_policy = args.policy if arm not in (*LEGACY, "dbim") else "inherited"
                    if (not payload.is_file() or known["settings"] != settings or known["budget_seconds"] != budget
                            or known["coefficient_stop_policy"] != expected_policy or known["metric"] != metric.__dict__
                            or known.get("pcie_method_revision") != "abs_gamma_v1"):
                        raise ValueError(f"Existing saved route has a different contract: {target}")
                    print("EXISTING", case.id, side, schedule, arm, known["status"], flush=True)
                    continue
                attempt = 1
                while True:
                    snapshot = monitor.ready()
                    row, arrays = reconstruct(args.data, case, side, schedule, arm, device,
                                              budget, settings, prefix, metric=metric, policy=args.policy)
                    row["archived_prefix_read_wall_seconds"] = read_seconds
                    if not (interference := monitor.uncertainty(snapshot)):
                        break
                    rejected = contended_path(reference, attempt)
                    _atomic_npz(rejected.with_suffix(".npz"), **arrays)
                    _atomic_json(rejected, dict(row, competing_gpu_clients=interference))
                    print("CONTENDED", case.id, side, schedule, arm, attempt, flush=True)
                    attempt += 1
                started = perf_counter()
                _atomic_npz(payload, **arrays)
                row["array_write_wall_seconds"] = perf_counter() - started
                row["end_to_end_wall_seconds_before_json"] = row["run_wall_seconds"] + row["array_write_wall_seconds"]
                _atomic_json(reference, row)
                print("PAID", case.id, side, schedule, arm, row["status"],
                      f"{row['run_wall_seconds']:.3f}s", flush=True)
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
