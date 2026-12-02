"""Route B increments in the inherited Part 2 paid, lossless frequency driver."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import numpy as np
import torch

from routeb_operators import HERE, PART2, fourier, timed
from routeb_online import StageContract, StageSpace, MatchedCurrent, mask_groups, _tensor
from pcie_core import MetricSettings, coeff_delta, synchronise
from pcie_multiband import alternating as native_alternating, read_archived_prefix
from cie_band import estimate_cie_state
from large_data import DOMAIN_SIZE, _atomic_json, _atomic_npz
from multiband_data import VIEWS, cases
from gpu_solver import material_update
from engine.shared import host
from part1_io import read_json
import reconstruct_part2 as frozen


ARMS = ("fourier_hard", "pde_hard", "fourier_soft", "pde_soft",
        "fourier_unanchored_hard", "classic_hard", "dbim")
DEV_CONTROL = ("fourier_unanchored_soft", "nie", "som")
GATE = 1e-3


class Route:
    def __init__(self, model, method, entry, options):
        self.model, self.method, self.options = model, method, options
        self.current0 = entry.current
        self.soft = method.endswith("soft")
        self.anchor_retained = "unanchored" not in method
        self.material = entry.material
        self.b = model.b
        self.weights = model.b.abs().square().sum(0).clamp_min(1e-30).reciprocal()
        self.roi = host(model.roi)
        geometry = SimpleNamespace(shape=model.shape, k0=model.band.k, roi_L=DOMAIN_SIZE,
                                   radius=DOMAIN_SIZE/(model.shape[0]*np.sqrt(np.pi)))
        self.geometry = geometry
        initial, groups = estimate_cie_state(model.band, model.roi, model.counts)
        self.determined = _tensor(initial, model.device, torch.complex128)
        receiver_case = SimpleNamespace(S=model.band.S, mask=model.band.mask)
        self.groups = mask_groups(receiver_case, self.determined, groups)
        warm = self.current0*model.roi[:,None]
        if not self.soft:
            dark = warm.clone()
            for group in self.groups:
                col = _tensor(group.columns, model.device, torch.long)
                v = _tensor(group.visible, model.device, torch.complex128)
                w = warm.index_select(1,col)
                dark.index_copy_(1, col, w-v@(v.mH@w))
            warm = self.determined+dark
        self.current = warm
        self.field = self.b+model.green.apply(warm)
        self.space = None
        side = model.shape[0]
        with timed(model.counts, "fourier_bank"):
            self.bank = fourier(side, min(side**2, 2*max(options.ranks)+16))*self.roi[:,None]
        model.counts["fourier_bank_bytes"] += self.bank.nbytes

    def configure(self, stage, beta):
        if self.space is not None:
            self.space.close()
        rank, protected = self.options.ranks[stage], self.options.protected[stage]
        model = self.model
        old = self.current.clone()
        self.space = StageSpace(self.geometry, self.groups, self.bank, rank, protected,
                                material=self.material, current=self.current, field=self.field,
                                arm=self.method, settings=self.options, device=model.device,
                                dtype=torch.complex128, counts=model.counts, roi=self.roi)
        self.solver = MatchedCurrent(self.space, model.green, model.ports,
                                     self.weights*self.options.state_weight, sourcewise=True)
        base = torch.zeros_like(self.determined) if self.soft else self.determined
        if not self.anchor_retained:
            self.current = base+self.space.apply(self.space.adjoint(self.current-base))
            self.field = self.b+model.green.apply(self.current)
        self.abs_coeff = self.space.adjoint(self.current-self.determined)
        self.local_coeff = torch.zeros_like(self.abs_coeff)
        self.beta = beta
        return dict(stage=stage, rank=rank, protected=protected, material_beta=beta, current_beta=beta,
                    hard_visible_locked=not self.soft, sourcewise_pr=True, affine_current_anchor=self.anchor_retained,
                    anchor_jump=float((old-self.current).norm()), hard_visible_error=self.visible_error(),
                    basis_storage_bytes=self.space.peak_basis_bytes, factor_storage_bytes=self.space.factor_storage_bytes,
                    masks=self.space.group_summaries,
                    aux_dtype="complex128", gate_reference="absolute_dark_coordinates_in_new_orthonormal_increment_basis")

    def visible_error(self):
        if self.soft:
            return None
        dif = self.current-self.determined
        obs = dif-self.space.dark_component(dif)
        return float(obs.norm()/self.determined.norm().clamp_min(1e-30))

    def step(self):
        mo = self.model
        latest = self.solver.step(self.current, self.field, self.material, self.beta)
        self.current, self.field, delta, capture, _, before, after, data_value = latest
        zero = torch.zeros_like(self.material)
        self.material, material_loss = material_update(
            self.current, self.field, self.material, self.beta,
            self.weights*self.options.state_weight/self.beta**2, zero, mo.upper, mo.reg, mo.counts,
            steps=3, return_value=True)
        dark = self.space.dark
        damping = coeff_delta(delta[:dark], self.abs_coeff[:dark])
        local = coeff_delta(delta[:dark], self.local_coeff[:dark])
        self.abs_coeff += delta
        self.local_coeff += delta
        mo.counts["auxiliary_material_current_steps"] += 1
        return damping, local, capture, before, after, material_loss+data_value

    def close(self):
        if self.space is not None:
            self.space.close()


def _save_if_incumbent(model, route, until, label):
    before = None if model.best is None else model.best.row["array_index"]
    frozen._consider(model, route, until, label)
    if model.best is not None and model.best.row["array_index"] != before:
        model.routeb_auxiliary = (model.best.row["array_index"], route.current.clone())
        model.counts["routeb_save_auxiliary"] += 1


def continuation(model, method, entry, deadline, *, options, policy):
    if method in ("classic_hard", "nie", "som"):
        canonical = "hard_native" if method=="classic_hard" else method
        return native_alternating(model, canonical, entry, deadline, metric=MetricSettings(), policy=policy)
    if entry is None or deadline-perf_counter()<1.8*model.typical_audit():
        model.receipts.append(dict(kind="alternating_not_started", reason="no_paid_entry_or_audit_reserve"))
        return
    started = perf_counter()
    interval = deadline-started
    route = Route(model, method, entry, options)
    try:
        for stage, (beta, fraction) in enumerate(zip((6.,2.,.5), (.24,.48,1.))):
            till = started+fraction*interval
            ts = perf_counter()
            if ts>=till:
                model.receipts.append(dict(kind="alternating_not_started", stage=stage, reason="stage_deadline"))
                continue
            event = route.configure(stage, beta)
            event.update(kind="alternating", begun_wall=ts-model.started,
                         planned_deadline_wall=till-model.started, coefficient_stop_policy=policy, gate_target=GATE)
            model.receipts.append(event)
            trace, latest_audit, crossing = [], 0, None
            count = 0
            stop = "wall_clock_or_audit_reserve"
            for i in range(1, model.settings["auxiliary_steps"]+1):
                if till-perf_counter()<.90*model.typical_audit():
                    break
                d, local, capture, before, after, objective = route.step()
                absolute = float(d)
                count = i
                if crossing is None and absolute<GATE:
                    crossing = i
                gate = bool(absolute<GATE and policy=="gate")
                terminal = i==model.settings["auxiliary_steps"]
                if (i%model.settings["audit_every"]==0 or terminal or gate):
                    _save_if_incumbent(model, route, till, f"route_b_{stage}_{i}")
                    latest_audit = i
                trace.append((i, perf_counter()-model.started, absolute, float(local), float(capture),
                              float(before), float(after), float(objective)))
                if gate:
                    stop = "delta_sqrt_gate"
                    break
                if terminal:
                    stop = "update_ceiling"
            if count and count!=latest_audit:
                _save_if_incumbent(model, route, till, f"route_b_{stage}_end_{count}")
            # Measured synchronized GPU route wall and qualification are inherited.
            synchronise(model.device)
            clean = [[v if np.isfinite(v) else None for v in row] for row in trace]
            event.update(auxiliary_updates=count, completed_wall=perf_counter()-model.started,
                         exit=stop, first_gate_step=crossing,
                         gamma_delta=[v[2] for v in clean], gamma_delta_local=[v[3] for v in clean],
                         gradient_capture=[v[4] for v in clean], trace=clean,
                         final_hard_visible_relative_error=route.visible_error())
    finally:
        route.close()


def reconstruct(data, case, side, schedule, method, device, seconds, settings, prefix, *, options, policy):
    alternating, storage = frozen.alternating, frozen._tensor_storage

    def callback(model, arm, entry, deadline):
        return continuation(model, arm, entry, deadline, options=options, policy=policy)

    def stash(model, frequency, arrays):
        storage(model, frequency, arrays)
        if model.best is not None:
            best_index = model.best.row["array_index"]
            item = getattr(model, "routeb_auxiliary", None)
            if item is not None and item[0]==best_index:
                arrays[f"f{frequency}_selected_auxiliary_current"] = host(item[1])
                arrays[f"f{frequency}_selected_auxiliary_index"] = np.array(item[0])
            else:
                arrays[f"f{frequency}_selected_physical_current"] = host(model.best.current)
    frozen.alternating, frozen._tensor_storage = callback, stash
    try:
        receipt, arrays = frozen.reconstruct(data, case, side, schedule, method, device, seconds, settings, prefix)
    finally:
        frozen.alternating, frozen._tensor_storage = alternating, storage
    receipt.update(route_b_revision="response_affine_v1", coefficient_stop_policy=policy,
                   rank_stages=list(options.ranks), protected_stages=list(options.protected), seed=options.seed,
                   aux_dtype="complex128")
    return receipt, arrays


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--prefix-root", type=Path, required=True)
    cli.add_argument("--settings", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--case", nargs="+", required=True)
    cli.add_argument("--views", nargs="+", required=True)
    cli.add_argument("--schedules", nargs="+", choices=("dense","sparse"), default=("dense","sparse"))
    cli.add_argument("--methods", nargs="+", choices=ARMS+DEV_CONTROL, default=ARMS)
    cli.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    cli.add_argument("--policy", choices=("gate","fixed"), default="gate")
    cli.add_argument("--cohort", choices=("main","development"), default="main")
    cli.add_argument("--development-seconds", type=float)
    cli.add_argument("--development-points", type=int)
    args = cli.parse_args()
    if args.cohort != "development" and (args.development_seconds is not None or args.development_points is not None):
        cli.error("Formal routes use the archived paid windows and original grid.")
    if args.cohort != "development" and args.device!="cuda":
        cli.error("Formal routes require the scheduled RTX device.")
    backend = "cudss" if args.device=="cuda" else "scipy"
    torch.set_num_threads(1)
    device = torch.device(args.device)
    setup = read_json(args.settings)
    settings = dict(frozen.DEFAULTS, **setup["settings"], pcie_aux_dtype="complex128")
    settings["backend"] = backend
    if args.development_points:
        settings["points_per_wavelength"] = args.development_points
    contrast = setup.get("route_b", {})
    options = StageContract(tuple(contrast.get("ranks", (48,96,144))),
                            tuple(contrast.get("protected", (24,48,96))), contrast.get("seed","low"),
                            contrast.get("loss_times_roi",1.),contrast.get("state_weight",1.))
    legal = {c.id:c for c in cases(args.cohort)}
    requested = set()
    for case_id in args.case:
        item = legal[case_id]
        prefix = read_archived_prefix(args.prefix_root, item, setup["settings"], development=args.cohort=="development")
        for side in VIEWS[item.scale]:
            key = f"{item.scale}:{side}"
            if key not in args.views:
                continue
            requested.add(key)
            seconds = float(args.development_seconds or setup["seconds_by_view"][key])
            pairings = tuple(product(args.schedules,args.methods))
            shift = (item.index+side)%len(pairings)
            for schedule, method in pairings[shift:]+pairings[:shift]:
                target = args.out/item.id/f"{side}sq"/schedule/method
                if target.with_suffix(".json").is_file() and target.with_suffix(".npz").is_file():
                    known = read_json(target.with_suffix(".json"))
                    if (known["route_b_revision"]!="response_affine_v1" or known["settings"]!=settings
                        or known["budget_seconds"]!=seconds or known["coefficient_stop_policy"]!=args.policy
                        or known["rank_stages"]!=list(options.ranks) or known["protected_stages"]!=list(options.protected)):
                        raise ValueError(f"Existing result has a different run contract: {target}")
                    continue
                row, arrays = reconstruct(args.data,item,side,schedule,method,device,seconds,settings,prefix,
                                          options=options,policy=args.policy)
                start = perf_counter()
                _atomic_npz(target.with_suffix(".npz"),**arrays)
                row["array_output_wall_s"] = perf_counter()-start
                _atomic_json(target.with_suffix(".json"),row)
                print("PAID",item.id,side,schedule,method,row["status"],flush=True)
    if requested!=set(args.views):
        raise ValueError("One or more frozen grid views were not visited")


if __name__ == "__main__":
    main()
