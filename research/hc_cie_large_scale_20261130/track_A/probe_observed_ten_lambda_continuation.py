"""Paired continuation with one public low-band acceptance condition."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from audit_cross_scale_warm import OPTIONS, training_comparison
from audit_ten_lambda_material_path import MEASUREMENT_KEYS, observation_matches, require_original
from fh_cie import InversionBand, TorchRegularizer
from large_data import _atomic_json, _atomic_npz, load_offline, load_online
from probe_observed_ten_lambda_gradient import build_view, data_adjoint, original_cost, step_in_box
from probe_ten_lambda_midband import BASE, CASE, SIDE, ratio
from score_a import score_material
from verification.verify_sealed_comparisons import geometry_qualifies, read


ARMS = ("high", "guard")
ROUNDS = 3
FRACTIONS = (1., .5, .25)
ARMIJO = 1e-4
ADJOINT_OPTIONS = dict(OPTIONS, rtol=1e-9)


@dataclass
class State:
    index: int
    material: np.ndarray
    high_field: torch.Tensor
    current: torch.Tensor
    solver: object
    data: dict


def forward(view, material):
    wall, cpu = perf_counter(), process_time()
    solver = view.wave(material)
    result = solver.solve_forward(view.incident, **OPTIONS)
    field = view.receive @ result.solution
    proof = InversionBand.solve_summary(result)
    proof["converged"] = bool(proof["converged"])
    if proof["converged"]:
        require_original(proof, view.incident.shape[1])
    cost = dict(wall_s=perf_counter()-wall, CPU_s=process_time()-cpu, setup=solver.setup_ledger,
                forward=proof, counts=dict(solver.counts))
    return field, result.solution, solver, cost


def lookup_seed(args, low, high):
    half = args.middle/"observed_gradients_half"
    sealed = read(half/"SEALED_ONLINE.json")
    original = read(args.middle/"observed_gradients"/"SEALED_ONLINE.json")
    scores = sealed["common_joint_evaluation"]["ten_refined"]
    choice = "refined_high"
    if (sealed["case"] != CASE or original["case"] != CASE or min(scores, key=scores.get) != choice
            or sealed["choices"][choice]["choice"] != choice
            or sealed["step_radius"] != original["step_radius"]/2.):
        raise ValueError("Expected the original training-selected common half step")
    with np.load(half/"PROPOSALS.npz", allow_pickle=False) as saved:
        warm, seed = saved["warm"], saved[choice]
    with np.load(half/"three"/"warm.npz", allow_pickle=False) as saved:
        observation_matches(saved, low.measurements)
        if not np.array_equal(saved["material"], warm):
            raise ValueError("The public guard anchor differs from the original warm material")
        base = original_cost(saved["field"], low, 0.)["original_phi"]
    with np.load(half/"three"/f"{choice}.npz", allow_pickle=False) as saved:
        observation_matches(saved, low.measurements)
        require_original(sealed["audits"]["three"][choice]["cost"]["forward"], low.incident.shape[1])
        if not np.array_equal(saved["material"], seed):
            raise ValueError("The cached low-band seed differs")
        seed_low = saved["field"]
    with np.load(half/"ten_refined"/f"{choice}.npz", allow_pickle=False) as saved:
        observation_matches(saved, high.measurements)
        if not np.array_equal(saved["material"], seed):
            raise ValueError("The cached terminal-band seed differs")
    measured = low.measurements
    energy = float(np.linalg.norm(measured["Y"][measured["mask"]])**2)
    noise = float(.5*low.scan.high.noise_sigma**2*np.count_nonzero(measured["mask"])/energy)
    guard = dict(anchor_data=base, noise_energy_allowance=noise, ceiling=base+noise)
    return seed, seed_low, sealed["step_radius"], guard


def summarize(low_field, high_field, low, high, reg, material):
    prior = float(reg.value(torch.from_numpy(material)))
    return dict(low=original_cost(low_field, low, 0.)["original_phi"],
                high=original_cost(high_field, high, 0.)["original_phi"], penalty=prior)


def observed_trials(args):
    started, cpu = perf_counter(), process_time()
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    if (root/"SEALED_ONLINE.json").is_file():
        raise FileExistsError("The continuation has already been sealed")
    scan = load_online(args.middle/"public", CASE, SIDE)
    low, low_preparation = build_view(replace(scan, high=scan.low))
    high, high_preparation = build_view(scan, refined=True)
    reg = TorchRegularizer((SIDE, SIDE), width=19.5*32/SIDE)
    seed, seed_low, radius, guard = lookup_seed(args, low, high)
    measurements = {f"{tag}_{key}": value for tag, view in (("low", low), ("high", high))
                    for key, value in view.measurements.items()}
    _atomic_npz(root/"OBSERVATIONS.npz", **measurements)
    seed_high, current, wave, seed_cost = forward(high, seed)
    if not seed_cost["forward"]["converged"]:
        _atomic_json(root/"SEED_UNQUALIFIED.json", seed_cost)
        raise RuntimeError("The original 10λ seed could not be qualified at 320²")
    values = summarize(seed_low, seed_high.numpy(), low, high, reg, seed)
    if values["low"] > guard["ceiling"]:
        raise RuntimeError("The fixed seed must satisfy the original public guard")
    initial = State(0, seed, seed_high, current, wave, values)
    held = dict.fromkeys(ARMS, initial)
    proposals = {"0": dict(qualified=True, data=values, high_cost=seed_cost, reused_low=True)}
    _atomic_npz(root/"candidate_000.npz", material=seed, low=seed_low, high=seed_high.numpy())
    del initial, current, wave, seed_high
    paid = {name: seed_cost["wall_s"]+low_preparation["wall_s"]+high_preparation["wall_s"] for name in ARMS}
    gradient_info = {}
    trajectory = {name: [dict(index=0, round=0, logical_wall_s=paid[name])] for name in ARMS}
    stopped = {}
    next_index = 1
    print(f"Qualified common seed, 3λ {values['low']:.7f}, cap {guard['ceiling']:.7f}, "
          f"10λ {values['high']+values['penalty']:.7f}", flush=True)

    for cycle in range(1, ROUNDS+1):
        groups = {}
        for name in ARMS:
            if name not in stopped:
                groups.setdefault(held[name].index, []).append(name)
        if not groups:
            break
        for names in groups.values():
            state = held[names[0]]
            waiting = list(names)
            mark, mark_cpu = perf_counter(), process_time()
            try:
                g, _, _, adjoint = data_adjoint(
                    high, state.solver, state.current, state.high_field, options=ADJOINT_OPTIONS)
            except ValueError as error:
                secs = perf_counter()-mark
                gradient_info[f"{cycle}-{state.index}"] = dict(wall_s=secs, reason=str(error))
                for name in waiting:
                    paid[name] += secs
                    stopped[name] = "original_adjoint_unqualified"
                continue
            _, prior_grad = reg.value_grad(torch.from_numpy(state.material))
            gradient = (g+prior_grad).numpy()
            secs = perf_counter()-mark
            gradient_info[f"{cycle}-{state.index}"] = dict(wall_s=secs, CPU_s=process_time()-mark_cpu,
                                                           reused_forward_factor=True, original=adjoint)
            for name in waiting:
                paid[name] += secs
            for fraction in FRACTIONS:
                if not waiting:
                    break
                attempt_mark, attempt_cpu = perf_counter(), process_time()
                material = step_in_box(state.material, gradient, scan.roi_mask, fraction*radius)
                predicted = float(np.dot(gradient, material-state.material))
                low_ports, low_current, low_factor, low_cost = forward(low, material)
                del low_current, low_factor
                high_ports, high_current, high_factor, high_cost = forward(high, material)
                idx, next_index = next_index, next_index+1
                qualified = low_cost["forward"]["converged"] and high_cost["forward"]["converged"]
                row = dict(round=cycle, parent=state.index, consulted=list(waiting), fraction=fraction,
                           step_norm=float(np.linalg.norm(material-state.material)), predicted=predicted,
                           qualified=qualified, low_cost=low_cost, high_cost=high_cost)
                _atomic_npz(root/f"candidate_{idx:03d}.npz", material=material, low=low_ports.numpy(),
                            high=high_ports.numpy())
                accepted = []
                if qualified:
                    row["data"] = summarize(low_ports.numpy(), high_ports.numpy(), low, high, reg, material)
                    val = row["data"]
                    actual = val["high"]+val["penalty"]-state.data["high"]-state.data["penalty"]
                    row.update(high_change=float(actual), high_step=bool(predicted < 0. and actual <= ARMIJO*predicted),
                               guard_step=bool(val["low"] <= guard["ceiling"]))
                    if row["high_step"]:
                        accepted = [name for name in waiting if name == "high" or row["guard_step"]]
                row.update(accepted=accepted, wall_s=perf_counter()-attempt_mark, CPU_s=process_time()-attempt_cpu)
                proposals[str(idx)] = row
                for name in waiting:
                    paid[name] += row["wall_s"]
                if accepted:
                    point = State(idx, material, high_ports, high_current, high_factor, row["data"])
                    for name in accepted:
                        held[name] = point
                        trajectory[name].append(dict(index=idx, round=cycle, logical_wall_s=paid[name]))
                        waiting.remove(name)
                    del point
                del high_ports, high_current, high_factor, low_ports
                print(f"Round {cycle} candidate {idx} from {state.index} length {fraction:g}, "
                      f"high Δ {row.get('high_change', float('nan')):.6g}, "
                      f"3λ {row.get('data',{}).get('low',float('nan')):.6g}, accepted {accepted}", flush=True)
                _atomic_json(root/"CHECKPOINT.json", dict(case=CASE, guard=guard, trajectory=trajectory,
                                                          attempts=proposals, paid=paid, stopped=stopped))
            for name in waiting:
                stopped[name] = "no_qualified_trial_within_three_lengths"
            del state
    for name in ARMS:
        stopped.setdefault(name, "three_round_limit")
    _atomic_json(root/"SEALED_ONLINE.json", dict(case=CASE, guard=guard, radius=radius, fractions=FRACTIONS,
                                                trajectory=trajectory, stopped=stopped, paid=paid,
                                                attempts=proposals, adjoints=gradient_info,
                                                precompute=dict(low=low_preparation, high=high_preparation),
                                                wall_s=perf_counter()-started, CPU_s=process_time()-cpu))


def score(args):
    root = args.out
    sealed = read(root/"SEALED_ONLINE.json")
    if sealed["case"] != CASE or set(sealed["trajectory"]) != set(ARMS) or set(sealed["stopped"]) != set(ARMS):
        raise ValueError("Both training-only paths must be sealed before scoring")
    with np.load(root/"OBSERVATIONS.npz", allow_pickle=False) as saved:
        observations = {band: {key: saved[f"{band}_{key}"] for key in MEASUREMENT_KEYS}
                        for band in ("low", "high")}
    reg = TorchRegularizer((SIDE, SIDE), width=19.5*32/SIDE)
    candidates = {}
    accepted_paths = {arm: [0] for arm in ARMS}
    guard_vetoes, joint_vetoes = [], []
    norm_defect, objective_defect = 0., 0.
    ceiling = sealed["guard"]["ceiling"]
    for label in sorted(sealed["attempts"], key=int):
        row = sealed["attempts"][label]
        if not row["qualified"]:
            continue
        with np.load(root/f"candidate_{int(label):03d}.npz", allow_pickle=False) as saved:
            material, lo, hi = saved["material"], saved["low"], saved["high"]
        prior = float(reg.value(torch.from_numpy(material)))
        objective_defect = max(objective_defect, abs(prior-row["data"]["penalty"]))
        for tag, field in (("low", lo), ("high", hi)):
            measured = observations[tag]
            nt, mask = len(measured["training_tx"]), measured["mask"]
            value = training_comparison(field[:, :nt][mask], measured["Y"][mask], 0.)["original_phi"]
            objective_defect = max(objective_defect, abs(value-row["data"][tag]))
            if tag == "high" or not row.get("reused_low"):
                require_original(row[f"{tag}_cost"]["forward"], nt+len(measured["unseen_tx"]))
        if label == "0":
            if row["data"]["low"] > ceiling:
                raise ValueError("The common starting point is outside the public guard")
        else:
            parent = str(row["parent"])
            length = float(np.linalg.norm(material-candidates[parent][0]))
            norm_defect = max(norm_defect, abs(length-row["fraction"]*sealed["radius"]),
                              abs(length-row["step_norm"]))
            before, after = sealed["attempts"][parent]["data"], row["data"]
            change = after["high"]+after["penalty"]-before["high"]-before["penalty"]
            high_accepts = row["predicted"] < 0. and change <= ARMIJO*row["predicted"]
            low_accepts = after["low"] <= ceiling
            expected = [arm for arm in row["consulted"] if high_accepts and (arm == "high" or low_accepts)]
            if (high_accepts != row["high_step"] or low_accepts != row["guard_step"]
                    or expected != row["accepted"] or any(accepted_paths[arm][-1] != row["parent"]
                                                         for arm in row["consulted"])):
                raise ValueError("A continuation choice did not reproduce from the public fields")
            objective_defect = max(objective_defect, abs(change-row["high_change"]))
            for arm in expected:
                accepted_paths[arm].append(int(label))
            if high_accepts and not low_accepts and "guard" in row["consulted"]:
                guard_vetoes.append(int(label))
                if "high" in row["consulted"]:
                    joint_vetoes.append(int(label))
        candidates[label] = (material, lo, hi)
    if (objective_defect > 1e-12 or norm_defect > 1e-10 or
            accepted_paths != {arm: [row["index"] for row in steps]
                               for arm, steps in sealed["trajectory"].items()}):
        raise ValueError("The sealed objective, step length or returned paths did not reproduce")
    offline = load_offline(args.offline, CASE, SIDE)
    scores = {}
    for label, (material, lo, hi) in candidates.items():
        geometry = score_material(material, offline.material)
        scores[label] = dict(geometry=geometry, recovery=geometry_qualifies(geometry),
                             three=ratio("3λ", observations["low"], lo, offline.low),
                             ten=ratio("10λ", observations["high"], hi, offline.high))
    trajectories = {name: [dict(step, **scores[str(step["index"])]) for step in sealed["trajectory"][name]]
                    for name in ARMS}
    checked = dict(paths=accepted_paths, guard_vetoes=guard_vetoes, shared_guard_vetoes=joint_vetoes,
                   max_absolute_training_defect=objective_defect, max_absolute_step_defect=norm_defect)
    _atomic_json(root/"SCORES.json", dict(case=CASE, trajectory=trajectories,
                                        all_qualified_trials=scores, public_rule_replay=checked))
    with np.load(args.middle/"observed_gradients_half"/"PROPOSALS.npz", allow_pickle=False) as saved:
        warm = saved["warm"]
    figures(root, sealed, trajectories, candidates, warm, offline.material)
    for name, events in trajectories.items():
        row = events[-1]
        print(f"{name}: {len(events)-1} steps, L2 {row['geometry']['rel_l2']:.5f}, "
              f"IoU {row['geometry']['iou']:.5f}, held {row['three']['held_clean']:.5f}/"
              f"{row['ten']['held_clean']:.5f}", flush=True)


def figures(root, sealed, trajectories, candidates, warm, reference):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), layout="constrained")
    for name, label, color, marker in (("high", "10λ acceptance", "#216985", "o"),
                                       ("guard", "10λ + 3λ guard", "#ad4936", "s")):
        steps = trajectories[name]
        ts = list(range(len(steps)))
        data = [sealed["attempts"][str(row["index"])]["data"] for row in steps]
        axes[0].plot(ts, [row["high"]+row["penalty"] for row in data], marker=marker, color=color, label=label)
        axes[1].plot(ts, [row["low"] for row in data], marker=marker, color=color)
        axes[2].plot(ts, [row["geometry"]["iou"] for row in steps], marker=marker, color=color)
    axes[0].legend(frameon=False)
    axes[1].axhline(sealed["guard"]["ceiling"], color="#77848b", linestyle=":", linewidth=1.)
    axes[2].axhline(.7, color="#77848b", linestyle=":", linewidth=1.)
    for axis, label in zip(axes, ("10λ training objective", "3λ training data term", "Material IoU"), strict=True):
        axis.set_xlabel("Accepted continuation steps")
        axis.set_ylabel(label)
        axis.set_xticks(range(ROUNDS+1))
        axis.spines[["right", "top"]].set_visible(False)
    for suffix in ("png", "pdf"):
        fig.savefig(root/f"continuation.{suffix}", dpi=270)
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.7), layout="constrained")
    high = str(trajectories["high"][-1]["index"])
    guard = str(trajectories["guard"][-1]["index"])
    materials = ((reference, "Reference"), (warm, "Original warm start"), (candidates["0"][0], "Common input"),
                 (candidates[high][0], "10λ acceptance"), (candidates[guard][0], "10λ + 3λ guard"))
    for axis, (material, title) in zip(axes, materials, strict=True):
        img = axis.imshow(material.reshape(SIDE, SIDE), cmap="viridis", vmin=0., vmax=20., origin="lower")
        axis.set_title(title)
        axis.set_axis_off()
    fig.colorbar(img, ax=axes.tolist(), label="Material contrast", shrink=.84)
    for suffix in ("png", "pdf"):
        fig.savefig(root/f"materials.{suffix}", dpi=270)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("online", "score"))
    parser.add_argument("--middle", type=Path, default=Path("results/development_10lambda_middle"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--offline", type=Path, default=BASE/"private_data")
    args = parser.parse_args()
    if args.out is None:
        args.out = args.middle/"observed_continuation"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase == "online":
        observed_trials(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
