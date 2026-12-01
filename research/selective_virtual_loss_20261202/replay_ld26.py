"""Repeat LD26's 3 GHz cavity grids and add fixed-air selective continuations."""

import argparse
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from microscope import ARMS, Regions, basin_grid, continuation, norm, probes, same_work_restarts


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LD_CODE = HERE.parent / "multifrequency_loss_dispersion_20261202"


def run(archive, output):
    sys.path.insert(0, str(LD_CODE))
    from basins import (STRONG_AXIS, WEAK_AXIS, phase_summary, physical_loss_key, read_training,
                        region_solve, restrict)
    from design import AMPLITUDE, EPS0, REAL, omega
    from wave import Wave

    frequency = 3.
    bands = np.array([frequency])
    metadata = json.loads((archive/"acquisition.json").read_text(encoding="utf-8"))
    ref, sigma = metadata["reference_rms"], metadata["noise_complex_rms"]
    wall_sigmas = (.03, .075, .60)
    matching_gamma = {d: d/(omega(frequency)*EPS0*REAL[0]) for d in wall_sigmas}
    base_wave = Wave(frequency)
    wall_epsilon = 1+REAL[0]
    alpha = {
        d: base_wave.k0 * np.sqrt(wall_epsilon+1j*d/(omega(frequency)*EPS0)).imag/np.sqrt(wall_epsilon)
        for d in wall_sigmas
    }
    # Use the ancestor's high dose and exact half-alpha path for the replay.
    changed_waves = {d: Wave(frequency, alpha=alpha[d]) for d in (.60,)}
    half_wave = Wave(frequency, alpha=alpha[.60]*.5)
    axes = (STRONG_AXIS, WEAK_AXIS)
    limits = np.array([2., 2.])
    results = {}
    for case in ("closed_shell", "open_cavity"):
        original_ops, weights = restrict([base_wave], case)
        real_modes = (REAL[:, None]*weights).T
        op = original_ops[0]
        original = Regions(op.G, AMPLITUDE*op.S, op.U, real_modes)
        y, noise = read_training(archive, case, "A")
        a_y, direction = y[-1], noise[-1]
        rows, arrays = {}, {"a": axes[0], "b": axes[1], "fixed_y": a_y}

        # Conductivities preserve the ancestor's fixed weak/strong sigma ratio.
        for dose in (0., *wall_sigmas):
            reading, _ = read_training(archive, case, physical_loss_key(dose))
            exact, raw = phase_summary(original_ops, weights, bands, reading[-1:], dose,
                                       ref, sigma, expensive=False)
            key = f"conductive_{dose:g}"
            rows[key] = dict(matched=exact["high"], probes=exact["probes"]["freq"][0],
                             schur_max_abs=exact["schur_max_abs"])
            arrays[f"cost_matched_{key}"] = raw["obj"][-1]
            arrays[f"root_matched_{key}"] = raw["labels_high"]
            arrays[f"matched_y_{key}"] = reading[-1]

        for arm, dose in [*(("selective", d) for d in wall_sigmas), ("full_space", .60)]:
            if arm == "full_space":
                changed_ops, _ = restrict([changed_waves[dose]], case)
                altered = changed_ops[0]
                region = Regions(altered.G, AMPLITUDE*altered.S, altered.U, real_modes)
                factor = 1.
                matching = region_solve(altered, REAL @ weights)[0]+direction
            else:
                region = original
                factor = 1+1j*matching_gamma[dose]
                matching = region.solve(factor*np.ones(2))[0]+direction
            key = f"{arm}_{dose:g}"
            data = np.stack((a_y, matching))
            obj, closure = region.grid(axes, factor, data, np.square([norm(view) for view in data]))
            rows[key] = dict(probes=probes(region, factor, sigma), schur_max_abs=closure,
                             matched_lossless_mismatch_over_sigma=float(
                                 np.sqrt(np.mean(abs(matching-a_y)**2))/sigma
                             ))
            for view, cost in zip(("fixed", "matched"), obj, strict=True):
                rows[key][view], root = basin_grid(cost, axes, limits)
                arrays[f"cost_{view}_{key}"] = cost
                arrays[f"root_{view}_{key}"] = root
            arrays[f"matched_y_{key}"] = matching

        # The new comparison runs all five pathways on the old, fixed Y0.
        # Use exactly the same 25 original LD26 coordinate pairs.
        high, _ = restrict([changed_waves[.60]], case)
        low, _ = restrict([half_wave], case)
        replay_doses = (.60, .15, 0.)
        global_models = {}
        for tag, operators in zip(replay_doses[:2], (high, low), strict=True):
            altered = operators[0]
            global_models[tag] = Regions(altered.G, AMPLITUDE*altered.S, altered.U, real_modes)
        models = {(arm, d): global_models[d] if d in global_models and arm == "full_space" else original
                  for arm in ARMS[:-1] for d in replay_doses}
        starts = [(a, b) for a in (.05,.45,.85,1.25,1.75) for b in (.10,.55,1.,1.45,1.90)]
        trajectories = []
        for start in starts:
            branched = {}
            for arm in ARMS:
                clock = process_time()
                if arm == "equal_work":
                    trial = same_work_restarts(models, a_y, np.asarray(start), limits, branched["selective"])
                else:
                    trial = continuation(models, a_y, np.asarray(start), limits, arm)
                trial["cpu_s"] = process_time()-clock
                branched[arm] = trial
            trajectories.append(dict(seed=start, **branched))
        case_results = dict(surfaces=rows, trajectories=trajectories,
                            hits={arm: sum(row[arm]["hit"] for row in trajectories) for arm in ARMS})
        results[case] = case_results
        np.savez_compressed(output/f"ld26_{case}.npz", **arrays)
        print(case, case_results["hits"], flush=True)

    metadata = dict(identical_source="LD26 parent 3 GHz primary FDFD, 61x31 grids",
                    historical_sigma_sm=list(wall_sigmas), wall_matched_gamma=matching_gamma,
                    wall_matched_alpha_np_m=alpha, td_reference_rms=ref, archived_noise_rms=sigma,
                    continuation_alpha=np.array([alpha[.60], alpha[.60]*.5, 0.]).tolist(),
                    continuation_gamma=[.60,.15,0.], cases=results)
    (output/"ld26_replay.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.archive, args.output)
