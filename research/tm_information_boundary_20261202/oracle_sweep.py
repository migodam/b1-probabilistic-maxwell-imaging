"""Common DBIM control initialized by a declared near-truth perturbation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import process_time

import numpy as np
from scipy.ndimage import gaussian_filter

from baseline_methods import run_dbim
from experiment_io import (
    APERTURES, ARTIFACT, HERE, NOISES, SIZES, SPECIMENS,
    load_observation, obs_id, save_arrays, save_record, truth_from_id, write_csv,
)
from phase_ray import tag


def oracle_start(truth, specimen, seed_offset=0, level="coherent"):
    """Fixed object-paired perturbation. The solver receives only the resulting m0."""
    n = truth.m.shape[0]
    seed = 2026120200 + int(specimen[2:]) + seed_offset
    rng = np.random.default_rng(seed)
    smooth = gaussian_filter(rng.normal(size=(n, n)), sigma=n/12, mode="reflect")
    smooth = (smooth - smooth.mean()) / smooth.std()
    # A coherent global error lowers the stronger material while adding low
    # amplitude background and cavity content. Clipping imposes passivity.
    coefficient, bias, amplitude = (.94, .018, .045) if level == "micro" else (.84, .15, .24)
    return np.clip(coefficient * truth.m + bias + amplitude * smooth, 0, 3).ravel()


def paths(out, identifier, label):
    run = out / identifier / label
    return run.with_suffix(".npz"), run.with_suffix(".json")


def seal(result, paths_, metadata, start):
    array, record = paths_
    save_arrays(array, start_m=start, raw_m=result.raw_m, selected_m=result.selected_m,
                raw_data=result.raw_data, selected_data=result.selected_data,
                candidate_m=result.candidate_m, candidate_data=result.candidate_data,
                candidate_steps=result.candidate_steps, candidate_cpu=result.candidate_cpu)
    save_record(record, {
        **metadata, "stop": result.stop, "history": result.history,
        "cpu_s": result.elapsed_cpu, "wall_s": result.elapsed_wall,
        "updates": result.updates, "counts": dict(result.counts),
        "selected_step": int(result.selected_step),
    })


def run_pair(job):
    artifact, out, specimen, size, aperture, side, options, noises, trials, long, perturbation = job
    rows = []
    op = None
    for noise in noises:
        identifier = obs_id(specimen, size, aperture, noise)
        if not (artifact / "online" / f"{identifier}.npz").is_file():
            continue
        name = "oracle_micro" if perturbation == "micro" else "oracle"
        run_labels = [name] if trials == 1 else [f"{name}{x+1}" for x in range(trials)]
        if long:
            run_labels = ["blind_extended"]
        if all(all(p.is_file() for p in paths(out, identifier, label)) for label in run_labels):
            continue
        obs = load_observation(artifact, identifier)
        if op is None:
            op = obs.op(side)
            side = op.side
        truth = truth_from_id(identifier, side)
        for j, label in enumerate(run_labels):
            destination = paths(out, identifier, label)
            if all(p.is_file() for p in destination):
                continue
            if long:
                start = np.zeros(op.n)
            else:
                start = oracle_start(truth, specimen, seed_offset=j * 100, level=perturbation)
            metadata = dict(obs_id=identifier, side=side, initial=label, **options)
            begin = process_time()
            try:
                result = run_dbim(op, obs.y, start=start, radius=obs.noise_radius, **options)
                seal(result, destination, metadata, start)
                rows.append(dict(**metadata, stop=result.stop, cpu_s=result.elapsed_cpu,
                                 wall_s=result.elapsed_wall, updates=result.updates))
            except (RuntimeError, ValueError, FloatingPointError) as error:
                # Preserve failed attempts with the same observation identity. A
                # later restart can still produce the final NPZ and JSON pair.
                failure = destination[1].with_name(f"{label}_error.json")
                save_record(failure, dict(**metadata, error=str(error), cpu_s=process_time()-begin))
    print(f"{specimen} {tag(size)} {aperture}: {len(rows)} new {side}² runs", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=type(ARTIFACT), default=ARTIFACT)
    parser.add_argument("--out", type=type(HERE), default=HERE / "oracle_results")
    parser.add_argument("--side", type=int)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--inner-steps", type=int, default=12)
    parser.add_argument("--max-cpu", type=float, default=12.)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--extended-blind", action="store_true")
    parser.add_argument("--perturbation", choices=("coherent", "micro"), default="coherent")
    parser.add_argument("--specimens", default=",".join(SPECIMENS))
    parser.add_argument("--sizes", default=",".join(map(str,SIZES)))
    parser.add_argument("--apertures", default=",".join(map(str,APERTURES)))
    parser.add_argument("--noises", default=",".join(map(str,NOISES)))
    opts = parser.parse_args()
    options = dict(max_steps=opts.max_steps, max_cpu=opts.max_cpu, inner_steps=opts.inner_steps)
    jobs = [(opts.artifact, opts.out, specimen, size, aperture, opts.side, options,
             tuple(map(int,opts.noises.split(","))), opts.trials, opts.extended_blind, opts.perturbation)
            for size in map(float, opts.sizes.split(","))
            for specimen in opts.specimens.split(",")
            for aperture in map(int, opts.apertures.split(","))]
    with ProcessPoolExecutor(max_workers=opts.jobs) as pool:
        rows = sum(pool.map(run_pair, jobs), [])
    role = "extended_blind" if opts.extended_blind else f"oracle_{opts.perturbation}"
    suffix = opts.out / f"last_{role}_batch.csv"
    if rows:
        write_csv(suffix, rows)
    print(f"{len(rows)} sealed outcomes", flush=True)


if __name__ == "__main__":
    main()
