"""True single-frequency DBIM solves linked by observed-data-only material states."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from baseline_methods import run_dbim
from experiment_io import (
    APERTURES, ARTIFACT, HERE, NOISES, SPECIMENS,
    load_observation, obs_id, prefix, save_arrays, save_record,
)


LADDER = (.5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6)
# The denser starting grid is a secondary experiment. Primary paths include
# a low anchor as well as deliberately later starts, with no truth selection.
PRIMARY_STARTS = (.5, 1, 1.75, 2.5, 3.5)
SECONDARY_STARTS = (.75, 1.25, 1.5, 2, 3)
FINAL = (4., 6.)
EXPLORATORY_STARTS = (.25, .35)


def route_id(path):
    return "f" + "_".join(f"{x:g}".replace(".", "p") for x in path)


def context_id(specimen, aperture, noise):
    return f"{specimen}__a{aperture}__n{noise:02d}"


def canonical_path(root, key, path):
    node = root / key / route_id(path)
    return node.with_suffix(".npz"), node.with_suffix(".json")


@lru_cache(maxsize=6)
def new_op(artifact, identifier, grid):
    obs = load_observation(artifact, identifier)
    return obs, obs.op(grid)


def stage(artifact, root, context, route, grid, options, m_in):
    specimen, aperture, noise = context
    key, identifier = context_id(*context), obs_id(specimen, route[-1], aperture, noise)
    logical = canonical_path(root, key, route)
    saved, traj = logical
    if saved.is_file() and traj.is_file():
        with np.load(saved) as f:
            return f["selected_m"]
    if not (artifact / "online" / f"{identifier}.npz").is_file():
        return None

    obs, op = new_op(artifact, identifier, grid)
    start = np.zeros(op.n) if m_in is None else m_in
    try:
        result = run_dbim(op, obs.y, start=start, radius=obs.noise_radius, **options)
    except (ValueError, RuntimeError, FloatingPointError) as e:
        save_record(traj.with_suffix(".error.json"), {"route": route, "obs_id": identifier, "error": str(e)})
        return None
    fit0 = result.history[0]["rel_res"]
    first_trial = next((e for e in result.history if e["event"]=="dbim_trial"), None)
    audits = [e for e in result.history if e["event"]=="physical_audit" and e["within_cpu_budget"]]
    save_arrays(saved, start_m=start, selected_m=result.selected_m, selected_data=result.selected_data,
                raw_m=result.raw_m, raw_data=result.raw_data)
    save_record(traj, {
        "side": grid, "context": key, "obs_id": identifier, "route": route, "stop": result.stop,
        "cpu_s": result.elapsed_cpu, "wall_s": result.elapsed_wall, "updates": result.updates,
        "selected_step": int(result.selected_step), "fitted_ports": int(obs.y.size),
        "initial_rel_res": fit0, "first_trial": first_trial,
        "selected_rel_res": min(e["rel_res"] for e in audits),
        "counts": dict(result.counts), "history": result.history, **options,
    })
    return result.selected_m


def execute_route(artifact, output, context, route, grid, options):
    m = None
    for i in range(len(route)):
        m = stage(artifact, output, context, route[:i+1], grid, options, m)
        if m is None:
            return False
    return True


def eligible_targets(context, targets_csv, finals):
    if targets_csv is None:
        return finals
    import csv
    specimen, aperture, noise = context
    with targets_csv.open(newline="") as f:
        return tuple(float(row["size"]) for row in csv.DictReader(f)
                     if (row["specimen"], int(row["aperture"]), int(row["noise_pct"])) ==
                     (specimen, aperture, noise) and row.get("all_baselines_failed") == "True"
                     and float(row["size"]) in finals)


def routes_for(target, mode):
    ladder = tuple(x for x in LADDER if x <= target)
    if mode == "anchor":
        return (ladder,)
    if mode == "primary":
        return tuple(tuple(x for x in ladder if x >= s) for s in PRIMARY_STARTS)
    if mode == "origins":
        # Route starts blindly at each of the dense-grid origins, then uses
        # each remaining rung. Includes a one-frequency control at the target.
        return tuple(tuple(x for x in ladder if x >= s) for s in (*SECONDARY_STARTS,target))
    if mode == "jumps":
        return tuple(ladder[:i+1] + (target,) for i, _ in enumerate(ladder[:-1]))
    if mode == "direct":
        return tuple((start,target) for start in ladder[:-1])
    raise ValueError(mode)


def run(job):
    artifact, output, context, grid, options, mode, targets_csv, finals, explicit = job
    done, total = 0, 0
    targets = eligible_targets(context, targets_csv, finals)
    for destination in targets:
        plans = tuple(r for r in explicit if r[-1]==destination) if explicit else routes_for(destination,mode)
        for route in plans:
            total += 1
            done += execute_route(artifact, output, context, route, grid, options)
    if total:
        print(context_id(*context), mode, f"{done}/{total} routes", flush=True)
    return done, total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", type=Path, default=ARTIFACT)
    p.add_argument("--out", type=Path, default=HERE / "relay_results")
    p.add_argument("--side", type=int, default=48)
    p.add_argument("--max-steps", type=int, default=16)
    p.add_argument("--max-cpu", type=float, default=12)
    p.add_argument("--inner-steps", type=int, default=12)
    p.add_argument("--finals", default="4,6")
    p.add_argument("--routes", help="Explicit increasing sizes, using commas within a route and semicolons between routes.")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--targets", type=Path)
    p.add_argument("--mode", choices=("anchor","primary","origins","jumps","direct"), default="primary")
    p.add_argument("--specimens", default=",".join(SPECIMENS))
    p.add_argument("--apertures", default=",".join(map(str, APERTURES)))
    p.add_argument("--noises", default=",".join(map(str, NOISES)))
    o = p.parse_args()
    opts = dict(max_steps=o.max_steps, max_cpu=o.max_cpu, inner_steps=o.inner_steps)
    finals=tuple(map(float,o.finals.split(",")))
    explicit=tuple(tuple(map(float, lane.split(","))) for lane in o.routes.split(";")) if o.routes else ()
    if any(tuple(sorted(set(r)))!=r or any(x not in (*LADDER,*EXPLORATORY_STARTS) for x in r) for r in explicit):
        p.error("Every route must be an increasing subset of the measured frequency ladder.")
    jobs = [(o.artifact, o.out, (s,a,n), o.side, opts, o.mode, o.targets, finals, explicit)
            for s in o.specimens.split(",") for a in map(int,o.apertures.split(","))
            for n in map(int,o.noises.split(","))]
    with ProcessPoolExecutor(max_workers=o.jobs) as pool:
        ratios = list(pool.map(run,jobs))
    print(f"{o.mode}: completed {sum(x[0] for x in ratios)} / {sum(x[1] for x in ratios)} routes", flush=True)


if __name__ == "__main__":
    main()
