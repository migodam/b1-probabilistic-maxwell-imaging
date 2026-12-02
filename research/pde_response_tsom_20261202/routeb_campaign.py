"""Run all frozen Mac observations for the matched Route B confirmation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from routeb_online import HERE, StageContract, _case_task
from routeb_data import load_production_training, training_roster
from part1_io import read_json, write_json


def _run_group(queue, case_id, arms, *, out, options, setup):
    # Inherit a per-view limit; every arm times its own real input load again.
    side = load_production_training(queue, case_id).side
    wall = setup["wall_seconds_by_side"][str(side)]
    errors = []
    for arm in arms:
        try:
            _case_task(queue, case_id, [arm], out=out, options=options, steps=setup["stage_steps"],
                       stride=setup["audit_stride"], wall=wall, device="cpu", policy=setup["policy"])
        except Exception as error:
            errors.append(dict(case=case_id, arm=arm, error=repr(error)))
            print("FAILED", case_id, arm, repr(error), flush=True)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=HERE/"FROZEN_MAC.json")
    parser.add_argument("--out", type=Path, default=HERE/"online")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--queue", nargs="+", choices=("austria","part1","historical","fresnel"))
    args = parser.parse_args()
    setup = read_json(args.contract)
    options = StageContract(tuple(setup["ranks"]), tuple(setup["protected"]), setup["seed"],
                            setup["loss_times_roi"], setup["state_weight"])
    arms = setup["arms"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for queue in args.queue or setup["observations"]:
            started, failures = perf_counter(), []
            roster = training_roster(queue)
            print("QUEUE_START", queue, len(roster), flush=True)
            futures = []
            for i, case_id in enumerate(roster):
                q = i % len(arms)
                futures.append(pool.submit(_run_group, queue, case_id, arms[q:]+arms[:q],
                                           out=args.out, options=options, setup=setup))
            for job in as_completed(futures):
                failures.extend(job.result())
            returned = sum((args.out/id/f"{a}.json").is_file()
                           and (args.out/id/f"{a}.npz").is_file() for id in roster for a in arms)
            write_json(args.out/f"{queue.upper()}_RECEIPT.json",
                       dict(queue=queue, observations=len(roster), arms=len(arms),
                            returned=returned, elapsed_wall_s=perf_counter()-started, failures=failures,
                            complete=(returned==len(roster)*len(arms) and not failures)))
            print("QUEUE_END", queue, returned, "failures", len(failures), flush=True)


if __name__ == "__main__":
    main()
