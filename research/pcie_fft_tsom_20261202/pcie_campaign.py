"""Execute frozen paired single-band trials before offline material/holdout scoring."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

from pcie_single import HERE, _run_case, _set_threads
from pcie_data import list_cases
from part1_io import read_json, write_json


def update_gated(fixed, target):
    if target.with_suffix(".json").is_file() and target.with_suffix(".npz").is_file():
        return True
    data = read_json(fixed.with_suffix(".json"))
    audited = {row["step"] for row in data["audits"]}
    crossed_early = any(stage["first_gate_step"] is not None
                        and (stage["first_gate_step"] < stage["last_step"]
                             or stage["first_gate_step"] not in audited)
                        for stage in data["stages"])
    if crossed_early:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    image = target.with_suffix(".npz")
    if not image.is_file():
        os.link(fixed.with_suffix(".npz"), image)
    data["coefficient_stop_policy"] = "gate"
    data["reuse_fixed_no_early_gate"] = True
    for stage in data["stages"]:
        if stage["first_gate_step"] is not None:
            stage["stop"] = "delta_sqrt_gate"
    write_json(target.with_suffix(".json"), data)
    return True


def run_row(root, contract, observation, index, *, through):
    side = observation["shape"][0]
    case_id = observation["case_id"]
    arms = contract["arms"]
    wall = contract["seconds_by_side"][str(side)]
    options = dict(stage_steps=contract["stage_steps"], stride=contract["stride"], wall=wall,
                   device="cpu", settings_path=HERE/contract["metrics"], force_dense=True)
    shift = index % len(arms)
    for arm in arms[shift:]+arms[:shift]:
        fixed = root/"fixed"
        try:
            _, _, wall_s = _run_case(case_id, arm, out=fixed, policy="fixed", **options)
            print(f"PCIE_FIXED {case_id} {arm} {wall_s:.3f}s", flush=True)
            if through == "gate" and arm in contract["gate_arms"]:
                goal = root/"gate"/case_id/arm
                reused = update_gated(fixed/case_id/arm, goal)
                if not reused:
                    _, _, gate_s = _run_case(case_id, arm, out=root/"gate", policy="gate", **options)
                    print(f"PCIE_GATE {case_id} {arm} {gate_s:.3f}s", flush=True)
        except Exception as error:
            error_path = root/"failures"/case_id/f"{arm}.json"
            write_json(error_path, dict(case=case_id, arm=arm, error=repr(error)))
            print(f"PCIE_FAILED {case_id} {arm} {error!r}", flush=True)
            continue
    return case_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=HERE/"FROZEN_SINGLE.json")
    parser.add_argument("--out", type=Path, default=HERE/"production")
    parser.add_argument("--queue", nargs="+", default=("austria","historical","p1","fresnel"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--through", choices=("fixed", "gate"), default="gate")
    args = parser.parse_args()
    contract = read_json(args.contract)
    selected = []
    for queue in args.queue:
        selected.extend(list_cases(queue))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_set_threads) as pool:
        jobs = [pool.submit(run_row, args.out, contract, row, index, through=args.through)
                for index, row in enumerate(selected)]
        for job in jobs:
            job.result()
    phase = args.through+"_"+("_".join(args.queue))
    write_json(args.out/f"completed_{phase}.json", dict(observations=len(selected), through=args.through))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
