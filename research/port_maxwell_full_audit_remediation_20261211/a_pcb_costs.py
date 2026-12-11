"""Aggregate each paid 4 GHz inverse checkpoint and deduplicate RF calibration."""

import argparse
from collections import Counter
import json

import numpy as np

from a_pcb_acquire import EVIDENCE, WORK
from imaging_model import write_json


def costs(interrupted_wall, resumed_wall):
    output = {}
    for name, folder in (("main", "fit"), ("monitor", "workpoint_fit")):
        records = []
        calibration_cost = {}
        for path in sorted((WORK / folder).glob("*.npz")):
            with np.load(path, allow_pickle=False) as run:
                record = json.loads(run["receipt"].item())
            key = path.stem
            if name == "main":
                tokens = key.split("_")
                key = tuple(tokens[i] for i in (0, 1, 3, 4)) + (record.get("fft_contraction", "numpy"),)
            calibration_cost[key] = record["shared_calibration_cpu_seconds"]
            records.append(record)
        output[name] = dict(
            endpoints=len(records), physical_evaluations=sum(r["n_eval"] for r in records),
            accepted_steps=sum(r["n_iter"] for r in records),
            linearized_evaluations=sum(r["linearized_evals"] for r in records),
            stopped=dict(Counter(r["stop"] for r in records)),
            fft_backend=dict(Counter(r.get("fft_contraction", "numpy") for r in records)),
            scored_inverse_cpu_seconds=sum(r["cpu_seconds"] for r in records),
            observed_calibrations=len(calibration_cost),
            completed_calibration_cpu_seconds=sum(calibration_cost.values()),
            all_calibration_charts_locally_identifiable=sum(r["rf_audit"]["identifiable"] == 30 for r in records),
        )
    output["main"].update(initial_backend_elapsed_seconds_at_interrupt_approx=interrupted_wall,
                          resumed_backend_wall_seconds=resumed_wall)
    output["scope_note"] = ("Counts concern checkpoints plus their calibration. Initial startup"
                            " and incomplete calls lost at the backend switchover have wall coverage"
                            " but lack individual CPU receipts. Concurrent per-fit wall times"
                            " must not be summed as campaign wall.")
    write_json(EVIDENCE / "a_costs.json", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--interrupted-wall", type=float)
    cli.add_argument("--resumed-wall", type=float)
    args = cli.parse_args()
    costs(args.interrupted_wall, args.resumed_wall)
