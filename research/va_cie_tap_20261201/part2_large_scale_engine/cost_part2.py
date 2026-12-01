"""Summarize paid RTX 4060 work separately from shared setup, scoring, and queueing."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re

import assets
from large_data import _atomic_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def log_durations(log):
    pending = {}
    elapsed = []
    for line in log.read_text(encoding="utf-8").splitlines():
        for match in re.finditer(r"(\S+) (START|END) (\S+)(?: (\d+))?$", line):
            when, state, label, code = match.groups()
            try:
                moment = datetime.fromisoformat(when).timestamp()
            except ValueError:
                continue
            if state == "START":
                pending[label] = moment
            elif label in pending:
                elapsed.append(dict(stage=label, exit=int(code), wall_seconds=moment-pending.pop(label)))
    return elapsed


def events_cost(events):
    counts = Counter()
    seconds = 0.
    for record in events:
        setup = record.get("setup") or {}
        counts.update(setup.get("counts", {}))
        r = record.get("solve", {}).get("cost", {})
        counts.update(r.get("counts", {}))
        seconds += r.get("cuda_stream_elapsed_seconds") or 0.
    return counts, seconds


def inference(root):
    planned = []
    prefix = []
    disputes = []
    for file in sorted(root.rglob("*.json")):
        row = read(file)
        if "competing_gpu_clients" in row:
            w = row.get("actual_route_wall_seconds", row.get("wall_seconds", 0))
            disputes.append(dict(file=str(file), wall_seconds=w))
        elif "schedule" in row and "stages" in row:
            planned.append(row)
        elif file.parent.name == "prefix":
            prefix.append(row)
    actual = 0.
    effective = 0.
    charge_by_view = defaultdict(float)
    solve_stream = 0.
    counts = Counter()
    for row in planned:
        actual += row["actual_route_wall_seconds"]+row["array_write_wall_seconds"]
        effective += row["end_to_end_wall_seconds_before_json"]
        charge_by_view[f"{row['scale']}:{row['side']}"] += row["end_to_end_wall_seconds_before_json"]
        for stage in row["stages"][1:]:
            counts.update(stage.get("counts", {}))
            delta, sec = events_cost(stage.get("events", []))
            counts.update(delta)
            solve_stream += sec
    for row in prefix:
        counts.update(row["counts"])
        delta, sec = events_cost(row["events"])
        counts.update(delta)
        solve_stream += sec
    return dict(routes=len(planned), prefix_objects=len(prefix),
                physical_wall_seconds=actual+sum(row["wall_seconds"] for row in prefix),
                charged_route_wall_seconds=effective,
                measured_original_solve_stream_seconds=solve_stream, counts=dict(counts),
                charged_view_wall_seconds=dict(charge_by_view), contaminated=disputes)


def solver_evidence(root):
    bench = []
    disputed = []
    for file in sorted(root.rglob("*.json")):
        record = read(file)
        if "competing_gpu_clients" in record:
            disputed.append(record["measured_wall_seconds"])
        else:
            bench.append(record)
    return dict(factors=len(bench), measured_wall_seconds=sum(r["measured_wall_seconds"] for r in bench),
                unqualified=sum(not r["qualified"] for r in bench),
                competing_gpu_attempts=len(disputed), competing_gpu_wall_seconds=sum(disputed))


def make(root, revision):
    results = root/"results"
    official = solver_evidence(results/f"solver_{revision}")
    runs = inference(results/f"inverse_{revision}")
    local_score = [read(p) for p in results.glob(f"score_{revision}_*/SCORE_SUMMARY.json")]
    stages = log_durations(root/"dispatch"/f"campaign_{revision}.log")
    record = dict(revision=revision, solver=official, reconstruction=runs,
                  score_wall_sum_seconds=sum(x["score_wall_seconds"] for x in local_score),
                  timed_remote_stages=stages,
                  sum_remote_stage_wall_seconds=sum(s["wall_seconds"] for s in stages))
    _atomic_json(results/f"analysis_{revision}"/"COST_LEDGER.json", record)
    print("Solver rows", official["factors"], "inverse routes", runs["routes"],
          "physical inverse GPU hours", runs["physical_wall_seconds"]/3600)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--revision", required=True)
    args = p.parse_args()
    make(args.root, args.revision)
