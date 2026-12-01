"""Recompute a sign-reversal edit and preserve the same-background arrays."""
import argparse
import json
from pathlib import Path

import numpy as np

from carve_physics import ExactTM
from inputs_track3 import load_online
from offline_track3 import load_offline
from run_track3 import atomic_json, atomic_npz
from score_track3 import material_metrics


def _select(runs, against):
    chosen = None
    for path in Path(runs).glob("*__d_block.json"):
        receipt = json.loads(path.read_text())
        if receipt["id"].startswith("part2"):
            continue
        for trace in receipt["stages"].get("local_rankings", []):
            best = trace["candidates"][trace["exact_index"]]
            leading = trace["candidates"][trace[against + "_index"]]
            advantage = best["state_gain"] - leading["state_gain"]
            if best["state_gain"] > 0 and leading["state_gain"] < 0:
                if chosen is None or advantage > chosen[0]:
                    chosen = advantage, path, receipt, trace
    if chosen is None:
        raise ValueError("No two-cut sign reversal")
    return chosen[1:]


def replay(runs, output, against):
    path, receipt, trace = _select(runs, against)
    case, = load_online(receipt["id"])
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as sealed:
        indices = sealed["incumbent_indices"]
        index = max(p for p, row in enumerate(indices)
                    if receipt["rows"][row]["completed_cpu_s"] <= trace["cpu_s"])
        start = sealed["material_history"][index]
    reference = load_offline(receipt["id"])
    truth = np.asarray(reference.material).reshape(case.n)
    audit = ExactTM(case, 60.)
    background = audit.try_material(start, "same_background")
    gain_baseline = background.loss
    if abs(gain_baseline - trace["baseline_loss"]) > 1.e-10:
        raise ValueError("Recorded base state differs from the sealed prior incumbent")
    levels = {"nucleate_hole": case.lower, "shape_erode": case.lower,
              "nucleate_core": receipt["stages"]["compensation"]["level"],
              "shape_dilate": receipt["stages"]["compensation"]["level"]}
    rows = {}
    raw = dict(background=background.material, truth=truth)
    for variant, key in (("linear", "linear_index"), ("born", "born_index"), ("exact", "exact_index")):
        candidate = trace["candidates"][trace[key]]
        m = start.copy()
        m[candidate["support"]] = levels[candidate["kind"]]
        full = audit.try_material(m, variant+"_new_dense_full_solve")
        direct = full.loss
        if abs(direct - candidate["exact_loss"]) > 1.e-10:
            raise ValueError("The whole-grid reanalysis differs from the local finite prediction")
        rows[variant] = dict(full_objective=direct, full_gain=gain_baseline-direct,
                             linear_loss_change=candidate["linear"], edit=candidate["kind"],
                             pixels=candidate["support"],
                             material=material_metrics(full.material, truth, case.shape, audit.roi))
        raw[variant], raw[f"{variant}_complex_prediction"] = full.material, full.prediction
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output.with_suffix(".json"), dict(id=receipt["id"], stage=trace["stage"], against=against, edits=rows,
                baseline_objective=gain_baseline,
                baseline_material=material_metrics(start, truth, case.shape, audit.roi),
                audit=audit.rows, cpu_s=audit.elapsed, wall_s=audit.wall))
    atomic_npz(output.with_suffix(".npz"), **raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--against", choices=("linear", "born"), default="linear")
    args = p.parse_args()
    replay(args.run, args.out, args.against)
