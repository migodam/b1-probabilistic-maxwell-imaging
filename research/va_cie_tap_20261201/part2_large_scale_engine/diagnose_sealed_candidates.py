"""Score the paid candidate sets offline after an inverse view has been sealed."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_fill_holes, label

import assets
from cie_band import METHODS
from cpu_reference import score_material
from large_data import _atomic_json, pixel_average
from multiband_data import FINE_SIDE, SCHEDULES, cases, load_offline
from score_part2 import Route
from summarize_inverse import data_rows, flag


def passes(metric):
    return metric["rel_l2"] <= .5 and metric["int_l2"] <= .5 and metric["iou"] >= .70


def source_kind(label):
    return "auxiliary" if label.startswith("cie_stage_") else label


def aligned_dbim_topology(predictions, routes, truth):
    """Compare masks after projecting every frequency to the same terminal grid."""
    rows = []
    for route in routes:
        if route.method != "dbim":
            continue
        side = route.side
        reference = pixel_average(truth[route.observation], FINE_SIDE, side).reshape(side, side)
        threshold = .5*float(reference.max())
        target = reference > threshold
        holes = binary_fill_holes(target) & ~target
        phases = []
        with np.load(route.path(predictions).with_suffix(".npz"), allow_pickle=False) as arrays:
            for frequency in SCHEDULES[route.scale][route.schedule]:
                name = f"f{frequency}_material"
                if name not in arrays:
                    continue
                original = arrays[name]
                material = pixel_average(original, int(original.size**.5), side).reshape(side, side)
                mask = material > threshold
                phases.append(dict(frequency=frequency, aligned_iou=float((mask&target).sum()/(mask|target).sum()),
                                   target_void_fill=float((mask&holes).sum()/holes.sum()) if holes.any() else None,
                                   material_components=int(label(mask, np.ones((3, 3)))[1])))
        rows.append(dict(observation=route.observation, schedule=route.schedule, side=side,
                         threshold=threshold, target_void_cells=int(holes.sum()), phases=phases))
    return rows


def analyze(data, predictions, scores, scale, side, *, topology=False):
    start = perf_counter()
    terminal = data_rows([scores])
    subjects = [item for item in cases("main") if item.scale == scale]
    routes = [Route(item.id, scale, side, route, method) for item in subjects
              for route, method in product(SCHEDULES[scale], METHODS)]
    if set(terminal) != {(r.observation, r.side, r.schedule, r.method) for r in routes}:
        raise ValueError("Provide the complete sealed scoring file for exactly one view")
    truth = {item.id: load_offline(data, item.id, FINE_SIDE).material for item in subjects}
    references = {}
    rows, counts = [], defaultdict(Counter)
    for route in routes:
        key = (route.observation, route.side, route.schedule, route.method)
        stem = route.path(predictions)
        trace = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as arrays:
            for stage in trace["stages"][1:]:
                f = stage["frequency"]
                group = counts[(route.schedule, route.method, f)]
                group["routes"] += 1
                pool = [event for event in stage.get("events", []) if "array_index" in event]
                if stage["status"] != "selected":
                    group["unselected"] += 1
                    continue
                q = (route.observation, stage["side"])
                if q not in references:
                    references[q] = pixel_average(truth[route.observation], FINE_SIDE, stage["side"])
                materials = arrays[f"f{f}_candidate_materials"]
                assert len(pool) == len(materials)
                results = []
                for event in pool:
                    assert event["qualified"] and event["selected_in_time"]
                    index = event["array_index"]
                    metrics = score_material(materials[index].ravel(), references[q])
                    results.append(dict(index=index, stage=event["stage"], phi=event["phi"],
                                        train_residual=event["train_residual"],
                                        material_passes=passes(metrics), **metrics))
                chosen = next(r for r in results if r["index"] == stage["selected_index"])
                data_only = min(results, key=lambda r: r["train_residual"])
                passing = [r for r in results if r["material_passes"]]
                stats = dict(candidates=len(results), passed_candidates=len(passing),
                             candidate_sources=dict(Counter(source_kind(r["stage"]) for r in results)),
                             passing_sources=dict(Counter(source_kind(r["stage"]) for r in passing)),
                             selected=chosen, data_only_selected=data_only,
                             handoff=next((r for r in results if r["stage"] == "frequency_handoff"), None),
                             closest_passing_phi=None if not passing else min(r["phi"] for r in passing),
                             all_candidates=results)
                if f == scale:
                    assert chosen["material_passes"] == flag(terminal[key], "success")
                group.update(selected_passes=int(chosen["material_passes"]),
                             data_only_passes=int(data_only["material_passes"]),
                             has_passing_candidate=int(bool(passing)),
                             handoff_passes=int(bool(stats["handoff"] and stats["handoff"]["material_passes"])))
                rows.append(dict(observation=route.observation, method=route.method, schedule=route.schedule,
                                 scale=scale, side=side, frequency=f, **stats))
    summary = {f"{schedule}:{method}:{frequency}": dict(count)
               for (schedule, method, frequency), count in counts.items()}
    report = dict(scope="offline_only_complete_sealed_view", summary=summary, rows=rows)
    if topology:
        report["aligned_dbim_topology"] = aligned_dbim_topology(predictions, routes, truth)
    report["wall_seconds"] = perf_counter()-start
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--view", default="6:96", choices=("6:96", "6:128", "8:128"))
    p.add_argument("--topology", action="store_true", help="Trace enclosed-void filling on the terminal grid")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = analyze(args.data, args.predictions, args.scores, *map(int, args.view.split(":")),
                     topology=args.topology)
    _atomic_json(args.out, report)
    for name, summary in report["summary"].items():
        print(name, summary)
