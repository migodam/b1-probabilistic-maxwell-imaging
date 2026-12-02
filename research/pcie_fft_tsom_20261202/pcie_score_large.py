"""Seal and score P-CIE multiband routes with the original Part 2 scorer."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from pcie_multiband import (
    ARMS, MAIN_ARMS, DEFAULT_DATA, DEFAULT_PREFIX, DEFAULT_SETTINGS, read_archived_prefix,
)
from pcie_score import _stamp as file_identity
from large_data import RTOL_FINE, _atomic_json, _atomic_npz
from multiband_data import FINE_SIDE, VIEWS, cases
from part1_io import read_json
from score_part2 import (
    FORMULA, Route, ScoreOptions, _sealed_record, evaluate_holdout, load_offline,
    pixel_average, relative, score_material, score_sealed, write_csv,
)


PAIRS = (
    ("hard_anchor", "hard_native"),
    ("soft_anchor", "soft_native"),
    ("r2_hard_native", "hard_native"),
    ("r2_soft_native", "soft_native"),
    ("r2_hard_anchor", "hard_anchor"),
    ("r2_soft_anchor", "soft_anchor"),
    ("r2_hard_anchor", "r2_hard_native"),
    ("r2_soft_anchor", "r2_soft_native"),
    ("r2_hard_anchor", "dbim"),
    ("r2_soft_anchor", "dbim"),
)
METRICS = ("rel_l2", "int_l2", "bg_l2", "iou", "success", "air", "terminal_train_residual",
           "held_source_common_rx_clean", "held_source_common_rx_noisy", "heldout_qualified")


def _expected(args):
    selected = cases(args.cohort)
    ids = {case.id for case in selected}
    if args.case and not set(args.case).issubset(ids):
        raise ValueError("Selected case IDs must belong to the requested cohort")
    return [Route(case.id, case.scale, side, schedule, arm)
            for case in selected if not args.case or case.id in args.case
            for side in VIEWS[case.scale] if not args.views or f"{case.scale}:{side}" in args.views
            for schedule, arm in product(dict.fromkeys(args.schedules), dict.fromkeys(args.methods))]


def _audit_events(stage):
    events = [row for row in stage.get("events", ())
              if row["kind"] == "audit" and "array_index" in row]
    if [row["array_index"] for row in events] != list(range(len(events))):
        raise ValueError("Original-physics audit indexes are not contiguous")
    if not all(row["qualified"] and row["selected_in_time"] and np.isfinite(row["phi"])
               and np.isfinite(row["train_residual"]) for row in events):
        raise ValueError("Saved candidate lacks an original-VIE qualification")
    return events


def _gate_trace(accepted):
    for row in accepted:
        if row["kind"] != "alternating" or "gamma_delta_abs" not in row:
            continue
        if len(row["gamma_delta_abs"]) != row["auxiliary_updates"]:
            raise ValueError("Original coefficient stopping trace is incomplete")
        step = next((i for i, value in enumerate(row["gamma_delta_abs"], 1)
                     if value is not None and value < row["gate_target"]), None)
        if row["first_gate_step"] != step:
            raise ValueError("Coefficient gate in the receipt disagrees with the absolute trace")
        if row["coefficient_stop_policy"] == "gate" and step is not None and (
                step != row["auxiliary_updates"] or row["exit"] != "delta_sqrt_gate"):
            raise ValueError("The gamma gate was crossed without stopping the actual route")


def _verify_routes(planned, args):
    prefix_cache = {}
    extant, missing = [], []
    stamps, records = {}, {}
    contract = read_json(args.settings)
    registered = {item.id: item for item in cases(args.cohort)}
    for route in planned:
        target = route.path(args.predictions)
        objects = [target.with_suffix(suffix) for suffix in (".json", ".npz")]
        availability = [path.is_file() for path in objects]
        if any(availability) and not all(availability):
            raise ValueError(f"Only part of a trajectory is sealed: {target}")
        for path in objects:
            stamps[str(path.relative_to(args.predictions))] = file_identity(path)
        if not all(availability):
            missing.append(route)
            continue
        record, prefix = _sealed_record(route, args.predictions)
        if route.observation not in prefix_cache:
            prefix_cache[route.observation] = read_archived_prefix(
                args.prefix_root, registered[route.observation], contract["settings"],
                development=args.cohort == "development")
        warm_record, warm = prefix_cache[route.observation]
        first = record["stages"][0]
        if (prefix is None or not all(np.array_equal(a, b) for a, b in
                                     zip(prefix, (warm["material"], warm["prediction"]), strict=True))
                or first["selected_index"] != warm_record["selected_index"]
                or record["shared_prefix_wall_seconds"] != warm_record["wall_seconds"]
                or first["stage_wall_seconds"] != warm_record["wall_seconds"]):
            raise ValueError(f"Warm prefix differs from the archived shared 1λ route: {target}")
        if args.cohort != "development":
            expected = contract["seconds_by_view"][f"{route.scale}:{route.side}"]
            same_contract = all(record["settings"][key] == value
                                for key, value in contract["settings"].items())
            if (record["device"] != "cuda" or record["settings"]["backend"] != "cudss"
                    or record["budget_seconds"] != expected or not same_contract
                    or record.get("pcie_method_revision") != "abs_gamma_v1"):
                raise ValueError(f"Formal route differs from the frozen RTX schedule: {target}")
        for stage in record["stages"][1:]:
            audits = _audit_events(stage)
            if audits:
                chosen = min(audits, key=lambda row: (row["phi"], row["array_index"]))
                if stage["selected_index"] != chosen["array_index"] or stage["selected_phi"] != chosen["phi"]:
                    raise ValueError(f"Selected material disagrees with paid original objective: {target}")
            _gate_trace(stage.get("events", ()))
        records[route] = record
        extant.append(route)
    if missing and not args.allow_missing:
        raise FileNotFoundError(f"{len(missing)} routes missing, first {missing[0]}")
    if not extant:
        raise ValueError("No complete prediction pair to seal")
    return extant, missing, records, stamps


def _seal_payload(args, stamps):
    return dict(schema="pcie_large_prediction_seal_v1",
                predictions=str(args.predictions.resolve()),
                schedule_contract=str(args.settings.resolve()),
                schedule_contract_identity=file_identity(args.settings),
                prefix_root=str(args.prefix_root.resolve()), expected_routes=len(stamps) // 2,
                frozen_contract=str(args.frozen_contract.resolve()) if args.frozen_contract else None,
                frozen_contract_identity=file_identity(args.frozen_contract) if args.frozen_contract else None,
                artifacts=stamps)


def _route_key(route):
    return (route.observation, route.scale, route.side, route.schedule, route.method)


@lru_cache(maxsize=2)
def _offline(data, observation):
    return load_offline(data, observation, FINE_SIDE)


def _terminal_updates(terminal):
    starts, ends, count = {}, {}, 0
    for event in terminal.get("events", ()):
        if event["kind"] == "alternating":
            stage = event["stage"]
            starts[stage] = count
            count += event["auxiliary_updates"]
            ends[stage] = count
    return count, starts, ends


def _step_eligible(row, limit, starts, ends):
    name = row["stage"]
    if name in ("air_reference", "frequency_handoff"):
        return True
    match = re.fullmatch(r"cie_stage_(\d+)_(?:checkpoint_(\d+)|(end))", name)
    if match is None:
        return False
    stage = int(match[1])
    return (ends[stage] if match[3] else starts[stage]+int(match[2])) <= limit


def _prefix_selection(route, record, limit, full, options, cache, *, steps=None):
    terminal = record["stages"][-1]
    accepted = [row for row in _audit_events(terminal) if row["completed_wall"] <= limit]
    if steps is not None:
        _, starts, ends = _terminal_updates(terminal)
        accepted = [row for row in accepted if _step_eligible(row, steps, starts, ends)]
    if not accepted:
        return dict(terminal_selected=False, status="no_paid_terminal_candidate", success=False,
                    heldout_qualified=False)
    winner = min(accepted, key=lambda row: (row["phi"], row["array_index"]))
    index, frequency = winner["array_index"], terminal["frequency"]
    inherited = dict(terminal_selected=True, status="selected", selected_wall=winner["completed_wall"],
                     selected_index=index, terminal_train_residual=winner["train_residual"])
    if index == terminal["selected_index"]:
        return {**{key: full.get(key) for key in METRICS}, **inherited}
    key = route, index
    if key in cache:
        return cache[key]
    truth = _offline(options.data, route.observation)
    side = terminal["side"]
    stamp = f"f{frequency:g}_"
    target = route.path(options.predictions).with_suffix(".npz")
    with np.load(target, allow_pickle=False) as trace:
        material = trace[stamp + "candidate_materials"][index].ravel()
        trained = trace[stamp + "candidate_prediction"][index]
    with np.load(options.data / "online" / f"{route.observation}.npz", allow_pickle=False) as online:
        actual = relative(trained[online[stamp + "mask"]],
                          online[stamp + "Y"][online[stamp + "mask"]])
    if not np.isclose(actual, winner["train_residual"], rtol=1e-9, atol=1e-11):
        raise ValueError(f"Common-prefix training field differs from its audit: {target}")
    metrics = score_material(material, pixel_average(truth.material, FINE_SIDE, side))
    air = not bool(np.any(material))
    success = bool(not air and metrics["rel_l2"] <= .5 and metrics["int_l2"] <= .5 and metrics["iou"] >= .7)
    band = next(item for item in truth.bands if item.electrical == frequency)
    prediction, proof = evaluate_holdout(material, side, band, options)
    if prediction is not None:
        path = route.path(options.output / "common_wall").with_name(route.method + f"_candidate_{index}")
        _atomic_npz(path.with_suffix(".npz"), prediction=prediction,
                    held_tx=band.heldout_index, held_rx=band.rx_index)
        _atomic_json(path.with_suffix(".json"), proof)
    answer = dict(**inherited, **metrics, air=air, success=success, heldout_qualified=proof["qualified"],
                  held_source_common_rx_clean=proof.get("held_source_common_rx_clean"),
                  held_source_common_rx_noisy=proof.get("held_source_common_rx_noisy"))
    cache[key] = answer
    return answer


def _pair_tables(planned, records, full, pairs, options, *, common):
    terminal_rows = []
    collect = defaultdict(list)
    scope = defaultdict(dict)
    for route in planned:
        scope[_route_key(route)[:-1]][route.method] = route
    cache = {}
    for block, arms in sorted(scope.items()):
        case_id, scale, side, schedule = block
        for method, control in pairs:
            if method not in arms or control not in arms:
                continue
            label = method + ":" + control
            a, b = arms[method], arms[control]
            full_a, full_b = full.get(a, {}), full.get(b, {})
            tracks = [(method, control, "full", None, full_a, full_b)]
            if common:
                if a in records and b in records:
                    limit = min(min(records[route]["budget_seconds"], records[route]["run_wall_seconds"])
                                for route in (a, b))
                    pa = _prefix_selection(a, records[a], limit, full_a, options, cache)
                    pb = _prefix_selection(b, records[b], limit, full_b, options, cache)
                    tracks.append((method, control, "common_wall", limit, pa, pb))
                else:
                    tracks.append((method, control, "common_wall", None, {}, {}))
            common_updates = None
            if "dbim" not in (method, control) and a in records and b in records:
                common_updates = min(_terminal_updates(records[route]["stages"][-1])[0] for route in (a,b))
                if common_updates > 0:
                    pa = _prefix_selection(a, records[a], float("inf"), full_a, options, cache, steps=common_updates)
                    pb = _prefix_selection(b, records[b], float("inf"), full_b, options, cache, steps=common_updates)
                    tracks.append((method, control, "common_terminal_updates", None, pa, pb))
            for left, right, criterion, wall, scored_a, scored_b in tracks:
                row = dict(case_id=case_id, scale=scale, side=side, schedule=schedule,
                           method=left, control=right, comparison=label, criterion=criterion,
                           common_wall_s=wall, terminal_updates=common_updates if criterion=="common_terminal_updates" else None,
                           method_selected=scored_a.get("terminal_selected"),
                           control_selected=scored_b.get("terminal_selected"),
                           method_index=scored_a.get("selected_index"),
                           control_index=scored_b.get("selected_index"))
                for metric in METRICS:
                    v, w = scored_a.get(metric), scored_b.get(metric)
                    delta = float(v) - float(w) if v is not None and w is not None else None
                    row.update({f"method_{metric}": v, f"control_{metric}": w, f"delta_{metric}": delta})
                    collect[scale, side, schedule, label, criterion, metric].append(delta)
                terminal_rows.append(row)
        for space in ("hard","soft"):
            labels=(f"r2_{space}_anchor",f"{space}_anchor",f"r2_{space}_native",f"{space}_native")
            if not all(label in arms for label in labels):
                continue
            routes=[arms[label] for label in labels]
            scores=[full.get(route,{}) for route in routes]
            interactions=[("full",None,scores)]
            if common and all(route in records for route in routes):
                wall=min(min(records[route]["budget_seconds"],records[route]["run_wall_seconds"])
                         for route in routes)
                comparable=[_prefix_selection(route,records[route],wall,score,options,cache)
                            for route,score in zip(routes,scores)]
                interactions.append(("common_wall_four",wall,comparable))
            name=f"r2_{space}_anchor_interaction"
            for criterion,wall,values in interactions:
                row=dict(case_id=case_id,scale=scale,side=side,schedule=schedule,comparison=name,
                         criterion=criterion,common_wall_s=wall)
                for metric in ("rel_l2","int_l2","iou","success","held_source_common_rx_clean"):
                    a,b,c,d=(v.get(metric) for v in values)
                    interaction=(float(a)-float(b))-(float(c)-float(d)) if None not in (a,b,c,d) else None
                    row["delta_"+metric]=interaction
                    collect[scale,side,schedule,name,criterion,metric].append(interaction)
                terminal_rows.append(row)
    summary = []
    rng = np.random.default_rng(20261202)
    for (scale, side, schedule, label, mode, metric), values in sorted(collect.items()):
        present = np.asarray([value for value in values if value is not None])
        interval = [None, None]
        if len(present) > 1:
            draws = rng.integers(len(present), size=(10000, len(present)))
            interval = np.quantile(present[draws].mean(axis=1), [.025, .975]).tolist()
        signed = -present if metric in {"iou", "success", "heldout_qualified"} else present
        summary.append(dict(scale=scale, side=side, schedule=schedule, comparison=label, criterion=mode,
                            metric=metric, expected_objects=len(values), paired_objects=len(present),
                            mean_delta=float(np.mean(present)) if len(present) else None,
                            median_delta=float(np.median(present)) if len(present) else None,
                            CI95_low=interval[0], CI95_high=interval[1],
                            better_objects=int(np.sum(signed < -1e-12)),
                            tie_objects=int(np.sum(np.abs(signed) <= 1e-12)),
                            worse_objects=int(np.sum(signed > 1e-12))))
    return terminal_rows, summary


def _operation_rows(route, record):
    base = dict(case_id=route.observation, terminal_scale=route.scale, reconstruction_side=route.side,
                method=route.method, schedule=route.schedule)
    for stage in record["stages"]:
        frequency = stage["frequency"]
        for operation, count in (stage.get("counts") or {}).items():
            yield dict(base, frequency=frequency, scope="band", operation=operation, value=count)
        for position, row in enumerate(stage.get("events", ())):
            ledger = row.get("solve", {}).get("ledger") or row.get("solve", {})
            counts = ledger.get("counts", {})
            for operation, count in counts.items():
                yield dict(base, frequency=frequency, scope=row["kind"], index=position,
                           operation=operation, value=count)
            for operation, count in row.get("setup", {}).get("counts", {}).items():
                yield dict(base, frequency=frequency, scope="candidate_setup", index=position,
                           operation=operation, value=count)
            if row["kind"] == "pcie_metric_refresh":
                for item in row["rows"]:
                    yield dict(base, frequency=frequency, scope="current_metric",
                               index=item.get("step"), operation=item["reason"],
                               value=item.get("wall_s"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("seal", "score"))
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--seal", type=Path)
    p.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    p.add_argument("--frozen-contract", type=Path)
    p.add_argument("--prefix-root", type=Path, default=DEFAULT_PREFIX)
    p.add_argument("--cohort", choices=("development", "main", "fresh", "exposed"), required=True)
    p.add_argument("--case", nargs="+")
    p.add_argument("--views", nargs="+", choices=("6:96", "6:128", "8:128"))
    p.add_argument("--schedules", nargs="+", choices=("dense", "sparse"), default=("dense", "sparse"))
    p.add_argument("--methods", nargs="+", choices=ARMS, default=MAIN_ARMS)
    p.add_argument("--pair", action="append", help="METHOD:CONTROL, repeatable")
    p.add_argument("--common-wall", action="store_true")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--stage-holdout", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--maxiter", type=int, default=320)
    p.add_argument("--restart", type=int, default=48)
    args = p.parse_args()
    development = args.cohort == "development"
    if not development and (args.seal is None or args.frozen_contract is None):
        p.error("Formal scoring requires explicit frozen contract and prediction seal")
    if args.frozen_contract is not None and not args.frozen_contract.is_file():
        p.error("Frozen protocol file does not exist")
    if min(args.workers, args.maxiter, args.restart) < 1:
        p.error("Workers and solve sizes must be positive")
    if args.mode == "score" and (args.out is None or args.out.resolve() == args.predictions.resolve()
                                 or args.predictions.resolve() in args.out.resolve().parents):
        p.error("Specify a scoring directory outside the prediction tree")
    planned = _expected(args)
    if not planned:
        p.error("No routes match the requested scope")
    extant, missing, records, stamps = _verify_routes(planned, args)
    payload = _seal_payload(args, stamps)
    if args.mode == "seal":
        if args.seal is None or args.seal.is_file():
            p.error("Specify a new --seal path")
        _atomic_json(args.seal, payload)
        return
    if args.seal is not None and read_json(args.seal) != payload:
        p.error("The prediction files or frozen experiment changed after sealing")
    pairs = tuple(tuple(pair.split(":")) for pair in args.pair) if args.pair else PAIRS
    if any(len(pair) != 2 or pair[0] == pair[1] for pair in pairs):
        p.error("Pairs use METHOD:CONTROL syntax and distinct arms")
    args.out.mkdir(parents=True, exist_ok=True)
    options = ScoreOptions(args.data, args.predictions, args.out, "cpu", "scipy",
                           args.stage_holdout, args.maxiter, args.restart)
    started = perf_counter()
    scores, stages, full = [], [], {}
    routes = {_route_key(route): route for route in extant}
    for row, stage_rows in score_sealed(extant, options, args.workers):
        key = tuple(row[name] for name in ("case_id", "scale", "side", "schedule", "method"))
        route = routes[key]
        spot = records[route]
        row.update(selected_index=spot["stages"][-1].get("selected_index"),
                   auxiliary_dtype=spot["settings"].get("pcie_aux_dtype", "inherited"),
                   coefficient_stop_policy=spot.get("coefficient_stop_policy"),
                   method_revision=spot.get("pcie_method_revision"))
        scores.append(row)
        full[route] = row
        for stage in stage_rows:
            values = {name: value for name, value in stage.items() if name not in ("holdout", "counts")}
            proof = stage.get("holdout", {})
            stages.append(dict(case_id=route.observation, scale=route.scale, method=route.method,
                               schedule=route.schedule, reconstruction_side=route.side, **values,
                               heldout_qualified=proof.get("qualified"),
                               holdout_clean=proof.get("held_source_common_rx_clean"),
                               holdout_noisy=proof.get("held_source_common_rx_noisy")))
        print(route.observation, route.side, route.schedule, route.method, row["terminal_status"], flush=True)
    for route in missing:
        scores.append(dict(case_id=route.observation, scale=route.scale, side=route.side,
                           schedule=route.schedule, method=route.method, terminal_status="missing_trajectory",
                           terminal_selected=False, success=False, heldout_qualified=False))
    pair_rows, summary = _pair_tables(planned, records, full, pairs, options, common=args.common_wall)
    write_csv(args.out / "metrics.csv", scores)
    write_csv(args.out / "frequency_metrics.csv", stages)
    write_csv(args.out / "paired_observations.csv", pair_rows)
    write_csv(args.out / "paired_summary.csv", summary)
    write_csv(args.out / "online_operations.csv", [row for route, rec in records.items()
                                                  for row in _operation_rows(route, rec)])
    _atomic_json(args.out / "SCORE_SUMMARY.json",
                 dict(cohort=args.cohort, planned=len(planned), scored=len(extant), missing=len(missing),
                      selected=sum(row["terminal_selected"] for row in scores),
                      successful=sum(row["success"] for row in scores),
                      heldout_qualified=sum(row["heldout_qualified"] for row in scores),
                      original_tolerance=RTOL_FINE, elapsed_seconds=perf_counter() - started,
                      paired_bootstrap_seed=20261202, paired_bootstrap_draws=10000, metrics=FORMULA,
                      common_wall=args.common_wall, stage_holdout=args.stage_holdout))


if __name__ == "__main__":
    main()
