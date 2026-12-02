"""After freezing predictions, replay P-CIE one-band comparisons in complex128."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import linalg

from pcie_data import list_cases, load_case


STATE_RTOL = 5e-8
PORT_REPLAY_RTOL = 5e-7
DEFAULT_PAIRS = ("r2_hard:hard", "r2_soft:soft")
DEV_PREFIX = "va1_dev_"
METRICS = ("rel_l2", "int_l2", "bg_l2", "iou", "high_quality", "air_failure",
           "train_res", "held_source_rel", "held_receiver_rel", "held_independent_ports_rel",
           "held_source_rms", "held_receiver_rms", "held_independent_ports_rms", "selected_wall_s")


def write_json(path, value):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def table(path, rows):
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        if names:
            writer = csv.DictWriter(f, names)
            writer.writeheader()
            writer.writerows(rows)


def _stamp(path):
    if not path.is_file():
        return None
    state = path.stat()
    return [state.st_size, state.st_mtime_ns]


def _prepare_seal(run, observations, arms, contract):
    if contract is not None and not contract.is_file():
        raise FileNotFoundError(contract)
    if any(not key.startswith(DEV_PREFIX) for key in observations) and contract is None:
        raise ValueError("Official scoring requires the frozen protocol file")
    files = {}
    for observation in observations:
        for arm in arms:
            target = run / observation / arm
            result = target.with_suffix(".json")
            arrays = target.with_suffix(".npz")
            failure = target.with_suffix(".error.json")
            available = [p for p in (result, arrays, failure) if p.is_file()]
            if (result in available) != (arrays in available):
                raise ValueError(f"Unsealed partial trajectory {target}")
            for path in (result, arrays, failure):
                files[str(path.relative_to(run))] = _stamp(path)
    return dict(schema="pcie_single_prediction_seal_v1", run=str(run), observations=observations, arms=arms,
                contract=None if contract is None else str(contract),
                contract_stamp=None if contract is None else _stamp(contract), files=files)


def _candidate_selection(trajectory, wall=None, updates=None):
    candidates = []
    for row in trajectory.receipt["audits"]:
        if not row["qualified"] or not row["within_wall_budget"]:
            continue
        paid_wall = trajectory.startup + row["elapsed_wall_s"]
        if wall is not None and paid_wall > wall:
            continue
        if updates is not None and row["step"] > updates:
            continue
        candidates.append(row)
    return min(candidates, key=lambda row: (row["phi"], row["candidate_index"]), default=None)


@dataclass
class Trajectory:
    arm: str
    receipt: dict
    path: Path

    @property
    def startup(self):
        return self.receipt["observation_load_s"]

    @property
    def wall(self):
        requested = self.receipt.get("requested_wall_s")
        actual = self.receipt["end_to_end_wall_s"]
        return min(actual, requested) if requested is not None else actual

    @property
    def updates(self):
        return self.receipt["updates"]

    @property
    def route(self):
        return self.receipt.get("coefficient_stop_policy", self.receipt.get("stop_policy", "native_baseline"))

    def array_values(self):
        with np.load(self.path, allow_pickle=False) as arrays:
            return {key: arrays[key] for key in ("candidate_chi", "candidate_training_prediction",
                                                 "candidate_step", "candidate_wall_s", "candidate_qualified",
                                                 "candidate_within_wall_budget")}

    def verify(self, case, arrays):
        rows = self.receipt["audits"]
        idx = np.arange(len(rows))
        if (self.receipt["observation_id"] != case.id or self.receipt["arm"] != self.arm
                or self.receipt["operator_side"] != case.side
                or arrays["candidate_chi"].shape != (len(rows), case.n)
                or arrays["candidate_training_prediction"].shape != (len(rows), case.nr, case.ns)):
            raise ValueError(f"Prediction identity or shape mismatch: {self.path}")
        if not np.array_equal(idx, [row["candidate_index"] for row in rows]):
            raise ValueError(f"Candidate order mismatch: {self.path}")
        for key, field in (("candidate_step", "step"), ("candidate_wall_s", "elapsed_wall_s"),
                           ("candidate_qualified", "qualified"),
                           ("candidate_within_wall_budget", "within_wall_budget")):
            if not np.array_equal(arrays[key], [row[field] for row in rows]):
                raise ValueError(f"Candidate ledger mismatch: {self.path} {field}")
        if self.route in {"fixed", "gate", "native"}:
            stage_rows = self.receipt.get("stages", ())
            for stage in stage_rows:
                first_gate = stage.get("first_gate_step")
                gate_stop = stage.get("stop") == "delta_sqrt_gate"
                if gate_stop and (self.route == "fixed" or first_gate != stage["last_step"]):
                    raise ValueError(f"Gate receipt does not record a stopped stage: {self.path}")
                if self.route != "fixed" and first_gate is not None and not gate_stop:
                    raise ValueError(f"Gate route crossed without stopping: {self.path}")
        winner = _candidate_selection(self)
        best = None if winner is None else winner["candidate_index"]
        if self.receipt["best_index"] != best:
            raise ValueError(f"Online winner conflicts with paid original-physics rule: {self.path}")


def _relative_error(prediction, reference, mask):
    diff = prediction[mask] - reference[mask]
    scale = np.linalg.norm(reference[mask])
    if len(diff) == 0 or scale <= 0.:
        raise ValueError("Field score requires observed channels with a positive norm")
    return float(np.linalg.norm(diff) / scale), float(np.sqrt(np.vdot(diff, diff).real / len(diff)))


def _join_fields(case, holdouts):
    columns = []
    index = {}
    splits = {"training": case, **holdouts}
    for name, item in splits.items():
        joined = []
        for B in item.B.T:
            col = next((i for i, original in enumerate(columns) if np.array_equal(B, original)), None)
            if col is None:
                col = len(columns)
                columns.append(B)
            joined.append(col)
        index[name] = joined
    return np.asfortranarray(np.column_stack(columns), dtype=np.complex128), index, splits


def _physical(case, contrast, B):
    """Directly solve the original finite-grid equation on exact material support."""
    active = np.flatnonzero(contrast)
    current = np.zeros(B.shape, dtype=np.complex128)
    rhs = contrast[:, None] * B
    if len(active):
        row, col = np.divmod(active, case.side)
        green = case.G.kernel
        L = np.empty((len(active), len(active)), dtype=np.complex128, order="F")
        for start in range(0, len(active), 128):
            stop = min(start + 128, len(active))
            r = (row[start:stop, None] - row) % green.shape[0]
            c = (col[start:stop, None] - col) % green.shape[1]
            L[start:stop] = -contrast[active[start:stop], None] * green[r, c]
        L.flat[::L.shape[0] + 1] += 1.
        lu, pivot = linalg.lu_factor(L, overwrite_a=True, check_finite=False)
        current[active] = linalg.lu_solve((lu, pivot), rhs[active], check_finite=False)
    state_error = current - contrast[:, None] * case.G.apply(current) - rhs
    absolute = np.linalg.norm(state_error, axis=0)
    rhs_norm = np.linalg.norm(rhs, axis=0)
    relative = absolute / np.where(rhs_norm > 0., rhs_norm, 1.)
    qualified = np.isfinite(relative).all() and np.max(relative) <= STATE_RTOL
    return current, absolute, relative, bool(qualified), len(active)


def _prior(case, material):
    image = material.reshape(case.shape)
    displacements = np.concatenate((np.diff(image, axis=0).reshape(-1),
                                    np.diff(image, axis=1).reshape(-1))) / 19.5
    return float(1e-4 * np.mean(displacements ** 2)
                 + 1e-4 * np.mean(np.sqrt(displacements ** 2 + .01 ** 2) - .01))


def _material(case, contrast, truth):
    from data.pcie_data_truth import as_reference_grid

    air = bool(np.max(abs(contrast - case.lower)) <= 1e-12)
    if truth.reference_material is None:
        return {"air_failure": air}
    target = truth.reference_material
    image = as_reference_grid(contrast.reshape(case.shape), target.shape[0])
    difference = image - target
    peak = float(target.max())
    historical_host = case.queue in {"r13", "r14"}
    interior = target > (case.lower + .5 if historical_host else .1 * peak)
    threshold = 1. if historical_host else .5 * peak
    inside = difference[interior]
    strength = np.linalg.norm(target)
    norm_inside = np.linalg.norm(target[interior])
    rel_l2 = float(np.linalg.norm(difference) / strength)
    int_l2 = float(np.linalg.norm(inside) / norm_inside) if norm_inside > 0 else None
    bg_l2 = float(np.linalg.norm(difference[~interior]) / strength)
    pic, gt = image > threshold, target > threshold
    intersection, union = (pic & gt).sum(), (pic | gt).sum()
    iou = float(intersection / union) if union else 1.
    high_quality = bool(not air and int_l2 is not None and rel_l2 <= .5 and int_l2 <= .5 and iou >= .7)
    return dict(rel_l2=rel_l2, int_l2=int_l2, bg_l2=bg_l2, iou=iou, air_failure=air,
                high_quality=high_quality,
                nrmse=float(np.sqrt(np.mean(difference**2)) / max(peak - case.lower, 1e-12)),
                score_grid_side=target.shape[0])


def _replay(case, field_contract, truth, contrast, saved_prediction, row):
    start, cpu = perf_counter(), process_time()
    B, indices, splits = field_contract
    contrast = np.asarray(contrast, dtype=np.float64)
    box_ok = (contrast.shape == (case.n,) and np.isfinite(contrast).all()
              and np.all(contrast >= case.lower) and np.all(contrast <= case.upper))
    if not box_ok:
        return {"replay_status": "material_outside_box"}, {}
    J, absolute, relative, qualified, active = _physical(case, contrast, B)
    if not qualified:
        return {"replay_status": "original_state_unqualified", "support_cells": active}, {}
    proof = dict(replay_status="verified", offline_state_max=float(np.max(relative)),
                 offline_LU=int(active > 0), offline_LU_RHS=len(B.T) if active else 0,
                 offline_state_RHS=len(B.T), support_cells=active)
    arrays = dict(material=contrast.reshape(case.shape))
    scores = _material(case, contrast, truth)
    for name, split in splits.items():
        cols = indices[name]
        prediction = np.where(split.M, split.S @ J[:, cols], 0.)
        relative_field, rms = _relative_error(prediction, split.Y, split.M)
        prefix = "train" if name == "training" else "held_" + name
        scores[prefix + "_rel"] = relative_field
        scores[prefix + "_rms"] = rms
        scores[prefix + "_channels"] = int(split.M.sum())
        arrays.update({name + "_prediction": prediction, name + "_mask": split.M,
                       name + "_source_ids": split.source_ids, name + "_receiver_ids": split.receiver_ids,
                       name + "_absolute_state_residual": absolute[cols],
                       name + "_relative_state_residual": relative[cols]})
        if name == "training":
            denominator = max(float(np.linalg.norm(case.Y[case.M])), 1e-300)
            field_gap = float(np.linalg.norm((prediction - saved_prediction)[case.M]) / denominator)
            residual_gap = abs(relative_field - row["train_res"])
            objective = .5 * relative_field**2 + _prior(case, contrast)
            objective_gap = abs(objective - row["phi"])
            proof.update(training_prediction_gap=field_gap, training_residual_gap=residual_gap,
                         original_phi_replayed=objective, original_phi_gap=objective_gap)
            if max(field_gap, residual_gap, objective_gap) > PORT_REPLAY_RTOL:
                proof["replay_status"] = "training_replay_mismatch"
    proof.update(offline_wall_s=perf_counter()-start, offline_CPU_s=process_time()-cpu)
    return {**scores, **proof}, arrays


def _comparisons(arms, pairs, groups):
    for label, scope in (*pairs, *groups):
        if len(scope) < 2 or not set(scope).issubset(arms):
            raise ValueError(f"Comparison {label} expects at least two requested arms")
        yield label, scope


def _score_observation(job):
    from data.pcie_data_truth import load_score_case

    run, out, case_id, arms, pairs, groups, curve_scores = job
    case = load_case(case_id)
    cohort = case.metadata.get("group") or case.queue
    base = dict(observation_id=case_id, object_id=case.object_id, queue=case.queue, cohort=cohort)
    runs = {}
    costs = []
    curves = []
    for arm in arms:
        origin = run / case_id / arm
        path = origin.with_suffix(".json")
        if not path.is_file():
            failure = origin.with_suffix(".error.json")
            costs.append(dict(base, arm=arm, status="failed" if failure.is_file() else "missing",
                              failure=read_json(failure).get("failure") if failure.is_file() else None))
            continue
        receipt = read_json(path)
        runs[arm] = Trajectory(arm, receipt, origin.with_suffix(".npz"))
        stages = receipt.get("stages") or []
        status = [s.get("stop") for s in stages]
        gate_steps = [s.get("first_gate_step") for s in stages]
        gate_targets = [s.get("gate") for s in stages]
        costs.append(dict(base, arm=arm, status="paid", route=runs[arm].route,
                          updates=receipt["updates"], planned_updates=receipt.get("planned_updates"),
                          stop_reason=receipt.get("stop_reason"), wall_s=runs[arm].wall,
                          actual_wall_s=receipt["end_to_end_wall_s"], CPU_s=receipt.get("CPU_s"),
                          device=receipt.get("device"), lu=receipt.get("LU"), fft_2d=receipt.get("FFT_2D"),
                          gate_hits=status.count("delta_sqrt_gate"),
                          earliest_crossing_updates=json.dumps(gate_steps),
                          stage_gate_targets=json.dumps(gate_targets),
                          reached_stage_count=len(stages), counts=json.dumps(receipt.get("counts", {}))))
    if not runs:
        empty = [dict(base, arm=arm, comparison="all", criterion="full_paid", status="missing_trajectory")
                 for arm in arms]
        for label, scope in _comparisons(arms, pairs, groups):
            empty.extend(dict(base, arm=arm, comparison=label, criterion=criterion,
                              status="missing_comparator")
                         for arm in scope for criterion in ("common_wall", "common_updates"))
        return empty, costs, curves

    truth = load_score_case(case_id)
    field_contract = _join_fields(case, truth.holdouts)
    choices = [("all", "full_paid", arms, None, None, True)]
    for label, scope in _comparisons(arms, pairs, groups):
        complete = all(arm in runs for arm in scope)
        same_device = complete and len({runs[arm].receipt["device"] for arm in scope}) == 1
        wall = min(runs[arm].wall for arm in scope) if complete else None
        steps = min(runs[arm].updates for arm in scope) if complete else None
        if complete and not same_device:
            raise ValueError(f"Mixed devices for comparison {label}/{case_id}")
        choices.extend(((label, "common_wall", scope, wall, None, complete),
                        (label, "common_updates", scope, None, steps, complete)))
    scores = []
    for arm in arms:
        trace = runs.get(arm)
        arrays = trace.array_values() if trace is not None else None
        if trace is not None:
            trace.verify(case, arrays)
        cache = {}
        for label, criterion, scope, wall, updates, complete in choices:
            if arm not in scope:
                continue
            row = dict(base, arm=arm, comparison=label, criterion=criterion,
                       prefix_wall_s=wall, prefix_updates=updates, route=trace.route if trace else None)
            if trace is None or not complete:
                status = "missing_trajectory" if criterion == "full_paid" else "missing_comparator"
                scores.append(dict(row, status=status))
                continue
            chosen = _candidate_selection(trace, wall=wall, updates=updates)
            if chosen is None:
                scores.append(dict(row, status="no_paid_candidate"))
                continue
            index = chosen["candidate_index"]
            material = arrays["candidate_chi"][index]
            if index not in cache:
                proof, fields = _replay(case, field_contract, truth, material,
                                        arrays["candidate_training_prediction"][index], chosen)
                if fields:
                    destination = out / "replayed" / case_id / arm
                    destination.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(destination / f"candidate_{index:04}.npz", **fields)
                cache[index] = proof
            proof = cache[index]
            scores.append(dict(row, status=proof["replay_status"], candidate_index=index,
                               selected_step=chosen["step"], selected_stage=chosen["stage"],
                               exact_paid_audit_at_update_cutoff=None if updates is None else chosen["step"] == updates,
                               selected_wall_s=trace.startup + chosen["elapsed_wall_s"],
                               selected_CPU_s=chosen.get("elapsed_CPU_s"), phi=chosen["phi"],
                               train_res=chosen["train_res"], **proof))
        if trace is not None:
            for entry in trace.receipt["audits"]:
                index = entry["candidate_index"]
                metrics = (_material(case, arrays["candidate_chi"][index], truth)
                           if curve_scores and entry["incumbent"] else {})
                curves.append(dict(base, arm=arm, route=trace.route, candidate_index=index,
                                   update=entry["step"], wall_s=trace.startup + entry["elapsed_wall_s"],
                                   phi=entry["phi"], train_res=entry["train_res"],
                                   qualified=entry["qualified"], incumbent=entry["incumbent"],
                                   within_wall_budget=entry["within_wall_budget"], **metrics))
    return scores, costs, curves


def _paired(rows, pairs, seed=20261202):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    paired = []
    indices = {(row["observation_id"], row["comparison"], row["criterion"], row["arm"]): row
               for row in rows}
    pair_labels = {label for label, _ in pairs}
    for label, (method, control) in pairs:
        for row in rows:
            if row["arm"] != method:
                continue
            comp = row["comparison"]
            if comp in pair_labels and comp != label:
                continue
            key = (row["observation_id"], comp, row["criterion"], control)
            other = indices.get(key)
            if other is None:
                continue
            for metric in METRICS:
                a, b = row.get(metric), other.get(metric)
                usable = row["status"] == other["status"] == "verified" and a is not None and b is not None
                delta = float(a) - float(b) if usable else None
                detail = dict(comparison=label, scope=comp, criterion=row["criterion"], queue=row["queue"],
                              cohort=row["cohort"], object_id=row["object_id"], observation_id=row["observation_id"],
                              method=method, control=control, metric=metric, delta=delta,
                              method_status=row["status"], control_status=other["status"])
                paired.append(detail)
                groups[label, comp, row["criterion"], row["queue"], metric].append(detail)
                if row["cohort"] != row["queue"]:
                    groups[label, comp, row["criterion"], row["cohort"], metric].append(detail)
    summary = []
    objects = []
    for (label, comp, criterion, queue, metric), subset in sorted(groups.items()):
        by_object = defaultdict(list)
        expected = {row["object_id"] for row in subset}
        for row in subset:
            if row["delta"] is not None:
                by_object[row["object_id"]].append(row["delta"])
        base = dict(comparison=label, scope=comp, criterion=criterion, queue=queue, metric=metric)
        observation_count = sum(len(v) for v in by_object.values())
        for object_id, values in sorted(by_object.items()):
            objects.append(dict(base, object_id=object_id, observations=len(values), mean_delta=float(np.mean(values))))
        values = np.asarray([np.mean(v) for _, v in sorted(by_object.items())])
        interval = [None, None]
        if len(values) >= 2:
            draws = rng.integers(len(values), size=(10000, len(values)))
            interval = np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()
        signed = -values if metric in {"iou", "high_quality"} else values
        summary.append(dict(base, method=subset[0]["method"], control=subset[0]["control"],
                            observations=observation_count, expected_observations=len(subset),
                            objects=len(values), expected_objects=len(expected),
                            mean_delta=float(np.mean(values)) if len(values) else None,
                            median_delta=float(np.median(values)) if len(values) else None,
                            better_objects=int(np.sum(signed < -1e-12)),
                            equal_objects=int(np.sum(np.abs(signed) <= 1e-12)),
                            worse_objects=int(np.sum(signed > 1e-12)),
                            CI95_low=interval[0], CI95_high=interval[1]))
    return paired, objects, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "score"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--frozen-contract", type=Path)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--queue", nargs="+")
    scope.add_argument("--ids", nargs="+")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--pair", action="append", default=[])
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--material-curves", action="store_true")
    args = parser.parse_args()
    observations = args.ids or [row["case_id"] for q in args.queue for row in list_cases(q)]
    observations = list(dict.fromkeys(observations))
    arms = list(dict.fromkeys(args.arms))
    run = args.run.resolve()
    contract = args.frozen_contract.resolve() if args.frozen_contract else None
    if args.mode == "seal":
        if args.seal is None:
            parser.error("seal requires --seal PATH")
        args.seal.parent.mkdir(parents=True, exist_ok=True)
        if args.seal.is_file():
            parser.error("provide a new path to avoid replacing an existing seal")
        write_json(args.seal, _prepare_seal(run, observations, arms, contract))
        return
    if args.out is None:
        parser.error("score requires --out PATH")
    if args.seal is not None:
        record = read_json(args.seal)
        frozen = Path(record["contract"]) if record["contract"] is not None else None
        if record != _prepare_seal(run, observations, arms, frozen):
            parser.error("trajectory run is stale or differs from the frozen prediction seal")
    elif any(not key.startswith(DEV_PREFIX) for key in observations):
        parser.error("official scoring requires a verified --seal")

    pairs = [(p, p.split(":")) for p in (args.pair or
             [p for p in DEFAULT_PAIRS if set(p.split(":")).issubset(arms)])]
    groups = [(g.split("=", 1)[0], g.split("=", 1)[1].split(",")) for g in args.group]
    if len(arms) > 1 and not groups:
        groups = [("all_arms", arms)]
    if any(len(scope) != 2 for _, scope in pairs):
        parser.error("pair syntax is METHOD:CONTROL")
    for _ in _comparisons(arms, pairs, groups):
        pass
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(run, args.out, case_id, arms, pairs, groups, args.material_curves) for case_id in observations]
    if args.workers == 1:
        result = [_score_observation(job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            result = list(pool.map(_score_observation, jobs))
    scores = [row for unit, _, _ in result for row in unit]
    costs = [row for _, unit, _ in result for row in unit]
    curves = [row for _, _, unit in result for row in unit]
    paired, objects, summary = _paired(scores, pairs)
    for name, rows in (("selected_metrics", scores), ("online_costs", costs), ("candidate_curves", curves),
                       ("paired_observations", paired), ("paired_objects", objects), ("paired_summary", summary)):
        table(args.out / (name + ".csv"), rows)
    write_json(args.out / "summary.json", dict(observations=len(observations), arms=arms,
               verified=sum(row["status"] == "verified" for row in scores), evaluated=len(scores),
               run=str(run), seal=str(args.seal) if args.seal else None,
               historical_material_scoring_grid=24, online_costs_and_offline_replay_separate=True,
               paired_bootstrap_seed=20261202, paired_bootstrap_draws=10000))
    print(f"Replayed {len(scores)} paid comparison slots across {len(observations)} observations.")


if __name__ == "__main__":
    main()
