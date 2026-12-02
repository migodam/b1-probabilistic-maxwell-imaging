"""Seal predictions, then independently score Route B with the original lossless VIE."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import sys
from time import perf_counter, process_time

import numpy as np
from scipy import linalg

from routeb_data import (
    HERE, PART2, ROUTE_A, TRAINING_QUEUES, _dataset, _on_grid, _pcie_data,
    _read_json, _training_manifest, load_production_training, load_score_references,
)


_pcie_data()
BASELINE = _dataset("routeb_parent_scoring", ROUTE_A / "pcie_score.py")
PRIMARY_PAIRS = (("pde_hard", "fourier_hard"), ("pde_soft", "fourier_soft"))
STATE_RTOL = BASELINE.STATE_RTOL
PORT_RTOL = BASELINE.PORT_REPLAY_RTOL


@dataclass(frozen=True)
class View:
    queue: str
    case_id: str
    side: int | None = None
    schedule: str | None = None
    job: str | None = None

    @property
    def key(self):
        return self.case_id if self.side is None else f"{self.case_id}/{self.side}sq/{self.schedule}"

    def origin(self, root, arm):
        directory = root if self.job is None else root / self.job
        return directory / self.key / arm


def _dispatch_views(plan):
    views = []
    for job in plan["jobs"]:
        planned = {PurePosixPath(name) for name in job["expected_outputs"]}
        if not all(len(path.parts) == 4 and path.suffix in {".json", ".npz"}
                   and path.with_suffix(".npz" if path.suffix == ".json" else ".json") in planned
                   for path in planned):
            raise ValueError(f"Unexpected Part 2 scored output paths in {job['label']}")
        members = {path.parent for path in planned}
        for view in sorted(members):
            case, side, schedule = view.parts
            views.append(View("part2", case, int(side.removesuffix("sq")), schedule, job["label"]))
    return views


def _views(queues, ids, plan, jobs=None):
    if plan is not None:
        config = _read_json(plan)
        views = (_dispatch_views(config) if config.get("schema") == "route_b_gpu_v1"
                 else [View(**row) for row in config["views"]])
        if jobs:
            if not set(jobs) <= {view.job for view in views}:
                raise ValueError("Requested returned job is outside the dispatch plan")
            views = [view for view in views if view.job in jobs]
    else:
        views = []
        for queue in queues or TRAINING_QUEUES:
            for item in _training_manifest(queue)["rows"]:
                case_id = item["case_id"]
                if ids and case_id not in ids:
                    continue
                if queue == "part2":
                    views.extend(View(queue, case_id, side, schedule)
                                 for side in item["coarse_sides"] for schedule in item["schedules"])
                else:
                    views.append(View(queue, case_id))
    if not views or len({v.key for v in views}) != len(views):
        raise ValueError("The scoring plan must contain unique registered observation views")
    if ids and set(ids) != {v.case_id for v in views}:
        raise ValueError("At least one requested observation is outside the scoring cohorts")
    for view in views:
        rows = _training_manifest(view.queue)["rows"]
        row = next((item for item in rows if item["case_id"] == view.case_id), None)
        if row is None:
            raise ValueError(f"Unknown observation in scoring plan: {view}")
        if view.queue == "part2":
            if view.side not in row["coarse_sides"] or view.schedule not in row["schedules"]:
                raise ValueError(f"Unknown Part 2 scoring view: {view}")
        elif view.side is not None or view.schedule is not None:
            raise ValueError(f"Single-band view already fixed by observation ID: {view}")
    return views


def _prepare_seal(run, contract, views, arms, pairs, comparisons, *, allow_missing):
    if not contract.is_file():
        raise FileNotFoundError(contract)
    files, counts = {}, Counter()
    jobs = {view.job for view in views if view.job is not None}
    if jobs:
        plan = _read_json(contract)
        if plan.get("schema") != "route_b_gpu_v1" or allow_missing:
            raise ValueError("Dispatched views require the complete frozen GPU contract")
        expected_jobs = {job["label"]: job for job in plan["jobs"]}
        if not jobs <= set(expected_jobs):
            raise ValueError("The scored jobs differ from the frozen GPU contract")
        for label in sorted(jobs):
            job = expected_jobs[label]
            completed = run / label / "EXECUTION_COMPLETE.json"
            done = _read_json(completed)
            if (done["returncode"] != 0 or done["revision"] != plan["revision"]
                    or done["job"]["expected_outputs"] != job["expected_outputs"]
                    or done["job"]["argv"] != job["argv"] or done["job"]["label"] != label):
                raise ValueError(f"Missing matching completion receipt for {label}")
            expected = {f"{view.key}/{arm}{suffix}" for view in views if view.job == label
                        for arm in arms for suffix in (".json", ".npz")}
            if expected != set(job["expected_outputs"]):
                raise ValueError(f"Scoring scope differs from the complete frozen matrix for {label}")
            files[completed.relative_to(run).as_posix()] = BASELINE._stamp(completed)
    for view in views:
        for arm in arms:
            origin = view.origin(run, arm)
            receipt = origin.with_suffix(".json")
            arrays = origin.with_suffix(".npz")
            failure = origin.with_suffix(".error.json")
            if receipt.is_file() != arrays.is_file():
                raise ValueError(f"Partial trajectory cannot be sealed: {origin}")
            if receipt.is_file() and failure.is_file():
                counts["recovered_after_error"] += 1
            status = "trajectory" if arrays.is_file() else "failed" if failure.is_file() else "missing"
            counts[status] += 1
            for path in (receipt, arrays, failure):
                files[path.relative_to(run).as_posix()] = BASELINE._stamp(path)
    if not counts["trajectory"]:
        raise ValueError("No prediction trajectories are available to seal")
    if counts["missing"] and not allow_missing:
        raise ValueError(f"{counts['missing']} planned trajectories are absent. Check the actual scope.")
    return dict(schema="routeb_candidate_seal_v1", run=str(run), contract=str(contract),
                contract_stamp=BASELINE._stamp(contract), allow_missing=allow_missing,
                views=[{key: value for key, value in v.__dict__.items() if key != "job" or value is not None}
                       for v in views], arms=arms,
                pairs=[dict(label=label, scope=list(scope)) for label, scope in pairs],
                comparisons=[dict(label=label, scope=list(scope)) for label, scope in comparisons],
                counts=dict(counts), files=files)


def _material(case, contrast, reference):
    """Route A thresholds and full-domain, interior and background normalizations."""
    air = bool(np.max(np.abs(contrast - case.lower)) <= 1e-12)
    if reference is None:
        return {"air_failure": air}
    target = np.asarray(reference, dtype=np.float64)
    image = _on_grid(contrast, case.side, target.shape[0])
    difference = image - target
    peak = float(target.max())
    history = case.queue in {"r13", "r14"}
    interior = target > (case.lower + .5 if history else .1 * peak)
    threshold = 1. if history else .5 * peak
    denominator = np.linalg.norm(target)
    inside_denominator = np.linalg.norm(target[interior])
    rel_l2 = float(np.linalg.norm(difference) / denominator)
    int_l2 = float(np.linalg.norm(difference[interior]) / inside_denominator) if inside_denominator else None
    bg_l2 = float(np.linalg.norm(difference[~interior]) / denominator)
    predicted, labelled = image > threshold, target > threshold
    union = np.count_nonzero(predicted | labelled)
    iou = float(np.count_nonzero(predicted & labelled) / union) if union else 1.
    return dict(rel_l2=rel_l2, int_l2=int_l2, bg_l2=bg_l2, iou=iou, air_failure=air,
                high_quality=bool(not air and int_l2 is not None
                                  and rel_l2 <= .5 and int_l2 <= .5 and iou >= .7),
                nrmse=float(np.sqrt(np.mean(difference**2)) / max(peak - case.lower, 1e-12)),
                score_grid_side=target.shape[0])


def _original_action(case, contrast, value):
    return value - contrast[:, None] * case.G.apply(value)


def _dense_original_rhs(case, contrast, rhs, active):
    """Original stencil-free disk Green on exact support, for arbitrary RHS."""
    if not len(active):
        return rhs.copy()
    row, col = np.divmod(active, case.side)
    kernel = case.G.kernel
    operator = np.empty((len(active), len(active)), dtype=np.complex128, order="F")
    for begin in range(0, len(active), 128):
        end = min(begin + 128, len(active))
        r = (row[begin:end, None] - row) % kernel.shape[0]
        c = (col[begin:end, None] - col) % kernel.shape[1]
        operator[begin:end] = -contrast[active[begin:end], None] * kernel[r, c]
    operator.flat[::len(active) + 1] += 1.
    exterior = rhs.copy()
    exterior[active] = 0.
    support_rhs = rhs[active].copy()
    if np.any(exterior):
        support_rhs += contrast[active, None] * case.G.apply(exterior)[active]
    lu = linalg.lu_factor(operator, overwrite_a=True, check_finite=False)
    exterior[active] = linalg.lu_solve(lu, support_rhs, check_finite=False)
    return exterior


def _original_rhs(case, contrast, rhs):
    active = np.flatnonzero(contrast)
    work = dict(support_cells=len(active), offline_state_RHS=rhs.shape[1])
    if case.n <= 3600 or not len(active):
        solution = _dense_original_rhs(case, contrast, rhs, active)
        work.update(offline_solver="direct_original_disk_support", offline_LU=int(len(active) > 0),
                    offline_LU_RHS=rhs.shape[1] if len(active) else 0)
    else:
        if str(PART2) not in sys.path:
            sys.path.insert(0, str(PART2))
        from volume_engine import VolumeEngine

        engine = VolumeEngine(case.G.kernel.copy(), case.shape, contrast, k=case.k,
                              side_length=case.roi_L, radius=case.radius, method="helmholtz9",
                              device="cpu", backend="scipy", reduce_to_support=True)
        try:
            wave = engine.solve(rhs, rtol=1e-8, maxiter=192, restart=48)
            solution = wave.solution.detach().cpu().numpy()
            work.update(offline_solver="original_disk_GMRES_helmholtz9_preconditioned",
                        offline_engine_converged=bool(wave.converged))
        finally:
            engine.close()
    residual = _original_action(case, contrast, solution) - rhs
    absolute = np.linalg.norm(residual, axis=0)
    scale = np.linalg.norm(rhs, axis=0)
    relative = absolute / np.where(scale > 0., scale, 1.)
    qualified = np.isfinite(relative).all() and np.max(relative) <= STATE_RTOL
    return solution, absolute, relative, bool(qualified), work


def _selected_auxiliary(trace, row, case):
    if row["candidate_index"] != trace.receipt["best_index"]:
        return None
    with np.load(trace.path, allow_pickle=False) as archive:
        if "selected_auxiliary_current" not in archive:
            return None
        value = archive["selected_auxiliary_current"]
        if ("selected_auxiliary_candidate_index" in archive
                and archive["selected_auxiliary_candidate_index"].item() != row["candidate_index"]):
            raise ValueError(f"Selected auxiliary current has the wrong candidate index: {trace.path}")
        if ("selected_auxiliary_step" in archive
                and archive["selected_auxiliary_step"].item() != row["step"]):
            raise ValueError(f"Selected auxiliary current has the wrong audit step: {trace.path}")
    if value.shape != case.B.shape or not np.iscomplexobj(value) or not np.isfinite(value).all():
        raise ValueError(f"Invalid selected auxiliary current: {trace.path}")
    return np.asarray(value, dtype=np.complex128)


def _port_value(split, current):
    return np.where(split.M, split.S @ current, 0.)


def _eq135(case, splits, index, physical, auxiliary, repair, state_defect, solved_residual):
    """Check the complex-vector identity on training and any seen-source receiver holdout."""
    proof = dict(eq135_status="verified", eq135_state_defect_fro=float(np.linalg.norm(state_defect)),
                 eq135_defect_solve_max=float(np.max(solved_residual)))
    arrays = dict(eq135_auxiliary_current=auxiliary, eq135_state_defect=state_defect,
                  eq135_repair_current=repair)
    training_columns = {column: pos for pos, column in enumerate(index["training"])}
    for name, split in splits.items():
        columns = index[name]
        if any(column not in training_columns for column in columns):
            continue
        aux_columns = [training_columns[column] for column in columns]
        aux_residual = _port_value(split, auxiliary[:, aux_columns]) - split.Y
        correction = _port_value(split, repair[:, aux_columns])
        true_residual = _port_value(split, physical[:, columns]) - split.Y
        closure = (aux_residual - correction - true_residual)[split.M]
        field_scale = np.linalg.norm(split.Y[split.M])
        compare_scale = max(field_scale, np.linalg.norm(aux_residual[split.M]),
                            np.linalg.norm(correction[split.M]), np.finfo(float).tiny)
        gap = float(np.linalg.norm(closure) / compare_scale)
        if gap > PORT_RTOL:
            proof["eq135_status"] = "complex_port_closure_mismatch"
        prefix = "eq135_" + name
        proof[prefix + "_closure"] = gap
        proof[prefix + "_relative_aux_residual"] = float(np.linalg.norm(aux_residual[split.M]) / field_scale)
        proof[prefix + "_relative_repair"] = float(np.linalg.norm(correction[split.M]) / field_scale)
        proof[prefix + "_relative_physical_residual"] = float(np.linalg.norm(true_residual[split.M]) / field_scale)
        arrays.update({prefix + "_aux_residual": aux_residual, prefix + "_port_repair": correction,
                       prefix + "_physical_residual": true_residual})
    return proof, arrays


def _replay(case, field_contract, reference, contrast, saved_prediction, row, auxiliary, saved_physical=None):
    start, cpu = perf_counter(), process_time()
    B, index, splits = field_contract
    if (contrast.shape != (case.n,) or np.iscomplexobj(contrast) or not np.isfinite(contrast).all()
            or np.any(contrast < case.lower) or np.any(contrast > case.upper)):
        return {"replay_status": "material_outside_box"}, {}
    contrast = np.asarray(contrast, dtype=np.float64)
    rhs = contrast[:, None] * B
    defect = None
    if auxiliary is not None:
        defect = _original_action(case, contrast, auxiliary) - contrast[:, None] * case.B
        rhs = np.column_stack((rhs, defect))
    try:
        solved, absolute, relative, qualified, work = _original_rhs(case, contrast, rhs)
    except (linalg.LinAlgError, RuntimeError, OSError, ValueError) as error:
        return dict(replay_status="original_replay_failed", offline_error=repr(error),
                    offline_wall_s=perf_counter() - start, offline_CPU_s=process_time() - cpu), {}
    proof = dict(replay_status="verified", offline_state_max=float(np.max(relative[:B.shape[1]])), **work)
    if not qualified and not np.all(relative[:B.shape[1]] <= STATE_RTOL):
        proof.update(replay_status="original_state_unqualified", offline_wall_s=perf_counter() - start,
                     offline_CPU_s=process_time() - cpu)
        return proof, {}
    physical = solved[:, :B.shape[1]]
    arrays = dict(material=contrast.reshape(case.shape))
    fields = _material(case, contrast, reference)
    for name, split in splits.items():
        columns = index[name]
        prediction = _port_value(split, physical[:, columns])
        delta, rms = BASELINE._relative_error(prediction, split.Y, split.M)
        prefix = "train" if name == "training" else "held_" + name
        fields.update({prefix + "_rel": delta, prefix + "_rms": rms,
                       prefix + "_channels": int(split.M.sum())})
        noisy = getattr(split, "Y_noisy", None)
        if noisy is not None:
            noisy_relative, noisy_rms = BASELINE._relative_error(prediction, noisy, split.M)
            fields.update({prefix + "_noisy_rel": noisy_relative, prefix + "_noisy_rms": noisy_rms})
        arrays.update({name + "_prediction": prediction, name + "_mask": split.M,
                       name + "_source_ids": split.source_ids, name + "_receiver_ids": split.receiver_ids,
                       name + "_absolute_state_residual": absolute[columns],
                       name + "_relative_state_residual": relative[columns]})
        if name == "training":
            denominator = np.linalg.norm(case.Y[case.M])
            gap = float(np.linalg.norm((prediction - saved_prediction)[case.M]) / denominator)
            residual_gap = abs(delta - row["train_res"])
            prior_input = contrast * (case.side / 32.) if case.queue == "part2" else contrast
            objective = .5 * delta**2 + BASELINE._prior(case, prior_input)
            objective_gap = abs(objective - row["phi"])
            proof.update(training_prediction_gap=gap, training_residual_gap=residual_gap,
                         original_phi_replayed=objective, original_phi_gap=objective_gap)
            if not np.isfinite(gap) or max(gap, residual_gap, objective_gap) > PORT_RTOL:
                proof["replay_status"] = "training_replay_mismatch"
    if auxiliary is not None:
        if qualified:
            eq_proof, eq_arrays = _eq135(case, splits, index, physical, auxiliary, solved[:, B.shape[1]:],
                                         defect, relative[B.shape[1]:])
            proof.update(eq_proof)
            arrays.update(eq_arrays)
        else:
            proof["eq135_status"] = "original_defect_rhs_unqualified"
    elif saved_physical is not None:
        rhs_original = contrast[:, None] * case.B
        residual = _original_action(case, contrast, saved_physical) - rhs_original
        norms = np.linalg.norm(rhs_original, axis=0)
        rel = float(np.max(np.linalg.norm(residual, axis=0) / np.where(norms > 0., norms, 1.)))
        port_delta = (_port_value(case, saved_physical) - saved_prediction)[case.M]
        port_gap = float(np.linalg.norm(port_delta) / np.linalg.norm(case.Y[case.M]))
        proof.update(eq135_status="saved_original_physical_current",
                     saved_original_state_max=rel, saved_original_port_gap=port_gap)
        if max(rel, port_gap) > PORT_RTOL:
            proof["replay_status"] = "saved_current_replay_mismatch"
        arrays["saved_original_physical_current"] = saved_physical
    else:
        proof["eq135_status"] = "auxiliary_current_unavailable_for_this_candidate"
    proof.update(offline_wall_s=perf_counter() - start, offline_CPU_s=process_time() - cpu)
    return {**fields, **proof}, arrays


def _comparison_plan(arms, pair_specs, group_specs):
    pairs = [(label, tuple(label.split(":"))) for label in pair_specs]
    if not pairs:
        pairs = [(":".join(pair), pair) for pair in PRIMARY_PAIRS if set(pair) <= set(arms)]
    groups = [(label, tuple(scope.split(","))) for label, scope in
              (entry.split("=", 1) for entry in group_specs)]
    if len(arms) > 1 and not groups:
        groups = [("all_arms", tuple(arms))]
    if any(len(pair) != 2 for _, pair in pairs):
        raise ValueError("A paired comparison is METHOD:CONTROL")
    all_scopes = pairs + groups
    labels = [label for label, _ in all_scopes]
    if len(set(labels)) != len(labels) or "all" in labels:
        raise ValueError("Comparison labels must be unique")
    for label, scope in all_scopes:
        if len(scope) < 2 or len(set(scope)) != len(scope) or not set(scope) <= set(arms):
            raise ValueError(f"Comparison contains unknown or repeated arms: {label}")
    return pairs, all_scopes


def _atomic_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def _verify_trace(case, trace):
    arrays = trace.array_values()
    trace.verify(case, arrays)
    previous = -1
    previous_wall = -1.
    for row in trace.receipt["audits"]:
        index = row["candidate_index"]
        step, elapsed = row["step"], row["elapsed_wall_s"]
        repeated_dbim_line_search = trace.arm == "dbim" and step == previous
        if ((step <= previous and not repeated_dbim_line_search) or elapsed < previous_wall
                or elapsed < 0. or step > trace.updates or trace.startup < 0.
                or trace.startup + elapsed > trace.receipt["end_to_end_wall_s"] + 1e-8):
            raise ValueError(f"Invalid actual audit order: {trace.path}")
        previous, previous_wall = step, elapsed
        if not row["qualified"]:
            continue
        target = arrays["candidate_training_prediction"][index]
        relative, _ = BASELINE._relative_error(target, case.Y, case.M)
        if not np.isfinite(relative) or abs(relative - row["train_res"]) > PORT_RTOL:
            raise ValueError(f"Candidate training complex field misses its receipt: {trace.path}/{index}")
    return arrays


def _status(path):
    error = path.with_suffix(".error.json")
    failure = None
    if error.is_file():
        info = _read_json(error)
        failure = info.get("failure", info.get("error"))
    if path.is_file():
        return "paid", failure
    return ("failed" if error.is_file() else "missing"), failure


def _score_view(job):
    run, out, view, arms, comparisons, curve_material = job
    case = load_production_training(view.queue, view.case_id, side=view.side)
    cohort = case.metadata.get("group") or (case.queue if view.queue == "historical" else view.queue)
    base = dict(observation_id=case.id, view_id=view.key, operator_side=case.side, schedule=view.schedule,
                queue=view.queue, cohort=cohort, object_id=case.object_id)
    if case.queue == "part2":
        base["cohort"] = f'{case.metadata["electrical_side"]}lambda'
    runs, costs, curves = {}, [], []
    if view.queue == "part2":
        from routeb_multiband_scoring import load_trace
    for arm in arms:
        stem = view.origin(run, arm)
        receipt_path = stem.with_suffix(".json")
        status, failure = _status(receipt_path)
        if status != "paid":
            costs.append(dict(base, arm=arm, status=status, failure=failure))
            continue
        if view.queue == "part2":
            trace = load_trace(view, arm, receipt_path, case)
        else:
            trace = BASELINE.Trajectory(arm, _read_json(receipt_path), stem.with_suffix(".npz"))
        receipt = trace.receipt
        runs[arm] = trace
        stages = receipt.get("stages") or []
        costs.append(dict(base, arm=arm, status="paid", prior_failure=failure, route=trace.route,
                          updates=trace.updates,
                          planned_updates=receipt.get("planned_updates"),
                          stop_reason=receipt.get("stop_reason"), reached_stages=len(stages),
                          wall_s=trace.wall, actual_wall_s=receipt["end_to_end_wall_s"],
                          observation_load_s=trace.startup, CPU_s=receipt.get("CPU_s"),
                          port_setup_wall_s=getattr(trace, "port_setup_wall_s", None),
                          shared_prefix_wall_s=getattr(trace, "shared_prefix_wall_s", None),
                          route_actual_wall_s=receipt.get("actual_route_wall_s"),
                          end_to_end_CPU_s=receipt.get("end_to_end_CPU_s"),
                          array_output_wall_s=receipt.get("array_output_wall_s"),
                          device=receipt.get("device"), device_interval_s=receipt.get("device_interval_s"),
                          peak_device_bytes=receipt.get("gpu_peak_bytes"), LU=receipt.get("LU"),
                          FFT_2D=receipt.get("FFT_2D"), counts=receipt.get("counts", {})))
    verified_traces = {arm: (trace.array_values() if view.queue == "part2" else _verify_trace(case, trace))
                       for arm, trace in runs.items()}
    if runs:
        target, fine, held, target_source = load_score_references(case.id, side=view.side)
        if case.queue == "part2":
            target = _on_grid(fine, fine.shape[0], case.side)
        field_contract = BASELINE._join_fields(case, held)
    else:
        target, target_source, field_contract = None, None, None

    choices = [("all", "full_paid", arms, None, None, True)]
    for label, scope in comparisons:
        complete = all(arm in runs for arm in scope)
        wall, updates = None, None
        complete_updates = complete and all(runs[arm].updates is not None for arm in scope)
        if complete:
            devices = {runs[arm].receipt["device"] for arm in scope}
            if len(devices) != 1:
                raise ValueError(f"Mixed devices for the matched comparison {view.key}/{label}")
            wall = min(runs[arm].wall for arm in scope)
            if complete_updates:
                updates = min(runs[arm].updates for arm in scope)
        choices.append((label, "common_wall", scope, wall, None, complete))
        if view.queue != "part2" or complete_updates:
            choices.append((label, "common_updates", scope, None, updates, complete_updates))
    scores = []
    for arm in arms:
        trace = runs.get(arm)
        arrays = verified_traces.get(arm)
        cache = {}
        for label, criterion, scope, wall, updates, complete in choices:
            if arm not in scope:
                continue
            row = dict(base, arm=arm, comparison=label, criterion=criterion,
                       prefix_wall_s=wall, prefix_updates=updates, route=trace.route if trace else None,
                       reference_archive=target_source)
            if trace is None or not complete:
                status = "missing_trajectory" if criterion == "full_paid" else "missing_comparator"
                scores.append(dict(row, status=status))
                continue
            picked = (trace.select(wall=wall, updates=updates) if view.queue == "part2"
                      else BASELINE._candidate_selection(trace, wall=wall, updates=updates))
            if picked is None:
                scores.append(dict(row, status="no_paid_original_candidate"))
                continue
            index = picked["candidate_index"]
            if index not in cache:
                if view.queue == "part2":
                    auxiliary, physical = trace.selected_states(picked, case)
                else:
                    auxiliary, physical = _selected_auxiliary(trace, picked, case), None
                proof, fields = _replay(case, field_contract, target, arrays["candidate_chi"][index],
                                        arrays["candidate_training_prediction"][index], picked,
                                        auxiliary, saved_physical=physical)
                if fields:
                    filename = f"candidate_{index:04d}.npz"
                    _atomic_arrays(out / "replayed" / view.key / arm / filename, **fields)
                cache[index] = proof
            proof = cache[index]
            scores.append(dict(row, status=proof["replay_status"], candidate_index=index,
                               selected_step=picked["step"], selected_stage=picked["stage"],
                               selected_native_stage=picked.get("native_stage"),
                               selected_wall_s=trace.startup+picked["elapsed_wall_s"],
                               selected_CPU_s=picked.get("elapsed_CPU_s"), phi=picked["phi"],
                               train_res=picked["train_res"],
                               exact_paid_audit_at_update_cutoff=(None if updates is None else picked["step"] == updates),
                               **proof))
        if trace is None:
            continue
        for item in trace.receipt["audits"]:
            index = item["candidate_index"]
            material_scores = (_material(case, arrays["candidate_chi"][index], target)
                               if curve_material and item["incumbent"] else {})
            curves.append(dict(base, arm=arm, candidate_index=index, update=item["step"], stage=item["stage"],
                               wall_s=trace.startup+item["elapsed_wall_s"], phi=item["phi"],
                               train_res=item["train_res"], qualified=item["qualified"],
                               within_wall_budget=item["within_wall_budget"], incumbent=item["incumbent"],
                               auxiliary_joint=item.get("auxiliary_joint"),
                               auxiliary_relative_data=item.get("auxiliary_relative_data"),
                               gradient_capture=item.get("gradient_capture"),
                               gradient_capture_all=item.get("gradient_capture_all"), **material_scores))
    return scores, costs, curves


def _pairwise(scores, pairs):
    as_observations = [dict(row, observation_id=row["view_id"]) for row in scores]
    paired, objects, summary = BASELINE._paired(as_observations, pairs)
    original = {row["view_id"]: row["observation_id"] for row in scores}
    for row in paired:
        row["view_id"] = row["observation_id"]
        row["observation_id"] = original[row["view_id"]]
    return paired, objects, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("seal", "score"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--job", action="append", help="Score one complete returned dispatch job")
    parser.add_argument("--queue", nargs="+", choices=TRAINING_QUEUES)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--pair", action="append", default=[])
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--material-curves", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.command == "seal":
        if args.contract is None or not args.arms or args.seal.exists():
            parser.error("seal requires --contract, --arms and a new --seal destination")
        if args.plan is not None and (args.queue or args.ids):
            parser.error("choose plan JSON or queue and observation filters")
        if args.job and args.plan is None:
            parser.error("--job requires the frozen dispatch --plan")
        views = _views(args.queue, args.ids, args.plan, args.job)
        arms = list(dict.fromkeys(args.arms))
        pairs, comparisons = _comparison_plan(arms, args.pair, args.group)
        seal = _prepare_seal(run, args.contract.resolve(), views, arms, pairs, comparisons,
                             allow_missing=args.allow_missing)
        args.seal.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_json(args.seal, seal)
        print(f"Sealed {seal['counts']} across {len(views)} frozen observation views.")
        return
    if args.out is None:
        parser.error("score requires --out")
    if args.contract or args.plan or args.job or args.queue or args.ids or args.arms or args.allow_missing or args.pair or args.group:
        parser.error("score takes its cohorts, arms, comparisons and contract from the seal")
    if args.workers < 1:
        parser.error("choose at least one offline worker")
    seal = _read_json(args.seal)
    views = [View(**row) for row in seal["views"]]
    arms = seal["arms"]
    pairs = [(row["label"], tuple(row["scope"])) for row in seal["pairs"]]
    comparisons = [(row["label"], tuple(row["scope"])) for row in seal["comparisons"]]
    current = _prepare_seal(run, Path(seal["contract"]), views, arms, pairs, comparisons,
                            allow_missing=seal["allow_missing"])
    if current != seal:
        raise ValueError("The trajectory payload or frozen contract differs from the prediction seal")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(run, args.out, v, arms, comparisons, args.material_curves) for v in views]
    if args.workers == 1:
        result = [_score_view(job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            result = list(pool.map(_score_view, jobs))
    scores, costs, curves = ([row for unit in result for row in unit[i]] for i in range(3))
    paired, objects, summary = _pairwise(scores, pairs)
    for name, rows in (("selected_metrics", scores), ("online_costs", costs), ("candidate_curves", curves),
                       ("paired_observations", paired), ("paired_objects", objects), ("paired_summary", summary)):
        BASELINE.table(args.out / (name + ".csv"), rows)
    metrics = dict(observation_views=len(views), arms=arms, run=str(run), seal=str(args.seal.resolve()),
                   candidate_status=dict(Counter(row["status"] for row in scores)),
                   selected_replay_slots=len(scores), paired_bootstrap_draws=10000,
                   paired_bootstrap_seed=20261202, original_state_tolerance=STATE_RTOL,
                   original_port_replay_tolerance=PORT_RTOL, online_and_offline_costed_separately=True)
    BASELINE.write_json(args.out / "summary.json", metrics)
    print(f"Original-VIE replay evaluated {len(scores)} slots across {len(views)} observation views.")


if __name__ == "__main__":
    main()
