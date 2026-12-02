"""Independently score sealed material and complex port predictions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.ndimage import binary_fill_holes, generate_binary_structure, label

from data import DATA, load_online
from physics_contract import VolumeGreen, dense_block, independent_currents
from run_campaign import (ARMS, HERE, atomic_arrays, atomic_record, case_id_of, cases_from_manifest,
                          nonempty_training, selected_cases)


def relative_error(predicted, observed):
    return float(np.linalg.norm(predicted - observed) / max(np.linalg.norm(observed), 1e-30)) if observed.size else None


def topology(mask):
    n_foreground = label(mask, structure=generate_binary_structure(2, 1))[1]
    bg = generate_binary_structure(2, 2)
    interior = binary_fill_holes(mask, structure=bg) & ~mask
    return n_foreground, label(interior, structure=bg)[1]


def enclosed(mask):
    return binary_fill_holes(mask, structure=generate_binary_structure(2, 2)) & ~mask


def aspect_ratio(mask):
    pixels = np.argwhere(mask).astype(float)
    if len(pixels) < 3:
        return None
    scale = np.linalg.eigvalsh(np.cov(pixels.T, bias=True) + np.eye(2) / 12)
    return float(np.sqrt(scale[-1] / scale[0]))


def average_precision(score, support):
    order = np.argsort(-score, kind="stable")
    sorted_score, truth = score[order], support[order]
    if not truth.any():
        return None
    thresholds = np.flatnonzero(np.r_[np.diff(sorted_score) != 0, True])
    true_positive = np.cumsum(truth)[thresholds]
    precision = true_positive / (thresholds + 1)
    recall_steps = np.diff(np.r_[0, true_positive]) / true_positive[-1]
    return float(precision @ recall_steps)


def material_metrics(material, scoring):
    if "material" not in scoring:
        return {}
    truth = scoring["material"]
    estimate = np.asarray(material).reshape(truth.shape)
    delta = estimate - truth
    result = {"relative_l2": relative_error(estimate, truth), "peak": float(estimate.max(initial=0.0)),
              "material_rms": float(np.sqrt(np.mean(delta ** 2)))}
    required = (("inside", "interior"), ("background", "background"), ("cavity", "cavity"))
    for name, key in required:
        w = np.asarray(scoring[key], dtype=float).reshape(truth.shape)
        result[f"{name}_rms"] = float(np.sqrt(np.sum(w * delta ** 2) / w.sum())) if w.sum() else None
        result[f"{name}_bias"] = float(np.sum(w * delta) / w.sum()) if w.sum() else None
        if name == "cavity" and w.sum():
            result["cavity_contrast_mean"] = float(np.sum(w * estimate) / w.sum())
    threshold = 0.15 * truth.max()
    target, called = truth >= threshold, estimate >= threshold
    result["support_iou"] = float(np.count_nonzero(target & called) / max(1, np.count_nonzero(target | called)))
    result["support_recall"] = float(np.count_nonzero(target & called) / max(1, np.count_nonzero(target)))
    result["target_components"], result["target_holes"] = topology(target)
    result["estimate_components"], result["estimate_holes"] = topology(called)
    result["topology_counts_equal"] = (result["target_components"] == result["estimate_components"]
                                       and result["target_holes"] == result["estimate_holes"])
    if result["target_holes"]:
        true_hole, called_hole = enclosed(target), enclosed(called)
        result["enclosed_cavity_iou"] = float(np.count_nonzero(true_hole & called_hole) /
                                             np.count_nonzero(true_hole | called_hole))
    if "material_fine" in scoring:
        fine = scoring["material_fine"]
        iy = np.minimum((np.arange(fine.shape[0]) + 0.5) * truth.shape[0] / fine.shape[0], truth.shape[0] - 1).astype(int)
        ix = np.minimum((np.arange(fine.shape[1]) + 0.5) * truth.shape[1] / fine.shape[1], truth.shape[1] - 1).astype(int)
        result["fine_sample_l2"] = relative_error(estimate[np.ix_(iy, ix)], fine)
    return result


def indicator_metrics(indicator, scoring):
    indicator = np.asarray(indicator, dtype=float)
    if "material" not in scoring:
        return {"indicator_aspect": aspect_ratio(indicator >= 0.5 * indicator.max())
                if indicator.ndim == 2 and indicator.max() > 0 else None}
    truth = scoring["material"]
    target = truth >= 0.15 * truth.max()
    values = np.asarray(indicator, dtype=float).reshape(truth.shape)
    called = values >= 0.5 * values.max() if values.max() > 0 else np.zeros_like(target)
    estimated_components, estimated_holes = topology(called)
    cavity = np.asarray(scoring["cavity"], dtype=bool)
    target_hole, called_hole = enclosed(target), enclosed(called)
    aspect, true_aspect = aspect_ratio(called), aspect_ratio(target)
    return {"indicator_iou": float(np.count_nonzero(called & target) / max(1, np.count_nonzero(called | target))),
            "indicator_ap": average_precision(values.ravel(), target.ravel()),
            "indicator_components": estimated_components, "indicator_holes": estimated_holes,
            "indicator_aspect": aspect, "target_aspect": true_aspect,
            "aspect_ratio_to_target": aspect / true_aspect if aspect is not None and true_aspect is not None else None,
            "indicator_cavity_iou": float(np.count_nonzero(target_hole & called_hole) /
                                          np.count_nonzero(target_hole | called_hole)) if target_hole.any() else None,
            "cavity_false_positive_fraction": float(np.mean(called[cavity])) if cavity.any() else None}


def read_member(result, arrays, *keys):
    value = result
    for key in keys:
        value = value[key]
    return arrays[value["array"]] if isinstance(value, dict) and set(value) == {"array"} else value


def choose_at(wall, objective, deadline):
    best = np.flatnonzero(wall <= deadline)
    return None if best.size == 0 else best[int(np.argmin(objective[best]))]


class OfflineReplay:
    def __init__(self, online, private):
        self.online, self.private = online, private
        self.volume = VolumeGreen(online["kernel0"], online["shape"])
        self.loss = float(online["loss"])
        self.training_rows, self.training_cols, self.y, self.mask = nonempty_training(online)
        self.train_incident = online["B"][:, self.training_cols]
        self.train_receiver = online["S"][self.training_rows]
        self.held_full = "B" in private and "double" in private
        self.held_separate = "held_y" in private and private["held_y"].size > 0
        self.held_folds = {}
        if self.held_full:
            for name in ("source_only", "receiver_only", "double", "joint_physical"):
                if name in private:
                    self.held_folds[name] = private[name].astype(bool)
            held_mask = np.logical_or.reduce(list(self.held_folds.values()))
            self.held_rows = np.flatnonzero(held_mask.any(axis=1))
            self.held_cols = np.flatnonzero(held_mask.any(axis=0))
            self.held_incident = private["B"][:, self.held_cols]
            self.held_receiver = private["S"][self.held_rows]
        elif self.held_separate:
            self.held_incident, self.held_receiver = private["held_b"], private["held_s"]
        self.norm = max(np.linalg.norm(self.y), 1e-30)
        self._memo = {}

    def predict(self, m):
        m = np.asarray(m).reshape(-1)
        key = m.astype(np.float64).tobytes()
        if key in self._memo:
            return self._memo[key]
        if self.held_full or self.held_separate:
            incident = np.hstack((self.train_incident, self.held_incident))
        else:
            incident = self.train_incident
        current, receipt = independent_currents(m, incident, self.volume, self.loss)
        split = self.train_incident.shape[1]
        training = np.where(self.mask, self.train_receiver @ current[:, :split], 0.)
        y = relative_error(training, self.y)
        scores = {"fit_relative": y, "phi": 0.5 * y * y, **receipt}
        fields = {"training": training}
        radius = float(self.online["delta"])
        if np.isfinite(radius) and radius > 0:
            scores["fit_over_noise"] = float(np.linalg.norm(training - self.y) / radius)
        if self.held_full:
            held = self.held_receiver @ current[:, split:]
            subview = np.ix_(self.held_rows, self.held_cols)
            reference = self.private["Y"][subview]
            for name, mask in self.held_folds.items():
                active = mask[subview]
                scores[f"held_{name}"] = relative_error(held[active], reference[active])
                scores[f"held_{name}_count"] = int(active.sum())
            fields["held"] = held
        elif self.held_separate:
            held = self.held_receiver @ current[:, split:]
            scores["held_native"] = relative_error(held, self.private["held_y"])
            scores["held_native_count"] = int(held.size)
            fields["held"] = held
        self._memo[key] = (scores, fields)
        return scores, fields

    def loss_gradient(self, m):
        """Real gradient using an independent direct active current solve and reciprocal adjoint."""
        z = 1.0 + 1j * self.loss
        contrast = z * np.asarray(m).reshape(-1)
        active = np.flatnonzero(contrast)
        current, _ = independent_currents(m, self.train_incident, self.volume, self.loss)
        total = self.train_incident + self.volume.apply(current)
        data_residual = np.where(self.mask, self.train_receiver @ current - self.y, 0.)
        rhs = self.train_receiver.conj().T @ data_residual
        if active.size:
            block = dense_block(self.volume.kernel, self.volume.shape, active)
            adjoint = np.eye(len(active)) - block.conj().T * contrast[active].conj()[None, :]
            dual_active = np.linalg.solve(adjoint, rhs[active])
            extension = np.zeros_like(total)
            extension[active] = contrast[active, None].conj() * dual_active
            dual = rhs + self.volume.adjoint(extension)
        else:
            dual = rhs
        return np.sum((dual.conj() * z * total).real, axis=1) / (self.norm * self.norm)


def verify_seal(record, result, arrays, replay):
    errors = []
    def check(ok, message):
        if not ok:
            errors.append(message)

    check(np.array_equal(arrays["training_row_indices"], replay.training_rows), "Wrong train receive axis")
    check(np.array_equal(arrays["training_col_indices"], replay.training_cols), "Wrong train source axis")
    get = lambda name: read_member(result, arrays, name)
    wall, sse, materials = get("candidate_wall"), get("candidate_rel_sse"), get("candidate_m")
    check(wall.size > 0 and np.all(np.diff(wall) >= 0), "Candidate times invalid")
    check(np.isfinite(sse).all() and np.all(sse >= 0), "Candidate objectives invalid")
    check(np.all(wall <= float(record["budget_s"]) + 1e-12), "Out-of-budget stored candidate")
    lower, upper = float(replay.online["lower"]), float(replay.online["upper"])
    check(np.isfinite(materials).all() and np.all(materials >= lower) and np.all(materials <= upper), "Material outside box")
    choice = int(np.argmin(sse))
    check(np.array_equal(get("selected_m"), materials[choice]), "Selected map is not paid minimum")
    check(np.array_equal(get("selected_data"), get("candidate_data")[choice]), "Selected prediction is not paid minimum")
    check(abs(float(result["training_relative_sse"]) - sse[choice]) <= 1e-12, "Selected SSE disagrees with candidate")
    if record.get("correction"):
        check(abs(float(sse[0]) - record["previous_sse"]) <= 1e-7, "Correction changed the sealed starting loss")
    else:
        check(np.isclose(sse[0], 1., rtol=0., atol=1e-13) and np.all(materials[0] == 0), "Air baseline missing")
    selected = get("selected_data")
    check(np.all(selected[~replay.mask] == 0), "Native selected data contains ineligible entries")
    check(abs(relative_error(selected, replay.y) ** 2 - sse[choice]) < 2e-11, "Logged selected objective cannot be recomputed")
    return errors


def components_row(row):
    keys = ("group", "unit", "statistical_cluster", "condition", "exposure", "source_observation_id", "held_contract",
            "aperture_deg", "noise_fraction", "layout", "frequency_hz", "measured_group")
    return {key: row[key] for key in keys if key in row}


def closed_shell_regions(private):
    for ancestor in HERE.parents:
        if (ancestor / "research/tm_information_boundary_20261202/specimens.py").is_file():
            sys.path.insert(0, str(ancestor))
            break
    from research.tm_information_boundary_20261202.specimens import render

    reference = render("tm01", private["material"].shape[0])
    if not np.array_equal(reference.m, private["material"]):
        raise ValueError("Closed-shell scorer no longer agrees with the archived raster")
    return {name: getattr(reference, name) for name in ("strong", "cavity", "background")}


def closed_shell_material(material, truth, weights):
    delta = material.reshape(truth.shape) - truth
    return {f"original_{name}_rms": float(np.sqrt(np.sum(w * delta**2) / np.sum(w))) for name, w in weights.items()}


def score_case(row, data_root, source, target, arms):
    case = case_id_of(row)
    out = target / case
    out.mkdir(parents=True, exist_ok=True)
    online = load_online(case, data_root)
    with np.load(data_root / "offline" / f"{case}.npz", allow_pickle=False) as tape:
        private = {key: tape[key] for key in tape.files}
    replay = OfflineReplay(online, private)
    shell = {}
    shell_weights = None
    if "certificate_vertex" in private:
        shell_weights = closed_shell_regions(private)
        vertex = private["certificate_vertex"]
        raw_grad = replay.loss_gradient(vertex)
        effective = np.where(vertex >= float(online["upper"]), -raw_grad, raw_grad)
        truth_model, truth_fields = replay.predict(private["material"])
        floor = None
        if "training_clean" in private and private["training_clean"].size == replay.mask.sum():
            floor = float(np.linalg.norm(truth_fields["training"][replay.mask] - private["training_clean"].ravel()))
        shell = {"vertex_phi": replay.predict(vertex)[0]["phi"],
                 "vertex_signed_gradient_min": float(effective.min()),
                 "vertex_signed_gradient_max": float(effective.max()),
                 "truly_negative_feasible_coordinates": int((effective < -1e-10).sum()),
                 "air_slope_toward_archived_shell": float(replay.loss_gradient(np.zeros_like(vertex)) @
                                                         private["material"].ravel()),
                 "truth_phi": truth_model["phi"], "truth_grid_floor": floor}
        atomic_record(out / "closed_shell.json", shell)
    rows = []
    for arm in arms:
        path = source / case / f"{arm}.json"
        base = {"observation_id": case, "arm": arm, **components_row(row)}
        if not path.is_file():
            rows.append(base | {"status": "not_run"})
            continue
        record = json.loads(path.read_text())
        if record["status"] != "sealed":
            rows.append(base | {"status": record["status"], "error": record.get("error")})
            continue
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as tape:
            captured = {key: tape[key] for key in tape.files}
        result = record["result"]
        flags = verify_seal(record, result, captured, replay)
        detail = {"status": "scored", "budget_s": record["budget_s"], "wall_s": record["actual_wall_s"],
                  "cpu_s": record["actual_cpu_s"], "stop": result["stop"], "steps": result["updates"],
                  "selected_step": result["selected_step"], "paid_audits": len(read_member(result, captured, "candidate_wall")),
                  "online_sse": result["training_relative_sse"], "counts": result["counts"], "flags": flags}
        extra_fields = {}
        for branch in ("selected", "raw"):
            m = read_member(result, captured, f"{branch}_m")
            detail[branch] = material_metrics(m, private)
            if shell_weights is not None:
                detail[branch].update(closed_shell_material(m, private["material"], shell_weights))
            try:
                values, data = replay.predict(m)
                detail[branch].update(values)
                for key, array in data.items():
                    extra_fields[f"{branch}_{key}"] = array
                original = read_member(result, captured, f"{branch}_data")
                agreement = float(np.linalg.norm(original - data["training"]) / replay.norm)
                detail[branch]["online_replay_difference"] = agreement
                if branch == "selected" and agreement > 3e-6:
                    flags.append(f"Original independent prediction disagreement {agreement:.5g}")
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                detail[branch]["replay_failure"] = f"{type(error).__name__}: {error}"
                if branch == "selected":
                    flags.append(detail[branch]["replay_failure"])
        budget = float(record["budget_s"])
        prefix_index = choose_at(read_member(result, captured, "candidate_wall"),
                                 read_member(result, captured, "candidate_rel_sse"), budget / 2)
        if prefix_index is not None:
            m = read_member(result, captured, "candidate_m")[prefix_index]
            detail["halftime"] = material_metrics(m, private)
            try:
                detail["halftime"].update(replay.predict(m)[0])
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                detail["halftime"]["replay_failure"] = str(error)
        initializer = result["initializer"]
        keys = ("status", "selected_sampler", "selected_rel_sse", "map_wall_s", "map_cpu_s", "calibration_wall_s",
                "calibration_cpu_s", "finite_candidate_count", "proposal_budget_reached", "verification_budget_reached")
        seed_info = {key: initializer[key] for key in keys if key in initializer}
        initial_events = [event for event in result["history"] if event["event"] == "calibration_summary"]
        if initial_events:
            seed_info["initialization_wall_s"] = initial_events[-1]["wall_s"]
        seed_info["samplers"] = {}
        for name in initializer.get("indicator_maps", {}):
            indicator = read_member(initializer, captured, "indicator_maps", name).reshape(replay.volume.shape)
            scores = indicator_metrics(indicator, private)
            scores["qualified"] = name in initializer.get("calibrated_m", {})
            if scores["qualified"]:
                m = read_member(initializer, captured, "calibrated_m", name)
                scores["selected_at_wall_s"] = initializer["calibrated_wall"][name]
                scores["online_phi"] = 0.5 * initializer["calibrated_rel_sse"][name]
                scores.update(material_metrics(m, private))
                if shell_weights is not None:
                    scores.update(closed_shell_material(m, private["material"], shell_weights))
                if arm == "init_pr_reset" or "certificate_vertex" in private:
                    try:
                        scores.update(replay.predict(m)[0])
                        if scores["phi"] >= 0.5:
                            flags.append(f"Qualified initializer {name} is not an independent strict improvement")
                    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                        flags.append(f"Initializer {name} cannot be independently replayed ({error})")
            seed_info["samplers"][name] = scores
        detail["initializer"] = seed_info
        detail["route"] = [entry for entry in result["history"] if entry["event"] in {
            "route_setup", "routed_graph_setup", "routed_ap", "sampling_current_embedding", "sampling_embedded_state"}]
        if shell:
            material = detail["selected"]
            radius = float(online["delta"])
            floor = shell["truth_grid_floor"]
            material["below_original_vertex"] = bool(material.get("phi", 1.0) < shell["vertex_phi"] - 1e-10)
            material["joint_material_gate"] = all(material[key] <= cut for key, cut in
                                                  {"relative_l2": .35, "original_strong_rms": .40,
                                                   "original_cavity_rms": .20, "original_background_rms": .15}.items())
            material["joint_data_gate"] = bool(floor is not None and material.get("fit_relative", np.inf) * replay.norm
                                               <= 1.01 * (radius + floor))
        atomic_record(out / f"{arm}.json", detail)
        atomic_arrays(out / f"{arm}.npz", extra_fields)
        rows.append(base | {key: detail[key] for key in ("status", "budget_s", "wall_s", "cpu_s", "stop", "steps",
                                                        "selected_step", "paid_audits", "online_sse")}
                    | {"audit_flags": len(flags), "reset_events": detail["counts"].get("periodic_pr_resets", 0),
                       "ap_steps": detail["counts"].get("ap_steps", 0),
                       "ap_effective": sum(x["event"] == "routed_ap" and x.get("injected_current_l2", 0.0) > 1e-10
                                           for x in detail["route"])}
                    | detail["selected"] | {f"raw_{k}": v for k, v in detail["raw"].items()}
                    | {f"half_{k}": v for k, v in detail.get("halftime", {}).items()}
                    | {f"init_{k}": v for k, v in seed_info.items() if k != "samplers"})
    return rows


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "manifest.json")
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--sealed", type=Path, default=HERE / "results/main")
    parser.add_argument("--out", type=Path, default=HERE / "results/audit")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--subset", choices=("route_control", "closed_shell", "fresnel_native"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    chosen = set(args.ids or ())
    rows = selected_cases(cases_from_manifest(args.manifest), chosen, args.subset)
    if not rows:
        raise ValueError("No scoring data selected")
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    errors = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(score_case, row, args.data_root, args.sealed, args.out, args.arms.split(",")):
                    case_id_of(row) for row in rows}
            for index, future in enumerate(as_completed(jobs), start=1):
                try:
                    all_rows.extend(future.result())
                except Exception as error:
                    errors[jobs[future]] = repr(error)
                print(f"{index:3d}/{len(rows)} {jobs[future]} {errors.get(jobs[future], 'checked')}", flush=True)
    all_rows.sort(key=lambda row: (row["group"], row["observation_id"], row["arm"]))
    write_csv(args.out / "scores.csv", all_rows)
    summary = {"observations": len(rows), "cases_failed": errors,
               "scored": sum(row["status"] == "scored" for row in all_rows),
               "solver_exception": sum(row["status"] == "solver_exception" for row in all_rows),
               "not_run": sum(row["status"] == "not_run" for row in all_rows),
               "arm_flags": sum(bool(row.get("audit_flags")) for row in all_rows)}
    atomic_record(args.out / "independent_replay.json", summary)
    print(summary)
    return int(bool(errors) or summary["arm_flags"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
