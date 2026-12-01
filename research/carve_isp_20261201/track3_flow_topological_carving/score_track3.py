"""Score sealed prediction files using separate material and held-out observations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import ndimage

from carve_physics import ExactTM, State, max_column_relative, norm
from inputs_track3 import load_online
from offline_track3 import load_offline
from run_track3 import atomic_json, initialize_worker


def significant_components(binary, minimum):
    lab, count = ndimage.label(binary)
    sizes = np.bincount(lab.ravel(), minlength=count + 1)
    return int(np.count_nonzero(sizes[1:] >= minimum))


def material_metrics(prediction, true, shape, roi):
    peak = max(float(np.max(true[roi])), 1.e-20)
    support = (true >= .35 * peak) & roi
    guess = (prediction >= .35 * peak) & roi
    outside = ~support & roi
    delta = prediction - true
    interior = norm(delta[support]) / max(norm(true[support]), 1.e-20)
    full = norm(delta[roi]) / max(norm(true[roi]), 1.e-20)
    bg = norm(delta[outside]) / (peak * np.sqrt(max(1, np.count_nonzero(outside))))
    union = np.count_nonzero(guess | support)
    iou = np.count_nonzero(guess & support) / max(union, 1)
    min_area = max(2, int(round(.001 * np.prod(shape))))

    def geometry(mask):
        image = mask.reshape(shape)
        pore = ndimage.binary_fill_holes(image) & ~image
        return significant_components(image, min_area), significant_components(pore, min_area), pore

    true_cc, true_holes, true_void = geometry(support)
    pred_cc, pred_holes, pred_void = geometry(guess)
    hole_union = np.count_nonzero(true_void | pred_void)
    void_iou = np.count_nonzero(true_void & pred_void) / hole_union if hole_union else None
    recover = bool(full <= .50 and interior <= .50 and iou >= .70)
    return dict(material_nrmse=full, interior_nrmse=interior, background_peak_rms=bg, iou=iou,
                support_relative_area=(np.count_nonzero(guess)-np.count_nonzero(support)) /
                                      max(1, np.count_nonzero(support)),
                true_components=true_cc, predicted_components=pred_cc, true_holes=true_holes,
                predicted_holes=pred_holes, hole_iou=void_iou, recovery=int(recover))


def heldout_metrics(audit, material, current, holdouts):
    if not holdouts:
        return {}, {}
    state = State(material, current, None, None, np.inf, np.inf)
    right = np.concatenate([material[:, None] * p.B for p in holdouts], axis=1)
    prediction_current = audit.solve(state, right, label="offline_heldout")
    if prediction_current is None:
        return {"heldout_error": "unqualified_original_state"}, {}
    rows, raw, offset = {}, {}, 0
    for split in holdouts:
        name = split.split
        cur = prediction_current[:, offset:offset+split.B.shape[1]]
        offset += split.B.shape[1]
        estimate = np.where(split.mask, split.S @ cur, 0.)
        target = np.where(split.mask, split.Y, 0.)
        score = norm(estimate - target) / max(norm(target), 1.e-30)
        rows[f"hold_{name}"] = score
        rows[f"ports_{name}"] = np.count_nonzero(split.mask)
        if split.clean is not None:
            clean = np.where(split.mask, split.clean, 0.)
            rows[f"clean_{name}"] = norm(estimate - clean) / max(norm(clean), 1.e-30)
        raw[name] = dict(prediction=estimate, ids_tx=split.source_ids, ids_rx=split.receiver_ids)
    return rows, raw


def offline_group(job):
    key, directory, modes, mode, side, output = job
    cpu, wall = process_time(), perf_counter()
    case = load_online(key, mode="single", side=side)[-1]
    reference = load_offline(key, side=side)
    scores = []
    for method in modes:
        stem = directory / f"{key}__{method}"
        record = dict(id=key, method=method, object_id=reference.object_id, mode=mode,
                      shape=case.shape[0], cpu_s=None, wall_s=None, selected_index=None)
        record_path, state_path = stem.with_suffix(".json"), stem.with_suffix(".npz")
        if not record_path.is_file():
            scores.append(dict(record, status="no_run_record"))
            continue
        receipt = json.loads(record_path.read_text())
        record.update(status=receipt["status"], cpu_s=receipt["cpu_s"], wall_s=receipt["wall_s"],
                      budget_s=receipt["budget_s"], stop_reason=receipt["stop_reason"],
                      selected_index=receipt["selected_index"])
        if receipt["selected_index"] is None or not state_path.is_file():
            scores.append(record)
            continue
        selected = receipt["rows"][receipt["selected_index"]]
        with np.load(state_path, allow_pickle=False) as raw:
            material, current, prediction = raw["material"], raw["current"], raw["prediction"]
        audit = ExactTM(case, 300.)
        verdict = np.where(case.mask, case.S @ current, 0.)
        training = norm(verdict - case.Y) / max(norm(case.Y), 1.e-30)
        field = case.B + audit.green.apply(current)
        original_residual = max_column_relative(current - material[:, None]*field,
                                                material[:, None]*case.B)
        record.update(training=training, training_phi=.5*training**2+case.reg.evaluate(material)[0],
                      selected_stage=selected["stage"], original_state=original_residual,
                      training_prediction_difference=float(norm(verdict - prediction)),
                      numerically_qualified=bool(original_residual <= audit.tolerance))
        if reference.material is not None:
            record.update(material_metrics(material, np.asarray(reference.material).reshape(case.n),
                                           case.shape, audit.roi))
        hold, raw = heldout_metrics(audit, material, current, reference.holdouts)
        record.update(hold, scored_cpu_s=audit.elapsed, scored_wall_s=audit.wall)
        if raw:
            path = output / "heldout_predictions" / f"{key}__{method}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **{f"{name}_{field}": values
                                        for name, split in raw.items() for field, values in split.items()})
        scores.append(record)
    return scores, dict(cpu_s=process_time()-cpu, wall_s=perf_counter()-wall)


def write_csv(path, records):
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    cfg = json.loads((args.run/"RUN.json").read_text())
    if "finished" not in cfg:
        p.error("seal every online arm before opening references")
    if cfg["phase"] == "main":
        from seal_track3 import verify
        verify(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    ids = cfg["object_ids"]
    data, costs, errors = {}, {}, {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker) as pool:
        jobs = {pool.submit(offline_group, (key, args.run, cfg["methods"], cfg["mode"], cfg["side"], args.out)):
                key for key in ids}
        for task in as_completed(jobs):
            key = jobs[task]
            try:
                data[key], costs[key] = task.result()
                print(key, len(data[key]), flush=True)
            except Exception as error:
                errors[key] = str(error)
                print(key, "scoring_error", error, flush=True)
    full = [row for k in ids for row in data.get(k, [dict(id=k, method=m, status="scoring_error",
                                                         scoring_error=errors.get(k)) for m in cfg["methods"]])]
    write_csv(args.out/"scores.csv", full)
    atomic_json(args.out/"OFFLINE_COST.json", dict(costs=costs, errors=errors, expected=len(ids)*len(cfg["methods"]),
                                                 scored=sum("training" in row for row in full)))


if __name__ == "__main__":
    main()
