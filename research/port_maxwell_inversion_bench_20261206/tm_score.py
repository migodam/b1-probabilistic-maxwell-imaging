"""Offline material and independently retained raw-wave scores for TM."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from tm import (
    DATA, OUTPUT, CompositeLink, active_state, cm, make_coarse, physical_error_box,
    read, training, w2,
)

CHECKPOINTS = (0, 1, 2, 4, 8, 12, 20, 28, 40, 55, 70, 85, 100, 120)


@lru_cache(maxsize=3)
def scoring_input(family):
    files = DATA[family]
    truth_name = "truth_scoring.npz" if family == "compact" else "offline_truth_and_circuit.npz"
    return read(files / "frequency_holdout.npz"), read(files / truth_name)


def error(predicted, truth):
    return w2.relative(predicted - truth, truth)


@lru_cache(maxsize=14)
def compact_block(frequency, boundary, model):
    return cm.from_background(frequency, boundary, model)


@lru_cache(maxsize=14)
def w2_block(frequency, legacy, z_bytes):
    z = np.frombuffer(z_bytes, dtype=np.complex128).reshape(w2.N_PORTS, w2.N_PORTS)
    return active_state(w2.make_block(make_coarse(frequency, ideal=legacy), frequency, z, ideal=legacy))


def calibration_paths(row, arrays, fit, hold, truth):
    case = row["case_index"]
    f_fit, f_hold = float(fit["frequency_hz"]), float(hold["frequency_hz"])
    legacy = row["model"] == "legacy"
    z_hold = make_coarse(f_hold, ideal=legacy).Z_b
    predicted = w2_block(f_hold, legacy, np.ascontiguousarray(z_hold, dtype=complex).tobytes())
    full = w2_block(f_hold, False, np.ascontiguousarray(truth["Z_b"][1], dtype=complex).tobytes())
    true_link = w2.true_link(truth, 1)
    physical_baseline = true_link.predict(hold["loads"])[0]
    clean_fit, clean_hold = truth["raw_clean"][case]
    measured_hold = hold["raw_obs"][case]
    baseline, hold_link = None, None
    if legacy:
        baseline = w2.to_wave(w2.inverse_matrix(z_hold))
    else:
        fit_link = CompositeLink(*(arrays[k] for k in ("link_a", "link_t", "link_d")))
        hold_link = fit_link.transport(w2.inverse_matrix(z_hold) - w2.inverse_matrix(arrays["fit_Z_b"]))
        baseline = hold_link.predict(hold["loads"])[0]

    true_increment = clean_hold[-1] - clean_hold[0]
    noisy_increment = measured_hold[-1] - measured_hold[0]
    material = truth["chi_coarse"][case].reshape(row["input_shape"])
    drift = truth["drift"][case, 1]

    def evaluate(chi):
        delta = predicted.forward(chi)
        inc = delta if legacy else hold_link.predict(delta) - baseline
        native = error(inc, true_increment)
        proper = true_link.predict(full.forward(chi) + drift) - physical_baseline
        return native, error(proper, true_increment), error(inc, noisy_increment), {}, inc, proper

    return material, float(f_fit), float(f_hold), evaluate


def compact_paths(row, arrays, fit, hold, truth):
    case = row["case_index"]
    sample = row["scenario_id"]
    layout = sample.split("__")[-1]
    f_fit, f_hold = float(fit["frequency_hz"]), float(hold["frequency_hz"])
    link_fit = CompositeLink(*(arrays[k] for k in ("link_a", "link_t", "link_d")))
    link_hold = link_fit.transport(cm.compact_background(f_hold, layout).U
                                  - cm.compact_background(f_fit, layout).U)
    known = physical_error_box(w2.N_PORTS).composite(cm.compact_background(f_hold, layout).U)
    known_fit = physical_error_box(w2.N_PORTS).composite(cm.compact_background(f_fit, layout).U)
    native_block = compact_block(f_hold, layout, row["model"])
    common_block = compact_block(f_hold, layout, "full_port")
    shadow_block = compact_block(f_fit, layout, "full_port") if row["software_mask"] else None
    zeros = np.zeros_like(cm.compact_background(f_hold, layout).U)
    fbase, tbase = link_hold.predict(zeros), known.predict(zeros)
    shadow_native = compact_block(f_fit, layout, row["model"]) if shadow_block is not None else None
    tbase_fit = known_fit.predict(zeros) if shadow_block is not None else None
    nbase_fit = link_fit.predict(zeros) if shadow_native is not None else None
    clean_fit, clean_hold = truth["raw_clean"][:, case]
    reference = clean_hold[-1] - clean_hold[0]
    measured = hold["raw_obs"][case, -1] - hold["raw_obs"][case, 0]
    early_reference = clean_fit[-1] - clean_fit[0]
    early_measured = fit["raw_obs"][case, -1] - fit["raw_obs"][case, 0]
    absent = np.ones_like(early_reference, dtype=bool)
    absent[4:, 4:] = False
    material = truth["coarse"][case].reshape(row["input_shape"])

    def evaluate(chi):
        native = link_hold.predict(native_block.forward(chi)) - fbase
        proper = known.predict(common_block.forward(chi)) - tbase
        same_freq = {}
        if shadow_block is not None:
            raw = known_fit.predict(shadow_block.forward(chi)) - tbase_fit
            own = link_fit.predict(shadow_native.forward(chi)) - nbase_fit
            same_freq = {
                "held_350_software_common": error(raw[absent], early_reference[absent]),
                "held_350_software_native": error(own[absent], early_reference[absent]),
                "held_350_software_noisy": error(own[absent], early_measured[absent]),
            }
        return error(native, reference), error(proper, reference), error(native, measured), same_freq, native, proper

    return material, f_fit, f_hold, evaluate


def checkpoints(points):
    ids = np.asarray([point["iteration"] for point in points])
    indices = {0, len(ids) - 1}
    for wanted in CHECKPOINTS:
        through = np.searchsorted(ids, wanted, side="right") - 1
        if through >= 0:
            indices.add(int(through))
    return sorted(indices)


def score_one(offline_job):
    metadata, archive, resultdir = offline_job
    meta = json.loads(Path(metadata).read_text())
    arrays = read(Path(archive))
    if "chi" not in arrays:
        return meta | {"status": "no_available_candidate"}
    a = meta["family"]
    fit = training(a)
    hold, truth = scoring_input(a)
    contract = compact_paths if a == "compact" else calibration_paths
    material, f_fit, f_hold, forward = contract(meta, arrays, fit, hold, truth)
    truth_name = "fine" if a == "compact" else "chi_fine"
    truth_fine = truth[truth_name][meta["case_index"]]
    fine_n = int(np.sqrt(truth_fine.size))
    tile = fine_n // material.shape[0]
    if tile * material.shape[0] != fine_n:
        raise ValueError("Fine material samples do not tile the inverse cells.")
    truth_fine = truth_fine.reshape(fine_n, fine_n)
    points = []
    selected_native = selected_common = None
    timer = perf_counter()
    for index in checkpoints(meta["snapshot_cost"]):
        point = dict(meta["snapshot_cost"][index])
        chi = arrays["trace_chi"][index]
        image = chi.reshape(material.shape)
        stats = w2.material_metrics(image, material)
        tiled = np.repeat(np.repeat(image, tile, axis=0), tile, axis=1)
        fine_scores = w2.material_metrics(tiled, truth_fine)
        stats.update({
            "fine_material_l2_relative": fine_scores["material_l2_relative"],
            "fine_target_interior_l2_relative": fine_scores["target_interior_l2_relative"],
            "fine_background_ghost_l2_over_total_truth": fine_scores["background_ghost_l2_over_total_truth"],
        })
        native, common, noisy, software, raw_native, raw_common = forward(chi)
        point.update(stats, held_native=native, held_common=common, held_noisy=noisy,
                     green_total_mvp=point["green_forward_rhs"] + point["green_adjoint_rhs"], **software)
        points.append(point)
        selected_native, selected_common = raw_native, raw_common
    last = points[-1]
    case = meta["case_index"]
    selected = {key: last.get(key) for key in (
        "material_l2_relative", "target_interior_l2_relative", "background_ghost_l2_over_total_truth",
        "support_iou", "held_native", "held_common", "held_noisy", "held_350_software_common",
        "held_350_software_native", "held_350_software_noisy",
        "fine_material_l2_relative", "fine_target_interior_l2_relative",
        "fine_background_ghost_l2_over_total_truth",
    )}
    atomic = w2.atomic_npz
    atomic(Path(resultdir) / (meta["run"] + ".npz"), {
        "material": arrays["chi"].reshape(material.shape), "truth": material, "truth_fine": truth_fine,
        "raw_native_425": selected_native, "raw_common_425": selected_common,
        "trace_chi": arrays["trace_chi"],
    })
    return meta | selected | {
        "status": "scored", "fit_frequency": f_fit, "hold_frequency": f_hold,
        "hold_observation_id": str(hold["observation_ids"][case]),
        "object_id": str(fit["material_ids"][case]) if "material_ids" in fit else meta["scenario_id"].split("__")[0],
        "trace": points, "score_wall_seconds": perf_counter() - timer,
    }


def run_score(args):
    dest = args.out / "scored"
    dest.mkdir(parents=True, exist_ok=True)
    tasks = [
        (file, file.with_suffix(".npz"), dest)
        for file in sorted((args.out / "sealed").glob("*.json"))
        if file.name.split("__")[0] in args.family
    ]
    if not tasks:
        raise ValueError("No sealed jobs match the selected families.")
    if args.workers == 1:
        with threadpool_limits(limits=1):
            rows = [score_one(job) for job in tasks]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(score_one, tasks, chunksize=1))
    path = args.out / "tm_results.json"
    w2.dump_json(path, rows)
    print(f"{len(rows)} scored rows in {path}", flush=True)
