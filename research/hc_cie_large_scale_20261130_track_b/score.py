"""Seal paid candidates, then score materials and genuinely unobserved fields."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path, PureWindowsPath
import time

from run_inversion import PRIMARY, write_json
from cie import sqnorm, weak_prior
from inputs import HERE, load_public
from physical import BackgroundSolver, GreenFFT

import numpy as np
from threadpoolctl import threadpool_limits


def csv_rows(path, rows):
    names = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def validate_and_seal(runs):
    schedule = json.loads((runs / "RUN_SCHEDULE.json").read_text())
    book = json.loads((runs / "BATCH_COMPLETE.json").read_text())
    total_expected = sum(len(row["methods"]) for row in schedule["runs"])
    if book["jobs"] != total_expected or book["failed"]:
        raise ValueError("Missing or failed comparison runs")
    config = schedule["config"]
    if schedule["phase"] in ("confirmation", "half") and config["status"] != "FROZEN":
        raise ValueError("Held-out access requires a frozen run schedule")
    selected = []
    matches = set()
    max_difference = 0.
    for item in schedule["runs"]:
        relpath = PureWindowsPath(item["observation"]).as_posix()
        observation = HERE / relpath
        data, meta = load_public(observation)
        for method in item["methods"]:
            stem = f"{observation.stem}_{method}"
            file = runs / f"{stem}.json"
            result = json.loads(file.read_text())
            if (result["observation"] != meta or result["method"] != method
                    or result["cap_wall_s"] != item["seconds"] or result["host"] != schedule["host"]):
                raise ValueError(f"Observation, budget, method or host mismatch in {file}")
            audits = [p for p in result["history"] if p["kind"] == "original_audit" and p["qualified"]]
            if len(audits) != int(result["eligible_candidates"]) or not audits:
                raise ValueError(f"The paid candidate index does not match {file}")
            if any(not q["solve"]["qualified"] or q["wall_s"] > item["seconds"] or
                   len(q["solve"]["per_source_relative_residual"]) != data["Y"].shape[1] or
                   any(x is None or x > config["physical"]["rtol"]
                       for x in q["solve"]["per_source_relative_residual"]) for q in audits):
                raise ValueError(f"Ineligible candidate among the paid states for {file}")
            public_best = min(audits, key=lambda row: row["phi"])
            with np.load(runs / f"{stem}.npz", allow_pickle=False) as arrays:
                material = arrays["material"]
                if not np.array_equal(material, arrays["candidates"][public_best["candidate"]]):
                    raise ValueError(f"Selected materials differ from paid candidates for {file}")
                if (len(material) != len(data["B"]) or not np.isfinite(material).all()
                        or np.min(material) < -1e-12 or np.max(material) > config["chi_upper"] + 1e-12):
                    raise ValueError(f"Material outside the common frozen contract for {file}")
                disagreement = sqnorm(arrays["prediction"] - data["Y"]) / sqnorm(data["Y"])
                phi = .5 * disagreement + weak_prior(material, meta["coarse"])
                max_difference = max(max_difference, abs(phi - result["phi"]))
            if (result["selected_candidate"] != public_best["candidate"] or
                result["selected_update"] != public_best["update"] or abs(phi - result["phi"]) > 1e-12):
                raise ValueError(f"Original physical selection fails recomputation in {file}")
            key = (meta["object_id"], meta["noise_level"], method)
            if key in matches:
                raise ValueError(f"Duplicate paid prediction {key}")
            matches.add(key)
            selected.append(dict(object_id=key[0], noise=key[1], electrical=meta["electrical"],
                                 method=method, file=stem, observation=relpath,
                                 candidate=public_best["candidate"], phi=phi,
                                 wall=public_best["wall_s"], cpu=public_best["cpu_s"]))
    if schedule["phase"] == "confirmation":
        tiers = {L: len({r["object_id"] for r in selected if r["electrical"] == L}) for L in (4, 6, 8)}
        if tiers != {4: 5, 6: 5, 8: 6} or len(selected) != 16 * 2 * len(PRIMARY):
            raise ValueError("Missing independent crossed-grid confirmation cohorts")
    seal = dict(phase=schedule["phase"], host=schedule["host"], paid_candidates=len(selected),
                max_recomputed_phi_difference=max_difference, used_offline_truth=False, rows=selected)
    path = runs / "SEALED_PREDICTIONS.json"
    if path.exists() and json.loads(path.read_text()) != seal:
        raise ValueError("The archived prediction seal differs from the current paid predictions")
    if not path.exists():
        write_json(path, seal)
    return schedule, selected


def metrics(material, truth):
    maximum = np.max(truth)
    active = truth > .1 * maximum
    background = ~active
    difference = material - truth
    ref = np.linalg.norm(truth)
    pm, tm = material > .5 * maximum, truth > .5 * maximum
    iou = float(np.count_nonzero(pm & tm) / np.count_nonzero(pm | tm))
    total = float(np.linalg.norm(difference) / ref)
    return dict(rel_l2=total, int_l2=float(np.linalg.norm(difference[active]) / np.linalg.norm(truth[active])),
                bg_l2=float(np.linalg.norm(difference[background]) / ref), iou=iou,
                bright_air_area=float(np.count_nonzero(pm & background) / len(truth)),
                mean_inner=float(np.mean(material[active])), peak_pred=float(np.max(material)),
                true_inner=float(np.mean(truth[active])), high_quality=(total <= .50 and iou >= .70))


def score_observation(root, rows, config, heldout):
    online, meta = load_public(HERE / rows[0]["observation"])
    data = HERE / config.get("data", "data")
    name, side = meta["object_id"], meta["coarse"]
    with np.load(data / "truth" / f"{name}.npz", allow_pickle=False) as private:
        truth = private["material"]
        provenance = json.loads(private["provenance"].item())
        gap = float(private["relative_grid_gap"])
        clean = private["Y_clean"]
        coarse_truth = private["Y_coarse_truth"]
    if heldout:
        with np.load(data / "heldout" / f"{name}.npz", allow_pickle=False) as hidden:
            b = hidden["B_held"]
            s_held = hidden["S_held"]
            held_tx, held_both = hidden["Y_held_tx"], hidden["Y_held_both"]
        counts = Counter()
        green = GreenFFT(side, 1., online["k0"], online["radius"], counts)
        both_s = np.vstack([online["S"], s_held])
        options = dict(config["physical"])
        options["max_restarts"] = max(options["max_restarts"], 16)
        if options.get("backend") == "gcrotmk":
            options["recycle_maxiter"] = max(options.get("recycle_maxiter", 20), 30)
    all_metrics = []
    cache = {}
    with threadpool_limits(limits=1):
        noise = sqnorm(clean - online["Y"])**.5 / sqnorm(clean)**.5
        ideal_res = sqnorm(coarse_truth - online["Y"])**.5 / sqnorm(online["Y"])**.5
        for row in rows:
            result = json.loads((root / f'{row["file"]}.json').read_text())
            with np.load(root / f'{row["file"]}.npz', allow_pickle=False) as values:
                m, prediction = values["material"], values["prediction"]
            online_clean_err = float((sqnorm(prediction - clean) / sqnorm(clean))**.5)
            k = row["method"]
            qualified_steps = [q for q in result["history"] if q["kind"] == "original_audit" and q["qualified"]]
            last_stage = ("block_sweep_3" if k.startswith(("b1", "b2")) else "global_3")
            third_phase = any(q["stage"] == last_stage for q in qualified_steps)
            values = dict(object_id=name, observation=Path(row["observation"]).stem,
                          electrical=meta["electrical"], method=k, noise_level=meta["noise_level"],
                          family=provenance["shape_family"], chi_peak=provenance["chi_peak"],
                          tx=meta["tx"], rx=meta["rx"], side=side, fine=meta["fine"],
                          train_res=result["physical_train_res"], raw_clean_error=online_clean_err,
                          coarse_truth_train_res=ideal_res, grid_gap=gap, noise_recomputed=noise,
                          phi=result["phi"], host=result["host"], cap_wall_s=result["cap_wall_s"],
                          wall_s=result["wall_s"], cpu_s=result["cpu_s"], selected_wall_s=row["wall"],
                          selected_cpu_s=row["cpu"], fft_2d=result["physical_fft_2d"],
                          updates=result["updates"], selected_update=result["selected_update"],
                          eligible_candidates=result["eligible_candidates"], stop=result["stop"],
                          qualified_third_phase=third_phase,
                          audit_attempts=sum(q["kind"] == "original_audit" for q in result["history"]),
                          candidate=row["candidate"], backed_iterations=result["counts"].get(
                              "helmholtz_sparse_LU_RHS", 0))
            values.update(metrics(m, truth))
            if heldout:
                memory_key = m.tobytes()
                if memory_key not in cache:
                    start_wall, start_cpu = time.perf_counter(), time.process_time()
                    before = counts.copy()
                    state = BackgroundSolver(green, m, **options).forward(b, both_s, require_qualified=False)
                    derived = dict(held_state_qualified=state.solve.qualified, held_wall_s=time.perf_counter() - start_wall,
                                   held_cpu_s=time.process_time() - start_cpu,
                                   held_ffts=sum(counts[label] - before[label] for label in counts
                                                 if label.endswith("_2D_transforms")))
                    if state.solve.qualified:
                        ptx = state.prediction[:len(online["S"])]
                        pboth = state.prediction[len(online["S"]):]
                        derived.update(held_tx_error=float((sqnorm(ptx - held_tx) / sqnorm(held_tx))**.5),
                                       held_tx_rx_error=float((sqnorm(pboth - held_both) / sqnorm(held_both))**.5),
                                       held_state_res=state.solve.max_relative_residual)
                    cache[memory_key] = derived
                else:
                    cache[memory_key] = dict(cache[memory_key], held_wall_s=0., held_cpu_s=0., held_ffts=0)
                values.update(cache[memory_key])
            all_metrics.append(values)
    return all_metrics


def run_score(runs, output, workers, heldout):
    schedule, sealed = validate_and_seal(runs)
    grouped = {}
    for r in sealed:
        grouped.setdefault(r["observation"], []).append(r)
    payloads = [(runs, group, schedule["config"], heldout) for group in grouped.values()]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for scores in pool.map(_score_group, payloads):
            rows.extend(scores)
            print(json.dumps(dict(scored=scores[0]["observation"], count=len(scores))), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_rows(output, rows)
    return rows


def _score_group(args):
    return score_observation(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--material-only", action="store_true")
    args = parser.parse_args()
    run_score(args.runs, args.output, args.workers, not args.material_only)


if __name__ == "__main__":
    main()
