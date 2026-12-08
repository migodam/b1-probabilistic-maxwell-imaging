"""Score paired shell results only after every requested arm has a terminal receipt."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import chi2, qmc
from threadpoolctl import threadpool_limits

from shell_contract import (ARTIFACTS, CUBE_HALF, FIT, FRESH, HELD, HISTORICAL, REFERENCE_GATE,
                            SOURCE_ARTIFACTS, atomic_json, atomic_npz)
from chart_front import ChartConfig, material_at
from score_nonspherical import true_material
from run_local import ARMS

GPU_ARMS = ("dbim_tv24_210s", "dbim_tv24_720s", "cie24_210s", "born24_210s")
BUDGETED = re.compile(r"(.+)_([0-9]+(?:\.[0-9]+)?)s")
TERMINAL = {"runtime_failure", "timeout", "unavailable", "qualification_failed"}


def capture(path, keys):
    with np.load(path, allow_pickle=False) as raw:
        missing = set(keys) - set(raw.files)
        if missing:
            raise ValueError(f"Missing {missing} in {path}")
        return {key: raw[key] for key in keys}


def gpu_terminal(gpu_root, identity, arm):
    vendor = gpu_root / identity / arm
    candidate, wave = vendor / "candidate.npz", vendor / "prediction.npz"
    if candidate.is_file() and wave.is_file():
        return candidate, wave
    match = BUDGETED.fullmatch(arm)
    if match:
        method, budget = match.groups()
        directory = gpu_root / identity / method / f"budget{float(budget):g}"
        gpu_receipt = directory / "SEALED.json"
        if gpu_receipt.is_file():
            seal = json.loads(gpu_receipt.read_text())
            candidate, wave = directory / "material.npz", directory / "predictions.npz"
            if ((seal["identity"], seal["arm"]) != (identity, arm)
                    or not candidate.is_file() or not wave.is_file()):
                raise ValueError(f"Invalid GPU seal in {gpu_receipt}")
            return candidate, wave
        prediction_error = directory / "prediction_failure.json"
        if prediction_error.is_file():
            fail = json.loads(prediction_error.read_text())
            if (fail["identity"], fail["arm"]) != (identity, arm):
                raise ValueError(f"GPU failed readout identity mismatch in {prediction_error}")
            return dict(id=identity, arm=arm, state="qualification_failed", reason=fail["error"])
    return read_status(vendor / "status.json", identity, arm)


def read_status(status, identity, arm):
    if not status.is_file():
        return None
    receipt = json.loads(status.read_text())
    if receipt["id"] != identity or receipt["arm"] != arm or receipt["state"] not in TERMINAL or not receipt["reason"]:
        raise ValueError(f"Invalid terminal receipt in {status}")
    return receipt


def terminal(root, identity, arm, gpu_roots=()):
    if arm in ARMS:
        candidate = root / "candidates" / identity / (arm + ".json")
        wave = root / "predictions" / identity / (arm + ".npz")
        if candidate.is_file() and wave.is_file():
            return candidate, wave
        failure = read_status(candidate.with_name(arm + "_status.json"), identity, arm)
    else:
        results = [gpu_terminal(gpu_root, identity, arm) for gpu_root in (root / "gpu", *gpu_roots)]
        for result in results:
            if isinstance(result, tuple):
                return result
        failure = next((item for item in results if isinstance(item, dict)), None)
    if failure is None:
        raise FileNotFoundError(f"Missing terminal sealed receipt for {identity}/{arm}")
    return failure


def qualify(root, identity):
    if identity in HISTORICAL:
        official = Path(__file__).resolve().parents[2] / "nonspherical_trace_20261208/reference_quality.json"
        archive = json.loads(official.read_text())
        selected = next(row for row in archive["cases"] if row["id"] == identity)
        return bool(selected["all_reference_pass"]), selected["matrix_pair_sigma"]
    quality = json.loads((root / "quality" / f"{identity}.json").read_text())
    pairs = quality["reference_rms_sigma"]
    if quality["id"] != identity or set(pairs) != set((*FIT, *HELD)):
        raise ValueError(f"Reference receipt has an incomplete contract for {identity}")
    qualified = max(pairs.values()) <= REFERENCE_GATE
    if qualified != quality["qualified"] or min(pairs.values()) < 0:
        raise ValueError(f"Reference gate disagrees with numeric receipt for {identity}")
    return qualified, pairs


def grid_sampler(epsilon):
    if epsilon.ndim != 3 or len(set(epsilon.shape)) != 1 or not np.isfinite(epsilon).all():
        raise ValueError("Expected a finite x,y,z cubic relative-permittivity array")
    n = len(epsilon)

    def evaluate(points):
        indices = np.floor((points + CUBE_HALF) * n / (2 * CUBE_HALF)).astype(int)
        inside = np.all((indices >= 0) & (indices < n), axis=1)
        result = np.ones(len(points), complex)
        result[inside] = epsilon[tuple(indices[inside].T)]
        return result

    return evaluate


def load_candidate(path, identity, arm):
    if arm in ARMS:
        record = json.loads(path.read_text())
        if (record["id"], record["arm"]) != (identity, arm) or tuple(record["blocks"]) != FIT:
            raise ValueError(f"Candidate identity or acquisition contract mismatch in {path}")
        cfg = ChartConfig(**record["cfg"])
        x = np.asarray(record["x"])
        return lambda p: material_at(x, cfg, p), float(record["fit_seconds"]), "shell" if cfg.shell else "solid"
    record = capture(path, ("epsilon", "identity", "arm", "fit_seconds"))
    if (str(record["identity"]), str(record["arm"])) != (identity, arm):
        raise ValueError(f"GPU candidate identity mismatch in {path}")
    return grid_sampler(record["epsilon"]), float(record["fit_seconds"]), "voxel"


def three_planes(center, n=144):
    axis = np.linspace(-.26, .26, n)
    xy = np.stack(np.meshgrid(axis, axis, indexing="xy"), axis=-1).reshape(-1, 2)
    planes = []
    for normal in (2, 1, 0):
        plane = np.broadcast_to(center, (n * n, 3)).copy()
        plane[:, [j for j in range(3) if j != normal]] += xy
        planes.append(plane)
    return axis, np.concatenate(planes)


def material_metrics(predicted, expected):
    residual = predicted - expected
    norm = np.linalg.norm(expected - 1.)
    strong = abs(expected - 1.) > 1.
    predicted_strong = abs(predicted - 1.) > 1.
    in_target = abs(expected - 1.) > 1.e-8
    scale = (2 * CUBE_HALF)**3
    intersection = int(np.sum(strong & predicted_strong))
    union = int(np.sum(strong | predicted_strong))
    return dict(material_rel=float(np.linalg.norm(residual) / norm),
                strong_material_IoU=intersection / union,
                inside_rel=float(np.linalg.norm(residual[in_target]) / norm),
                background_rel=float(np.linalg.norm(residual[~in_target]) / norm),
                strong_inside_rel=float(np.linalg.norm(residual[strong]) / norm),
                true_strong_volume_lambda3=float(np.mean(strong) * scale),
                predicted_strong_volume_lambda3=float(np.mean(predicted_strong) * scale))


def checked_predictions(path, identity, arm):
    result = capture(path, ("identity", "arm", "readout_seconds", *FIT, *HELD))
    if (str(result["identity"]), str(result["arm"])) != (identity, arm):
        raise ValueError(f"Prediction identity mismatch in {path}")
    waves = {key: result[key] for key in (*FIT, *HELD)}
    for key, wave in waves.items():
        expected_count = 36 if key in FIT else 10
        if wave.shape != (expected_count,) or not np.iscomplexobj(wave) or not np.isfinite(wave).all():
            raise ValueError(f"Invalid original raw-wave prediction {path}/{key}")
    return waves, float(result["readout_seconds"])


def rms(x, sigma):
    return float(np.sqrt(np.mean(abs(x)**2)) / sigma)


def independent_metrics(root, identity, native, truth, sigma):
    folder = root / "independent_readout" / identity
    path = folder / "receipt.json"
    if not path.exists():
        return {}
    receipt = json.loads(path.read_text())
    pairs = receipt["pairs_sigma"]
    if ((receipt["id"], receipt["arm"]) != (identity, "trace_dual")
            or set(pairs) != set(HELD) or min(pairs.values()) < 0):
        raise ValueError(f"Invalid independent candidate reference receipt for {identity}")
    qualified = max(pairs.values()) <= REFERENCE_GATE
    if qualified != receipt["qualified"]:
        raise ValueError(f"Candidate gate disagrees for {identity}")
    result = dict(independent_mfs_candidate_qualified=qualified,
                  independent_mfs_candidate_reference_max_sigma=max(pairs.values()),
                  independent_mfs_candidate_s=receipt["elapsed_seconds"])
    if not qualified:
        return result
    wave = capture(folder / "predictions.npz", ("identity", "arm", *HELD))
    if (str(wave["identity"]), str(wave["arm"])) != (identity, "trace_dual"):
        raise ValueError(f"Candidate re-solve identity disagrees for {identity}")
    for name in HELD:
        if (wave[name].shape != native[name].shape or not np.iscomplexobj(wave[name])
                or not np.isfinite(wave[name]).all()):
            raise ValueError(f"Invalid independent raw-wave prediction {identity}/{name}")
        discretization = native[name] - wave[name]
        material = wave[name] - truth[name + "_clean"]
        result[name + "_native_discretization_sigma"] = rms(discretization, sigma)
        result[name + "_independent_material_clean_sigma"] = rms(material, sigma)
        result[name + "_independent_material_observed_sigma"] = rms(wave[name] - truth[name + "_obs"], sigma)
        result[name + "_discretization_material_cross_sigma2"] = float(
            2 * np.mean((discretization.conj() * material).real) / sigma**2)
    return result


def channel_rows(arm, group, prediction, observed, clean, sigma):
    ports = 8 if group in FIT else 4
    rx, tx = np.triu_indices(ports)
    for r, t, pred, obs, reference in zip(rx, tx, prediction, observed, clean, strict=True):
        yield {
            "arm": arm, "use": "fit" if group in FIT else "held_out", "block": group,
            "receive_mode": int(r) + 1, "transmit_mode": int(t) + 1,
            "measured_real": float(obs.real), "measured_imag": float(obs.imag),
            "predicted_real": float(pred.real), "predicted_imag": float(pred.imag),
            "clean_real": float(reference.real), "clean_imag": float(reference.imag),
            "error_over_noise_rms": float(abs(pred - obs) / sigma), "noise_rms": sigma,
        }


def score_one(task):
    root, out, identity, receipts, reference = task
    sealed_dir = (root / "vault/sealed") if identity in FRESH else SOURCE_ARTIFACTS / "sealed"
    fields = ("truth", "sigma", "reference_rms", "identity",
              *(f"{key}_{suffix}" for key in (*FIT, *HELD) for suffix in ("obs", "clean")))
    data = capture(sealed_dir / f"{identity}.npz", fields)
    if str(data["identity"]) != identity:
        raise ValueError(f"Scoring vault identity mismatch for {identity}")
    if json.loads(str(data["reference_rms"])) != reference:
        raise ValueError(f"Public reference qualification and scoring vault differ for {identity}")
    truth = json.loads(str(data["truth"]))
    rank_file = root / "sealed_ranks.json"
    ranks = {
        row["arm"]: {key: value for key, value in row.items() if key not in ("id", "arm")}
        for row in (json.loads(rank_file.read_text()) if rank_file.exists() else [])
        if row["id"] == identity
    }
    sigma = float(data["sigma"])
    points = qmc.Sobol(d=3, scramble=True, seed=1637).random_base2(m=17) * (2 * CUBE_HALF) - CUBE_HALF
    cuts_axis, cuts = three_planes(np.asarray(truth["center"]))
    rows = []
    channels = []
    with threadpool_limits(limits=1):
        expected = true_material(points, truth)
        sections = {"truth": true_material(cuts, truth).reshape(3, len(cuts_axis), len(cuts_axis))}
        for arm, receipt in receipts.items():
            result = dict(id=identity, cohort="fresh" if identity in FRESH else "exposed",
                          class_=truth["kind"], arm=arm, reference_max_sigma=max(reference.values()))
            if isinstance(receipt, dict):
                rows.append(dict(result, status=receipt["state"], reason=receipt["reason"]))
                continue
            candidate_path, wave_path = receipt
            sample, fit_seconds, representation = load_candidate(candidate_path, identity, arm)
            waves, readout_seconds = checked_predictions(wave_path, identity, arm)
            observed_fit = np.concatenate([waves[key] - data[key + "_obs"] for key in FIT])
            result.update(status="scored", topology=representation, train_sigma=rms(observed_fit, sigma),
                          fit_seconds=fit_seconds, readout_seconds=readout_seconds,
                          total_seconds=fit_seconds + readout_seconds)
            result.update(material_metrics(sample(points), expected))
            result.update(ranks.get(arm, {}))
            sections[arm] = sample(cuts).reshape(sections["truth"].shape)
            for key in (*FIT, *HELD):
                channels.extend(channel_rows(arm, key, waves[key], data[key + "_obs"],
                                             data[key + "_clean"], sigma))
            for key in HELD:
                pred = waves[key]
                result[key + "_sigma"] = rms(pred - data[key + "_obs"], sigma)
                result[key + "_clean_sigma"] = rms(pred - data[key + "_clean"], sigma)
                result[key + "_reference_sigma"] = reference[key]
                result[key + "_pass_1253"] = result[key + "_sigma"] <= 1.253
                result[key + "_pass_3"] = result[key + "_sigma"] <= 3.
            result["both_1253"] = all(result[key + "_pass_1253"] for key in HELD)
            result["both_3"] = all(result[key + "_pass_3"] for key in HELD)
            if arm == "trace_dual" and identity in FRESH:
                result.update(independent_metrics(root, identity, waves, data, sigma))
            rows.append(result)
    atomic_npz(out / "cuts" / f"{identity}.npz", axis=cuts_axis, **sections)
    if channels:
        wave_dir = out / "waves"
        wave_dir.mkdir(exist_ok=True)
        save_csv(wave_dir / f"{identity}.csv", channels)
    return rows


def summarize(rows, arms):
    results = []
    for cohort in ("fresh", "exposed"):
        for arm in arms:
            selected = [r for r in rows if r["cohort"] == cohort and r["arm"] == arm]
            if not selected:
                continue
            values = [r for r in selected if r["status"] == "scored"]
            result = dict(cohort=cohort, arm=arm, planned_or_attempted=len(selected), scored=len(values),
                          excluded_reference=sum(r["status"] == "reference_ineligible" for r in selected),
                          other_missing=sum(r["status"] not in ("scored", "reference_ineligible") for r in selected))
            result.update({name: sum(r[name] for r in values) for name in (
                "hold_port_pass_1253", "hold_freq_pass_1253", "both_1253",
                "hold_port_pass_3", "hold_freq_pass_3", "both_3")})
            for key in ("hold_port_sigma", "hold_freq_sigma", "material_rel", "strong_material_IoU",
                        "fit_seconds", "readout_seconds", "total_seconds"):
                result["median_" + key] = float(np.median([r[key] for r in values])) if values else None
            results.append(result)
    return results


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stage = path.with_suffix(".partial")
    with stage.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ARTIFACTS)
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "score")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--ids", nargs="+", choices=(*FRESH, *HISTORICAL), default=(*FRESH, *HISTORICAL))
    parser.add_argument("--gpu-arms", nargs="*", default=GPU_ARMS)
    parser.add_argument("--gpu-root", action="append", type=Path, default=[])
    args = parser.parse_args()
    arms = (*ARMS, *args.gpu_arms)
    tasks = []
    excluded = []
    for ident in args.ids:
        valid, reference = qualify(args.root, ident)
        if valid:
            receipts = {arm: terminal(args.root, ident, arm, args.gpu_root) for arm in arms}
            tasks.append((args.root, args.out, ident, receipts, reference))
        else:
            excluded.extend(dict(id=ident, cohort="fresh" if ident in FRESH else "exposed",
                                 arm=arm, status="reference_ineligible", reference_max_sigma=max(reference.values()))
                            for arm in arms)
    # Enforce all reference and arm gates above before reading any sealed observations.
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as workers:
        rows = [row for scored in workers.map(score_one, tasks) for row in scored] + excluded
    aggregates = summarize(rows, arms)
    null = float(chi2.cdf(20 * 1.253**2, 20))
    save_csv(args.out / "per_specimen.csv", rows)
    save_csv(args.out / "table3.csv", aggregates)
    atomic_json(args.out / "results.json", dict(rows=rows, summary=aggregates,
                                                noise_only_pass_one_block=null,
                                                noise_only_pass_both_independent_blocks=null**2))
    print("Scored", len(rows), "rows from", len(args.ids), "independent materials")


if __name__ == "__main__":
    main()
