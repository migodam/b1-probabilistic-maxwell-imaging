"""Score sealed Fresnel material maps with a separate double-precision dense forward solve."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import hankel1, j1
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from prepare_fresnel import HERE, SPECIMENS, save_json, save_npz


def relative(predicted, expected):
    return float(np.linalg.norm(predicted - expected) / np.linalg.norm(expected))


def weak_prediction_power_fraction(predicted, expected):
    weights = abs(expected)**2
    weak = abs(predicted) <= 1e-8 * np.sqrt(weights.mean())
    return float(weights[weak].sum() / weights.sum())


def phase_metrics(predicted, expected):
    phases = np.angle(predicted * expected.conj())
    # Phase at a zero predicted field is undefined and receives the worst angle.
    phases[abs(predicted) == 0] = np.pi
    weights = abs(expected)**2
    return (float(np.rad2deg(np.sqrt(np.dot(weights, phases**2) / weights.sum()))),
            float(np.dot(weights, np.cos(phases)) / weights.sum()))


def receive_metrics(predicted, target):
    phase_rms, phase_cosine = phase_metrics(predicted, target)
    return dict(
        complex_nrmse=relative(predicted, target),
        amplitude_nrmse=relative(abs(predicted), abs(target)),
        power_nrmse=relative(abs(predicted)**2, abs(target)**2),
        weighted_phase_rms_deg=phase_rms,
        weighted_phase_cosine=phase_cosine,
        near_zero_predicted_phase_power_fraction=weak_prediction_power_fraction(predicted, target),
    )


@lru_cache(maxsize=7)
def frequency_arrays(measured, object_id, ghz):
    with np.load(measured / "offline" / object_id / f"{ghz:02d}GHz.npz", allow_pickle=False) as source:
        data = dict(source)
    centers, receivers = data["centers"], data["receivers"]
    k = data["k"].item()
    h = data["side"].item() / data["n"].item()
    radius = h / np.sqrt(np.pi)
    prefactor = 0.5j * np.pi * k * radius * j1(k * radius)
    domain_distance = cdist(centers, centers)
    np.fill_diagonal(domain_distance, radius)
    domain = prefactor * hankel1(0, k * domain_distance)
    np.fill_diagonal(domain, 0.5j * np.pi * k * radius * hankel1(1, k * radius) - 1)
    receiver = prefactor * hankel1(0, k * cdist(receivers, centers))
    return data, domain, receiver


def independent_forward(chi, data, domain, receiver, r8_calibration):
    """Original air-operator electric field solve independent of the inverse solver."""
    contrast = chi.ravel().astype(np.float64)
    incident = data["incident_r8" if r8_calibration else "incident"]
    matrix = np.eye(contrast.size, dtype=np.complex128) - domain * contrast[None, :]
    field = np.linalg.solve(matrix, incident)
    current = contrast[:, None] * field
    scatter = (receiver @ current).T
    equation = field - (incident + domain @ current)
    relative_state_error = np.linalg.norm(equation, axis=0) / np.linalg.norm(incident, axis=0)
    audit_error = float(relative_state_error.max())
    if not np.isfinite(scatter).all() or not np.isfinite(audit_error) or audit_error > 1e-9:
        raise ArithmeticError(f"Independent forward solve residual {audit_error:g}.")
    return scatter, audit_error


def update_scored_phase_coverage(receipt, fields_file, measured):
    """Record weak-phase coverage for earlier sealed snapshots without another solve."""
    if "scatter_raw_near_zero_predicted_phase_power_fraction" in receipt["rows"][0]:
        return False
    object_id = receipt["observation"]["object_id"]
    with np.load(fields_file, allow_pickle=False) as fields:
        for ghz in range(2, 9):
            with np.load(measured / "offline" / object_id / f"{ghz:02d}GHz.npz", allow_pickle=False) as raw:
                scatter_target, total_target = raw["scattered"], raw["total_vna"].conj()
                by_field = [
                    ("scatter_raw", fields[f"{ghz}GHz_scattered"], scatter_target),
                    ("scatter_blank_gauge", fields[f"{ghz}GHz_scattered_blank_gauged"], scatter_target),
                    ("total_raw", fields[f"{ghz}GHz_total"], total_target),
                    ("total_blank", fields[f"{ghz}GHz_total_with_blank"], total_target),
                ]
                for row in receipt["rows"]:
                    if row["frequency_GHz"] != ghz:
                        continue
                    mask = raw[row["split"]]
                    for name, predicted, expected in by_field:
                        row[name + "_near_zero_predicted_phase_power_fraction"] = (
                            weak_prediction_power_fraction(predicted[mask], expected[mask]))
    return True


def score_material(prediction, observation, route, measured, output, seal_id, inverse_ledger):
    started_wall, started_cpu = perf_counter(), process_time()
    source_path = prediction.resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    with np.load(source_path, allow_pickle=False) as source:
        arrays = dict(source)
    chi = arrays["chi"]
    if chi.ndim != 2 or chi.shape[0] != chi.shape[1] or not np.isrealobj(chi) or not np.isfinite(chi).all() or (chi < -1e-12).any():
        raise ValueError(f"Invalid saved square real contrast material in {source_path}.")
    material_name = observation["obs_id"] + "__" + route
    score_file = output / "receipts" / f"{material_name}.json"
    fields_file = output / "predicted_fields" / f"{material_name}.npz"
    if score_file.is_file() and fields_file.is_file():
        archived_score = json.loads(score_file.read_text())
        if (archived_score["input"] == str(source_path) and archived_score["observation"] == observation
                and archived_score["inverse_ledger"] == inverse_ledger):
            if update_scored_phase_coverage(archived_score, fields_file, measured):
                save_json(score_file, archived_score)
            return archived_score
        raise ValueError(f"Existing offline score disagrees with new sealed ledger: {score_file}.")
    object_id = observation["object_id"]
    blank_sensitivity = observation["domain"] == "blank_calibration_sensitivity"
    rebuilt = {"chi": chi}
    ghz_schedule = observation["frequencies_GHz"]
    anchor = next(item.anchor_ghz for item in SPECIMENS if item.identifier == object_id)
    summaries = []
    source_rhs = 0
    for ghz in range(2, 9):
        data, domain, receiver = frequency_arrays(measured, object_id, ghz)
        if chi.shape != (int(data["n"]),) * 2:
            raise ValueError(f"Material size disagrees with frozen inverse domain in {source_path}.")
        scatter, state_relative = independent_forward(chi, data, domain, receiver, blank_sensitivity)
        source_rhs += len(data["sources"])
        used_in_inverse = ghz in ghz_schedule
        prediction_discrepancy = None
        if used_in_inverse and f"f{ghz_schedule.index(ghz)}_scattered" in arrays:
            original = arrays[f"f{ghz_schedule.index(ghz)}_scattered"]
            scale = max(np.linalg.norm(scatter), np.linalg.norm(original), 1e-30)
            prediction_discrepancy = float(np.linalg.norm(scatter - original) / scale)
            if prediction_discrepancy > 1e-9:
                raise ValueError(f"Saved and independently rebuilt fields differ by {prediction_discrepancy:g}."
                                 f" Input {source_path} at {ghz} GHz.")
        corrected = scatter if blank_sensitivity else scatter * data["offline_blank_phase_gauge"][:, None]
        reference_corrected = corrected + data["empty_vna"].conj()
        if blank_sensitivity:
            total = scatter + data["empty_vna"].conj()
        else:
            total = scatter + data["strict_offset"]
        scatter_target = data["scattered"]
        total_target = data["total_vna"].conj()
        rebuilt.update({f"{ghz}GHz_{name}": value for name, value in (
            ("scattered", scatter), ("scattered_blank_gauged", corrected),
            ("total", total), ("total_with_blank", reference_corrected),
            ("hold_tx", data["hold_tx"]), ("hold_rx", data["hold_rx"]),
        )})
        for split in ("train", "hold_tx", "hold_rx"):
            mask = data[split]
            metadata = dict(
                obs_id=observation["obs_id"], object_id=object_id, route=route, domain=observation["domain"],
                input_arm=observation["arm"], schedule=observation["schedule"], frequency_GHz=ghz,
                frequency_used_in_inverse=used_in_inverse, anchor_frequency=ghz == anchor,
                split=split, count=int(mask.sum()), source_count=int(mask.any(axis=1).sum()),
                receiver_count=int(mask.any(axis=0).sum()), independent_state_relative=state_relative,
                inverse_vs_independent_prediction_relative=prediction_discrepancy,
            )
            fields = (
                ("scatter_raw", scatter, scatter_target),
                ("scatter_blank_gauge", corrected, scatter_target),
                ("total_raw", total, total_target),
                ("total_blank", reference_corrected, total_target),
            )
            for name, predicted, target in fields:
                results = receive_metrics(predicted[mask], target[mask])
                metadata.update({f"{name}_{key}": value for key, value in results.items()})
            summaries.append(metadata)

    save_npz(fields_file, **rebuilt)
    receipt = dict(
        observation=observation, route=route, seal_id=seal_id, input=str(source_path),
        inverse_ledger=inverse_ledger, material_min=float(chi.min()), material_max=float(chi.max()),
        wall_seconds=perf_counter()-started_wall, cpu_seconds=process_time()-started_cpu,
        dense_full_wave_solves=7, actual_complex_source_rhs=source_rhs,
        rows=summaries,
    )
    save_json(score_file, receipt)
    return receipt


def write_csv(path, rows):
    temporary = path.with_suffix(".pending")
    with temporary.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prediction_jobs(seal, measured):
    manifest = json.loads((measured / "MANIFEST.json").read_text())
    observations = {item["obs_id"]: item for item in manifest["packs"]}
    entries = seal["predictions"]
    if not entries:
        raise ValueError("This seal lists no prediction files.")
    jobs, seen = [], set()
    for entry in entries:
        observation = observations.get(entry["obs_id"])
        if observation is None:
            continue
        route = entry["route"]
        sealed_path = Path(entry["path"])
        if "bytes" in entry and sealed_path.stat().st_size != entry["bytes"]:
            raise OSError(f"Sealed prediction size changed: {sealed_path}.")
        identity = (observation["obs_id"], route)
        if identity in seen:
            raise ValueError(f"Duplicate Fresnel sealed prediction {identity}.")
        seen.add(identity)
        jobs.append((Path(entry["path"]), observation, route, entry.get("ledger", {})))
    if not jobs:
        raise ValueError("This seal lists no known Fresnel observation.")
    return sorted(jobs, key=lambda job: (job[1]["object_id"], job[1]["schedule"], job[1]["arm"], job[2]))


def run(args):
    started_wall, started_cpu = perf_counter(), process_time()
    seal = json.loads(args.seal.read_text())
    jobs = prediction_jobs(seal, args.measured)
    rows, receipts, failures = [], [], []
    for path, observation, route, ledger in jobs:
        name = f"{observation['obs_id']} {route}"
        try:
            receipt = score_material(path, observation, route, args.measured, args.output,
                                     args.seal.name, ledger)
        except (ValueError, FileNotFoundError, ArithmeticError, np.linalg.LinAlgError) as error:
            failures.append(dict(prediction=name, error=str(error)))
            print(name, error, flush=True)
            continue
        rows.extend(receipt["rows"])
        receipts.append({key: value for key, value in receipt.items() if key not in {"rows", "inverse_ledger"}})
        print(name, "scored", flush=True)
    if rows:
        write_csv(args.output / "fresnel_all_scores.csv", rows)
    save_json(args.output / "INDEPENDENT_SCORE_RECEIPT.json", dict(
        seal=str(args.seal.resolve()), observations=len(jobs), scored=len(receipts), failures=failures,
        independently_rebuilt_dense_solves=7 * len(receipts),
        grid_contract="24×24 inverse raster, separate dense disk VIE reassembly/solve, identical physical settings",
        denominator="L2 of raw measured field, amplitude, or power on each subset",
        phase=("RMS wrapped phase weighted by measured power, with literal zero predictions scored 180 degrees; "
               "nonzero predicted magnitudes at or below 1e-8 measured subset RMS remain scored and their "
               "share of measured power is reported separately; no object-derived phase alignment"),
        source_phase_gauge="analytic predicted phase is primary; labelled diagnostics use independent blank scans only",
        raw_objects_disjointness="independent_input_audit lists the exact source/receiver/orbit splits",
        inverse_costs=[
            dict(obs_id=obs["obs_id"], route=route, domain=obs["domain"], schedule=obs["schedule"],
                 **{key: ledger[key] for key in (
                    "cpu_seconds", "wall_seconds", "runner_cpu_seconds", "runner_wall_seconds",
                    "selection_cpu_seconds", "iterations", "stop", "counts", "selection"
                 ) if key in ledger})
            for _, obs, route, ledger in jobs
        ],
        runs=receipts,
        isolated_run_cpu_seconds_sum=sum(row["cpu_seconds"] for row in receipts),
        isolated_run_wall_seconds_sum=sum(row["wall_seconds"] for row in receipts),
        current_invocation_wall_seconds=perf_counter()-started_wall,
        current_invocation_cpu_seconds=process_time()-started_cpu,
    ))
    if failures:
        raise SystemExit("One or more independent Fresnel predictions could not be scored.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", required=True, type=Path)
    parser.add_argument("--measured", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE / "scores")
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args)


if __name__ == "__main__":
    main()
