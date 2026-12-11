"""Fit Virtual VNA stage one using legal waves and independent-object CV aggregation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from contract import ACTIVE, DEFAULT_ARTIFACTS, FIT_FREQS, SNRS, TARGETS, write_json, write_npz
from stages import fit_stage, stage_target

_CV_EVALUATIONS = 24
_REFIT_EVALUATIONS = 180


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: plain(field) for key, field in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(field) for field in value]
    return value


def inputs(root, target, snr, fi):
    with np.load(root / "legal" / "design.npz") as config:
        s, gamma = config["background_s"][fi], config["gamma"][fi]
    with np.load(root / "legal" / f"{target}.npz") as data:
        wave, sigma = data[f"coded_{snr}"][fi], float(data[f"coded_sigma_{snr}"])
    return s, gamma, wave, sigma


def crossvalidate(root, target, snr, fi):
    path = root / "network_cv" / f"{target}_{snr}_{fi}.json"
    if path.exists():
        return path
    s, gamma, wave, sigma = inputs(root, target, snr, fi)
    diagnostics = fit_stage(s, ACTIVE, gamma, wave, sigma, True, cv_only=True,
                            cv_max_nfev=_CV_EVALUATIONS)
    write_json(path, plain(diagnostics))
    print(f"code deletion {target} {snr} dB {FIT_FREQS[fi]} GHz in {diagnostics['seconds']:.1f}s",
          flush=True)
    return path


def fit_object(root, target, snr, selection, passive, shared_cv_seconds):
    prefix = root / "stage1" / f"{target}_{snr}_{'passive' if passive else 'free'}"
    if prefix.with_suffix(".npz").exists():
        return
    matrices, whitening, packed_targets, stats = [], [], [], []
    phases = []
    for fi, ridge in enumerate(selection):
        s, gamma, wave, sigma = inputs(root, target, snr, fi)
        stage = fit_stage(s, ACTIVE, gamma, wave, sigma, passive, max_nfev=_REFIT_EVALUATIONS,
                          selected_lambda=ridge)
        point, precision_factor = stage_target(stage, passive)
        packed_targets.append(point)
        whitening.append(precision_factor)
        matrices.append(stage["S"])
        phases.append({key: plain(stage[key]) for key in (
            "lambda", "seconds", "cpu_seconds", "data_sse", "nfev", "sigma_max", "stop",
            "success", "rank", "rank_rtol", "singular_values", "condition_fisher_retained",
            "full_fits", "gauge_signs", "gauge_wave_relative_error", "gauge_runner_up_gap",
        )})
        stats.append((stage["seconds"], stage["cpu_seconds"], stage["data_sse"], stage["sigma_max"],
                      stage["rank"], stage["nfev"], np.linalg.norm(stage["score_offset"])))
    metrics = np.asarray(stats)
    write_json(prefix.with_suffix(".json"), {"fold_target": target, "snr": snr, "passive": passive,
                                            "cv_wall_s_allocated": shared_cv_seconds, "frequencies": phases})
    write_npz(prefix.with_suffix(".npz"), target=np.array(packed_targets), whiten=np.array(whitening),
              scattering=np.array(matrices), cv_shared_seconds=shared_cv_seconds, stats=metrics)
    print(f"network {'passive' if passive else 'free'} {target} {snr} dB {metrics[:, 0].sum():.1f}s",
          flush=True)


def prepare(root, workers, snrs=SNRS):
    from json import loads

    started = monotonic()
    submitted = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(submitted) < len(TARGETS):
            if monotonic() - started > 1800:
                raise TimeoutError("legal acquisition was not ready after 30 minutes")
            for target in TARGETS:
                if target in submitted or not (root / "legal" / f"{target}.npz").exists():
                    continue
                submitted[target] = {
                    (snr, fi): pool.submit(crossvalidate, root, target, snr, fi)
                    for snr in snrs for fi in range(len(FIT_FREQS))
                }
            if len(submitted) < len(TARGETS):
                sleep(2)
        selections = {}
        refits = []
        for snr in snrs:
            cv = {object_id: [loads(submitted[object_id][snr, fi].result().read_text())
                              for fi in range(len(FIT_FREQS))]
                  for object_id in TARGETS}
            shared_cost = sum(entry["seconds"] for rows in cv.values() for entry in rows) / len(TARGETS)
            for target in TARGETS:
                training = [key for key in TARGETS if key != target]
                chosen = []
                for fi in range(len(FIT_FREQS)):
                    risks = np.array([cv[other][fi]["cv_sse"] for other in training])
                    # Each independent object contributes the same weight.
                    scaled = np.mean(risks / np.maximum(risks.min(axis=1, keepdims=True), 1e-30), axis=0)
                    candidates = cv[training[0]][fi]["lambdas"]
                    choice = float(candidates[np.argmin(scaled)])
                    chosen.append(choice)
                    selections[f"{target}/{snr}/{FIT_FREQS[fi]:.2f}"] = {
                        "other_targets": training, "lambda_grid": candidates, "mean_scaled_deviance": scaled.tolist(),
                        "lambda": choice, "object_only_cv_lambda": cv[target][fi]["lambda"]}
                for passive in (True, False):
                    refits.append(pool.submit(fit_object, root, target, snr, chosen, passive, shared_cost))
        for future in as_completed(refits):
            future.result()
    write_json(root / "network_selection.json", selections)
    print(f"finished {len(selections)} outer-fold network selections in {monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--snrs", nargs="+", type=int, default=SNRS, choices=SNRS)
    args = parser.parse_args()
    prepare(args.artifacts, args.workers, args.snrs)
