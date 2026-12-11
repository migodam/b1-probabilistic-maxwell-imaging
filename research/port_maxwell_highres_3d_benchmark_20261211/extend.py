"""Give all evaluation-limited fits the same extra legal-data convergence budget."""
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from time import monotonic, perf_counter, process_time, sleep

import numpy as np

from contract import (
    ACTIVE, DEFAULT_ARTIFACTS, FIT_FREQS, MATERIAL_BOUNDS, METHODS, NC, SNRS, TARGETS,
    coded, real_rows, take_upper, write_json, write_npz,
)
from material_polish import polish
from reconstruct import (
    TOLERANCE, TWOSTAGE, MaterialObjective, estimate, fixtures, ledger_sum, method_view,
    original_mvp, used,
)

EXTRA_TRIALS = 65


def replace_full(old, key, value):
    series = np.asarray(old[key])
    old[key] = np.asarray((series[0].item(), value)) if series.ndim == 1 else np.array([series[0], value])


def round_label(number):
    return "extension" if number == 1 else f"extension_round{number}"


def extend_one(root, target, snr, method, device, number):
    name = f"{target}_{snr}_{method}"
    path = root / "predictions" / f"{name}.npz"
    label = round_label(number)
    receipt = root / label / f"{name}.json"
    if receipt.exists():
        return
    with np.load(path, allow_pickle=False) as arr:
        previous = dict(arr)
    initial_status = int(previous["solver_status"])
    if initial_status > 0:
        write_json(receipt, {"received_stop": str(previous["stop"][-1]), "trials": 0,
                             "did_extend": False, "final_status": initial_status})
        return
    if (root / "sealed_predictions.json").exists():
        raise ValueError("formal predictions already sealed")
    with np.load(root / "legal" / "design.npz") as arr:
        n, gamma = int(arr["n"]), arr["gamma"]
    view = method_view(method)
    with np.load(root / "legal" / f"{target}.npz") as arr:
        data, sigma = arr[f"{view}_{snr}"], float(arr[f"{view}_sigma_{snr}"])
        raw, raw_sigma = arr[f"coded_{snr}"], float(arr[f"coded_sigma_{snr}"])
    stage = None
    if method in TWOSTAGE:
        stage_label = "passive" if method == "vvna_passive_cov" else "free"
        with np.load(root / "stage1" / f"{target}_{snr}_{stage_label}.npz") as arr:
            stage = dict(arr)
    model = fixtures(n, device=device)
    ledger = ledger_sum(model)
    objective = MaterialObjective(model, method, gamma, data, sigma, stage)
    start, cpu_start = perf_counter(), process_time()
    x = previous["x"][-1].ravel()
    values = objective.fun(x)
    starting_cost = float(.5 * (values @ values))
    new_points = []

    def on_accept(point, detail):
        new_points.append((point, {**detail, "mvp": original_mvp(model, ledger)}))

    answer = polish(objective.fun, objective.jac, x, MATERIAL_BOUNDS, max_nfev=EXTRA_TRIALS,
                    callback=on_accept, data_rows=len(values)-objective.penalty.shape[0], **TOLERANCE)
    elapsed, cpu = perf_counter() - start, process_time() - cpu_start
    if answer.cost > starting_cost * (1 + 1e-9):
        raise ArithmeticError(f"extension cost rose for {name}")
    improved = not np.array_equal(answer.x, x)
    archive = root / f"before_{label}" / path.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, archive)
    residual = max(previous["solve_state_residual_max"].item(), objective.max_state)
    if improved:
        forecasts = estimate(answer.x, fixtures(n, held=True, device=device), gamma)
        s_fit, h1, h2, audit, forecast_seconds, forecast_mvp = forecasts
        replace_full(previous, "x", answer.x.reshape(n, n, n))
        replace_full(previous, "s_fit", s_fit)
        replace_full(previous, "h1", h1)
        replace_full(previous, "h2", h2)
        replace_full(previous, "prediction_state_residual", audit)
        replace_full(previous, "prediction_seconds", previous["prediction_seconds"][-1] + forecast_seconds)
        replace_full(previous, "prediction_mvp", previous["prediction_mvp"][-1] + forecast_mvp)
        common_waves = np.array([coded(s, gamma[i]) for i, s in enumerate(s_fit)])
        error = take_upper(common_waves - raw)
        replace_full(previous, "train_coded_wave_sigma",
                     float(np.linalg.norm(real_rows(error)) / (raw_sigma * np.sqrt(NC))))
        predicted = common_waves if view == "coded" else (
            s_fit[:, ACTIVE[:, None], ACTIVE] if view == "fixed" else s_fit)
        error = take_upper(predicted - data)
        replace_full(previous, "training_wave_sigma",
                     float(np.linalg.norm(error) / (sigma * np.sqrt(2*error.size))))
    additional_mvp = original_mvp(model, ledger)
    replace_full(previous, "seconds", previous["seconds"][-1] + elapsed)
    replace_full(previous, "cpu_seconds", previous["cpu_seconds"][-1] + cpu)
    replace_full(previous, "charged_seconds", previous["seconds"][-1] + previous["prediction_seconds"][-1])
    replace_full(previous, "mvp", previous["mvp"][-1] + additional_mvp)
    replace_full(previous, "total_mvp", previous["mvp"][-1] + previous["prediction_mvp"][-1])
    replace_full(previous, "batch_mvp", previous["batch_mvp"][-1]
                 + used(model, ledger, "green_apply_calls") + used(model, ledger, "mps_cpu_c128_audit_batches"))
    replace_full(previous, "nfev", int(previous["nfev"][-1] + objective.count))
    replace_full(previous, "final_eval", int(previous["final_eval"][-1] + objective.count))
    replace_full(previous, "iterations", int(previous["iterations"][-1] + answer.nit))
    replace_full(previous, "optimality", float(answer.optimality))
    replace_full(previous, "stopping_optimality", float(answer.optimality))
    replace_full(previous, "objective", answer.cost)
    replace_full(previous, "stop", label + "_" + answer.stop)
    previous["solve_state_residual_max"] = residual
    previous["solver_status"] = int(answer.status)
    previous["extension_seconds"] = float(previous.get("extension_seconds", 0.)) + elapsed
    previous["extension_mvp"] = int(previous.get("extension_mvp", 0)) + additional_mvp
    previous["extension_nfev"] = int(previous.get("extension_nfev", 0)) + objective.count
    previous["solve_failed_state_trials"] = int(previous.get("solve_failed_state_trials", 0)) + objective.failed_state_trials
    if device == "mps":
        for key in ("mps_cpu_fallback_calls", "mps_cpu_c128_audit_rhs"):
            previous[key] = int(previous[key]) + used(model, ledger, key)
        previous["mps_driver_max_sample_bytes"] = max(
            int(previous["mps_driver_max_sample_bytes"]),
            *(item.ledger["mps_driver_bytes_sampled"] for item in model),
        )
    write_npz(path, **previous)
    if new_points:
        write_npz(root / f"{label}_trajectories" / path.name,
                  x=np.array([point for point, _ in new_points]),
                  **{key: np.array([item[key] for _, item in new_points])
                     for key in ("objective", "optimality", "mvp", "seconds", "cpu_seconds", "nfev")})
    write_json(receipt, {"did_extend": True, "trial_cap": EXTRA_TRIALS, "trials": objective.count,
                         "wall_s": elapsed, "cpu_s": cpu, "forward_vie_rhs": additional_mvp,
                         "accepted": int(answer.nit), "old_cost_replayed": starting_cost,
                         "final_cost": answer.cost, "final_status": int(answer.status),
                         "final_stop": answer.stop, "optimality": float(answer.optimality),
                         "attempts": answer.history, "inner": answer.quadratics})
    print(f"{label} {name}: {starting_cost:.6g} -> {answer.cost:.6g}, {objective.count} "
          f"evaluations, {elapsed:.1f}s, {answer.stop}", flush=True)


def schedule(root, workers, snrs, device, number):
    started = monotonic()
    waiting = list(product(TARGETS, snrs, METHODS))
    submitted = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        while waiting:
            next_pending = []
            for target, snr, method in waiting:
                path = root / "predictions" / f"{target}_{snr}_{method}.npz"
                previous_valid = number == 1 or (
                    root / round_label(number - 1) / path.with_suffix(".json").name).exists()
                if path.exists() and previous_valid:
                    submitted.append(executor.submit(extend_one, root, target, snr, method, device, number))
                else:
                    next_pending.append((target, snr, method))
            waiting = next_pending
            if waiting:
                sleep(8)
        for work in as_completed(submitted):
            work.result()
    print(f"extension queue completed in {monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    p.add_argument("--snrs", nargs="+", type=int, choices=SNRS, default=SNRS)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--round", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    schedule(args.artifacts, args.workers, args.snrs, args.device, args.round)
