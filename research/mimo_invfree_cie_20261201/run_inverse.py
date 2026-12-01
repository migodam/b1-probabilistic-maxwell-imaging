"""Run paired online inversions. This entry point accepts no scoring directory."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.optimize import minimize

from inverse_methods import ARMS, Fit
from native_cie import NATIVE_ARMS, NATIVE_OPTIONS, run_native

OPTIONS = dict(
    chi_initial=0.0, chi_upper=20.0, prior_smooth=0.0, prior_tv=0.0,
    current_rtol=2e-8, max_fft_iterations=24, profile_sweeps=5,
    profile_pgtol=2e-7, profile_damping=1e-5, profile_line_search_steps=9,
    opt_pgtol=1e-8, opt_ftol=1e-11, opt_max_line_search=20, opt_maxiter=1000,
)
PUBLIC_KEYS = (
    "observation_id", "object_id", "domain_width", "coarse_side", "wavenumber",
    "port_positions", "Goo", "d_nominal", "raw_obs", "rx_coupling",
    "incident_amplitude", "raw_sigma", "noise_fraction",
)
OUTPUT_VERSION = 2


class DeadlineReached(Exception):
    pass


class ReplayTargetReached(Exception):
    pass


def parse_json(payload):
    return json.loads(payload.item())


def atomic_npz(path, **arrays):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_public(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in PUBLIC_KEYS}
    if str(data["observation_id"]) != path.stem:
        raise ValueError(f"Observation ID does not match filename {path}")
    if np.asarray(data["rx_coupling"]).ndim == 0:
        data["rx_coupling"] = np.full(len(data["d_nominal"]), data["rx_coupling"])
    return data


def run_arm(public, arm, options, seconds, d_oracle=None, cpu_seconds=None,
            replay_stop_iteration=None):
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    fit = Fit(public, arm, options, d_oracle=d_oracle)
    initial = fit.starting_point()
    bounds = fit.bounds()
    latest = None
    latest_x = None
    best = None
    best_early = None
    trajectory = []
    budget_checks = dict(optimizer_evaluations=0, evaluated_after_deadline=0,
                         admission_rejected_after_deadline=0)
    provisional_iter = 0
    optimize_result = None

    def elapsed():
        return time.perf_counter() - wall_start, time.process_time() - cpu_start

    def at_deadline():
        wall, cpu = elapsed()
        return wall >= seconds or (cpu_seconds is not None and cpu >= cpu_seconds)

    def record(v, result, iteration):
        nonlocal best, best_early
        val, gradient, audit, d, b, k, h = result
        lo, hi = np.asarray(bounds).T
        wall, cpu = elapsed()
        if wall >= seconds or (cpu_seconds is not None and cpu >= cpu_seconds):
            budget_checks["admission_rejected_after_deadline"] += 1
            raise DeadlineReached
        metrics = dict(audit, iteration=iteration, wall_seconds=wall, cpu_seconds=cpu,
                       projected_gradient_inf=float(np.max(abs(v - np.clip(v - gradient, lo, hi)))))
        trajectory.append(metrics)
        state = dict(chi=v[:fit.n].copy(), d=d.copy(), b_pred=b.copy(), K_pred=k.copy(),
                     H_pred=h.copy(), metrics=metrics)
        if best is None or val < best["metrics"]["objective"]:
            best = state
        if wall <= seconds / 2 and (cpu_seconds is None or cpu <= cpu_seconds / 2):
            if best_early is None or val < best_early["metrics"]["objective"]:
                best_early = state
        if arm == "raw_profile":
            fit.profile_d = d.copy()
        if iteration == replay_stop_iteration:
            raise ReplayTargetReached

    def value_gradient(v):
        nonlocal latest, latest_x
        if latest_x is not None and np.array_equal(latest_x, v):
            return latest[0], latest[1]
        if at_deadline():
            raise DeadlineReached
        budget_checks["optimizer_evaluations"] += 1
        result = fit.evaluate(v)
        if at_deadline():
            budget_checks["evaluated_after_deadline"] += 1
            raise DeadlineReached
        latest_x, latest = v.copy(), result
        return result[0], result[1]

    def on_accepted(v):
        nonlocal provisional_iter
        if latest_x is None or not np.array_equal(latest_x, v):
            value_gradient(v)
        if at_deadline():
            raise DeadlineReached
        provisional_iter += 1
        record(v, latest, provisional_iter)

    reason = "completed"
    error = None
    try:
        budget_checks["optimizer_evaluations"] += 1
        latest = fit.evaluate(initial)
        latest_x = initial.copy()
        if at_deadline():
            budget_checks["evaluated_after_deadline"] += 1
            raise DeadlineReached
        record(initial, latest, 0)
        optimize_result = minimize(
            value_gradient, initial, jac=True, method="L-BFGS-B", bounds=bounds,
            callback=on_accepted,
            options=dict(maxiter=options["opt_maxiter"], ftol=options["opt_ftol"],
                         gtol=options["opt_pgtol"], maxls=options["opt_max_line_search"]),
        )
        reason = str(optimize_result.message)
    except ReplayTargetReached:
        reason = "technical_replay_iteration"
    except DeadlineReached:
        reason = "wall_deadline" if elapsed()[0] >= seconds else "cpu_deadline"
    except (FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
        reason = "numerical_failure"
        error = repr(exc)
    wall, cpu = elapsed()
    info = dict(
        status=("OK" if best is not None and error is None else
                "NUMERICAL_FAILURE_WITH_STATE" if best is not None else "NO_VALID_CANDIDATE"),
        observation_id=str(public["observation_id"]), object_id=str(public["object_id"]),
        arm=arm, time_limit_wall_seconds=seconds, time_limit_cpu_seconds=cpu_seconds,
        wall_seconds=wall, cpu_seconds=cpu, stop_reason=reason, error=error,
        optimizer_iterations=provisional_iter, budget_checks=budget_checks,
        scipy_status=optimize_result.status if optimize_result is not None else None,
        scipy_success=bool(optimize_result.success) if optimize_result is not None else None,
        method_counts=dict(fit.numerical), physics_counts=dict(fit.current.count),
        highest_current_residual=fit.current.max_relative_residual,
        max_profile_projected_gradient=fit.profile_pg_max if arm == "raw_profile" else None,
        Kobs_condition_if_explicit=fit.initial_condition,
        selection="Lowest in-arm objective among completed, physically audited L-BFGS-B accepted iterates",
        selected=best["metrics"] if best is not None else None,
        selected_half=best_early["metrics"] if best_early is not None else None,
        trajectory=trajectory, options=options,
    )
    def state_arrays(state, prefix):
        if state is None:
            return {}
        return {prefix + key: value for key, value in state.items() if key != "metrics"}
    arrays = state_arrays(best, "")
    if "chi" in arrays:
        arrays["chi"] = arrays["chi"].reshape(fit.current.side, fit.current.side)
    half = state_arrays(best_early, "half_")
    if "half_chi" in half:
        half["half_chi"] = half["half_chi"].reshape(fit.current.side, fit.current.side)
    arrays.update(half)
    return info, arrays


def pair_task(spec):
    path, out, oracle_dir, order, options, seconds, cpu_seconds = spec
    public = load_public(path)
    input_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    finished = {}
    for arm in order:
        destination = out / path.stem / f"{arm}.npz"
        destination.parent.mkdir(exist_ok=True, parents=True)
        d_oracle = None
        oracle_sha = None
        if arm in ("oracle", "oracle_native"):
            if oracle_dir is None:
                raise ValueError("The Oracle arm needs --oracle-dir")
            oracle_path = oracle_dir / f"{path.stem}.npz"
            oracle_sha = hashlib.sha256(oracle_path.read_bytes()).hexdigest()
            with np.load(oracle_path, allow_pickle=False) as oracle:
                d_oracle = np.asarray(oracle["d_true"], complex).copy()
        identity = [OUTPUT_VERSION, input_sha, oracle_sha, options, seconds, cpu_seconds,
                    NATIVE_OPTIONS if arm in NATIVE_ARMS else None]
        if destination.exists():
            with np.load(destination, allow_pickle=False) as old:
                info = parse_json(old["receipt"])
            if info["resume_identity"] != identity:
                raise ValueError(f"Incompatible frozen run already exists at {destination}")
        else:
            runner = run_native if arm in NATIVE_ARMS else run_arm
            info, arrays = runner(public, arm, options, seconds, d_oracle=d_oracle,
                                  cpu_seconds=cpu_seconds)
            info["resume_identity"] = identity
            atomic_npz(destination, receipt=json.dumps(info, allow_nan=False), **arrays)
        finished[arm] = [
            info["status"], info["optimizer_iterations"],
            round(info["wall_seconds"], 3), item_or_none(info["selected"], "raw_relative_fit"),
        ]
    return path.stem, finished


def item_or_none(d, name):
    return None if d is None else d.get(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-dir", type=Path, required=True)
    p.add_argument("--oracle-dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--cpu-seconds", type=float)
    p.add_argument("--manifest", type=Path, help="Text file of allowed public observation IDs")
    p.add_argument("--select", action="append", default=[], help="Match an online ID glob, repeatable")
    p.add_argument("--arms", nargs="+", choices=ARMS + NATIVE_ARMS, default=ARMS + NATIVE_ARMS)
    args = p.parse_args()
    if args.select and args.manifest is not None:
        p.error("select either explicit glob(s) or a frozen manifest")
    if not args.select and args.manifest is None:
        p.error("one of --select or --manifest is required")
    if args.manifest is not None:
        ids = args.manifest.read_text().splitlines()
        paths = sorted({args.public_dir / f"{line.strip()}.npz" for line in ids if line.strip()})
    else:
        paths = sorted({path for pattern in args.select for path in args.public_dir.glob(pattern + ".npz")})
    if not paths or not all(path.is_file() for path in paths):
        p.error("online selection is empty or incomplete")
    args.output.mkdir(parents=True, exist_ok=True)
    args.arms = tuple(dict.fromkeys(args.arms))
    spec = []
    for path in paths:
        # Cyclic order is a deterministic function of the public observation ID.
        offset = int.from_bytes(hashlib.sha256(path.stem.encode()).digest()[:2], "big") % len(args.arms)
        order = args.arms[offset:] + args.arms[:offset]
        spec.append((path, args.output, args.oracle_dir, order, OPTIONS, args.seconds, args.cpu_seconds))
    metadata = dict(
        os=platform.platform(), processor=platform.processor(), numpy=np.__version__,
        scipy=scipy.__version__, workers=args.workers,
        env={key: os.environ.get(key) for key in ("VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS")},
        time_scope="Wall and process CPU include all arm setup, FFT/dense solves, nuisance solving and audits. Exclude shared disk reads and result serialization.",
        total_observations=len(paths), total_arm_jobs=len(paths) * len(args.arms),
        arms=list(args.arms), wall_budget_seconds=args.seconds, cpu_budget_seconds=args.cpu_seconds,
    )
    meta = args.output / "schedule.json"
    if meta.exists() and json.loads(meta.read_text()) != metadata:
        p.error("Schedule metadata differs from the frozen run")
    meta.write_text(json.dumps(metadata, indent=2) + "\n")
    start = time.perf_counter()
    if args.workers == 1:
        for job in spec:
            key, receipt = pair_task(job)
            print(json.dumps({"observation_id": key, "arms": receipt}), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(pair_task, job) for job in spec]
            for job in as_completed(jobs):
                key, receipt = job.result()
                print(json.dumps({"observation_id": key, "arms": receipt}), flush=True)
    print(json.dumps({"current_batch_wall_seconds": time.perf_counter() - start}), flush=True)


if __name__ == "__main__":
    main()
