"""Five matched full-wave inverse arms. This process reads only legal inputs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time, sleep

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import LinearOperator

from contract import (
    ACTIVE, ACTIVE_UPPER, BUDGETS, DEFAULT_ARTIFACTS, FIT_FREQS, FREQUENCIES,
    MATERIAL_BOUNDS, METHODS, NC, SNRS, TARGETS, coded, corresponding_real_jac,
    held_probe_response, packed, real_jac, real_rows, take_upper, write_json, write_npz,
)
from physics import Fixture

FINAL_CAP = 120
FAST_CAP = 40
POLISH_CAP = 65
LOW_BANDS = ((1, 7), (2, 9))
TOLERANCE = {"ftol": 1e-5, "xtol": 1e-4, "gtol": 1e-6}
TWOSTAGE = ("vvna_free_unweighted", "vvna_passive_cov")


@lru_cache(maxsize=2)
def fixtures(n, held=False, device="cpu"):
    freqs = FREQUENCIES if held else FIT_FREQS
    factory = Fixture
    if device == "mps":
        from mps_physics import MPSFixture
        factory = MPSFixture
    return tuple(factory(n, f, held=held) for f in freqs)


def method_view(method):
    return {"fixed_na": "fixed", "ideal_full_array": "ideal"}.get(method, "coded")


def regularizer(n):
    """Common terminal penalty sqrt(.15)||x|| and sqrt(3)||Dx||."""
    grid = np.arange(n**3).reshape(n, n, n)
    left, right = [], []
    for axis in range(3):
        shifted = np.moveaxis(grid, axis, 0)
        left.append(shifted[:-1].ravel())
        right.append(shifted[1:].ravel())
    a, b = np.concatenate(left), np.concatenate(right)
    row = np.arange(len(a))
    difference = sparse.coo_matrix(
        (np.tile([-np.sqrt(3.), np.sqrt(3.)], (len(a), 1)).ravel(),
         (np.repeat(row, 2), np.column_stack((a, b)).ravel())),
        shape=(len(a), n**3))
    return sparse.vstack((np.sqrt(.15) * sparse.eye(n**3), difference), format="csr")


class MaterialObjective:
    def __init__(self, model, method, gamma, data, noise, stage):
        self.model, self.method = model, method
        self.data, self.gamma, self.noise, self.stage = data, gamma, noise, stage
        self.penalty = regularizer(model[0].n)
        self.penalty_t = self.penalty.T.tocsr()
        self.cache = [None] * len(model)
        self.count = 0
        self.max_state = 0.
        self.failed_state_trials = 0
        self.max_failed_state = 0.
        self.use_bands(len(model))

    def use_bands(self, count):
        self.count_bands = count
        self.current = None
        self.point = None
        self.snapshot = None

    def evaluate(self, x):
        if self.point is not None and np.array_equal(x, self.point):
            return self.current
        residual, factors, scattering = [], [], []
        for i, model in enumerate(self.model[:self.count_bands]):
            selected = ACTIVE if self.method == "fixed_na" else None
            s, ds, cache, error = model.evaluate(x, jac=True, cache=self.cache[i], selected=selected)
            self.cache[i] = cache
            if not np.isfinite(error) or error > 1e-5:
                self.failed_state_trials += 1
                self.max_failed_state = max(self.max_failed_state, error) if np.isfinite(error) else np.inf
                raise ArithmeticError(f"original Maxwell residual {error:g} at {FIT_FREQS[i]} GHz")
            self.max_state = max(self.max_state, error)
            if self.method in TWOSTAGE:
                whiten = self.stage["whiten"][i]
                transform = whiten if np.ndim(whiten) else None
                factor = real_jac(ds) * whiten if transform is None else real_jac(ds)
                r = packed(s) - self.stage["target"][i]
                r = whiten * r if transform is None else transform @ r
            elif self.method == "pm_one_stage":
                wave, jnet = coded(s, self.gamma[i], derivative=True)
                r = real_rows(take_upper(wave - self.data[i])) / self.noise
                factor, transform = real_jac(ds), corresponding_real_jac(jnet) / self.noise
            elif self.method == "fixed_na":
                wave = s[np.ix_(ACTIVE, ACTIVE)]
                ds = ds[ACTIVE[:, None], ACTIVE]
                r = real_rows(take_upper(wave - self.data[i])) / self.noise
                factor, transform = real_rows(ds[ACTIVE_UPPER]) / self.noise, None
            else:
                r = real_rows(take_upper(s - self.data[i])) / self.noise
                factor, transform = real_jac(ds) / self.noise, None
            residual.append(r)
            factors.append((factor, transform))
            scattering.append(s)
        sizes = [len(r) for r in residual]
        indices = np.cumsum([0, *sizes])
        root_n = np.sqrt(NC)
        p = np.concatenate([*residual, self.penalty @ x]) / root_n

        def mult(v):
            result = []
            for basis, weight in factors:
                result.append(basis @ v if weight is None else weight @ (basis @ v))
            return np.concatenate([*result, self.penalty @ v]) / root_n

        def trans(v):
            v = np.asarray(v).ravel()
            result = self.penalty_t @ v[indices[-1]:]
            for i, (basis, weight) in enumerate(factors):
                part = v[indices[i]:indices[i + 1]]
                result += basis.T @ (part if weight is None else weight.T @ part)
            return result / root_n

        self.count += 1
        op = LinearOperator((len(p), len(x)), matvec=lambda v: mult(v.ravel()),
                            rmatvec=trans, matmat=mult, dtype=float)
        self.point = x.copy()
        self.current = p, op
        self.snapshot = np.array(scattering)
        return self.current

    def fun(self, x):
        return self.evaluate(x)[0]

    def jac(self, x):
        return self.evaluate(x)[1]


def ledger_sum(model):
    out = Counter()
    for item in model:
        out.update(item.ledger)
    return out


def used(model, before, key):
    return sum(item.ledger[key] for item in model) - before[key]


def original_mvp(model, prior):
    return used(model, prior, "green_apply_rhs") + used(model, prior, "mps_cpu_c128_audit_rhs")


def estimate(x, model, gamma):
    started = perf_counter()
    before = ledger_sum(model)
    h1, h2, fit_s, state_res = [], None, [], []
    for i, fixture in enumerate(model):
        s, _, _, error = fixture.evaluate(x)
        state_res.append(error)
        if not np.isfinite(error) or error > 1e-5:
            raise ArithmeticError(f"sealed prediction original Maxwell residual {error:g}")
        if i < len(FIT_FREQS):
            fit_s.append(s[:16, :16])
            h1.append(held_probe_response(s, gamma[i]))
        else:
            h2 = coded(s[:16, :16], gamma[i])
    return (np.array(fit_s), np.array(h1), h2, max(state_res), perf_counter() - started,
            original_mvp(model, before))


def record(meta, x, prior, before, fitting, start, cpu_start, stage_s, stage_cpu, *, stop):
    cost, op = fitting.evaluate(x)
    gradient = op.rmatvec(cost)
    projected = np.clip(x - gradient, *MATERIAL_BOUNDS) - x
    return dict(x=x.copy(), seconds=stage_s + perf_counter() - start,
                cpu_seconds=stage_cpu + process_time() - cpu_start,
                mvp=original_mvp(fitting.model, before),
                batch_mvp=(used(fitting.model, before, "green_apply_calls") +
                           used(fitting.model, before, "mps_cpu_c128_audit_batches")),
                iterations=prior + int(getattr(meta, "nit", 0)),
                nfev=int(fitting.count), stop=stop,
                optimality=float(np.linalg.norm(projected, np.inf)),
                stopping_optimality=float(getattr(meta, "optimality", np.nan)),
                objective=float(.5 * (cost @ cost)))


def fit(root, name, snr, method, hybrid=False, device="cpu"):
    path = root / "predictions" / f"{name}_{snr}_{method}.npz"
    if path.exists():
        return
    with np.load(root / "legal" / "design.npz") as data:
        n, gamma = int(data["n"]), data["gamma"]
    view = method_view(method)
    with np.load(root / "legal" / f"{name}.npz") as data:
        waves = data[f"{view}_{snr}"]
        sigma = float(data[f"{view}_sigma_{snr}"])
        raw, raw_sigma = data[f"coded_{snr}"], float(data[f"coded_sigma_{snr}"])
    stage = None
    stage_time, stage_cpu, stage_cv_time = 0., 0., 0.
    if method in TWOSTAGE:
        which = "passive" if method == "vvna_passive_cov" else "free"
        with np.load(root / "stage1" / f"{name}_{snr}_{which}.npz") as pack:
            stage = dict(pack)
        stage_time, stage_cpu = stage["stats"][:, :2].sum(axis=0)
        stage_cv_time = float(stage["cv_shared_seconds"])
    acquisition = 12 * len(FIT_FREQS)
    model = fixtures(n, device=device)
    before = ledger_sum(model)
    objective = MaterialObjective(model, method, gamma, waves, sigma, stage)
    print(f"start {name} {snr} dB {method}", flush=True)
    started, cpu_started = perf_counter(), process_time()
    x = np.full(n**3, .025)
    earlier = 0
    history = []
    trace_x = []
    full_trf_cap = FAST_CAP if hybrid else FINAL_CAP
    for band_count, cap in (*LOW_BANDS, (len(FIT_FREQS), full_trf_cap)):
        objective.use_bands(band_count)
        final_band = band_count == len(FIT_FREQS)
        start_count = objective.count
        accepted = 0
        if final_band:
            entry = record(None, x, earlier, before, objective, started, cpu_started, stage_time,
                           stage_cpu, stop="full_band_entry")
            entry["final_eval"] = objective.count - start_count
            history.append(entry)
            trace_x.append(x.copy())

        def log_step(intermediate_result):
            nonlocal accepted
            accepted += 1
            if final_band:
                trace_x.append(intermediate_result.x.copy())
                history.append(record(intermediate_result, intermediate_result.x, earlier, before, objective,
                                      started, cpu_started, stage_time, stage_cpu, stop="accepted_update"))
                history[-1]["final_eval"] = objective.count - start_count
                history[-1]["iterations"] = earlier + accepted
            return None

        fit_result = least_squares(
            objective.fun, x, jac=objective.jac, bounds=MATERIAL_BOUNDS, method="trf",
            tr_solver="lsmr", tr_options={"maxiter": 28, "atol": 1e-5, "btol": 1e-5},
            max_nfev=cap, callback=log_step, **TOLERANCE,
        )
        x = fit_result.x
        if not final_band:
            earlier += accepted
    terminal = record(fit_result, x, earlier, before, objective, started, cpu_started, stage_time,
                      stage_cpu, stop=str(fit_result.message))
    terminal["final_eval"] = objective.count - start_count
    terminal["iterations"] = earlier + accepted
    eligible = [row for row in history if row["final_eval"] <= FAST_CAP]
    fast = eligible[-1] if eligible else terminal
    if terminal["final_eval"] <= FAST_CAP:
        fast = terminal.copy()
    else:
        fast = {**fast, "stop": "shared_40_trial_checkpoint"}
    stop_code = int(fit_result.status)
    if hybrid:
        from material_polish import polish

        before_polish_count = objective.count
        before_polish_iterations = terminal["iterations"]
        data_rows = len(objective.fun(x)) - objective.penalty.shape[0]
        polish_accepted = 0

        def save_polish(x_new, event):
            nonlocal polish_accepted
            polish_accepted += 1
            trace_x.append(x_new.copy())
            point = record(None, x_new, before_polish_iterations + polish_accepted, before, objective,
                           started, cpu_started, stage_time, stage_cpu, stop="accepted_box_gn_update")
            point["final_eval"] = objective.count - start_count
            history.append(point)

        polished = polish(objective.fun, objective.jac, x, MATERIAL_BOUNDS, max_nfev=POLISH_CAP,
                          data_rows=data_rows, callback=save_polish, **TOLERANCE)
        terminal = record(polished, polished.x, before_polish_iterations, before, objective, started,
                          cpu_started, stage_time, stage_cpu, stop=str(polished.stop))
        terminal["final_eval"] = objective.count - start_count
        stop_code = int(polished.status)
        write_json(root / "polish_trace" / path.with_suffix(".json").name,
                   {"before_polish_actual_evals": before_polish_count,
                    "trf_status": int(fit_result.status), "stop": polished.stop,
                    "accepted": int(polished.nit), "objective_before": fast["objective"],
                    "objective_after": polished.cost, "inner_quadratics": polished.quadratics,
                    "attempts": polished.history})
    held = fixtures(n, held=True, device=device)
    output = {"target": name, "snr": snr, "method": method, "stage1_seconds": stage_time,
              "stage1_wall_s_allocated_cv": stage_cv_time, "acquisition_seconds": acquisition,
              "solve_state_residual_max": objective.max_state, "solver_status": stop_code,
              "solve_failed_state_trials": objective.failed_state_trials,
              "solve_max_failed_state_residual": objective.max_failed_state,
              "optimizer_hybrid": hybrid, "device": device, "budget": BUDGETS,
              "continuation_accepted": earlier}
    forecasts = []
    for step in (fast, terminal):
        if forecasts and np.array_equal(step["x"], fast["x"]):
            forecasts.append(forecasts[-1])
        else:
            forecasts.append(estimate(step["x"], held, gamma))
    for key in terminal:
        output[key] = np.array([step[key] for step in (fast, terminal)])
    output["x"] = output["x"].reshape(len(BUDGETS), n, n, n)
    keys = ("s_fit", "h1", "h2", "prediction_state_residual", "prediction_seconds", "prediction_mvp")
    for i, field in enumerate(keys):
        output[field] = np.array([forecast[i] for forecast in forecasts])
    output["train_coded_wave_sigma"] = np.array([
        np.linalg.norm(real_rows(take_upper(np.array([coded(s, gamma[i]) for i, s in enumerate(ss)]) - raw)))
        / (raw_sigma * np.sqrt(NC)) for ss in output["s_fit"]])
    output["training_wave_sigma"] = np.array([
        np.linalg.norm(real_rows(take_upper(predicted - waves)))
        / (sigma * np.sqrt(2 * take_upper(waves).size))
        for ss in output["s_fit"] for predicted in [
            np.array([coded(s, gamma[i]) for i, s in enumerate(ss)]) if view == "coded" else (
                ss[:, ACTIVE[:, None], ACTIVE] if view == "fixed" else ss)]])
    output["charged_seconds"] = output["seconds"] + output["prediction_seconds"]
    output["fixture_shared_setup_seconds"] = sum(item.ledger["fixture_setup_wall_s"] for item in model)
    output["total_mvp"] = output["mvp"] + output["prediction_mvp"]
    if device == "mps":
        output["mps_cpu_c128_audit_rhs"] = used(model, before, "mps_cpu_c128_audit_rhs")
        output["mps_cpu_fallback_calls"] = used(model, before, "mps_cpu_fallback_calls")
        output["mps_driver_max_sample_bytes"] = max(item.ledger["mps_driver_bytes_sampled"] for item in (*model, *held))
    write_npz(path, **output)
    write_npz(root / "trajectories" / path.name,
              x=np.array(trace_x),
              **{key: np.array([step[key] for step in history]) for key in
                 ("seconds", "cpu_seconds", "final_eval", "iterations", "objective", "mvp", "optimality")})
    print(f"done {name} {snr} dB {method} {terminal['seconds']:.1f}s final-evals={terminal['final_eval']} "
          f"max defect={objective.max_state:.2e} stop={terminal['stop']}", flush=True)


def execute(root, workers, arms, target_filter, snr_filter, hybrid, device="cpu"):
    began = perf_counter()
    jobs = []
    for ni, snr in enumerate(snr_filter):
        for ti, name in enumerate(target_filter):
            rotate = (ti + ni) % len(arms)
            jobs.extend((name, snr, method) for method in (*arms[rotate:], *arms[:rotate]))
    submitted = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while jobs:
            ready, waiting = [], []
            for name, snr, method in jobs:
                legal = (root / "legal" / f"{name}.npz").exists()
                stage = method not in TWOSTAGE or (root / "stage1" /
                    f"{name}_{snr}_{'passive' if method == 'vvna_passive_cov' else 'free'}.npz").exists()
                (ready if legal and stage else waiting).append((name, snr, method))
            submitted.extend(pool.submit(fit, root, *job, hybrid, device) for job in ready)
            jobs = waiting
            if jobs:
                if perf_counter() - began > 3600:
                    raise TimeoutError("a legal observation or stage-one payload did not become available")
                sleep(3)
        failures = []
        for future in as_completed(submitted):
            try:
                future.result()
            except Exception as error:
                failures.append(repr(error))
                print(f"reconstruct failure {error!r}", flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} acquisitions or reconstructions failed")
    print(f"material queue elapsed {perf_counter()-began:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--arms", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--targets", nargs="+", default=TARGETS, choices=TARGETS)
    parser.add_argument("--snrs", nargs="+", type=int, default=SNRS, choices=SNRS)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    execute(args.artifacts, args.workers, args.arms, args.targets, args.snrs, args.hybrid, args.device)
