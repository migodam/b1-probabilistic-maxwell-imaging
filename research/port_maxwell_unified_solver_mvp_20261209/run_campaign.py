"""Run legal training and export original-scorer-compatible paid checkpoints."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
from time import perf_counter, process_time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

import solver
import campaign as previous
from backend_models import PECBand, TEBand, source_modules
from rf_models import unit_noise
from rf_observation import upper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
FAMILIES = previous.FAMILIES
NOISE = {"native": None, "mid": .001, "high": .01}


def duration_label(seconds):
    return f"{seconds:g}s"


def output_lane(root, grid, mode, noise):
    return root / f"main{grid}" if mode == "main" else root / "noise" / noise / f"grid{grid}"


def shared_packet(root, case, label, **arrays):
    path = root / "training_packets" / f"{case}__{label}.npz"
    if not path.is_file():
        previous.write_arrays(path, **arrays)
    return str(path.relative_to(root))


def rotate(methods, index):
    return methods[index % len(methods):] + methods[:index % len(methods)]


def apply_vector_noise(case, observation, label):
    if label == "native":
        return observation, None
    sigma = NOISE[label]
    draw = upper(unit_noise(case, 1, "target:0", len(observation.active_port_index)))
    native = observation.sigma[0, 0]
    return replace(observation, wave=observation.wave + (sigma - native) * draw[None, None],
                   sigma=np.full_like(observation.sigma, sigma)), draw


def apply_tm_noise(train, family, index, label):
    observed = train["raw_target_fit"][index]
    sigma = float(train["raw_sigma"])
    if label == "native":
        return observed, sigma, None
    factors = [np.linalg.cholesky(train[f"covariance_{axis}"]) for axis in ("state", "rx", "tx")]
    state, rx, tx = factors
    shape = len(state), len(rx), len(tx)
    seed = 2026120302 if family == "classic" else 2026120404
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 0]))
    if family == "classic":
        n = int(np.prod(shape))
        standard = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.)
        unit = (np.kron(state, np.kron(rx, tx)) @ standard).reshape(shape)
    else:
        standard = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.)
        unit = np.einsum("ai,bj,ck,ijk->abc", *factors, standard, optimize=True)
    ports = np.ix_(previous.tm.FIT, previous.tm.FIT)
    draw = unit[previous.tm.LAST][ports]
    target = NOISE[label]
    return observed + (target - sigma) * draw, target, draw


class Checkpoints:
    def __init__(self, cutoffs):
        self.cutoffs = cutoffs
        self.data = {}

    def put(self, wall, cpu, iteration, material, state):
        for cutoff in self.cutoffs:
            if wall <= cutoff:
                self.data[cutoff] = (wall, cpu, iteration, material, state)


def snapshot_details(prefix, terminal_s, terminal_cpu, stop, error, check, trace, linear, detail, clock_key):
    history = [row for row in trace if row[clock_key] <= prefix]
    attempted = [row for row in linear if row["started_s"] < prefix]
    completed = [row for row in attempted if row["finished_s"] <= prefix]
    shown = completed + [{k: row[k] for k in ("iteration", "started_s", "linear_method", "preconditioner",
                                               "requested_tolerance", "real_rows", "free_coordinates")}
                         | {"status": "in flight at cutoff"} for row in attempted[len(completed):]]
    capped = prefix < terminal_s
    prefix_error = None if capped else error
    status = "no candidate" if check is None else "failed" if prefix_error else "fit"
    if detail.get("initialize_finished_s", np.inf) > prefix:
        detail = {"requested": detail.get("requested")} if detail else {}
    return {"status": status, "stop": "wall limit" if capped else stop, "error": prefix_error,
            "wall_s": min(prefix, terminal_s), "cpu_s": None if capped else terminal_cpu,
            "parent_measured_wall_s": terminal_s, "parent_measured_cpu_s": terminal_cpu,
            "history": history, "linear_trace": shown, "start_details": detail,
            "linear_completed_solves": sum(row["status"] == "completed" for row in completed),
            "linear_iterations": sum(row["iterations"] for row in completed),
            "linear_completed_wall_s": sum(row["wall_s"] for row in completed if row["status"] == "completed"),
            "outer_attempts_with_linear_step": len({row["iteration"] for row in attempted}),
            "complete_original_wave_audits": sum("objective" in row for row in history),
            "paid_candidate_cpu_s": None if check is None else check[1],
            "cutoff_is_parent_trace_prefix": True}


def completed(files, iterations):
    if not all(path.is_file() for path in files.values()):
        return None
    record = json.loads(files[max(files)].read_text())
    if record["iteration_limit"] != iterations:
        raise ValueError(f"Iteration cap changed for {record['fit_id']}")
    return record


def vector_task(case, method, observation, band, setup, cutoffs, iterations, track, packet, label, slot):
    name = previous.vector_id(case, method)
    files = {t: track / duration_label(t) / "vector_online" / f"{name}.json" for t in cutoffs}
    existing = completed(files, iterations)
    if existing is not None:
        return existing
    clock = previous.vector.Clock(max(cutoffs))
    checkpoints = Checkpoints(cutoffs)

    class RecordedObjective(previous.vector.Objective):
        def audit(self, value, info, iteration, **kwargs):
            super().audit(value, info, iteration, **kwargs)
            if self.trace[-1]["selected"]:
                checkpoints.put(self.trace[-1]["wall_s"], process_time() - clock.cpu, iteration, value.copy(), info)

    objective = RecordedObjective([band], observation, clock)
    linear, start, error = [], {}, None
    work0 = band.interaction_counts.copy()
    try:
        stop = solver.vector_fit(objective, iterations, method, linear, start)
    except previous.vector.Deadline:
        stop = "wall limit"
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        stop, error = "numerical failure", f"{type(exc).__name__}: {exc}"
    wall, cpu = clock.elapsed(), process_time() - clock.cpu
    for prefix, path in files.items():
        check = checkpoints.data.get(prefix)
        record = snapshot_details(prefix, wall, cpu, stop, error, check, objective.trace, linear, start, "wall_s")
        if prefix == max(cutoffs):
            record.update(cpu_s=cpu, parent_overrun_s=max(0., wall - prefix),
                          parent_late_linear_calls=[row for row in linear if row["finished_s"] > prefix])
        record.update(mother=case, regime=previous.REGIME, calibration=previous.FRONT, method=method,
                      model="full", budget_s=prefix, iteration_limit=iterations, fit_id=name,
                      actual_run_budget_s=max(cutoffs), method_order_slot=slot, grid=band.grid_shape[0],
                      chart="33×33" if case in previous.TE_CASES else "normalized", setup_wall_s=setup,
                      source_observation=f"{case}__R1 / T100", training_packet=packet, noise_lane=label,
                      science_observation_protocol="native_five", science_sigma=objective.sigma[:, :, 0].tolist(),
                      science_frequency=observation.frequencies.tolist(),
                      fixed_calibration_wall_s=float(observation.seconds),
                      state_calls=objective.state_calls if prefix == max(cutoffs) else None,
                      reciprocal_tangent_calls=objective.tangent_calls if prefix == max(cutoffs) else None,
                      interaction_work=dict(band.interaction_counts - work0) if prefix == max(cutoffs) else {},
                      method_details={})
        if check is not None:
            paid, _, iteration, material, result = check
            record.update(paid_candidate_s=paid, selected_iteration=iteration, train_objective=result[0],
                          training_rms_sigma=float(np.linalg.norm(result[2])),
                          training_state_residual=max(float(state[2]) for state in result[1]))
            previous.write_arrays(path.with_suffix(".npz"), material=material, train_wave=np.asarray(result[3]),
                                  sigma=observation.sigma)
        previous.write_json(path, record)
    return record


def tm_task(family, modules, train, index, rig, method, cutoffs, iterations, track, packet, label,
            measured, sigma, slot):
    tm = previous.tm
    mod = modules[0]
    name = tm.stem(train, index, "oracle", method)
    files = {t: track / duration_label(t) / "tm" / "online" / family / f"{name}.json" for t in cutoffs}
    existing = completed(files, iterations)
    if existing is not None:
        return existing
    adapter, block, tangent, setup, calibration = rig
    budget = mod.Budget(max(cutoffs), iterations)
    checkpoints = Checkpoints(cutoffs)
    empty = np.empty((0,) + measured.shape, complex)
    bounds = (float(train["material_box_real_upper"][index]), float(train["material_box_imag_upper"][index]))
    prior = mod.TVPrior((mod.COARSE_SIDE,) * 2, mod.w2.TV_WEIGHT, mod.w2.TV_EPSILON)
    raw = mod.RawTerm(empty, measured, sigma**2, empty, offset=block.absolute_background)

    class RecordedHistory(mod.History):
        def audit(self, *args, **kwargs):
            old = self.best
            result = super().audit(*args, **kwargs)
            result.wall = budget.elapsed()
            self.points[-1]["wall_seconds"] = result.wall
            if result.wall >= budget.wall_seconds:
                self.best = old
                self.points[-1]["late_original_audit"] = True
                self.count["late_audits"] += 1
                raise mod.Deadline
            if self.best is not old:
                checkpoints.put(result.wall, budget.cpu_elapsed(), result.iteration, result.chi.copy(), result)
            return result

    history = RecordedHistory(block, raw, budget, bounds, prior)
    ports = np.ix_(tm.FIT, tm.FIT)
    cov = train["covariance_rx"][ports], train["covariance_tx"][ports]
    original_work = Counter(block.counts)
    linear, start, error = [], {}, None
    try:
        stop = solver.tm_fit(history, adapter, tm.FIT, method, linear, start, sigma, cov)
    except mod.Deadline:
        stop = "wall limit"
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        stop, error = "numerical failure", f"{type(exc).__name__}: {exc}"
    wall, cpu = budget.elapsed(), budget.cpu_elapsed()
    last_work = dict(Counter(block.counts) - original_work)
    exports = {}
    for prefix, path in files.items():
        check = checkpoints.data.get(prefix)
        record = snapshot_details(prefix, wall, cpu, stop, error, check, history.points, linear, start, "wall_seconds")
        if prefix == max(cutoffs):
            record.update(cpu_s=cpu, parent_overrun_s=max(0., wall - prefix),
                          parent_late_linear_calls=[row for row in linear if row["finished_s"] > prefix],
                          parent_late_original_audits=history.count["late_audits"],
                          parent_late_audit_trace=[point for point in history.points if point.get("late_original_audit")])
        record.update(mother=str(train["material_ids"][index]), scenario_index=index, fit_id=name,
                      method=method, source_observation=str(train["observation_ids"][index]),
                      model="full", calibration="oracle", budget_s=prefix, actual_run_budget_s=max(cutoffs),
                      iteration_limit=iterations, noise_lane=label, raw_sigma=sigma, science_sigma=sigma,
                      training_packet=packet, method_order_slot=slot,
                      physics="TM Classic" if family == "classic" else "TM Strong",
                      fit_grid=mod.COARSE_SIDE, setup_wall_s=setup, fixed_calibration_wall_s=calibration,
                      fit_ports=tm.FIT.tolist(), held_ports=tm.HOLD.tolist(),
                      state_calls=last_work.get("state_calls", 0) if prefix == max(cutoffs) else None,
                      work=last_work if prefix == max(cutoffs) else {}, reciprocal_tangent=tangent,
                      method_details={}, phases=history.phases if prefix == max(cutoffs) else [])
        if check is not None:
            paid, _, iteration, chi, result = check
            if paid not in exports:
                began = perf_counter()
                dz = adapter.block.forward(chi)
                pred = adapter.link.predict(dz + adapter.shift)[ports]
                difference = pred - block.absolute_background - result.point.delta
                closure = float(np.linalg.norm(difference) / max(np.linalg.norm(result.point.delta), 1e-13))
                exports[paid] = dz, pred, closure, perf_counter() - began
            dz, pred, closure, export_wall = exports[paid]
            record.update(paid_candidate_s=paid, selected_iteration=iteration, selected_phase=result.phase,
                          train_objective=result.objective, training_state_residual=result.state.relative_residual,
                          training_rms_sigma=float(np.sqrt(np.mean(abs(pred-measured)**2)) / sigma),
                          front_end=mod.w2.FRONTS[3], original_wave_export_wall_s=export_wall,
                          masked_wave_closure_relative=closure, masked_wave_closure_pass=closure <= 2e-10)
            previous.write_arrays(path.with_suffix(".npz"), chi=chi.reshape((mod.COARSE_SIDE,)*2),
                                  fit_Z_b=adapter.anchor_z, fit_nominal_Z_b=adapter.nominal_z,
                                  fit_link_a=adapter.link.A, fit_link_t=adapter.link.T, fit_link_d=adapter.link.D,
                                  fit_predicted_latent_delta=dz, train_wave=pred, sigma=sigma)
        previous.write_json(path, record)
    return record


def report(row, noise):
    print(row["mother"], row["method"], row.get("grid", row.get("fit_grid")), noise,
          row["stop"], f'{row["wall_s"]:.3f}s', row.get("training_rms_sigma"), row.get("error") or "", flush=True)


def run(args):
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot
    reserve_mac_memory_slot("统一材料求解器严格单线程配对")
    root = args.out.resolve()
    with threadpool_limits(limits=1), previous.tm.legacy_sources() as modules:
        for family in args.families:
            methods = args.methods
            if family in ("classic", "strong"):
                train, oracle = previous.tm_packet(modules[0], family, root)
                for k in range(4 if family == "classic" else 5):
                    name = str(train["scenario_ids"][k])
                    if args.cases and name not in args.cases and str(train["material_ids"][k]) not in args.cases:
                        continue
                    rig = previous.tm_rig(modules, train, oracle, k)
                    for label in args.noise_levels:
                        track = output_lane(root, 14, args.lane, label)
                        measured, sigma, draw = apply_tm_noise(train, family, k, label)
                        info = {} if draw is None else {"archived_unit_noise": draw}
                        packet = shared_packet(root, name, label, wave=measured, sigma=sigma,
                                               original=train["raw_target_fit"][k], **info)
                        for slot, method in enumerate(rotate(methods, k)):
                            row = tm_task(family, modules, train, k, rig, method, args.budgets, args.iterations,
                                          track, packet, label, measured, sigma, slot)
                            report(row, label)
                continue
            methods = tuple(m for m in methods if m != "zero_jacobi_loose")
            if not methods:
                continue
            cases = previous.TE_CASES if family == "te" else previous.VECTOR_CASES
            for grid in args.pec_grids if family == "pec" else (14,):
                for k, case in enumerate(cases):
                    if args.cases and case not in args.cases:
                        continue
                    start = perf_counter()
                    original = previous.center_observation(case)
                    band = (TEBand(previous.TE_GRID, float(original.frequencies[0]), original.z_background[0])
                            if family == "te" else PECBand(grid, "T100", original.z_background[0],
                                                          previous.vector.load_3d_metadata(case)))
                    setup = perf_counter() - start
                    for label in args.noise_levels:
                        track = output_lane(root, grid, args.lane, label)
                        observation, draw = apply_vector_noise(case, original, label)
                        info = {} if draw is None else {"archived_unit_noise": draw}
                        packet = shared_packet(root, case, label, wave=observation.wave, sigma=observation.sigma,
                                               original=original.wave, **info)
                        for slot, method in enumerate(rotate(methods, k)):
                            row = vector_task(case, method, observation, band, setup, args.budgets, args.iterations,
                                              track, packet, label, slot)
                            report(row, label)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--methods", nargs="+", choices=solver.METHODS,
                        default=solver.PRIMARY + ("zero_jacobi_loose",))
    parser.add_argument("--budgets", nargs="+", type=float, default=(12., 20.))
    parser.add_argument("--pec-grids", nargs="+", type=int, default=(14, 20))
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--noise-levels", nargs="+", choices=tuple(NOISE), default=("native",))
    parser.add_argument("--lane", choices=("main", "noise"), default="main")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.budgets = tuple(sorted(set(args.budgets)))
    if min(args.budgets) <= 0. or args.iterations < 1:
        parser.error("Positive cutoffs and iteration cap are required")
    if args.lane == "main" and tuple(args.noise_levels) != ("native",):
        parser.error("Use the separate noise lane for changed observation variance")
    if os.environ.get("PM_MAXWELL_METAL") == "1":
        parser.error("Online timing uses the common single-thread CPU operator")
    run(args)


if __name__ == "__main__":
    main()
