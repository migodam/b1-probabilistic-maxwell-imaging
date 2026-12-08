"""Seal a single-frequency 20 s paired comparison on the archived legal inputs."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
PARENT = ROOT / ".artifacts/paper1_unified_benchmark_20261208"
sys.path.insert(0, str(HERE.parent / "paper1_unified_benchmark_20261208"))

import backend_fit as vector
import backend_tm as tm
from backend_models import PECBand, TEBand, source_modules
from rf_observation import TE_CASES, VECTOR_CASES

BASELINES = vector.METHODS
PROPOSALS = ("prsom", "dual", "takagi", "takagi_control")
VECTOR_ABLATION = ("prsom_fourier",)
FAMILIES = ("classic", "strong", "te", "pec")
FRONT = "known_rf_matched"
REGIME = "R1"
ITERATIONS = 120
SECONDS = 20.
TE_GRID = 64
PEC_GRID = 14
FIT_BAND = 1


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".partial.json")
    draft.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draft.replace(path)


def write_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".partial.npz")
    np.savez_compressed(draft, **arrays)
    draft.replace(path)


def save_basis(path, diagnostics):
    for index, basis in enumerate(diagnostics.get("selected_bases", ())):
        if basis:
            write_arrays(path.with_name(f"{path.stem}_band{index}.npz"), **basis)
    for index, basis in enumerate(diagnostics.get("bases", ())):
        selected = diagnostics.get("selected_bases", ())
        if basis and (index >= len(selected) or basis["basis"].shape != selected[index]["basis"].shape):
            write_arrays(path.with_name(f"{path.stem}_band{index}_terminal.npz"), **basis)
    if diagnostics.get("anchor") is not None:
        write_arrays(path.with_name(f"{path.stem}_anchor.npz"), material_anchor=diagnostics["anchor"])


def center_observation(case):
    source = vector.load_backend_observation(case, REGIME, FRONT, PARENT / "rf")
    index = slice(FIT_BAND, FIT_BAND+1)
    return replace(source, maps=source.maps[index], **{
        key: getattr(source, key)[index]
        for key in ("z_background", "zero_impedance", "effective_impedance", "reserve_load",
                    "wave", "sigma", "series", "compensation", "bridge", "tail", "anchors",
                    "anchor_wave", "anchor_sigma", "frequencies")
    })


def vector_rig(case):
    stamp = perf_counter()
    obs = center_observation(case)
    if case in TE_CASES:
        band = TEBand(TE_GRID, float(obs.frequencies[0]), obs.z_background[0])
    else:
        band = PECBand(PEC_GRID, "T100", obs.z_background[0], vector.load_3d_metadata(case))
    return obs, band, perf_counter() - stamp


def vector_id(case, method):
    return f"{case}__{REGIME}__{FRONT}__full__{method}"


def vector_fit(case, method, observation, band, setup, out, seconds, iterations):
    name = vector_id(case, method)
    record = out / "vector_online" / f"{name}.json"
    candidate = record.with_suffix(".npz")
    if record.is_file():
        previous = json.loads(record.read_text())
        if (previous["budget_s"], previous["iteration_limit"]) != (seconds, iterations):
            raise ValueError(f"Budget changed for {name}. Use a different output path.")
        return previous
    work0 = band.interaction_counts.copy()
    clock = vector.Clock(seconds)
    objective = vector.Objective([band], observation, clock)
    instrument = Counter()
    material = np.zeros_like(objective.low)
    error, details, diagnostics = None, {}, {}
    try:
        initial = objective.trial(material)
        objective.audit(material, initial, 0)
        if method == "dbim":
            stop = vector.dbim_fit(objective, material, initial, iterations)
        elif method in BASELINES:
            stop = vector.split_fit(objective, material, initial, method, iterations)
        elif method.startswith("prsom"):
            from prsom import prsom_fit

            _, details, diagnostics = prsom_fit(objective, material, initial, iterations, mode=method)
            stop = details["stop"]
        else:
            from material_subspace import vector_fit as material_fit

            stop = material_fit(objective, material, initial, iterations, method=method, instrument=instrument)
    except vector.Deadline:
        stop = "wall limit"
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        stop = "numerical failure"
    wall, cpu = clock.elapsed(), process_time() - clock.cpu
    result = {
        "mother": case, "regime": REGIME, "calibration": FRONT, "method": method, "model": "full",
        "status": "no candidate" if objective.best is None else "failed" if error else "fit",
        "stop": stop, "error": error, "budget_s": seconds, "iteration_limit": iterations,
        "wall_s": wall, "cpu_s": cpu, "setup_wall_s": setup, "state_calls": objective.state_calls,
        "reciprocal_tangent_calls": objective.tangent_calls, "history": objective.trace,
        "interaction_work": dict(band.interaction_counts - work0),
        "method_details": {**details, "material_step": dict(instrument)},
        "chart": "33×33" if case in TE_CASES else "normalized", "grid": band.grid_shape[0],
        "science_frequency": observation.frequencies.tolist(),
        "source_observation": f"{case}__R1 / T100",
        "science_observation_protocol": "native_five", "science_sigma": objective.sigma[:, :, 0].tolist(),
    }
    if objective.best is not None:
        material, selected = objective.best
        result["paid_candidate_s"] = objective.snapshot_times[-1]
        result["training_rms_sigma"] = float(np.linalg.norm(selected[2]))
        result["selected_iteration"] = [p["iteration"] for p in objective.trace if p.get("selected")][-1]
        write_arrays(candidate, material=material, train_wave=np.asarray(selected[3]),
                     observation=objective.waves, sigma=objective.sigma,
                     trace_material=np.asarray(objective.snapshots), trace_seconds=objective.snapshot_times)
        save_basis(out / "current_basis" / candidate.name, diagnostics)
    write_json(record, result)
    return result


def tm_packet(mod, family, out):
    saved = PARENT / "backends/tm/legal"
    files = saved / f"{family}.npz", saved / f"{family}_oracle.npz"
    if not all(path.is_file() for path in files):
        files = tm.prepare_legal(mod, family, out / "tm")
    return tuple(mod.read_npz(path) for path in files)


def tm_rig(modules, train, oracle, index):
    mod, active, meter, physical = modules
    if np.linalg.norm(oracle["drift"][index]) > 1e-14:
        raise ValueError("A drifted target cannot enter the nominal paired comparison.")
    stamp = perf_counter()
    adapter, calibration = tm.prepared_front(mod, train, index, "oracle", oracle)
    native = tm.masked_front(adapter.link, adapter.block, adapter.shift, physical.PortMaxwellObservationBlock)
    block = active.active_state(native)
    tangent = tm.use_tangent(block, meter)
    return adapter, block, tangent, perf_counter() - stamp, calibration


def tm_fit(family, modules, train, index, rig, method, out, seconds, iterations):
    mod, _, _, _ = modules
    name = tm.stem(train, index, "oracle", method)
    record = out / "tm" / "online" / family / f"{name}.json"
    if record.is_file():
        previous = json.loads(record.read_text())
        if (previous["budget_s"], previous["iteration_limit"]) != (seconds, iterations):
            raise ValueError(f"Budget changed for {name}. Use a different output path.")
        return previous
    adapter, block, tangent, setup, calibration = rig
    measured = train["raw_target_fit"][index]
    background = block.absolute_background
    start_work = Counter(block.counts)
    budget = mod.Budget(seconds, iterations)
    empty = np.empty((0,) + measured.shape, dtype=complex)
    term = mod.RawTerm(empty, measured, float(train["raw_sigma"])**2, empty, offset=background)
    bounds = (float(train["material_box_real_upper"][index]), float(train["material_box_imag_upper"][index]))
    initial = np.zeros(mod.COARSE_SIDE**2, complex)
    prior = mod.TVPrior((mod.COARSE_SIDE,) * 2, mod.w2.TV_WEIGHT, mod.w2.TV_EPSILON)

    class TracedHistory(mod.History):
        def __init__(self):
            super().__init__(block, term, budget, bounds, prior)
            self.snapshots = []

        def audit(self, *args, **kwargs):
            former = self.best
            result = super().audit(*args, **kwargs)
            if self.best is not former:
                self.snapshots.append(self.best)
            return result

    history = TracedHistory()
    instrument = Counter()
    error, details, diagnostics = None, {}, {}
    try:
        if method == "dbim":
            stop = mod.dbim_gn(history, initial, None, update_nuisance_every=0)
        elif method in BASELINES:
            stop = mod.subspace_inverse(history, initial, None, measured - background,
                                        mod.SOLVERS[tm.METHODS.index(method)])
        elif method.startswith("prsom"):
            from prsom import prsom_fit_tm

            _, details, diagnostics = prsom_fit_tm(history, adapter.block, adapter.link, adapter.shift,
                                                    tm.FIT, measured, initial=initial, iterations=iterations,
                                                    mode=method)
            stop = details["stop"]
        else:
            from material_subspace import tm_fit as material_fit

            ports = np.ix_(tm.FIT, tm.FIT)
            stop = material_fit(history, initial, None, method=method, instrument=instrument,
                                tm_offset=adapter.link.A[ports],
                                tm_covariance=(train["covariance_rx"][ports], train["covariance_tx"][ports]))
    except mod.Deadline:
        stop = "wall limit"
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        stop = "numerical failure"
    wall, cpu = budget.elapsed(), budget.cpu_elapsed()
    work = dict(Counter(block.counts) - start_work)
    result = {
        "mother": str(train["material_ids"][index]), "scenario_index": index, "fit_id": name,
        "source_observation": str(train["observation_ids"][index]), "calibration": "oracle",
        "physics": "TM Classic" if family == "classic" else "TM Strong", "fit_grid": 32,
        "method": method, "status": "no candidate" if history.best is None else "failed" if error else "fit",
        "model": "full", "stop": stop, "error": error, "budget_s": seconds, "iteration_limit": iterations,
        "wall_s": wall, "cpu_s": cpu, "setup_wall_s": setup, "fixed_calibration_wall_s": calibration,
        "fit_ports": tm.FIT.tolist(), "held_ports": tm.HOLD.tolist(), "state_calls": work.get("state_calls", 0),
        "history": history.points, "phases": history.phases,
        "method_details": {**details, "material_step": dict(instrument)},
        "work": work, "reciprocal_tangent": tangent,
    }
    if history.best is not None:
        best = history.best
        draw = best.chi.reshape(mod.COARSE_SIDE, mod.COARSE_SIDE)
        dz = adapter.block.forward(best.chi)
        pred = adapter.link.predict(dz + adapter.shift)[np.ix_(tm.FIT, tm.FIT)]
        closure = float(np.linalg.norm(pred - background - best.point.delta) /
                        max(np.linalg.norm(best.point.delta), 1e-13))
        if closure > 2e-10:
            raise ArithmeticError(f"{name} failed original VNA wave closure: {closure:g}")
        result.update(masked_wave_closure_relative=closure, paid_candidate_s=best.wall,
                      selected_iteration=best.iteration, selected_phase=best.phase,
                      training_rms_sigma=float(np.sqrt(np.mean(abs(pred-measured)**2))/train["raw_sigma"]),
                      front_end=mod.w2.FRONTS[3])
        candidate = record.with_suffix(".npz")
        write_arrays(candidate, chi=draw, fit_Z_b=adapter.anchor_z, fit_nominal_Z_b=adapter.nominal_z,
                     fit_link_a=adapter.link.A, fit_link_t=adapter.link.T, fit_link_d=adapter.link.D,
                     fit_predicted_latent_delta=dz, train_wave=pred, observation=measured,
                     sigma=train["raw_sigma"], trace_material=np.asarray([p.chi for p in history.snapshots]),
                     trace_seconds=np.asarray([p.wall for p in history.snapshots]))
        save_basis(out / "current_basis" / candidate.name, diagnostics)
    write_json(record, result)
    return result


def rotate(values, index):
    k = index % len(values)
    return values[k:] + values[:k]


def show(record):
    print(record["mother"], record["method"], record["stop"],
          f'{record["wall_s"]:.2f}s', record.get("training_rms_sigma"), record.get("error") or "", flush=True)


def run(args):
    out = args.out.resolve()
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot
    reserve_mac_memory_slot("Port–Maxwell PR-SOM 单频匹配反演")

    with threadpool_limits(limits=1), tm.legacy_sources() as modules:
        for family in args.families:
            if family in ("classic", "strong"):
                train, oracle = tm_packet(modules[0], family, out)
                count = 4 if family == "classic" else 5
                methods = tuple(m for m in args.methods if m not in VECTOR_ABLATION)
                if not methods:
                    continue
                for k in range(count):
                    if args.cases and str(train["material_ids"][k]) not in args.cases:
                        continue
                    rig = tm_rig(modules, train, oracle, k)
                    for method in rotate(methods, k):
                        show(tm_fit(family, modules, train, k, rig, method, out, args.seconds, args.iterations))
            else:
                cases = TE_CASES if family == "te" else VECTOR_CASES
                for k, case in enumerate(cases):
                    if args.cases and case not in args.cases:
                        continue
                    obs, band, setup = vector_rig(case)
                    for method in rotate(args.methods, k):
                        show(vector_fit(case, method, obs, band, setup, out, args.seconds, args.iterations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--methods", nargs="+", choices=BASELINES+PROPOSALS+VECTOR_ABLATION,
                        default=BASELINES+PROPOSALS+VECTOR_ABLATION)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
