"""Replay the same TE fit with and without reuse of the accepted trial state."""

import argparse
import cProfile
import inspect
import json
from pathlib import Path
import pstats
from statistics import median

from run import (Grid, Model, N_INVERSE, REPO, inverse, material_basis,
                 material_model, polarization_solve)
import numpy as np


def profile_run(evaluate):
    profiler = cProfile.Profile()
    profiler.runcall(evaluate)
    stats = pstats.Stats(profiler)
    by_function = stats.stats

    def source(func, cumulative):
        filename = inspect.getsourcefile(func)
        key = (filename, func.__code__.co_firstlineno, func.__name__)
        return by_function[key][3 if cumulative else 2]

    def scipy_lu(function):
        return sum(v[3] for (name, _, f), v in by_function.items()
                   if name.endswith("/_decomp_lu.py") and f == function)

    profile = {
        "material_lu_factor_s": scipy_lu("lu_factor"),
        "material_lu_triangular_solve_s": scipy_lu("lu_solve"),
        "material_matrix_assembly_and_bookkeeping_s": source(polarization_solve, False),
        "model_setup_and_feedback_assembly_excluding_port_solve_s": source(Model.__init__, False),
        "port_small_solve_s": source(Model.port_inverse, True),
    }
    assert profile["material_lu_factor_s"] > 0 and profile["material_lu_triangular_solve_s"] > 0
    profile["remaining_python_and_array_operations_s"] = stats.total_tt - sum(profile.values())
    profile["profiled_total_s"] = stats.total_tt
    return profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path,
                        default=REPO/".artifacts/port_maxwell_inversion_bench_20261206/te2d")
    parser.add_argument("--repetitions", type=int, default=9)
    args = parser.parse_args()
    directory = args.directory
    saved = np.load(directory/"observations_and_reconstructions.npz")
    grid = Grid(N_INVERSE)
    basis = material_basis("ellipse", N_INVERSE)
    empty = saved["empty_impedance"]
    observed = saved["ellipse_high_observed"]
    held_clean = saved["ellipse_high_clean"]
    mask = np.ones(len(saved["train_rows"]), bool)
    arms = [(arm, cache) for arm in ("fixed", "schur") for cache in (False, True)]
    runs = {f"{arm}_reuse{int(cache)}": [] for arm, cache in arms}

    def evaluate(arm, cache):
        return inverse(grid, basis, empty, 8., arm, mask, observed, reuse_trial=cache)

    original, original_path, _, _ = evaluate("fixed", False)
    original_states = np.array([r["coefficients"] for r in original_path])
    physical, material = material_model(grid, basis, empty, 8., "schur")
    held_indices = saved["held_rows"], saved["held_columns"]
    for rep in range(args.repetitions):
        offset = rep % len(arms)
        for arm, cache in arms[offset:] + arms[:offset]:
            coef, states, stop, cost = evaluate(arm, cache)
            comparable = np.allclose([r["coefficients"] for r in states], original_states,
                                     rtol=1e-10, atol=1e-10)
            assert comparable
            clean = held_clean[held_indices]
            physical_wave = [physical.evaluate(material @ s["coefficients"])[0][held_indices]
                             for s in states]
            held_error = np.linalg.norm(np.array(physical_wave)-clean, axis=1)/np.linalg.norm(clean)
            first_5pct = next(i for i, error in enumerate(held_error) if error <= .05)
            runs[f"{arm}_reuse{int(cache)}"].append({
                "stop": stop,
                "coefficient_max_abs_difference": float(np.max(np.abs(original-coef))),
                "final_physical_held": float(held_error[-1]),
                "reached_5pct_wall_s": states[first_5pct]["wall_s"],
                "reached_5pct_material_rhs": states[first_5pct]["material_rhs"],
                **cost,
            })
    profiles = {f"{arm}_reuse{int(cache)}": profile_run(lambda: evaluate(arm, cache))
                for arm, cache in arms}
    summary = {label: {k: median(r[k] for r in series)
                       for k in ("wall_s", "cpu_s", "material_lu", "material_rhs", "port_lu",
                                 "reached_5pct_wall_s", "reached_5pct_material_rhs")}
               for label, series in runs.items()}
    result = {"observation": "pmtebridge20261206_ellipse_high_n54_disk8x8_t6_h2_noise01",
              "grid": N_INVERSE, "repetitions": args.repetitions,
              "medians": summary, "profile_one_pass_each": profiles, "all_timings": runs}
    (directory/"trial_state_reuse_profile.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"medians": summary, "profile_one_pass_each": profiles}, indent=2))


if __name__ == "__main__":
    main()
