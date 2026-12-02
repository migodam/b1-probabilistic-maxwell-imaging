"""Run frozen paired analytic basins and read out exact-physics candidates."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time

import numpy as np
import scipy
from scipy.optimize import minimize

from basin_irwri import ExtendedWaves, adjoint, material_prox, run_irwri


ROOT = Path(__file__).resolve().parent
DEFAULT_REFERENCE = ROOT.parent.parent / "operator_fixedpoint_isp_20261202" / "basin"
HASHES = {
    "slab": "297898c8e520bcc9d7083457bd4d0812576db15f149571b165d4e7c5d6350d44",
    "cylinder": "52c78e02bcfa5a5256fa3d9c3908d2e6c57111457799191d7c053e4649e52065",
}
ARMS = {"dbim": None}
ARMS.update({f"{label}_l{value:g}": (value, tv) for label, tv in (
    ("irwri", 0.), ("tv", .001)) for value in (.1, 1., 10.)})


def verify_fixed_points(op, truth, analytic, data):
    discrete, current, jac = op.forward(truth, tangent=True)
    field = op.inc + op.G @ current
    linear_residual = op.identity - op.contrast(truth) * op.G
    source_defect = np.linalg.norm(current - op.contrast(truth) * field) / np.linalg.norm(op.inc)
    results = []
    for penalty, tv in (value for value in ARMS.values() if value):
        method = ExtendedWaves(op, discrete, penalty, tv)
        shift_sign = np.sign(truth[0] - truth[1]) * np.array([1., -1.])
        jac_real = np.concatenate((jac.real.reshape(-1, 2), jac.imag.reshape(-1, 2)))
        rhs = method.data_norm**2 * method.tv_weight * shift_sign
        data_shift = jac_real @ np.linalg.solve(jac_real.T @ jac_real, rhs)
        shifted_d = (data_shift[:data.size] + 1j * data_shift[data.size:]).reshape(data.shape)
        shifted_s = np.linalg.solve(adjoint(linear_residual), -(adjoint(op.R) @ shifted_d)
                                    / (method.wave_weight * method.data_norm)**2)
        fixed = method.step(truth, shifted_d, shifted_s)
        zero = method.step(truth, np.zeros_like(data), np.zeros_like(current))
        matrix, vector = method.wave_system(truth, shifted_d, shifted_s)
        ls_defect = np.linalg.norm(adjoint(matrix) @ (matrix @ fixed.current - vector))
        results.append(dict(penalty=penalty, tv=tv,
                            fixed_material_abs=float(np.linalg.norm(fixed.material - truth)),
                            fixed_current_rel=float(np.linalg.norm(fixed.current - current)
                                                    / np.linalg.norm(current)),
                            fixed_data_shift_abs=float(np.linalg.norm(fixed.shifted_data - shifted_d)),
                            fixed_source_shift_abs=float(np.linalg.norm(fixed.shifted_source - shifted_s)),
                            wave_ls_gradient_abs=float(ls_defect),
                            zero_shift_first_material_abs=float(np.linalg.norm(zero.material - truth)),
                            data_shift_abs=float(np.linalg.norm(shifted_d)),
                            source_shift_abs=float(np.linalg.norm(shifted_s))))
    expected = dict(continuum_data_replay_rel=float(np.linalg.norm(analytic(truth) - data)
                                                   / np.linalg.norm(data)),
                    green_truth_data_rel=float(np.linalg.norm(discrete - data) / np.linalg.norm(data)),
                    green_truth_wave_relative=float(source_defect), fixed_point=results)
    assert expected["green_truth_data_rel"] < 2e-8
    assert expected["continuum_data_replay_rel"] < 2e-12
    assert source_defect < 1e-11
    for row in results:
        assert max(row[name] for name in ("fixed_material_abs", "fixed_current_rel",
                                          "wave_ls_gradient_abs")) < 1e-9
    return expected


def verify_material(upper):
    rng = np.random.default_rng(119)
    errors = []
    constraint = {
        "type": "ineq",
        "fun": lambda x: np.array([x[2] - x[0] + x[1], x[2] + x[0] - x[1]]),
        "jac": lambda x: np.array([[-1., 1., 1.], [1., -1., 1.]]),
    }
    for trial in range(48):
        curvature = np.exp(rng.uniform(-2, 2, 2))
        center = rng.uniform(-1, 2, 2) * upper
        if trial % 4 == 0:
            center[1] = center[0] + .04
        correlation = curvature * center
        tv = np.exp(rng.uniform(-3, 2))
        selected = material_prox(curvature, correlation, upper, tv, np.zeros(2))

        def objective(x):
            return .5 * (curvature * (x[:2] - center)**2).sum() + tv * x[2]

        def gradient(x):
            return np.r_[curvature * (x[:2] - center), tv]

        opt = minimize(objective, [0., 0., 0.], method="SLSQP", jac=gradient,
                       bounds=[(0., bound) for bound in upper] + [(0., None)],
                       constraints=[constraint], options={"ftol": 1e-11})
        # Recompute the true TV objective rather than a numerically approximate epigraph.
        ref = np.clip(opt.x[:2], 0., upper)
        val = objective(np.r_[selected, abs(selected[0] - selected[1])])
        refval = objective(np.r_[ref, abs(ref[0] - ref[1])])
        assert abs(val - refval) <= 2e-8 * max(1., abs(val))
        errors.append(abs(val - refval))
    return dict(cases=len(errors), max_objective_abs=float(max(errors)))


def scan(case, data, folder, reference):
    from experiment import CAPS, DATA_TOL, MATERIAL_TOL, NSTART, STEPS
    from experiment import best_in_prefix, classify, material_error, write_json
    from methods import run

    label = folder.name
    elapsed_wall, elapsed_cpu = perf_counter(), process_time()
    seeds = np.stack(np.meshgrid(np.linspace(0., case.op.upper[0], NSTART),
                                 np.linspace(0., case.op.upper[1], NSTART), indexing="ij"), axis=-1)
    old_path = reference / label / "metrics.csv"
    with old_path.open() as file:
        old_exact = [r for r in csv.DictReader(file) if r["method"] == "dbim"]
    assert len(old_exact) == NSTART**2
    for row in old_exact:
        np.testing.assert_array_equal(seeds[int(row["i"]), int(row["j"])],
                                      [float(row["seed_core"]), float(row["seed_shell"])])

    rows, traces, duals = [], {}, {}
    arm_order = list(ARMS)
    for ii, jj in np.ndindex(seeds.shape[:2]):
        i, j = int(ii), int(jj)
        seed = seeds[i, j]
        rotation = (i * NSTART + j) % len(arm_order)
        for arm in arm_order[rotation:] + arm_order[:rotation]:
            if arm == "dbim":
                records, costs = run(case.op, data, seed, "dbim",
                                     wall_cap=CAPS[-1], data_tolerance=9e-8, max_steps=STEPS)
            else:
                records, costs, dual = run_irwri(case.op, data, seed, *ARMS[arm],
                                                wall_cap=CAPS[-1], data_tolerance=9e-8,
                                                max_steps=STEPS)
                duals[f"{arm}_{i}_{j}"] = np.asarray(dual)
            h = np.asarray([(*r[:-1], *r[-1]) for r in records])
            traces[f"{arm}_{i}_{j}"] = h
            terminal = np.asarray(costs["terminal"])
            last = h[-10:, 3:]
            stable = costs["stop"] == "dbim_line_stalled" or (
                len(last) >= 10 and np.max(np.linalg.norm(last - last[-1], axis=-1)) <= 1e-5)
            row = dict(arm=arm, i=i, j=j, seed_core=seed[0], seed_shell=seed[1],
                       truth_seed=np.array_equal(seed, case.truth),
                       stable=stable, terminal_core=terminal[0], terminal_shell=terminal[1],
                       terminal_matrel=material_error(terminal, case),
                       terminal_mismatch=float(h[np.flatnonzero(np.all(h[:, 3:] == terminal, axis=1))[-1], 2]),
                       **{key: value for key, value in costs.items() if key != "terminal"})
            for coordinate, clock in enumerate(("wall", "cpu")):
                for index, cap in enumerate(CAPS):
                    p = best_in_prefix(h, coordinate, cap)
                    err = material_error(p[3:], case)
                    key = f"{clock}_{index}"
                    row.update({f"{key}_class": classify(err, p[2], stable and costs[clock] <= cap
                                                         and np.linalg.norm(p[3:] - terminal) <= 1e-5),
                                f"{key}_mismatch": p[2], f"{key}_matrel": err,
                                f"{key}_core": p[3], f"{key}_shell": p[4],
                                f"{key}_audits_after_start": int(np.count_nonzero(h[:, coordinate] <= cap) - 1)})
            rows.append(row)
        if j == NSTART - 1:
            print(label, "completed start rows", i + 1, "/", NSTART, flush=True)
    bench = dict(wall=perf_counter() - elapsed_wall, cpu=process_time() - elapsed_cpu)
    write_json(folder / "scan_overhead_inclusive.json", bench)
    selected = {}
    norm = np.linalg.norm(data)
    for row in rows:
        q = np.asarray([row["wall_2_core"], row["wall_2_shell"]])
        if np.all(np.isfinite(q)):
            z_green = case.op.forward(q)[0]
            z_cont = case.reference(q)
            row["continuum_mismatch"] = float(np.linalg.norm(z_cont - data) / norm)
            row["green_continuum_delta"] = float(np.linalg.norm(z_cont - z_green) / norm)
            row["continuum_accepts"] = bool(row["continuum_mismatch"] <= DATA_TOL
                                            and row["wall_2_matrel"] <= MATERIAL_TOL)
            for index, name in enumerate(("core", "shell")):
                row[f"{name}_abs_error"] = abs(q[index] - case.truth[index])
            selected[f"{row['arm']}_{row['i']}_{row['j']}"] = np.stack([z_green, z_cont])
        else:
            for key in ("continuum_mismatch", "green_continuum_delta", "core_abs_error",
                        "shell_abs_error"):
                row[key] = np.nan
            row["continuum_accepts"] = False
    with (folder / "metrics.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(folder / "audits.npz", **traces)
    np.savez_compressed(folder / "defects.npz", **duals)
    np.savez_compressed(folder / "selected_ports.npz", observation=data, **selected)
    np.savez_compressed(folder / "starts.npz", starts=seeds, upper=case.op.upper, truth=case.truth,
                        volume=case.volume)
    summarize(case, folder, reference)


def summarize(case, folder, reference):
    from experiment import CAPS, DATA_TOL, MATERIAL_TOL, NSTART, STEPS, write_json

    with (reference / folder.name / "metrics.csv").open() as stream:
        historic_count = sum(r["method"] == "dbim" and r["wall_2_class"] == "1"
                             for r in csv.DictReader(stream))
    with (folder / "metrics.csv").open() as stream:
        rows = []
        bool_keys = {"continuum_accepts", "truth_seed", "stable"}
        str_keys = {"arm", "stop", "projection_ranks"}
        int_keys = {"i", "j", "forward_solves"}
        for row in csv.DictReader(stream):
            rows.append({
                key: value == "True" if key in bool_keys else value if key in str_keys else
                int(value) if key in int_keys or key.endswith("_class") else float(value)
                for key, value in row.items()
            })
    assert len(rows) == NSTART**2 * len(ARMS)
    bench_path = folder / "scan_overhead_inclusive.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else None
    arm_sums = {key: sum(row[key] for row in rows) for key in ("wall", "cpu")}
    report = dict(case=case.name, starts_per_arm=int(NSTART**2), historic_dbim=historic_count,
                  original_truth=case.truth.tolist(), raw_benchmark=bench,
                  per_arm_total=arm_sums,
                  caps_seconds=CAPS, max_updates=STEPS, arms={},
                  platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                  omp_threads=os.environ.get("OMP_NUM_THREADS"),
                  accelerate_threads=os.environ.get("VECLIB_MAXIMUM_THREADS"),
                  openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"))
    arm_rows = {arm: [row for row in rows if row["arm"] == arm] for arm in ARMS}
    baseline_success = {(row["i"], row["j"]) for row in arm_rows["dbim"] if row["continuum_accepts"]}
    for arm, items in arm_rows.items():
        successes = {(r["i"], r["j"]) for r in items if r["continuum_accepts"]}
        report["arms"][arm] = dict(
            penalty_tv=ARMS[arm],
            **{f"{clock}_counts": [sum(r[f"{clock}_{idx}_class"] == 1 for r in items)
                                   for idx in range(3)] for clock in ("wall", "cpu")},
            continuum_success=len(successes),
            continuum_success_excluding_truth=sum(r["continuum_accepts"] and not r["truth_seed"]
                                                  for r in items),
            continuum_disagreement=sum(r["continuum_accepts"] != (r["wall_2_class"] == 1)
                                       for r in items),
            recovered_new_vs_dbim=[list(map(int, x)) for x in sorted(successes - baseline_success)],
            misses_vs_dbim=[list(map(int, x)) for x in sorted(baseline_success - successes)],
            wall_2_wrong_material_low_residual=sum(r["wall_2_class"] == 2 for r in items),
            stable_wrong=sum(r["stable"] and r["terminal_mismatch"] > DATA_TOL
                             and r["terminal_matrel"] > MATERIAL_TOL for r in items),
            stops={stop: sum(r["stop"] == stop for r in items)
                   for stop in sorted({r["stop"] for r in items})},
            max_green_continuum_delta=float(np.nanmax([r["green_continuum_delta"] for r in items])),
            **{f"median_{key}": float(np.nanmedian([r[key] for r in items])) for key in (
                "wall", "cpu", "wall_2_mismatch", "wall_2_matrel", "wall_2_audits_after_start",
                "forward_solves", "core_abs_error", "shell_abs_error")},
        )
    report["paired_tv_effect"] = {}
    for penalty in (.1, 1., 10.):
        plain = {(r["i"], r["j"]) for r in arm_rows[f"irwri_l{penalty:g}"]
                 if r["continuum_accepts"]}
        regularized = {(r["i"], r["j"]) for r in arm_rows[f"tv_l{penalty:g}"]
                       if r["continuum_accepts"]}
        report["paired_tv_effect"][str(penalty)] = dict(
            new_successes=len(regularized - plain), lost_successes=len(plain - regularized))
    report["air_start"] = {}
    with np.load(folder / "audits.npz") as paths, np.load(folder / "defects.npz") as defects:
        for arm, items in arm_rows.items():
            key = f"{arm}_0_0"
            row = next(r for r in items if r["i"] == r["j"] == 0)
            h = paths[key]
            best = np.array([row["wall_2_core"], row["wall_2_shell"]])
            info = dict(selected_material=best.tolist(), independent_fit=row["continuum_mismatch"],
                        raw_terminal=[row["terminal_core"], row["terminal_shell"]])
            if key in defects.files:
                stamps = h[:, 0] <= CAPS[-1]
                good = h[stamps]
                last = defects[key][np.count_nonzero(stamps) - 1]
                info.update(distinct_audited_materials=len(np.unique(good[:, 3:], axis=0)),
                            last_completed_iteration=int(last[0]),
                            last_completed_aux_fit=float(last[1]),
                            last_completed_source_defect=float(last[2]),
                            last_completed_scaled_data_dual=float(last[3]),
                            last_completed_scaled_source_dual=float(last[4]))
            report["air_start"][arm] = info
    report = json.loads(json.dumps(report, default=lambda value: value.item()))
    write_json(folder / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def extend(case, data, folder):
    from experiment import DATA_TOL, MATERIAL_TOL, best_in_prefix, material_error, write_json
    from methods import run

    # Same three diagnostic starts as the previous 900 ms continuation.
    nearest = np.stack(np.meshgrid(*(np.linspace(0., x, 13) for x in case.op.upper),
                                   indexing="ij"), axis=-1).reshape(-1, 2)
    distance = np.linalg.norm((nearest - case.truth) / case.op.upper, axis=-1)
    distance[distance < 1e-12] = np.inf
    seeds = {
        "near_truth_offset": np.clip(case.truth + [.09, -.12], 0., case.op.upper),
        "nearest_nontruth_grid": nearest[distance.argmin()],
        "far_grid": case.op.upper * [.75, .25],
    }
    outputs, traces, duals = [], {}, {}
    for label, seed in seeds.items():
        for arm, parameters in ARMS.items():
            if parameters is None:
                records, costs = run(case.op, data, seed, "dbim", wall_cap=.90,
                                     data_tolerance=9e-8, max_steps=2400)
            else:
                records, costs, dual = run_irwri(case.op, data, seed, *parameters,
                                                wall_cap=.90, data_tolerance=9e-8, max_steps=2400)
                duals[f"{label}_{arm}"] = np.asarray(dual)
            h = np.asarray([(*r[:-1], *r[-1]) for r in records])
            traces[f"{label}_{arm}"] = h
            p = best_in_prefix(h, 0, .90)
            matrel = material_error(p[3:], case)
            fit = np.linalg.norm(case.reference(p[3:]) - data) / np.linalg.norm(data)
            outputs.append(dict(seed=label, initial=seed.tolist(), arm=arm,
                                selected=p[3:].tolist(), matrel=matrel,
                                green_mismatch=p[2], continuum_mismatch=fit,
                                succeeds=bool(fit <= DATA_TOL and matrel <= MATERIAL_TOL),
                                **costs))
    write_json(folder / "extension.json", outputs)
    np.savez_compressed(folder / "extension_audits.npz", **traces)
    np.savez_compressed(folder / "extension_defects.npz", **duals)
    print(case.name, "extended 21 paired runs completed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--case", choices=("all", "slab", "cylinder"), default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "basin")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--verify-only", action="store_true")
    phase.add_argument("--extension", action="store_true")
    phase.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    reference = args.reference_root.resolve()
    sys.path.insert(0, str(reference))
    from analytic import cylinder, slab
    from experiment import write_json
    from methods import Green

    for label, build in (("slab", slab), ("cylinder", cylinder)):
        if args.case not in ("all", label):
            continue
        clock, cpu = perf_counter(), process_time()
        path = reference / label / "observation.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[label]:
            raise RuntimeError(f"Unexpected observation hash for {label}")
        parent_audit = json.loads((reference / label / "qualification.json").read_text())
        if not parent_audit["upper_bound_qualified"]:
            raise RuntimeError(f"{label} original qualification missing")
        with np.load(path) as cached:
            op = Green(*(cached[key] for key in ("G", "R", "incident", "labels", "degrees")))
            data, truth, volume = (cached[key] for key in ("data", "truth", "volume"))
        case = build()
        for key in ("G", "R", "inc"):
            np.testing.assert_allclose(getattr(op, key), getattr(case.op, key), atol=5e-14, rtol=5e-13)
        np.testing.assert_array_equal(truth, case.truth)
        np.testing.assert_array_equal(volume, case.volume)
        case.op = op
        geometry = dict(wall=perf_counter() - clock, cpu=process_time() - cpu)
        folder = args.out / label
        folder.mkdir(parents=True, exist_ok=True)
        if args.summarize_only:
            summarize(case, folder, reference)
            continue
        audit = verify_fixed_points(op, truth, case.reference, data)
        audit["material_quadratic_tv"] = verify_material(op.upper)
        audit["shared_load_and_geometry"] = geometry
        write_json(folder / "qualification.json", audit)
        print(label, "qualified", flush=True)
        if args.extension:
            extend(case, data, folder)
        elif not args.verify_only:
            scan(case, data, folder, reference)


if __name__ == "__main__":
    main()
