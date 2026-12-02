"""Recoverability gate, paired starts, then offline scoring and plotting."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import scipy
from scipy.optimize import least_squares

from analytic import slab, cylinder
from methods import (as_real_jac, cayley, current_step, material_step,
                     real_vector, run, WaveProjection)


FOLDER = Path(__file__).resolve().parent
METHODS = ("dbim", "cie", "cayley", "rrr")
CAPS = (.025, .075, .20)
DATA_TOL = 1e-7
MATERIAL_TOL = 1e-5
NSTART = 13
STEPS = 200


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def material_error(point, case):
    return float(np.linalg.norm((point - case.truth) * np.sqrt(case.volume))
                 / np.linalg.norm(case.truth * np.sqrt(case.volume)))


def qualify(case, data):
    start_wall, start_cpu = perf_counter(), process_time()
    op = case.op
    scale = np.linalg.norm(data)
    pred, current, jac = op.forward(case.truth, tangent=True)
    delta = 1e-5
    perturb = np.eye(2) * delta
    finite_diff = np.stack([(op.forward(case.truth + d)[0] -
                             op.forward(case.truth - d)[0]) / (2 * delta)
                            for d in perturb], axis=-1)
    singular = np.linalg.svd(as_real_jac(jac) / scale, compute_uv=False)
    project = WaveProjection(op, pred, .5)
    minus, plus = project.lift(current)
    relation = float(np.linalg.norm(minus - cayley(op.contrast(case.truth), .5) * plus)
                     / np.linalg.norm(minus))
    proj_phys = project.physical(minus, plus)
    proj_mat, mat_q = project.material(minus, plus, case.truth)
    defect = max(float(np.linalg.norm(proj_phys[0] - minus) / np.linalg.norm(minus)),
                 float(np.linalg.norm(proj_phys[1] - plus) / np.linalg.norm(plus)),
                 float(np.linalg.norm(proj_mat[0] - minus) / np.linalg.norm(minus)),
                 float(np.linalg.norm(proj_mat[1] - plus) / np.linalg.norm(plus)),
                 material_error(mat_q, case))
    current_defects = {}
    for arm in ("cie", "cayley"):
        fit = current_step(op, pred, op.contrast(case.truth), current, .5, .5, arm, True)
        coordinate = material_step(op, fit, case.truth, .5, .5, arm)
        current_defects[arm] = max(material_error(coordinate, case),
                                   float(np.linalg.norm(fit - current) / np.linalg.norm(current)))
    # A true witness records original Maxwell residual, independent continuum
    # residual, and both full trf recovery paths.
    bounds = (np.zeros(2), op.upper)
    truth_offset = np.clip(case.truth + [.09, -.12], *bounds)
    seeds = [truth_offset] + [op.upper * x for x in (
        np.array([.05, .05]), np.array([.5, .5]), np.array([.95, .95]),
        np.array([.05, .95]), np.array([.95, .05]))]
    restarts = []
    for seed in seeds:
        wall_0, cpu_0 = perf_counter(), process_time()
        ans = least_squares(lambda p: real_vector(op.forward(p)[0] - data) / scale,
                            seed, jac=lambda p: as_real_jac(op.forward(p, tangent=True)[2]) / scale,
                            bounds=bounds, max_nfev=200, ftol=1e-13, gtol=1e-13, xtol=1e-13)
        start_seed = seed.tolist()
        fit = float(np.linalg.norm(op.forward(ans.x)[0] - data) / scale)
        err = material_error(ans.x, case)
        continuum_fit = float(np.linalg.norm(case.reference(ans.x) - data) / scale)
        restarts.append(dict(seed=start_seed, endpoint=ans.x.tolist(), matrel=err,
                             fit=fit, continuum_fit=continuum_fit, nfev=ans.nfev,
                             njev=ans.njev, cpu=process_time() - cpu_0,
                             wall=perf_counter() - wall_0, status=ans.status,
                             success=(fit <= DATA_TOL and err <= MATERIAL_TOL)))
    truth_fit = float(np.linalg.norm(pred - data) / scale)
    farther = np.maximum(np.array([0, 0]), np.minimum(op.upper, [
        [.8, 1.1], [.85 * op.upper[0], .8 * op.upper[1]],
        [case.truth[0], .85 * op.upper[1]]]))
    checks = [{"point": p.tolist(), "relative_port_discrepancy": float(
        np.linalg.norm(op.forward(p)[0] - case.reference(p)) / np.linalg.norm(case.reference(p)))}
              for p in farther]
    rel_diff = float(np.linalg.norm(finite_diff - jac) / np.linalg.norm(jac))
    eligible = ((truth_fit < 2e-8) and min(singular) > 1e-6 and rel_diff < 2e-6
                and relation < 1e-10 and defect < 1e-10 and max(current_defects.values()) < 1e-10
                and restarts[0]["success"])
    return dict(
        name=case.name, truth=case.truth.tolist(), green_truth_fit=truth_fit,
        independent_continuum_checks=checks, continuum_tail_relative=case.cylinder_tail_relative,
        singular=singular.tolist(), jac_fd_relative=rel_diff, wave_truth_defect=relation,
        material_and_physical_projection_truth_defect=defect, cie_truth_defects=current_defects,
        upper_bound_qualified=eligible, recovers=sum(q["success"] for q in restarts),
        restarts=restarts, qualification_wall=perf_counter() - start_wall,
        qualification_cpu=process_time() - start_cpu,
        host=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
    )


def best_in_prefix(history, index, cap):
    reached = history[history[:, index] <= cap]
    if not len(reached):
        return np.full(history.shape[1], np.nan)
    return reached[np.argmin(reached[:, 2])]


def classify(error, fit, stabilize=False):
    if not np.isfinite(fit):
        return 0
    if error <= MATERIAL_TOL and fit <= DATA_TOL:
        return 1
    if fit <= DATA_TOL:
        return 2
    if stabilize:
        return 3
    return 4


def scan(case, data, out):
    rows, traces = [], {}
    for i, u in enumerate(np.linspace(0., case.op.upper[0], NSTART)):
        for j, v in enumerate(np.linspace(0., case.op.upper[1], NSTART)):
            for method in METHODS:
                seed = np.array([u, v])
                history, costs = run(case.op, data, seed, method, wall_cap=CAPS[-1],
                                     data_tolerance=9e-8, max_steps=STEPS)
                h = np.array([(*r[:-1], *r[-1]) for r in history])
                traces[f"{method}_{i}_{j}"] = h
                point_best = best_in_prefix(h, 0, CAPS[-1])
                point_final = np.array(costs["terminal"])
                terminal_fit = float(np.linalg.norm(case.op.forward(point_final)[0] - data)
                                     / np.linalg.norm(data))
                # Last ten material points qualify for the observed stability gate.
                last = h[-10:, 3:]
                stable = costs["stop"] == "dbim_line_stalled" or (
                    len(last) >= 10 and np.max(np.linalg.norm(last - last[-1], axis=-1)) <= 1e-5)
                row = dict(method=method, i=i, j=j, seed_core=u, seed_shell=v,
                           selected_core=point_best[3], selected_shell=point_best[4],
                           selected_mismatch=point_best[2], selected_matrel=material_error(point_best[3:], case),
                           terminal_fit=terminal_fit, terminal_matrel=material_error(point_final, case),
                           terminal_stable=stable, stable_wrong=stable and terminal_fit > DATA_TOL
                           and material_error(point_final, case) > MATERIAL_TOL,
                           terminal_core=point_final[0], terminal_shell=point_final[1],
                           **{k: v for k, v in costs.items() if k != "terminal"})
                for coordinate, label in enumerate(("wall", "cpu")):
                    for index, cap in enumerate(CAPS):
                        p = best_in_prefix(h, coordinate, cap)
                        err = material_error(p[3:], case)
                        key = f"{label}_{index}"
                        row[f"{key}_class"] = classify(err, p[2], stable and
                            costs[label] <= cap and np.linalg.norm(p[3:] - point_final) <= 1e-5)
                        row[f"{key}_mismatch"] = p[2]
                        row[f"{key}_matrel"] = err
                rows.append(row)
        print(case.name, "finished seed-grid row", i + 1, "of", NSTART, flush=True)
    with (out / "metrics.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / "audits.npz", **traces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("qualify", "scan"))
    parser.add_argument("--case", choices=("all", "slab", "cylinder"), default="all")
    args = parser.parse_args()
    for label, make in (("slab", slab), ("cylinder", cylinder)):
        if args.case not in ("all", label):
            continue
        model_wall, model_cpu = perf_counter(), process_time()
        case = make()
        data = case.reference(case.truth)
        geometry = dict(geometry_wall=perf_counter() - model_wall,
                        geometry_cpu=process_time() - model_cpu)
        out = FOLDER / label
        out.mkdir(exist_ok=True)
        witness_path = out / "qualification.json"
        if args.phase == "qualify":
            write_json(witness_path, qualify(case, data) | geometry)
            np.savez_compressed(out / "observation.npz", data=data, G=case.op.G, R=case.op.R,
                                incident=case.op.inc, labels=case.op.labels,
                                degrees=case.op.upper, truth=case.truth, volume=case.volume)
        else:
            if not json.loads(witness_path.read_text())["upper_bound_qualified"]:
                raise RuntimeError(f"{label} did not pass recoverability qualification")
            with np.load(out / "observation.npz") as frozen:
                np.testing.assert_array_equal(data, frozen["data"])
                np.testing.assert_array_equal(case.op.G, frozen["G"])
            scan(case, data, out)


if __name__ == "__main__":
    main()
