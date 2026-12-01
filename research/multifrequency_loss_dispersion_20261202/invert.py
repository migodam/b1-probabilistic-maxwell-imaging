"""Projected distorted-Born iterations with true full-wave line search."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
from sys import platform

if platform == "darwin":
    import resource

import numpy as np
from scipy import linalg, sparse

from design import (AMPLITUDE, BUDGET, DELTA_LEVELS, FREQ, H, HELD_R, HELD_S,
                    IMAGE_SHAPE, NAMES, SCALE_X, TRAIN_R, TRAIN_S, UPPER_X,
                    ImageBasis, fractions, make_waves, material_columns,
                    observation_id, score_material)
from observe import A, B_LEVELS, C, ENDPOINT_FLAT, delta_key, write_json
from roi_wave import WindowWave


def reg_matrix(nparam):
    ny, nx = IMAGE_SHAPE
    i = np.arange(ny*nx).reshape(ny, nx)
    source = np.concatenate((i[:, :-1].ravel(), i[:-1, :].ravel()))
    target = np.concatenate((i[:, 1:].ravel(), i[1:, :].ravel()))
    row = np.tile(np.arange(len(source)), 2)
    col = np.concatenate((source, target))
    vals = np.repeat([1, -1], len(source))
    grad = sparse.csr_matrix((vals, (row, col)), shape=(len(source), i.size))
    square = 0.00012 / (i.size*nparam) * sparse.eye(i.size)
    square += 0.003 / (len(source)*nparam) * (grad.T @ grad)
    return sparse.block_diag([square]*nparam).toarray()


class Problem:
    def __init__(self, waves, basis, bands, y, law, reference):
        self.waves = waves
        self.bands = np.asarray(bands, int)
        self.basis = basis
        self.y = y[self.bands][:, TRAIN_R][:, :, TRAIN_S]
        self.law = law
        self.reference_norm = reference * np.sqrt(self.y.size)
        self.nparam = len(SCALE_X[law])
        self.reg = reg_matrix(self.nparam)
        self.upper = np.repeat(UPPER_X[law] / SCALE_X[law], basis.ncoef)
        self.calls = 0
        self.factors = 0
        self.forward_rhs = 0
        self.transpose_rhs = 0

    def node_contrast(self, x, idx):
        cm = material_columns(FREQ[idx], self.law)
        return self.basis.to_nodes(cm @ x.reshape(self.nparam, -1))

    def evaluate(self, x, derivative):
        pred = np.empty(self.y.shape, complex)
        tangents = []
        for j, i in enumerate(self.bands):
            op = self.waves[i]
            q = self.node_contrast(x, i)
            nonzero = np.any(q)
            actual_factor = nonzero or (derivative and op._background_lu is None)
            self.calls += 1
            self.factors += int(actual_factor)
            self.forward_rhs += len(TRAIN_S) * int(nonzero)
            self.transpose_rhs += len(TRAIN_R) * int(derivative)
            d, _, jnode = op.solve(q, source_indices=TRAIN_S, receiver_indices=TRAIN_R,
                                   derivative_indices=self.basis.ids if derivative else None)
            pred[j] = AMPLITUDE*d
            if derivative:
                jcoef = AMPLITUDE*self.basis.to_tangent(jnode)
                cm = material_columns(FREQ[i], self.law)
                tangents.append(np.hstack([p*jcoef for p in cm]))
        err = (pred-self.y).ravel()/self.reference_norm
        err_real = np.r_[err.real, err.imag]
        val = float(err_real @ err_real + x @ self.reg @ x)
        if not derivative:
            return val, None, None
        cmat = np.vstack(tangents)/self.reference_norm
        mat = np.vstack([cmat.real, cmat.imag])
        return val, mat.T @ err_real + self.reg @ x, mat.T @ mat + self.reg


def fit(problem, x, budget):
    start_wall, start_cpu = perf_counter(), process_time()
    nfreq = len(problem.bands)
    keep = []
    damping = .015
    rejected_rounds = 0
    stop = "frequency_solve_cap"
    reuse = None
    while problem.calls + 2*nfreq <= budget*nfreq:
        val, grad, hessian = reuse or problem.evaluate(x, True)
        if not keep:
            keep.append({"calls": problem.calls, "objective": val, "step": 0.})
        active = ((x <= 1e-11) & (grad >= 0)) | ((x >= problem.upper-1e-11) & (grad <= 0))
        free = ~active
        if not free.any() or np.max(np.abs(grad[free])) < 1e-8:
            stop = "projected_gradient"
            break
        diag = np.diag(hessian)
        normal = hessian[np.ix_(free, free)].copy()
        normal.flat[::normal.shape[0]+1] += damping*np.maximum(diag[free], np.mean(diag))
        direction = np.zeros_like(x)
        if rejected_rounds < 2:
            direction[free] = -linalg.solve(normal, grad[free], assume_a="pos", check_finite=False)
        else:
            direction[free] = -grad[free]/np.maximum(diag[free], np.mean(diag))
            direction /= max(np.max(np.abs(direction))/.25, 1)
        accepted = False
        for step in (1., .5, .25):
            if problem.calls + nfreq > budget*nfreq:
                break
            trial = np.clip(x+step*direction, 0, problem.upper)
            if np.linalg.norm(trial-x) < 1e-10:
                continue
            tval, _, _ = problem.evaluate(trial, False)
            if tval < val - 1e-12:
                keep.append({"calls": problem.calls, "objective": tval, "step": step})
                x = trial
                accepted = True
                rejected_rounds = 0
                damping = max(damping*(.7 if step == 1 else 1.15), .001)
                break
        if accepted:
            reuse = None
        else:
            damping *= 5
            rejected_rounds += 1
            reuse = val, grad, hessian
            if rejected_rounds >= 4:
                stop = "line_search_plateau"
                break
    return x, {
        "bands_ghz": FREQ[problem.bands].tolist(), "stop": stop, "history": keep,
        "calls": problem.calls, "factorizations": problem.factors, "rhs_forward": problem.forward_rhs,
        "rhs_transpose": problem.transpose_rhs, "cost_cpu_s": process_time()-start_cpu,
        "cost_wall_s": perf_counter()-start_wall,
    }


def solve_image(waves, basis, observed, arm, reference, budget):
    law = "debye" if arm == "joint_debye" else "nondisp"
    x = np.zeros(len(SCALE_X[law])*basis.ncoef)
    stages = []
    pre = []
    if arm in ("joint_debye", "joint_flat"):
        prob = Problem(waves, basis, np.arange(len(FREQ)), observed, law, reference)
        x, stats = fit(prob, x, budget)
        stages.append(stats)
        stage = np.tile(x, (len(FREQ), 1))
        pre = stage
    else:
        for j in range(len(FREQ)):
            if arm == "ind":
                x = np.zeros_like(x)
            prob = Problem(waves, basis, [j], observed, law, reference)
            x, stats = fit(prob, x, budget)
            stages.append(stats)
            pre.append(x.copy())
        stage = pre if arm == "ind" else np.tile(x, (len(FREQ), 1))
    fields = np.array([material_columns(f, law) @ coefs.reshape(len(SCALE_X[law]), -1)
                       for f, coefs in zip(FREQ, stage, strict=True)])
    return fields, np.asarray(stage), np.asarray(pre), stages, law


def port_scores(data, clean, observed):
    def rel(a, b):
        return float(np.linalg.norm(a-b)/np.linalg.norm(b))
    select = {
        "train": np.ix_(np.arange(len(FREQ)), TRAIN_R, TRAIN_S),
        "held_source": np.ix_(np.arange(len(FREQ)), np.arange(24), HELD_S),
        "held_receiver": np.ix_(np.arange(len(FREQ)), HELD_R, TRAIN_S),
    }
    out = {}
    for key, idx in select.items():
        out[f"{key}_clean"] = rel(data[idx], clean[idx])
        out[f"{key}_observed"] = rel(data[idx], observed[idx])
        out[f"{key}_clean_per_f"] = [rel(a, b) for a, b in zip(data[idx], clean[idx], strict=True)]
    return out


def image(out, name, key, grid, arms, waves, basis, reference, budget, inverse_h, setup):
    obs_id = observation_id(name, key, grid)
    with np.load(out / "observations" / f"{obs_id}.npz") as obs:
        y, clean, region = obs["observed"], obs["clean"], obs["region_q"]
    full = waves[0].full
    shape = fractions(full, name)
    truth = region @ shape
    directory = out / "images" / obs_id
    directory.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        tag = "" if inverse_h == H else f"_inv{round(inverse_h*10000):03d}"
        path = directory / f"{arm}{tag}.json"
        if path.exists():
            continue
        field_coef, stage_coef, prefix, stages, law = solve_image(waves, basis, y, arm, reference, budget)
        score_start_cpu, score_start_wall = process_time(), perf_counter()
        q = np.array([basis.to_nodes(v) for v in field_coef])
        pred = AMPLITUDE * np.array([op.solve(v)[0] for op, v in zip(waves, q, strict=True)])
        q_prefix = [basis.to_nodes(material_columns(f, law) @ par.reshape(len(SCALE_X[law]), -1))
                    for f, par in zip(FREQ, prefix, strict=True)]
        prefix_pred = (AMPLITUDE*np.array([op.solve(v)[0] for op, v in zip(waves, q_prefix, strict=True)])
                       if arm == "hop" else pred)
        stats = [score_material(full, basis, shape, t, a) for t, a in zip(truth, q, strict=True)]
        ports = port_scores(pred, clean, y)
        prefix_ports = port_scores(prefix_pred, clean, y)
        work = {k: sum(s[k] for s in stages)
                for k in ("calls", "factorizations", "rhs_forward", "rhs_transpose", "cost_cpu_s", "cost_wall_s")}
        if arm == "hop":
            np.savez_compressed(directory / f"{arm}{tag}.npz", q=q[:, basis.ids], field_coef=field_coef,
                                stage_coef=stage_coef, prefix=prefix, pred=pred, prefix_pred=prefix_pred,
                                positions=full.xy[basis.ids], truth=truth[:, basis.ids],
                                weights=shape[:, basis.ids])
        else:
            np.savez_compressed(directory / f"{arm}{tag}.npz", q=q[:, basis.ids], field_coef=field_coef,
                                stage_coef=stage_coef, pred=pred, positions=full.xy[basis.ids],
                                truth=truth[:, basis.ids], weights=shape[:, basis.ids])
        write_json(path, {
            "name": name, "obs_id": obs_id, "case": key, "truth_grid": grid, "inverse_h_m": inverse_h,
            "arm": arm, "score_by_f": stats, "ports": ports, "prefix_ports": prefix_ports,
            "stages": stages, "work": work,
            "shared_exact_exterior_setup": setup,
            "score_cpu_s": process_time()-score_start_cpu,
            "score_wall_s": perf_counter()-score_start_wall,
            "max_rss_bytes_on_macos": (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                       if platform=="darwin" else None),
            "score_fullwave_calls": 2*len(FREQ) if arm == "hop" else len(FREQ),
        })
        print(f"{obs_id:47} {arm+tag:19} "
              f"complex L2(3G) {stats[-1]['complex_rel']:.3f} "
              f"held sources {ports['held_source_clean']:.3f} "
              f"training {work['cost_wall_s']:.2f}s", flush=True)


def run(out, name, mode, budget, inverse_h):
    reference = json.loads((out / "acquisition.json").read_text())["reference_rms"]
    setup_cpu, setup_wall = process_time(), perf_counter()
    waves = make_waves(step=inverse_h)
    basis = ImageBasis(waves[0])
    waves = [WindowWave(op, basis.ids) for op in waves]
    setup = {"factors": len(waves), "broadcast_scope": mode,
             "cost_cpu_s": process_time()-setup_cpu, "cost_wall_s": perf_counter()-setup_wall}
    main_arms = ("hop", "ind", "joint_debye")
    first = [(C, "primary", (*main_arms, "joint_flat"))]
    lossless_and_lossy = [(k, "primary", main_arms) for k in (A, *B_LEVELS)]
    sweep = [(delta_key(delta), "primary",
              ("hop", "joint_debye", "joint_flat") if delta in (0., 6.) else ("hop",))
             for delta in DELTA_LEVELS]
    cross = [(C, "h50", main_arms), (delta_key(6.), "h50", ("hop", "joint_debye", "joint_flat"))]
    todo = {"primary": first+lossless_and_lossy, "sweep": sweep, "cross": cross,
            "all": first+sweep+lossless_and_lossy+cross,
            "endpoint": [(ENDPOINT_FLAT, "primary", ("hop",))]}[mode]
    for key, grid, arms in todo:
        image(out, name, key, grid, arms, waves, basis, reference, budget, inverse_h, setup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--name", choices=NAMES, required=True)
    parser.add_argument("--mode", choices=("primary", "sweep", "cross", "all", "endpoint"), required=True)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--inverse-h", type=float, default=H)
    args = parser.parse_args()
    run(args.out, args.name, args.mode, args.budget, args.inverse_h)
