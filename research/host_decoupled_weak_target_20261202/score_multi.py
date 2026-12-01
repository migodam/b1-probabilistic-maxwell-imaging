"""Separate the Debye conditional information from blind material/port errors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data_replay import HERE, WORK, read, write_manifest
from multifrequency import FREQ, METHODS, SpectrumProblem, projector, select_host
from design import HELD_R, HELD_S, pole


VIEWS = ("primary", "h50")
REFS = ("closed_shell_debye", "closed_shell_debye_null")


def norm(a):
    return float(np.linalg.norm(a))


def frac_mean(y, w):
    return float(np.asarray(y) @ w / w.sum())


def room(geometry, positions):
    x, y = positions.T
    inner = (np.hypot(x + .014, y - .002) < .061).astype(float)
    return inner * np.maximum(0, 1 - geometry.sum(axis=0))


def array_errors(problem, x, truth, fractions, air, is_null):
    clean = truth["clean"]
    actual = truth["region_q"] @ fractions
    template = (truth["positive_region_q"] if is_null else truth["region_q"]) @ fractions
    q = np.asarray([problem.basis.to_nodes(m) for m in problem.q(x)])
    pred = problem.amplitude * np.asarray([w.solve(m)[0] for w, m in zip(problem.waves, q, strict=True)])
    indices = {"held_source": np.ix_(np.arange(len(FREQ)), np.arange(24), HELD_S),
               "held_receiver": np.ix_(np.arange(len(FREQ)), HELD_R, problem.tx),
               "fit": np.ix_(np.arange(len(FREQ)), problem.rx, problem.tx)}
    scores = {region: norm((pred-clean)[sl]) / norm(clean[sl]) for region, sl in indices.items()}
    scores.update(fit_observed=norm((pred-truth["observed"])[indices["fit"]]) / norm(truth["observed"][indices["fit"]]))
    info = []
    inside = problem.basis.ids
    for i, f in enumerate(FREQ):
        m = q[i]
        err = abs(m-actual[i])**2
        prominence = frac_mean(m.real, fractions[1]) - frac_mean(m.real, air)
        expected = frac_mean(template[i].real, fractions[1]) - frac_mean(template[i].real, air)
        info.append(dict(frequency_ghz=f, material_relative=norm(m[inside]-actual[i, inside])/norm(actual[i, inside]),
                         weak_rms=np.sqrt(frac_mean(err, fractions[1])), wall_rms=np.sqrt(frac_mean(err, fractions[0])),
                         air_rms=np.sqrt(frac_mean(err, air)), weak_mean_real=frac_mean(m.real, fractions[1]),
                         weak_mean_imag=frac_mean(m.imag, fractions[1]), weak_prominence=prominence/expected))
    return scores, info, q[:, inside], pred


def bandwise_tail(shared, free, target):
    keep_debye = norm(shared.apply(target))
    keep_free = norm(free.apply(target))
    return dict(shared_d=keep_debye, free_d=keep_free, shared_rank=shared.rank, free_rank=free.rank,
                shared_fraction=keep_debye/max(norm(target), 1e-250), free_fraction=keep_free/max(norm(target), 1e-250))


def same_state(problem, coefficients, weak_area):
    residual_parts, weak_parts, blocks, deriv_errors = [], [], [], []
    coef = problem.q(coefficients)
    direction = 2.4 * pole(FREQ)[:, None] * weak_area
    for i, wave in enumerate(problem.waves):
        model = problem.basis.to_nodes(coef[i])
        rx, tx = problem.rx, problem.tx
        u = problem.amplitude
        pred, _, tangent = wave.solve(model, receiver_indices=rx, source_indices=tx, derivative_indices=problem.basis.ids)
        local = direction[i, problem.basis.ids]
        physical = (tangent @ local) * u
        blocks.append(u * problem.basis.to_tangent(tangent))
        weak_parts.append(problem.realify(physical.ravel()))
        residual_parts.append(problem.realify((u*pred-problem.y[i]).ravel()))
        h = 1e-4
        yplus = wave.solve(model + h*direction[i], receiver_indices=rx, source_indices=tx)[0]
        yminus = wave.solve(model - h*direction[i], receiver_indices=rx, source_indices=tx)[0]
        deriv_errors.append(norm(u*(yplus-yminus)/(2*h)-physical) / norm(physical))
    target, residual = np.concatenate(weak_parts), np.concatenate(residual_parts)
    host, valid = select_host(coef[0].real)
    if not valid:
        host[:] = False
    matrix = problem.host_matrix(blocks, host)
    exact_shared, exact_free = projector(matrix, 0), problem.free_basis(blocks, host, cutoff=0)
    selected_shared, selected_free = projector(matrix), problem.free_basis(blocks, host)
    exact = bandwise_tail(exact_shared, exact_free, target)
    assert exact["free_d"] <= exact["shared_d"] + 1e-7

    def signed(P):
        new = P.apply(target)
        return -float(P.apply(residual) @ new) / max(norm(new), 1e-250)

    return dict(host_cells=int(host.sum()), host_valid=bool(valid), unprojected_d=norm(target),
                raw_signed_z=-float(residual @ target)/norm(target), finite_difference_max=max(deriv_errors),
                exact=exact, selected=bandwise_tail(selected_shared, selected_free, target),
                selected_shared_signed_z=signed(selected_shared), selected_free_signed_z=signed(selected_free))


def score_one(job):
    root, observation, out = job
    with threadpool_limits(limits=1):
        fit = root / "data" / "public" / f"{observation}.npz"
        truth = read(root / "data" / "private" / f"{observation}.npz")
        geo = read(root / "data" / "private" / "closed_shell_geometry.npz")
        fractions = geo["frac"]
        problem = SpectrumProblem(fit)
        air = room(fractions, geo["xy"])
        inside = problem.basis.ids
        runs = {m: read(root / "runs" / f"{observation}__{m}.npz") for m in METHODS}
        base = runs["joint_debye"]
        budget = float(base["cpu_seconds"][-1])
        expected = (truth.get("positive_region_q", truth["region_q"])) @ fractions
        summaries, comparisons, material = {}, [], {}
        conditional_cache = {}
        for method, run in runs.items():
            history = run["coefficients"]
            meta = json.loads(str(run["run_metadata"]))
            scores = {}
            image_cache = {}
            for tag, keep in (("f16", run["paid"][:, 0] <= 16*len(FREQ)),
                              ("f64", run["paid"][:, 0] <= 64*len(FREQ)),
                              ("same_cpu", run["cpu_seconds"] <= budget+1e-12)):
                k = int(np.flatnonzero(keep)[-1])
                if k not in image_cache:
                    image_cache[k] = array_errors(problem, history[k], truth, fractions, air, "_null" in observation)
                s, regional, q, pred = image_cache[k]
                scores[tag] = dict(phase_index=k, cost=run["paid"][k].tolist(), cpu_seconds=float(run["cpu_seconds"][k]),
                                   wall_seconds=float(run["wall_seconds"][k]), ports=s, frequencies=regional)
                material[f"{method}_{tag}"] = q
                material[f"{method}_{tag}_pred"] = pred
            for k in sorted({0, 3, 8, 16, len(history)-1} & set(range(len(history)))):
                state_id = history[k].tobytes()
                if state_id not in conditional_cache:
                    conditional_cache[state_id] = same_state(problem, history[k], fractions[1])
                comparisons.append(dict(method=method, index=k, **conditional_cache[state_id]))
            traces = []
            for step, x in enumerate(history):
                q = problem.basis.to_nodes(problem.q(x)[-1]).real
                contrast = frac_mean(q, fractions[1]) - frac_mean(q, air)
                amp = frac_mean(expected[-1].real, fractions[1]) - frac_mean(expected[-1].real, air)
                traces.append(float(contrast/amp))
            phase, reason = run["phase"], run["reason"]
            summaries[method] = dict(native=meta, matches=scores, history_prominence_3ghz=traces,
                                     weak_trials=int(np.count_nonzero(phase == "weak")),
                                     weak_accepted=int(np.count_nonzero((phase == "weak") & (reason == "accepted"))),
                                     outcomes={str(r): int((reason == r).sum()) for r in np.unique(reason)})
        material.update(positions=geo["xy"][inside], truth=(truth["region_q"]@fractions)[:, inside],
                        strong_weights=fractions[0, inside], weak_weights=fractions[1, inside], air_weights=air[inside])
        np.savez_compressed(out / f"{observation}_maps.npz", **material)
        write_manifest(out / f"{observation}_scores.json", dict(common_cpu_seconds=budget, fits=summaries,
                                                                 conditional=comparisons))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, default=WORK / "multi")
    args.add_argument("--out", type=Path, default=HERE / "results")
    args.add_argument("--workers", type=int, default=2)
    args.add_argument("--observation", choices=tuple(f"{case}__{view}" for case in REFS for view in VIEWS))
    cfg = args.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    ids = [f"{case}__{view}" for case in REFS for view in VIEWS]
    staging = cfg.root / "scores"
    staging.mkdir(exist_ok=True, parents=True)
    selected = [cfg.observation] if cfg.observation else ids
    items = [(cfg.root, obs, staging) for obs in selected if not (staging / f"{obs}_scores.json").exists()]
    with ProcessPoolExecutor(max_workers=cfg.workers) as executor:
        list(executor.map(score_one, items))
    if not all((staging / f"{obs}_scores.json").exists() for obs in ids):
        return
    rows = {obs: json.loads((staging / f"{obs}_scores.json").read_text()) for obs in ids}
    prior = read_prior(cfg.root / "prior_probe" / "spectra" / "cavity_spatial_probe.json")
    write_manifest(cfg.out / "multifrequency.json", dict(observations=rows, inherited_41_column_replay=prior))


def read_prior(file):
    data = json.loads(file.read_text())
    return data["cavities"]["closed_shell"]


if __name__ == "__main__":
    main()
