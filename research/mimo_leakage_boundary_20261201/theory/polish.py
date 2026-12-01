"""Data-space bounded Gauss–Newton polish of saved two-band feasible opponents."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from joint_refit import GRADES, HERE, JointFit, PORTS, WAVE_AMPLITUDE, ZREF


def pack_symmetric(value, diagonal):
    i, j = np.triu_indices(len(value), k=0 if diagonal else 1)
    w = np.where(i == j, 1., np.sqrt(2))
    return value[i, j] * w


def outer_columns(rows, coeff, diagonal):
    i, j = np.triu_indices(rows.shape[1], k=0 if diagonal else 1)
    w = np.where(i == j, 1., np.sqrt(2))
    return ((rows[:, i] * rows[:, j]) * w * coeff[:, None]).T


def linearize(fit, y, mode):
    record = fit.evaluate(y)
    residual, jac = [], []
    for band_index in range(2):
        sides = []
        for arm, sign in enumerate((1, -1)):
            st = record["both"][arm][band_index]
            g = fit.geom[arm][band_index]
            rows = np.vstack([st["fields"]] + [st["currents"]] * 3)
            coeff = sign * np.r_[-1j * g.wave.disk.pulse * g.cap, g.law.ravel()]
            if mode == "reaction":
                sides.append(outer_columns(rows, coeff, False))
            else:
                coeff *= 2 * ZREF * WAVE_AMPLITUDE
                sides.append(np.vstack([outer_columns(rows @ st[key], coeff, True)
                                        for key in ("matched_inverse", "loaded_inverse")]))
        jac.append(np.concatenate(sides, axis=1))
        if mode == "raw":
            residual.extend(pack_symmetric(v, True) for v in record["diffs"][band_index])
        else:
            residual.append(pack_symmetric(record["zdiffs"][band_index], False))
    jac = np.vstack(jac) / fit.baseline[mode]
    residual = np.concatenate(residual) / fit.baseline[mode]
    return np.r_[residual.real, residual.imag], np.vstack([jac.real, jac.imag])


def bounded_direction(jac, residual, y, trust, damping):
    # Data-space damped step with saturation, following the historical
    # native-wave active-set implementation in paths/joint_recheck.py.
    lo, hi = np.maximum(-trust, -y), np.minimum(trust, 1 - y)
    grad = jac.T @ residual
    free = ~((lo >= -1e-12) & (grad >= 0)) & ~((hi <= 1e-12) & (grad <= 0))
    step = np.zeros_like(y)
    for _ in range(8):
        inds = np.flatnonzero(free)
        if not len(inds):
            break
        a = jac[:, inds]
        gram = a @ a.T
        scale = max(np.trace(gram) / len(gram), 1e-16)
        gram.flat[::1 + len(gram)] += damping * scale
        back = residual + jac[:, ~free] @ step[~free]
        raw = -a.T @ solve(gram, back, assume_a="pos", check_finite=False)
        step[inds] = np.clip(raw, lo[inds], hi[inds])
        sat = (raw < lo[inds]) | (raw > hi[inds])
        if not np.any(sat):
            break
        free[inds[sat]] = False
    return step


def optimize(fit, start, mode, steps):
    wall, cpu, prev = perf_counter(), process_time(), fit.calls
    y = start.copy()
    loss = fit.evaluate(y)["scores"][mode] / fit.baseline[mode]
    init = loss
    damping, trust, stall = .001, .35, 0
    reason = "iteration budget"
    trace = []
    for it in range(steps):
        residual, jac = linearize(fit, y, mode)
        f1, g1 = fit.cost(y, mode)
        ge = np.max(abs(2 * jac.T @ residual - g1))
        if not np.allclose(residual @ residual, f1, rtol=2e-10, atol=1e-18) or ge > 1e-7:
            raise ArithmeticError(("Jacobian check", mode, f1, residual @ residual, ge))
        direction = bounded_direction(jac, residual, y, trust, damping)
        improved = False
        for step in [1., .5, .25, .125, .0625]:
            trial = np.clip(y + step * direction, 0., 1.)
            candidate = fit.evaluate(trial)["scores"][mode] / fit.baseline[mode]
            if candidate < loss * (1 - 1e-10):
                y, loss, improved = trial, candidate, True
                break
        if improved:
            damping = max(1e-8, damping * .6)
            trust = min(.5, trust * 1.3)
            stall = 0
        else:
            damping, trust, stall = min(1.e4, damping * 8), max(3e-6, trust / 2), stall + 1
        trace.append(float(loss))
        if loss < 5e-10 or stall >= 12:
            reason = "relative residual below 5e-10" if loss < 5e-10 else "12 unsuccessful steps"
            break
    return dict(mode=mode, total_pair_evaluations=fit.calls-prev, iterations=it+1,
                start_relative=float(init), end_relative=float(loss), stop=reason,
                wall_s=perf_counter()-wall, process_cpu_s=process_time()-cpu, trace=trace)


def polish(grade, outdir, steps):
    file = outdir / f"{grade.name}.json"
    data = json.loads(file.read_text())
    npzfile = file.with_suffix(".npz")
    with np.load(npzfile) as source:
        arrays = {k:source[k] for k in source.files}
    fit = JointFit(data["side"], grade)
    for k in ("raw", "reaction"):
        fit.evaluate(arrays[f"best_{k}"])
    if grade.kind == "shell":
        # Tighter boxes solved earlier remain valid starts at this thickness.
        shell_ids = np.flatnonzero(fit.cap)
        for g in GRADES:
            other = outdir / f"{g.name}.npz"
            if g.kind != "shell" or g == grade or not other.exists():
                continue
            with np.load(other) as z:
                oldcap = z["cap"]
                if np.any(oldcap > fit.cap + 1e-13):
                    continue
                old_ids = np.flatnonzero(oldcap)
                for mode in ("raw","reaction"):
                    old = z[f"best_{mode}"].reshape(2,-1)
                    start = np.zeros((2, fit.n))
                    shell = np.zeros((2, len(oldcap)))
                    shell[:, old_ids] = old[:, :len(old_ids)] * oldcap[old_ids]
                    start[:, :len(shell_ids)] = shell[:, shell_ids] / fit.cap[shell_ids]
                    start[:, len(shell_ids):] = old[:, len(old_ids):]
                    fit.evaluate(start.ravel())
    stats = []
    for k in ("reaction", "raw"):
        if not (k == "reaction" and grade.kind == "hidden" and grade.count == 0):
            stats.append(optimize(fit, fit.best[k][1], k, steps))
    results = {k:v[1].copy() for k,v in fit.best.items()}
    for k,y in results.items():
        data["best"][k], additions = fit.replay(y, k)
        arrays[f"best_{k}"] = y
        arrays.update(additions)
    data.setdefault("polish_passes", []).extend(stats)
    data["total_joint_state_evaluations"] += fit.calls
    data["total_wall_s"] += sum(v["wall_s"] for v in stats)
    data["total_cpu_s"] += sum(v["process_cpu_s"] for v in stats)
    np.savez_compressed(npzfile, **arrays)
    file.write_text(json.dumps(data, indent=2) + "\n")
    print(grade.name, *(round(data["best"][k]["relative_"+k],8) for k in ("raw","reaction")),
          round(sum(v["wall_s"] for v in stats),2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("grades", nargs="*")
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--outdir", type=Path, default=HERE / "refits")
    args = p.parse_args()
    with threadpool_limits(1):
        for g in GRADES:
            if not args.grades or g.name in args.grades:
                polish(g, args.outdir, args.steps)
