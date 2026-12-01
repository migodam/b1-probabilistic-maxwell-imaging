"""Retest the same coarse annular material on aligned meshes and then refit there."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from joint_refit import GRADES, HERE, JointFit
from polish import optimize


def transfer(coarse, fine, grade, source):
    """Keep sub-cell annular density piecewise constant on coarse physical cells."""
    if fine % coarse:
        raise ValueError("This transfer expects nested square grids")
    fit = JointFit(fine, grade)
    with np.load(source) as z:
        old = z["best_raw"].reshape(2, -1)
        cap = z["cap"]
        old_idx = np.flatnonzero(cap)
        old_field = np.zeros((2, coarse**2))
        old_field[:, old_idx] = old[:, :len(old_idx)]
        fine_ids = np.flatnonzero(fit.cap)
        fy, fx = np.unravel_index(fine_ids, (fine, fine))
        factor = fine // coarse
        coarse_ids = (fy // factor) * coarse + fx // factor
        fine_y = np.hstack([old_field[:, coarse_ids], old[:, len(old_idx):]])
    return fit, fine_y.ravel()


def run(fine, steps, resume=False):
    name = "shell_d110_chi4.5"
    grade = next(g for g in GRADES if g.name == name)
    wall, cpu = perf_counter(), process_time()
    path = HERE / "refinement"
    path.mkdir(exist_ok=True)
    fit, y = transfer(32, fine, grade, HERE / "refits" / (name + ".npz"))
    orig = fit.evaluate(y)["scores"].copy()
    info = dict(side=fine, n_free_each=fit.n, n_shell_each=int(np.count_nonzero(fit.cap)),
                coarse_source=name, protocol="geometry-preserving nested subcell density, common physical RLC",
                clean=fit.baseline, frozen_transfer=dict(**orig, relative={k:orig[k]/v
                    for k,v in fit.baseline.items()}))
    result = {"transferred":y.copy(), "fine_core":fit.core, "fine_cap":fit.cap}
    f0, ar0 = fit.replay(y, "transfer")
    info["transferred_native"] = f0
    result.update(ar0)
    print("fixed",fine,orig,flush=True)
    if steps:
        start_model = y
        history = []
        if resume:
            old = json.loads((path/f"side{fine}.json").read_text())
            with np.load(path/f"side{fine}.npz") as prior:
                start_model = prior["best_raw"].copy()
            history = old.get("all_fit_passes", [old["native_refit"]])
            info["prior_wall_s"] = old["wall_s"] + old.get("prior_wall_s", 0.)
            info["prior_process_cpu_s"] = old["process_cpu_s"] + old.get("prior_process_cpu_s", 0.)
        info["native_refit"] = optimize(fit, start_model, "raw", steps)
        info["all_fit_passes"] = history + [info["native_refit"]]
        best = fit.best["raw"][1]
        f1, ar1 = fit.replay(best, "raw")
        info["refitted_native"] = f1
        result["best_raw"] = best
        result.update(ar1)
        print("refit", fine, f1["raw_norm_sqrt_W"],f1["reaction_norm_ohm"],flush=True)
    info["wall_s"], info["process_cpu_s"] = perf_counter()-wall, process_time()-cpu
    np.savez_compressed(path / f"side{fine}.npz", **result)
    (path / f"side{fine}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("side", type=int)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    with threadpool_limits(1):
        run(a.side, a.steps, a.resume)
