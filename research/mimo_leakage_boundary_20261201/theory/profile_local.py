"""For each off-diagonal witness, use equivalent local RLC choices to align raw waves."""
import json
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from joint_refit import BANDS, GRADES, HERE, JointFit, PORTS
from polish import optimize


def profiled_candidates(fit, y):
    # Regularized by the actual two-band three-parameter RLC law. Physical
    # off-diagonal Z is invariant under every exposed diagonal choice.
    count = fit.waves[0].size
    ext = len(fit.geom[0][0].ext)
    record = fit.evaluate(y)
    shape = y.reshape(2, -1)
    bare = []
    for arm, states in enumerate(record["both"]):
        values = []
        for geom, st in zip(fit.geom[arm], states):
            _, loads = geom.unpack(shape[arm])
            values.append(np.diag(st["z"]) - loads[:PORTS])
        bare.append(np.stack(values))
    diff = bare[0] - bare[1]
    f = np.asarray(BANDS) / BANDS[0]
    d = np.vstack([(-diff.real.mean(axis=0) / 50)[None, :],
                   np.linalg.solve(np.stack([-f, 1/f], axis=1), -diff.imag) / 140])
    d = np.clip(d, -1., 1.)
    for ratio in ((1,1,0), (1,0,1), (.5,.5,.5)):
        medium = abs(d)/2 + (1-abs(d))*np.array(ratio)[:,None]
        candidate = shape.copy()
        group = candidate[:,ext:].reshape(2,3,count)
        group[0,:,:PORTS] = medium + d/2
        group[1,:,:PORTS] = medium - d/2
        yield np.clip(candidate.ravel(),0,1)


def run(grade, steps):
    wall, cpu = perf_counter(), process_time()
    outdir = HERE / "refits"
    path = outdir / (grade.name + ".json")
    src = outdir / (grade.name + ".npz")
    data = json.loads(path.read_text())
    with np.load(src) as archive:
        arrays = {k:archive[k] for k in archive.files}
    fit = JointFit(data["side"],grade)
    initial_y = arrays["best_reaction"]
    initial_z = fit.evaluate(initial_y)["scores"].copy()
    raw_old = fit.evaluate(arrays["best_raw"])["scores"]["raw"]
    candidates = [initial_y] + list(profiled_candidates(fit,initial_y))
    def raw_value(y):
        return fit.evaluate(y)["scores"]["raw"]
    y0 = min(candidates,key=raw_value)
    initial_raw = raw_value(y0)
    check = float(abs(fit.evaluate(y0)["scores"]["reaction"] - initial_z["reaction"]))
    if check > 1.e-12:
        raise ArithmeticError(("Exposed local gauge changed off-diagonal entries",check))
    extra = None
    if steps and grade.kind == "shell" and initial_raw < 2 * raw_old and raw_old > 1.e-11:
        extra = optimize(fit, y0, "raw", steps)
    raw = fit.best["raw"][1].copy()
    rz = fit.best["reaction"][1].copy()
    # Tie-break physically identical off-diagonal witnesses by original waves.
    candidates = [rz] + list(profiled_candidates(fit,rz))
    best_off = min(candidates,key=raw_value)
    rscore = raw_value(raw)
    if raw_value(best_off) < rscore:
        raw = best_off.copy()
    for k,y in (("raw",raw),("reaction",best_off)):
        data["best"][k], out = fit.replay(y,k)
        arrays[f"best_{k}"] = y
        arrays.update(out)
    data["local_profile"] = dict(raw_on_unprofiled_Z=initial_z["raw"],
                                 raw_on_same_Z_before_GN=initial_raw,
                                 abs_offdiagonal_score_change=check,
                                 raw_refit=extra, wall_s=perf_counter()-wall,
                                 process_cpu_s=process_time()-cpu)
    data["total_wall_s"] += data["local_profile"]["wall_s"]
    data["total_cpu_s"] += data["local_profile"]["process_cpu_s"]
    data["total_joint_state_evaluations"] += fit.calls
    np.savez_compressed(src,**arrays)
    path.write_text(json.dumps(data,indent=2)+"\n")
    print(grade.name, data["best"]["raw"]["raw_norm_sqrt_W"],
          data["best"]["reaction"]["raw_norm_sqrt_W"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for grade in GRADES:
            run(grade, 24)
