"""Additional upper control on a declared known-geometry material family."""
import json
from time import perf_counter, process_time

import numpy as np
from scipy.ndimage import label
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from exact import Ports, norm2
from prepare import DATA, HERE, load


def check(online, offline, *, initial_scale=.90):
    port = Ports(online)
    t = offline["material"].ravel()
    cc, n = label(offline["material"] > 0)
    if "feature_fraction" in offline:
        is_feature = (offline["feature_fraction"] > .5) & (t > 0)
        templates = [t * ~is_feature]
        if np.any(is_feature):
            templates.append(t * is_feature)
    else:
        templates = [t * (cc.ravel() == i) for i in range(1, n + 1)]
    mat = np.array(templates).T
    x0 = np.full(mat.shape[1], initial_scale)

    def fn(x):
        q = np.minimum(mat@x, port.upper)
        j, e, eff, error = port.forward(q, tangent=True)
        if error > 1e-8:
            raise ArithmeticError("Original frequency solve did not certify the oracle")
        r = port.receive(j) - port.Y
        v = eff.conj().T @ r
        g = np.sum((v.conj() * port.z * e).real, axis=1)
        g = np.where(mat@x <= port.upper, g, 0)
        return .5*norm2(r)/port.scale, (mat.T @ g)/port.scale

    f0, _ = fn(x0)
    max_coeffs = np.min(np.where(mat>0, port.upper[:,None] / np.maximum(mat,1e-10),
                                np.inf), axis=0)
    bounds = [(0.8, min(1.2, val)) for val in max_coeffs]
    res = minimize(fn, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=18, maxfun=42, gtol=1e-9))
    q = np.minimum(mat @ res.x, port.upper)
    l2 = np.linalg.norm(q-t)/np.linalg.norm(t)
    feature = offline.get("feature_fraction")
    retention, feature_mean = None, None
    if feature is not None and np.sum(feature) > 0:
        feature_mean = float(feature@q / np.sum(feature))
        amplitude = float(feature@t / np.sum(feature))
        if amplitude:
            retention = feature_mean/amplitude
    starter_l2 = float(np.linalg.norm(mat @ x0 - t) / np.linalg.norm(t))
    qualified = (res.nit >= 1 and res.fun < f0 and l2 <= .25 and
                 (l2 <= .9 * starter_l2 or
                  (l2 <= starter_l2 + .02 and res.fun <= .64 * f0)))
    if retention is not None:
        qualified = qualified and retention >= .50
    if qualified and feature_mean is not None and retention is None:
        qualified = feature_mean <= .1
    return q, dict(qualified=bool(qualified), selected_l2=float(l2), starter_l2=starter_l2,
                   coeffs=res.x.tolist(),
                   train_relative=float(np.sqrt(2*res.fun)), initial_fit=float(np.sqrt(2*f0)),
                   feature_retention=retention, feature_mean=feature_mean,
                   steps=int(res.nit), scope="known-geometry fixed-region original-frequency restart")


def main():
    start, cpu0 = perf_counter(), process_time()
    base = json.loads((HERE/"upper.json").read_text())["rows"]
    rows = []
    for row in base:
        if row["qualified"] or row["group"] not in ("basin", "weak"):
            continue
        case, band = (row[k] for k in ("case", "band"))
        filename = f"{case}--{band}.npz"
        tick, cpu = perf_counter(), process_time()
        with threadpool_limits(limits=1, user_api="blas"):
            material, info = check(load(DATA/"online"/filename), load(DATA/"offline"/filename))
        np.save(HERE / "upper_material" / f"{case}--{band}--regional.npy", material)
        rows.append(dict(case=case, band=band, group=row["group"],
                         elapsed_wall_s=perf_counter()-tick, elapsed_cpu_s=process_time()-cpu, **info))
        print(case, info["qualified"], info["selected_l2"], round(info["train_relative"], 4), flush=True)
    (HERE / "upper_regional.json").write_text(json.dumps(dict(
        rows=rows, wall_s=perf_counter()-start, cpu_s=process_time()-cpu0), indent=2)+"\n")


if __name__ == "__main__":
    main()
