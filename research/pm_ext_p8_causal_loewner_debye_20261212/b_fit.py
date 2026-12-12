"""Blind DBIM on identical legal coded waves. See B_INVERSE_ZH.md."""
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter, process_time
import json

import numpy as np
from scipy import linalg, sparse

from b_model import BASE, TAU, EPS0, RUN, CASES, FREQ, Fixture, contract, debye

N = 12
METHODS = ("const", "ind", "debye")
W0 = 2 * np.pi * 3.3e9
AXIS = (np.arange(N) + 0.5 - N / 2) * 1.25 / N
GRID = np.stack(np.meshgrid(AXIS, AXIS, AXIS, indexing="ij"), -1).reshape(-1, 3)
IX = np.flatnonzero(np.max(abs(GRID), axis=1) <= 0.52)
SIZE = len(IX)
assert SIZE == 1000
A = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(10, 10))
DD = sparse.kronsum(A, sparse.kronsum(A, A))
R = ((0.15 * sparse.eye(SIZE) + 3. * DD) / 4.).tocsr()


def model(method, ids):
    if method == "debye":
        w = np.array([FREQ[i] for i in ids]) * 2 * np.pi * 1e9
        c = np.column_stack((np.ones_like(w), 1 / (1 - 1j * w * TAU), 1j * W0 / w))
        lo, hi = [-15 / 16, 0, 0], [4., 4., 2.5]
    else:
        c = np.tile([1., 1j], (len(ids), 1))
        lo, hi = [-15 / 16, 0], [8., 5.]
    return c, np.repeat(lo, SIZE), np.repeat(hi, SIZE)


def expand(x):
    v = np.zeros((len(x), N**3), dtype=x.dtype)
    v[:, IX] = x
    return v.reshape(-1, N, N, N)


def step(state, lo, hi, lam):
    """Solve the damped box quadratic, keeping the damped term out of reduction ratios."""
    x, c = state["x"], state["c"]
    J, r = state["J"], state["r"]
    p, nf = c.shape[1], len(c)
    G = (c.conj().T @ c).real
    reg = sparse.kron(G, R, format="coo")
    H = J.T @ J
    H[reg.row, reg.col] += reg.data
    grad = J.T @ r + reg @ x
    rho = 16 + 2 * lam
    hp = H.copy(order="F")
    damp = lam * (G + 0.03 * nf * np.eye(p)) + rho * np.eye(p)
    col = np.arange(SIZE)
    for i, j in product(range(p), repeat=2):
        hp[i*SIZE+col, j*SIZE+col] += damp[i, j]
    L = linalg.cho_factor(hp, overwrite_a=True, lower=True, check_finite=False)
    u = np.zeros_like(x)
    z = np.zeros_like(x)
    lower, upper = lo - x, hi - x
    for _ in range(20):
        h = linalg.cho_solve(L, rho * (z - u) - grad, check_finite=False)
        over = 1.5 * h - 0.5 * z
        z = np.clip(over + u, lower, upper)
        u += over - z
    fallback = bool(grad @ z >= 0)
    if fallback:
        z = np.clip(-grad / max(np.max(np.diag(H)), 1e-20), lower, upper)
    curvature = max(float(z @ (H @ z)), 1e-30)
    slope = float(grad @ z)
    cap = float(np.max(abs(c @ z.reshape(p, SIZE))))
    scale = max(0., min(1., -slope / curvature, 1. / max(1e-30, cap)))
    pred = -(2. * scale * slope + scale**2 * curvature)
    return np.clip(x + scale * z, lo, hi), dict(
        admm_gap=float(np.linalg.norm(h-z)), grad_fallback=fallback, scale=scale,
        max_chi_step=scale * cap, predicted_drop=pred)


def audit(fixt, contrast, cache=None, jac=False):
    s, ds, new, err = fixt.evaluate(contrast.ravel(), jac=jac, cache=cache)
    if not np.isfinite(err) or err > 3e-6 or not np.isfinite(s).all():
        raise ArithmeticError(f"VIE or port evaluation failed at {fixt.freq} GHz: {err}")
    return s, ds, new, dict(fixt.last_audit)


def evaluate(x, c, ids, fixtures, gamma, data, sigma, cache, entry):
    chi = c @ x.reshape(len(c[0]), SIZE)
    reg = float(np.vdot(chi.T, R @ chi.T).real)
    J = np.empty((len(ids) * 480, x.size))
    r = np.empty(len(ids) * 480)
    new = {}
    for k, (i, v) in enumerate(zip(ids, expand(chi), strict=True)):
        s, ds, new[i], check = audit(fixtures[i], v, cache.get(i), jac=True)
        wave, M = contract.coded(s, gamma[i], derivative=True)
        diff = contract.take_upper(wave - data[i]) / sigma
        K = M @ ds[contract.UPPER][:, IX] / sigma
        index = slice(k*480, (k+1)*480)
        r[index] = contract.real_rows(diff)
        for j, coeff in enumerate(c[k]):
            J[index, j*SIZE:(j+1)*SIZE] = contract.real_rows(K * coeff)
        entry["audits"].append(check)
    fit = float(r @ r)
    if not np.isfinite(fit + reg) or not np.isfinite(J).all():
        raise ArithmeticError("Nonfinite cost or Jacobian")
    entry.update(cost=fit+reg, fit=fit, regularization=reg)
    return dict(c=c, x=x, J=J, r=r, cost=fit+reg, cache=new)


def stage(method, ids, count, fixtures, gamma, data, sigma, history, logfile, prior=None):
    c, lo, hi = model(method, ids)
    init = prior["x"] if prior is not None else np.zeros_like(hi)
    caches = prior["cache"] if prior is not None else {}
    lam, best = 8., None
    for iteration in range(count):
        start = perf_counter()
        rec = dict(frequency_indices=list(ids), trial=iteration,
                   lambda_in=lam, accepted=False, audits=[])
        if best is None:
            x = init
        else:
            x, stats = step(best, lo, hi, lam)
            rec.update(stats)
        try:
            point = evaluate(x, c, ids, fixtures, gamma, data, sigma, caches, rec)
        except ArithmeticError as failure:
            rec.update(error=str(failure))
            if best is None:
                raise
            lam *= 8.
        else:
            if best is None:
                rec["accepted"] = True
            else:
                drop = best["cost"] - point["cost"]
                ratio = drop / max(1e-25, stats["predicted_drop"])
                rec.update(drop=drop, ratio=ratio, accepted=bool(drop > 0))
                if drop <= 0:
                    lam *= 8.
                elif ratio < 0.25:
                    lam *= 4.
                elif ratio > 0.75:
                    lam *= 0.5
            if rec["accepted"]:
                best, caches = point, point["cache"]
            del point
        lam = float(np.clip(lam, 0.01, 1e6))
        rec.update(elapsed_s=perf_counter() - start, best_cost=best["cost"])
        history.append(rec)
        logfile.write(json.dumps(rec, allow_nan=False)+"\n")
        logfile.flush()
    return best


def predict(eps, gamma, flat):
    results = {"coded": [], "h1": []}
    checks = []
    for i, f in enumerate(FREQ):
        fixture = Fixture(N, f, held=True)
        s, _, _, a = audit(fixture, eps[i]/BASE - 1.)
        wave = contract.coded(s[:16, :16], gamma[i])
        probes = contract.held_probe_response(s, gamma[i])
        if i < 4:
            results["coded"].append(wave)
            results["h1"].append(probes)
        else:
            results["h2"], results["h12"] = wave, probes
        checks.append(dict(frequency=f, audit=a, ledger=dict(fixture.ledger)))
        if flat and i == 4:
            fixture = Fixture(N, f, held=True)
            s, _, _, a = audit(fixture, eps[3]/BASE - 1.)
            results["h2_flat"] = contract.coded(s[:16, :16], gamma[i])
            checks.append(dict(frequency=f, flat=True, audit=a, ledger=dict(fixture.ledger)))
    return results, checks


def fit(pair):
    case, method = pair
    key = f"{case}_{method}"
    output = RUN / "predictions" / f"{key}.npz"
    trace = RUN / "trace"
    trace.mkdir(exist_ok=True, parents=True)
    if output.is_file():
        print("resume", key, flush=True)
        return
    if (RUN / "sealed.json").exists():
        raise RuntimeError("Pre-existing seal. Use a separate run directory.")
    print("start", key, flush=True)
    wall, cpu = perf_counter(), process_time()
    with np.load(RUN / "legal" / "design.npz", allow_pickle=False) as a:
        gamma = a["gamma"]
    with np.load(RUN / "legal" / f"{case}.npz", allow_pickle=False) as a:
        data, sigma = a["coded_70"], float(a["coded_sigma_70"])
    assert gamma.shape == (5, 24, 12) and data.shape == (4, 24, 4, 4) and sigma > 0
    fix = [Fixture(N, f) for f in FREQ[:4]]
    hist, extra = [], {}
    with (trace / f"{key}.jsonl").open("w") as logfile:
        args = fix, gamma, data, sigma, hist, logfile
        if method == "ind":
            parts = []
            for i, cap in enumerate([21, 21, 15, 15]):
                best = stage(method, [i], cap, *args)
                parts.append(best["c"][0] @ best["x"].reshape(2, SIZE))
            frequencies = np.asarray(FREQ[:4])
            d = frequencies - frequencies.mean()
            weights = 0.25 + (FREQ[4] - frequencies.mean()) * d / np.dot(d, d)
            extrap = weights @ np.asarray(parts)
            parts.append(np.clip(extrap.real, -15/16, 8) + 1j * np.clip(extrap.imag, 0, 5))
            eps = BASE * (1 + expand(np.asarray(parts)))
        else:
            warm = stage(method, [0, 1], 6, *args)
            best = stage(method, range(4), 15, *args, prior=warm)
            c = model(method, range(5))[0]
            x = best["x"].reshape(len(c[0]), SIZE)
            eps = BASE * (1 + expand(c @ x))
            if method == "debye":
                theta = expand(x) * np.array([BASE, BASE, BASE*W0*EPS0])[:, None, None, None]
                theta[0] += BASE
                assert np.max(abs(eps - [debye(theta, f) for f in FREQ])) < 1e-10
                extra["theta"] = theta
    nfreq = sum(len(rec["frequency_indices"]) for rec in hist)
    assert nfreq == 72
    times = dict(wall_s=perf_counter()-wall, cpu_s=process_time()-cpu)
    wall, cpu = perf_counter(), process_time()
    results, checks = predict(eps, gamma, method == "ind")
    times.update(prediction_s=perf_counter()-wall, prediction_cpu_s=process_time()-cpu)
    info = dict(object_id=case, method=method, stop="frequency_candidate_cap",
                attempted_frequency_slots=nfreq, candidates=len(hist),
                accepted=sum(rec["accepted"] for rec in hist),
                failed=sum("error" in rec for rec in hist),
                train_ledgers=[dict(ff.ledger) for ff in fix], prediction_checks=checks, **times)
    contract.write_json(trace / f"{key}.json", info)
    contract.write_npz(output, eps=eps, **results, **extra, **times)
    print("done", key, times, "accepted", info["accepted"], "failures", info["failed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    opt = parser.parse_args()
    pairs = [(case, METHODS[(k+i) % 3]) for k in range(3)
             for i, case in enumerate(CASES) if case in opt.cases]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        list(pool.map(fit, pairs))
    print("batch_wall_s", perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
