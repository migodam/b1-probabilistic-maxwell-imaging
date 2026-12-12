"""Post-hoc equal-budget sensitivity on the sealed primary reconstructions."""
from b_fit import (BASE, CASES, EPS0, FREQ, GRID, IX, METHODS, N, R, RUN, SIZE, W0,
                   Fixture, contract, debye, expand, model, predict, stage)
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter, process_time

import numpy as np

EXTRA = RUN / "extra"


def initial(m, i, volumes):
    """Restore a legal state from a primary estimate; never restore a field cache."""
    if m == "debye":
        x = volumes["theta"].reshape(3, -1)[:, IX] / np.array([BASE, BASE, BASE*EPS0*W0])[:, None]
        x[0] -= 1.
    else:
        v = volumes["eps"][i].ravel()[IX] / BASE - 1.
        x = np.stack((v.real, v.imag))
    _, lo, hi = model(m, [i])
    bounded = np.clip(x.ravel(), lo, hi)
    np.testing.assert_allclose(bounded, x.ravel(), rtol=1e-12, atol=1e-12)
    return dict(x=bounded, cache={})


def resume(pair):
    case, method = pair
    key = f"{case}_{method}"
    output = EXTRA / "predictions" / f"{key}.npz"
    trace = EXTRA / "trace"
    trace.mkdir(exist_ok=True, parents=True)
    if output.is_file():
        print("skip completed", key, flush=True)
        return
    if (EXTRA / "sealed.json").exists() or not (RUN / "sealed.json").exists():
        raise RuntimeError("Expected sealed primary predictions and an open supplementary run")
    print("start", key, flush=True)
    wall, cpu = perf_counter(), process_time()
    with np.load(RUN / "legal" / "design.npz", allow_pickle=False) as a:
        gamma = a["gamma"]
    with np.load(RUN / "legal" / f"{case}.npz", allow_pickle=False) as a:
        data, sigma = a["coded_70"], float(a["coded_sigma_70"])
    fix = [Fixture(N, f) for f in FREQ[:4]]
    hist, other = [], {}
    with (trace / f"{key}.jsonl").open("w") as stream, np.load(
            RUN / "predictions" / f"{key}.npz", allow_pickle=False) as volumes:
        args = fix, gamma, data, sigma, hist, stream
        if method == "ind":
            parts = []
            for i in range(4):
                seed = initial(method, i, volumes)
                best = stage(method, [i], 18, *args, prior=seed)
                parts.append(best["c"][0] @ best["x"].reshape(2, SIZE))
            t = np.asarray(FREQ[:4])
            d = t - t.mean()
            weights = .25 + (FREQ[4]-t.mean()) * d / np.dot(d, d)
            raw = weights @ np.asarray(parts)
            parts.append(np.clip(raw.real, -15/16, 8) + 1j*np.clip(raw.imag, 0, 5))
            eps = BASE * (1 + expand(np.asarray(parts)))
        else:
            seed = initial(method, 0, volumes)
            best = stage(method, range(4), 18, *args, prior=seed)
            c = model(method, range(5))[0]
            x = best["x"].reshape(len(c[0]), SIZE)
            eps = BASE * (1 + expand(c @ x))
            if method == "debye":
                theta = expand(x) * np.array([BASE, BASE, BASE*W0*EPS0])[:, None, None, None]
                theta[0] += BASE
                np.testing.assert_allclose(eps, [debye(theta, f) for f in FREQ], atol=1e-10)
                other["theta"] = theta
    nfreq = sum(len(rec["frequency_indices"]) for rec in hist)
    assert nfreq == 72
    times = dict(wall_s=perf_counter()-wall, cpu_s=process_time()-cpu)
    wall, cpu = perf_counter(), process_time()
    results, checks = predict(eps, gamma, method == "ind")
    times.update(prediction_s=perf_counter()-wall, prediction_cpu_s=process_time()-cpu)
    start_cost = sum(rec["cost"] for rec in hist if rec["trial"] == 0)
    end_cost = sum(rec["best_cost"] for rec in hist if rec["trial"] == 17)
    info = dict(object_id=case, method=method, stop="frequency_candidate_cap",
                phase="posthoc_restart_72", attempted_frequency_slots=nfreq,
                initial_cost=start_cost, final_cost=end_cost, candidates=len(hist),
                accepted=sum(rec["accepted"] for rec in hist),
                failed=sum("error" in rec for rec in hist),
                train_ledgers=[dict(ff.ledger) for ff in fix], prediction_checks=checks, **times)
    contract.write_json(trace / f"{key}.json", info)
    contract.write_npz(output, eps=eps, **results, **other, **times)
    print("done", key, times, "accepted", info["accepted"], "failures", info["failed"], flush=True)


def inspect(case, method, path):
    key = f"{case}_{method}"
    trace = EXTRA / "trace"
    logs = [json.loads(l) for l in (trace / f"{key}.jsonl").read_text().splitlines()]
    meta = json.loads((trace / f"{key}.json").read_text())
    expected = {"eps": (5, N, N, N), "coded": (4, 24, 4, 4), "h1": (4, 24, 2, 4),
                "h2": (24, 4, 4), "h12": (24, 2, 4)}
    if method == "debye":
        expected["theta"] = (3, N, N, N)
    if method == "ind":
        expected["h2_flat"] = (24, 4, 4)
    with np.load(path, allow_pickle=False) as a:
        for name, shape in expected.items():
            if a[name].shape != shape or not np.all(np.isfinite(a[name])):
                raise ValueError(f"{key}: invalid {name}")
        for name in ("wall_s", "cpu_s", "prediction_s", "prediction_cpu_s"):
            if not np.isfinite(a[name]) or a[name] <= 0:
                raise ValueError(f"{key}: invalid cost {name}")
        coeff, coded = a["eps"], a["coded"]
        if method == "debye":
            np.testing.assert_allclose(coeff, [debye(a["theta"], f) for f in FREQ],
                                       rtol=1e-10, atol=1e-10)
            if np.any(a["theta"][1:] < -1e-12) or np.any(a["theta"][0] < 1. - 1e-12):
                raise ValueError(f"{key}: invalid dispersive parameters")
        elif method == "const":
            np.testing.assert_allclose(coeff, np.broadcast_to(coeff[0], coeff.shape))
        else:
            t = np.array(FREQ[:4])
            # Independent scalar complex linear regression, with a bounded extension.
            design = np.column_stack((np.ones_like(t), t))
            line = np.linalg.lstsq(design, coeff[:4].reshape(4, -1), rcond=None)[0]
            raw = line[0] + FREQ[-1] * line[1]
            projected = np.clip(raw.real, 1., BASE*9) + 1j * np.clip(raw.imag, 0., BASE*5)
            np.testing.assert_allclose(coeff[-1].ravel(), projected, atol=1e-9, rtol=1e-9)
        if np.min(coeff.imag) < -1e-12 or np.min(coeff.real) < 1. - 1e-12:
            raise ValueError(f"{key}: unphysical complex permittivity")
    inactive = np.max(np.abs(GRID), axis=1) > 0.52
    np.testing.assert_allclose(coeff.reshape(5, -1)[:, inactive], BASE)
    if (meta["stop"] != "frequency_candidate_cap" or
            sum(len(z["frequency_indices"]) for z in logs) != 72):
        raise ValueError(f"{key}: incomplete run")
    slots = [sum(i in z["frequency_indices"] for z in logs) for i in range(4)]
    if slots != [18, 18, 18, 18]:
        raise ValueError(f"{key}: unequal frequency budget {slots}")
    residuals = [a["max_original_residual"] for rec in logs for a in rec["audits"]]
    pred = [rec["audit"]["max_original_residual"] for rec in meta["prediction_checks"]]
    if max(residuals + pred) > 3e-6 or not np.all(np.isfinite(residuals + pred)):
        raise ArithmeticError(f"{key}: VIE audit")
    # Recompute the final training objective from an independent probe-inclusive solve.
    with np.load(RUN / "legal" / f"{case}.npz", allow_pickle=False) as legal:
        delta = contract.take_upper(coded - legal["coded_70"]) / float(legal["coded_sigma_70"])
    chi = (coeff[:4].reshape(4, -1)[:, IX] / BASE - 1.).T
    value = float(np.vdot(delta, delta).real + np.vdot(chi, R @ chi).real)
    terminal = {tuple(z["frequency_indices"]): z["best_cost"] for z in logs}
    selected = sum(terminal.values()) if method == "ind" else terminal[tuple(range(4))]
    if meta["initial_cost"] < selected or abs(meta["final_cost"] - selected) > 1e-7:
        raise ArithmeticError(f"{key}: non-decreasing selection or inconsistent ledger")
    if any(z["lambda_in"] != 8 for z in logs if z["trial"] == 0):
        raise ValueError(f"{key}: damping was not reset")
    rel = abs(value - selected) / max(1., selected)
    if not np.isfinite(value) or rel > 1e-3:
        raise ArithmeticError(f"{key}: training replay {value} versus selected {selected}")
    return dict(key=key, initial_cost=meta["initial_cost"], train_replayed=value, train_selected=selected, train_relative_gap=rel,
                max_train_vie=max(residuals), max_prediction_vie=max(pred), slots=slots,
                failed_trials=meta["failed"], accepted=meta["accepted"])


def seal():
    names, checks = [], []
    for case in CASES:
        for method in METHODS:
            relative = f"predictions/{case}_{method}.npz"
            checks.append(inspect(case, method, EXTRA / relative))
            names.append(relative)
    path = EXTRA / "sealed.json"
    if path.exists():
        prior = json.loads(path.read_text())
        if prior["files"] != names or prior.get("complete") is not True:
            raise ValueError("Existing seal incompatible with expected inventory")
    else:
        contract.write_json(path, dict(complete=True, files=names, audits=checks,
                                       phase="posthoc_restart_72"))
    print(f"12 supplementary predictions, max replay gap {max(q['train_relative_gap'] for q in checks):.3g}, "
          f"max VIE residual {max(max(q['max_train_vie'], q['max_prediction_vie']) for q in checks):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument("--seal-only", action="store_true")
    opt = parser.parse_args()
    if not opt.seal_only:
        pairs = [(case, METHODS[(k+i) % 3]) for k in range(3) for i, case in enumerate(CASES)]
        start = perf_counter()
        with ProcessPoolExecutor(max_workers=opt.workers) as pool:
            list(pool.map(resume, pairs))
        print("batch_wall_s", perf_counter() - start, flush=True)
    seal()


if __name__ == "__main__":
    main()
