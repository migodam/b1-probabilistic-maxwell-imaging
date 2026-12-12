"""Matched 3D DBIM on nominal coded waves. No held receivers in fitting fixtures."""
from b_fit_linear import (
    BASE, D, EPS0, FREQ, IX, METHODS, N, POLES_PS, SCALES, SIZE, contract,
    direction, expand, model, penalty, tangent)
from b_model import Fixture, RUN, CASES, debye
import argparse
import json
import os
from time import perf_counter, process_time

import numpy as np

STAGES = [(2,6), (4,5), (6,12)]
SLOTS = [sum(cap for count, cap in STAGES if i < count) for i in range(6)]
assert sum(SLOTS) == 104


def fixtures(device, probes):
    return [Fixture(N,f,fine=True,held=probes,device=device)
            for f in (FREQ if probes else FREQ[:-1])]


def audit(fixture, contrast, cache=None, jac=False):
    s, ds, saved, err = fixture.evaluate(contrast.ravel(), jac=jac, cache=cache)
    if not np.isfinite(err) or err > 3e-6 or not np.isfinite(s).all():
        raise ArithmeticError(f"VIE or port failure {fixture.freq} GHz: {err}")
    return s, ds, saved, dict(fixture.last_audit)


def evaluate(method, x, c, ids, fix, gamma, data, std, cache, rec):
    material = expand(c @ x)
    jac, caches, sse = [], {}, 0.
    reg = penalty(method, x, c)
    for v, i in zip(material, ids, strict=True):
        s, ds, caches[i], check = audit(fix[i], v, cache.get(i), jac=True)
        current = tangent(s, ds, gamma[i], data[i], std)
        jac.append(current)
        check["sse"] = float(np.vdot(current[0],current[0]).real)
        rec["audits"].append(check)
        sse += check["sse"]
    if not np.isfinite(sse + reg):
        raise ArithmeticError("Nonfinite objective")
    rec.update(cost=sse+reg, fit=sse, regularization=reg)
    return dict(c=c, x=x, jac=jac, cost=sse+reg, penalty=reg, cache=caches)


def stage(method, ids, cap, fix, gamma, data, std, logs, stream, prior=None):
    c, lo, hi = model(method, ids)
    first = prior["x"] if prior else np.zeros((len(lo), SIZE))
    cache = prior["cache"] if prior else {}
    lam, best = 3., None
    for j in range(cap):
        t = perf_counter()
        rec = dict(frequency_indices=list(ids), trial=j, lambda_in=lam, accepted=False, audits=[])
        if best is None:
            x = first
        else:
            x, info = direction(method,best,lam,lo,hi)
            rec.update(info)
        try:
            point = evaluate(method, x, c, ids, fix, gamma, data, std, cache, rec)
        except ArithmeticError as err:
            rec.update(error=str(err))
            if best is None:
                raise
            lam *= 8.
        else:
            if best is None:
                rec["accepted"] = True
            else:
                drop = best["cost"] - point["cost"]
                ratio = drop / max(1e-25, info["predicted_drop"])
                rec.update(drop=drop, ratio=ratio, accepted=bool(drop>0))
                if drop <= 0:
                    lam *= 8.
                elif ratio < .25:
                    lam *= 4.
                elif ratio > .75:
                    lam *= .5
            if rec["accepted"]:
                if best is not None:
                    for key in ("dual_x","dual_g"):
                        if key in best:
                            point[key] = best[key]
                best, cache = point, point["cache"]
            del point
        lam = float(np.clip(lam,.01,1e6))
        rec.update(elapsed_s=perf_counter()-t, best_cost=best["cost"])
        logs.append(rec)
        stream.write(json.dumps(rec, allow_nan=False)+"\n")
        stream.flush()
    return dict(x=best["x"],cache=best["cache"])


def reconstruct(method, fix, gamma, data, std, logs, stream):
    args = fix, gamma, data, std, logs, stream
    other = {}
    if method == "ind":
        parts = []
        for i, cap in enumerate(SLOTS):
            result = stage(method, [i], cap, *args)
            parts.append(model(method,[i])[0][0] @ result["x"])
        t = np.array(FREQ[:6])
        d = t-t.mean()
        weights = 1/6 + (FREQ[6]-t.mean())*d/np.dot(d,d)
        raw = weights @ np.asarray(parts)
        parts.append(np.clip(raw.real,-15/16,8.)+1j*np.clip(raw.imag,0.,5.))
        eps = BASE*(1+expand(np.asarray(parts)))
    else:
        point = None
        for count, cap in STAGES:
            point = stage(method, range(count), cap, *args, prior=point)
        x = point["x"]
        c = model(method, range(7))[0]
        eps = BASE*(1+expand(c @ x))
        if method.startswith(("debye","multi")):
            y = expand(x)*np.asarray(SCALES[method])[:,None,None,None]
            theta = np.stack((BASE+y[0],y[1:-1].sum(axis=0),y[-1]))
            other["theta"] = theta
            if method == "multi_JTV":
                other["strengths"] = y[1:3]
                other["poles_ps"] = POLES_PS
                other["tau_ps"] = np.divide(np.einsum('i,ijkl->jkl',POLES_PS,y[1:3]),
                                            theta[1],out=np.zeros_like(theta[1]),where=theta[1]>0)
    return eps,other


def predict(eps, gamma, flat, probes):
    results = {"coded": [], "h1": []}
    checks = []
    for i, f in enumerate(FREQ):
        fixture = probes[i]
        fixture.ledger.clear()
        s, _, _, a = audit(fixture, eps[i]/BASE - 1.)
        wave = contract.coded(s[:16, :16], gamma[i])
        h = contract.held_probe_response(s, gamma[i])
        if i < 6:
            results["coded"].append(wave)
            results["h1"].append(h)
        else:
            results["h2"], results["h12"] = wave, h
        checks.append(dict(frequency=f, audit=a, ledger=dict(fixture.ledger)))
        if flat and i == 6:
            fixture.ledger.clear()
            s, _, _, a = audit(fixture, eps[5]/BASE - 1.)
            results["h2_flat"] = contract.coded(s[:16, :16], gamma[i])
            checks.append(dict(frequency=f, flat=True, audit=a, ledger=dict(fixture.ledger)))
    return results, checks


def fit(case, method, train, probes, device):
    key = f"{case}_{method}"
    output = RUN / "predictions" / f"{key}.npz"
    trace = RUN / "trace"
    trace.mkdir(exist_ok=True, parents=True)
    if output.is_file():
        print("skip completed", key, flush=True)
        return
    if (RUN / "sealed.json").exists():
        raise RuntimeError("Primary run already sealed")
    print("start", key, flush=True)
    wall, cpu = perf_counter(), process_time()
    with np.load(RUN / "legal" / "design.npz", allow_pickle=False) as a:
        gamma = a["gamma"]
    with np.load(RUN / "legal" / f"{case}.npz", allow_pickle=False) as a:
        data, std = a["coded_70"], float(a["coded_sigma_70"])
    assert gamma.shape == (7,24,12) and data.shape == (6,24,4,4) and std > 0
    for ff in train:
        ff.ledger.clear()
    logs = []
    path = trace / f"{key}.jsonl"
    if path.exists():
        path.replace(trace / f"{key}.interrupted{os.getpid()}.jsonl")
    with path.open("w") as stream:
        eps, other = reconstruct(method, train, gamma, data, std, logs, stream)
    slots = [sum(i in z["frequency_indices"] for z in logs) for i in range(6)]
    if slots != SLOTS:
        raise RuntimeError(f"{key}: incorrect work slots {slots}")
    times = dict(wall_s=perf_counter()-wall, cpu_s=process_time()-cpu)
    wall, cpu = perf_counter(), process_time()
    results, checks = predict(eps, gamma, method == "ind", probes)
    times.update(prediction_s=perf_counter()-wall, prediction_cpu_s=process_time()-cpu)
    final = {tuple(z["frequency_indices"]): z["best_cost"] for z in logs}
    info = dict(object_id=case, method=method, stop="frequency_candidate_cap", device=device,
                attempted_frequency_slots=sum(slots), slots=slots,
                final_cost=sum(final.values()) if method=="ind" else final[tuple(range(6))],
                candidates=len(logs), accepted=sum(z["accepted"] for z in logs),
                failed=sum("error" in z for z in logs),
                projected_fallbacks=sum(z.get("projected_fallback",False) for z in logs),
                train_ledgers=[dict(ff.ledger) for ff in train], prediction_checks=checks, **times)
    contract.write_json(trace / f"{key}.json", info)
    contract.write_npz(output, eps=eps, **results, **other, **times)
    print("done", key, times, "accepted", info["accepted"], "failures", info["failed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps","cpu"), default="mps")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    opt = parser.parse_args()
    pairs = [(case,METHODS[(i+j)%len(METHODS)]) for j in range(len(METHODS))
             for i,case in enumerate(CASES) if case in opt.cases
             and METHODS[(i+j)%len(METHODS)] in opt.methods]
    jobs = [(k,m) for k,m in pairs if not (RUN/"predictions"/f"{k}_{m}.npz").is_file()]
    if not jobs:
        print("All requested predictions already present")
        return
    from b_model import reserve_gpu
    wait = perf_counter()
    if opt.device == "mps":
        reserve_gpu()
    started, clock = perf_counter(), process_time()
    train, probes = fixtures(opt.device, False), fixtures(opt.device, True)
    trace = RUN / "trace"
    trace.mkdir(parents=True, exist_ok=True)
    summary = dict(jobs=jobs, device=opt.device, setup_s=perf_counter()-started,
                   setup_cpu_s=process_time()-clock, gpu_lock_wait_s=started-wait,
                   setup_ledgers=[dict(f.ledger) for f in train+probes])
    if opt.device == "mps":
        import torch
        summary["torch"] = str(torch.__version__)
        summary["mps_available"] = torch.backends.mps.is_available()
    target = trace / f"batch_{os.getpid()}.json"
    contract.write_json(target, summary)
    try:
        for pair in jobs:
            fit(*pair, train, probes, opt.device)
    finally:
        summary.update(batch_wall_s=perf_counter()-started, batch_cpu_s=process_time()-clock)
        contract.write_json(target, summary)
    print(f"batch_wall_s {summary['batch_wall_s']:.6f}",flush=True)


if __name__ == "__main__":
    main()
