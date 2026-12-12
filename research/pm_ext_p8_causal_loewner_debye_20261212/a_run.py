"""Paired Regime III replay. Run local -> fit -> score in separate processes."""
import argparse
from pathlib import Path
import sys
import os
import pickle
import json
import platform
from time import perf_counter, process_time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".artifacts" / HERE.name / "a"
EVIDENCE = HERE / "evidence"
AUDIT = "port_maxwell_full_audit_remediation_20261211"
for env in "OPENBLAS_NUM_THREADS OMP_NUM_THREADS VECLIB_MAXIMUM_THREADS MKL_NUM_THREADS".split():
    os.environ[env] = "1"
os.environ["MPLCONFIGDIR"] = str(WORK / "mpl")
sys.path.insert(0, str(HERE.parent / AUDIT))
import b_regime3_run as parent
from b_regime3_run import np, SIGMA, F
from scipy.linalg import solve_triangular

IDS = [l.split("|")[1] for l in (HERE / "A_FREEZE_ZH.md").read_text().splitlines()
       if l.startswith("|b11_")]
assert len(set(IDS)) == len(IDS) == 12
CASES = ROOT / ".artifacts" / AUDIT / "b_regime3" / "cases"
CACHE = WORK / "cache"


def local(obs):
    """Replay historical estimation with only legal waves plus characterized board."""
    start = perf_counter()
    with np.load(CASES / obs / "raw.npz", allow_pickle=False) as z:
        assert np.array_equal(z["frequency_hz"], F)
        wave = z["legal_raw_wave"]
    n = wave.shape[-1]
    assert wave.shape == (8, len(F), n, n)
    model = parent.board(n)
    setup = perf_counter() - start
    cpu0 = process_time()
    estimate = parent.estimate(n, model, wave, .5, SIGMA, common_covariance=True)
    estimate["cpu_parent_s"] = process_time() - cpu0
    estimate["input_board_s"] = setup
    with (CACHE / (obs+".pkl")).open("wb") as out:
        pickle.dump(estimate, out, protocol=5)
    print(obs, "wall, local+band", round(estimate["seconds_total"], 3), flush=True)


def read_local(obs):
    # This is a local, private scratch cache. Always generate with 'local' first.
    with (CACHE / (obs+".pkl")).open("rb") as src:
        return pickle.load(src)


def metric(estimate):
    """Local Fisher factors R with R.T @ R = J.T @ inv(cov) @ J."""
    W = []
    R = []
    local = estimate["methods"]["third_arm_local_gls"]
    for k, (solver, roots, anchors) in enumerate(zip(
            estimate["locals"], estimate["roots"], estimate["known"], strict=True)):
        chosen = int(estimate["witness_info"][k, 0])
        cov = solver.raw_covariance(roots[chosen].u, anchors, SIGMA)
        w = solve_triangular(np.linalg.cholesky(cov), np.eye(len(cov)), lower=True)
        W.append(w)
        R.append(np.linalg.qr(w @ solver.rj(local[k])[1], mode="r"))
    return np.asarray(W), np.asarray(R)


import a_vf as vf
from calibration import _pack

def raw_score(estimate, W, Y):
    res = np.stack([_pack((solver.wave(u)-solver.waves)[..., *solver.upper])
                    for solver, u in zip(estimate["locals"], Y, strict=True)])
    r = np.einsum("fij,fj->fi", W, res)
    return float(np.sum(r*r))


def fit(obs, extend=False):
    estimate = read_local(obs)
    t, cpu = perf_counter(), process_time()
    W, R = metric(estimate)
    U = estimate["methods"]["third_arm_local_gls"]
    n = U.shape[-1]
    s = 1j*(F/1e9)
    y = U[:, *np.triu_indices(n)]
    N = R.shape[0]*2*R.shape[1]
    rows, models = [], {}
    if extend:
        z = json.loads((WORK / "seal" / (obs+".json")).read_text())
        meta0 = z["meta"]
        rows = z["rows"]
        prev = next((r for r in rows if r["selected"]), None)
        trigger = prev is None or prev["sse"] > 2*prev["N"]
        with np.load(WORK / "seal" / (obs+".npz"), allow_pickle=False) as f:
            models = {k:f[k] for k in f.files if k.startswith(("poles_", "coeff_", "pre_"))}
    orders = (range(9, 17) if trigger else []) if extend else range(9)
    for order in orders:
        t0 = perf_counter()
        row = dict(obs=obs, order=order, failure="")
        try:
            poles, n_reloc, refl = vf.relocate(s, y, order)
            row.update(vf_steps=n_reloc, reflected=refl)
            poles, c, T, status = vf.refine(s, y, R, poles)
            row.update(status)
            if not np.all(poles.real < 0):
                raise ArithmeticError("unstable")
            final, stats = vf.repair(poles, c, n, T)
            row.update(stats)
            y0 = vf.matrices(vf.basis(s, poles) @ c, n)
            y1 = vf.matrices(vf.basis(s, poles) @ final, n)
            k = c.size + order
            penalty = 2*k + 2*k*(k+1)/(N-k-1)
            raw = raw_score(estimate, W, y1)
            row.update(sse_unconstrained=raw_score(estimate, W, y0), sse=raw,
                       aicc=raw+penalty, k=k, N=N)
            models.update({f"poles_{order}":poles, f"pre_{order}":c, f"coeff_{order}":final})
            if not np.isfinite(raw) or not stats["certified"]:
                raise ArithmeticError("numerical or PR certificate failed")
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
            row["failure"] = str(error)
        row["seconds"] = perf_counter()-t0
        rows.append(row)
    admitted = [row for row in rows if not row["failure"]]
    selected = min(admitted, key=lambda r:r["aicc"])["order"] if admitted else -1
    meta = dict(obs=obs, n=n, model_select_s=perf_counter()-t, model_cpu_s=process_time()-cpu,
                local_s=estimate["seconds_local"], local_band_s=estimate["seconds_total"],
                board_input_s=estimate["input_board_s"], cpu_parent_s=estimate["cpu_parent_s"],
                local_sse=raw_score(estimate, W, U), selected=selected)
    if extend:
        meta.update(extension_triggered=trigger, extension_s=meta["model_select_s"],
                    extension_cpu_s=meta["model_cpu_s"], primary_selected=meta0["selected"])
        meta["model_select_s"] += meta0["model_select_s"]
        meta["model_cpu_s"] += meta0["model_cpu_s"]
    if admitted:
        poles = models[f"poles_{selected}"]
        for key, desc in [("pre","third_arm_vf_pre"), ("coeff", "third_arm_vf_pr")]:
            c = models[f"{key}_{selected}"]
            models[desc] = vf.matrices(vf.basis(s, poles)@c, n)
    for r in rows:
        r["selected"] = r["order"] == selected
    fout = WORK / ("extended" if extend else "seal")
    fout.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fout / (obs+".npz"), **models, selected=selected, n=n, frequency_hz=F)
    (fout / (obs+".json")).write_text(json.dumps(dict(meta=meta, rows=rows),
                               allow_nan=False, indent=2, default=float)+"\n")
    print(obs, "order", selected, "wall", round(meta["model_select_s"], 2),
          "white SSE (local)", round(meta["local_sse"]),
          "pre, post", [(round(r["sse_unconstrained"]), round(r["sse"])) if not r["failure"]
                       else r["failure"] for r in rows], flush=True)
    return rows, meta


def fit_all(extend=False):
    all_rows, timing = [], []
    for obs in IDS:
        rows, meta = fit(obs, extend)
        timing.append(meta)
        all_rows.extend(rows)
    suffix = "_extended" if extend else ""
    parent.write_csv(EVIDENCE / f"a_candidates{suffix}.csv", all_rows)
    parent.write_csv(EVIDENCE / f"a_times{suffix}.csv", timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["local", "fit", "extend", "score"])
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    if args.phase == "local":
        for obs in IDS:
            local(obs)
    if args.phase == "fit":
        fit_all()
    if args.phase == "extend":
        fit_all(True)
    if args.phase == "score":
        from a_score import score
        score()
