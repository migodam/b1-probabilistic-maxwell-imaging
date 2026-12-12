"""Oracle material-space controls only, permitted after sealing all blind runs."""
import csv
import json
import os
from time import perf_counter, process_time
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from b_model import BASE, TAU, EPS0, FREQ, CASES, HERE, RUN, Fixture, debye, contract

OUT = HERE / "evidence"
KINDS = ("constant", "ohmic")
F = np.array(FREQ[:-1])
T = 3. / F
X = 2*np.pi*1e9*F*TAU
D = 1. / (1.+X**2)
BETA = float(np.mean(T*X*D) / np.mean(T*T))
SIG0 = 2*np.pi*3e9*EPS0


def check_seal():
    names = {f"predictions/{case}_{method}.npz" for case in CASES
             for method in ("const", "ind", "debye")}
    seal = json.loads((RUN / "sealed.json").read_text())
    if seal["complete"] is not True or set(seal["files"]) != names or not all(
            (RUN / name).is_file() for name in names):
        raise RuntimeError("The 12 original blind predictions must be complete")


def projections(theta):
    actual = np.array([debye(theta, f) for f in FREQ])
    constant = np.broadcast_to(actual[:4].mean(axis=0), actual.shape)
    inf, delta, sigma = theta
    alternate = (inf+D.mean()*delta, np.zeros_like(delta), sigma+SIG0*BETA*delta)
    ohmic = np.array([debye(alternate, f) for f in FREQ])
    err = actual[:-1] - ohmic[:-1]
    np.testing.assert_allclose(err.real.mean(axis=0), 0, atol=5e-14)
    np.testing.assert_allclose(T @ err.imag.reshape(4, -1), 0, atol=5e-14)
    assert min(ohmic.imag.min(), constant.imag.min()) >= 0
    return actual, dict(constant=constant, ohmic=ohmic)


def load(s, gamma):
    return (contract.take_upper(contract.coded(s[:16, :16], gamma)),
            contract.held_probe_response(s, gamma).reshape(-1))


def blocks(pairs):
    wave, probe = map(np.stack, zip(*pairs))
    return dict(coded=wave[:4], h1=probe[:4], h2=wave[-1], h12=probe[-1],
                **{f"coded_{f:.1f}": wave[i] for i, f in enumerate(F)},
                **{f"h1_{f:.1f}": probe[i] for i, f in enumerate(F)})


def score(case, n, kind, waves, reference, blank, sigma):
    row = dict(case=case, n=n, substitution=kind)
    for key, arr in waves.items():
        err = arr - reference[key]
        norm = np.linalg.norm(err)
        row[key + "_sigma"] = float(norm / (np.sqrt(2 * err.size) * sigma))
        row[key + "_relative"] = float(norm / np.linalg.norm(reference[key] - blank[key]))
    return row


def main():
    check_seal()
    start, cpu = perf_counter(), process_time()
    with np.load(RUN / "legal/design.npz") as design:
        codes = design["codes"]
    schedule_sigma = contract.acquisition_times(70)["coded"]["thermal_sigma"]
    material, gamma, truth, blank, substitutes = {}, {}, {}, {}, {}
    raw, provenance, setups = {}, [], []
    for case in CASES:
        with np.load(RUN / "vault" / f"{case}.npz") as vault:
            gamma[case] = [contract.load_states(codes, f, vault["tolerance"]) for f in FREQ]
            for n, field in ((12, "coarse_s"), (24, "fine_s")):
                material[case, n] = projections(vault[f"theta{n}"])
                truth[case, n] = blocks([load(s, g) for s, g in zip(vault[field], gamma[case], strict=True)])
                blank[case, n] = []
                for kind in KINDS:
                    substitutes[case, n, kind] = []

    for n in (12, 24):
        for i, f in enumerate(FREQ):
            t0, c0 = perf_counter(), process_time()
            model = Fixture(n, f, held=True, fine=(n == 24))
            setups.append(dict(n=n, freq_GHz=f, wall_s=perf_counter()-t0, cpu_s=process_time()-c0))
            for case in CASES:
                g = gamma[case][i]
                blank[case, n].append(load(model.background_S, g))
                for kind in KINDS:
                    t0, c0 = perf_counter(), process_time()
                    ledger = model.ledger.copy()
                    eps = material[case, n][1][kind][i]
                    s, _, _, residual = model.evaluate(eps/BASE-1)
                    if (not np.isfinite(s).all() or residual > 3e-6 or
                            model.last_audit["main_spectral_norm_s"] > 1+1e-6):
                        raise ArithmeticError((case, n, kind, model.last_audit))
                    result = load(s, g)
                    substitutes[case, n, kind].append(result)
                    provenance.append(dict(case=case, n=n, freq_GHz=f, substitution=kind,
                                           wall_s=perf_counter()-t0, cpu_s=process_time()-c0,
                                           ledger=dict(model.ledger-ledger), **model.last_audit))
            print(f"offline {n}^3 {f:.1f} GHz complete", flush=True)

    rows = []
    for case in CASES:
        for n in (12, 24):
            background = blocks(blank[case, n])
            actual, models = material[case, n]
            for kind in KINDS:
                received = blocks(substitutes[case, n, kind])
                for key in ("coded", "h1", "h2", "h12"):
                    raw[f"{case}_{n}_{kind}_{key}"] = received[key]
                row = score(case, n, kind, received, truth[case, n], background, schedule_sigma)
                for label, sl in (("train", slice(0,4)), ("out", 4)):
                    row[label + "_eps_rel"] = float(
                        np.linalg.norm(models[kind][sl]-actual[sl]) / np.linalg.norm(actual[sl]-BASE))
                rows.append(row)
        rows.append(score(case, 12, "grid", truth[case,12], truth[case,24], blocks(blank[case,24]), schedule_sigma))

    contract.write_npz(RUN / "checks/b_control_waves.npz", **raw)
    with (OUT / "b_check_dispersion.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    stats = dict(wall_s=perf_counter()-start, cpu_s=process_time()-cpu,
                 max_vie=max(p["max_original_residual"] for p in provenance),
                 rhs=sum(p["ledger"]["forward_solve_rhs"] for p in provenance),
                 max_norm_s=max(p["main_spectral_norm_s"] for p in provenance),
                 sigma_real=schedule_sigma, beta=BETA, mean_d=float(D.mean()), sigma0=SIG0)
    contract.write_json(OUT / "b_check_control.json", dict(summary=stats, setup=setups, tests=provenance))
    print(json.dumps(stats, indent=2))
    print("case n substitution coded H1 H2 H12 (complex RMS / sigma)")
    for row in rows:
        print(row["case"], row["n"], row["substitution"],
              *(f'{row[key + "_sigma"]:.5g}' for key in ("coded", "h1", "h2", "h12")))


if __name__ == "__main__":
    main()
