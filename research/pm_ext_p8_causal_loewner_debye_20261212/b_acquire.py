"""Frozen phantom generator for P8. Inversion must never import this module."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from time import perf_counter, process_time
import shutil
import traceback

for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from b_model import BASE, CASES, FREQ, PARENT, ROOT, RUN, Fixture, debye, contract
from acquire import thermal, parent_grid

B = (BASE, 0., 0.)
A = (1., 0., 0.)
F = (3.116, 1.592, 0.050)
L = (12.99, 24.40, 0.397)
M = (13.81, 35.55, 0.738)
H = (23.20, 46.05, 1.306)


def phantom(points, name):
    def ell(center, axes, power=2):
        return np.sum(((points - center) / axes)**power, axis=1) < 1

    result = np.tile(B, (len(points), 1))
    if name == "d1":
        mask = ell((-.014,.016,-.009), (.345,.295,.315))
        roi = mask & ell((.085,-.043,.035), (.152,.135,.143))
        result[mask], result[roi] = L, H
    elif name == "d2":
        mask = ell((.018,-.016,.015), (.299,.334,.267), 4)
        roi = mask & ell((-.039,.033,-.012), (.157,.171,.132))
        result[mask], result[roi] = M, A
    elif name == "d3":
        left = ell((-.194,-.061,.029), (.154,.195,.207))
        roi = ell((.161,.065,-.042), (.174,.167,.132))
        mask = left | roi
        result[left], result[roi] = F, M
    elif name == "d4":
        center, axes = (-.016,.01,.021), np.array([.326,.277,.247])
        mask = ell(center, axes, 4)
        roi = ell(center, .55 * axes, 4)
        result[mask] = F
    else:
        raise ValueError(name)
    return np.column_stack((result, mask, roi))


def volume(model, name):
    order = 4
    shifts = (np.arange(order) + .5) / order - .5
    total = np.zeros((model.voxels, 5))
    for k in np.ndindex((order,)*3):
        total += phantom(model.points + model.h * shifts[list(k)], name)
    fields = (total.T / order**3).reshape((5,) + model.shape)
    theta = fields[:3]
    return dict(theta24=theta, theta12=np.stack([parent_grid(v) for v in theta]),
                fraction24=fields[3], roi_fraction24=fields[4],
                mask24=fields[3] >= .5, roi24=fields[4] >= .5)


def responses(model, theta, f, gamma):
    chi = debye(theta, f) / BASE - 1
    s, _, _, residual = model.evaluate(chi)
    audit = dict(frequency_ghz=f, n=model.n, **model.last_audit, ledger=dict(model.ledger))
    if (not np.isfinite(s).all() or residual > 3e-6 or audit["main_spectral_norm_s"] > 1 + 1e-6
            or audit["main_min_hermitian_z"] < -1e-6):
        raise ArithmeticError(audit)
    wave = contract.coded(s[:16, :16], gamma)
    probe = contract.held_probe_response(s, gamma)
    return s, wave, probe, audit


def generate(case):
    t, cpu = perf_counter(), process_time()
    seed = 812120 + CASES.index(case)
    rng = np.random.default_rng(seed)
    tolerance = rng.uniform(.995, 1.005, (12, 3, 3))
    codes = np.load(RUN / "legal/design.npz")["codes"]
    theta = None
    by_freq, audit = [], []
    for f in FREQ:
        wall = perf_counter()
        gamma = contract.load_states(codes, f, tolerance)
        model = Fixture(24, f, held=True, fine=True)
        if theta is None:
            theta = volume(model, case)
        s, w, h, fine_audit = responses(model, theta["theta24"], f, gamma)
        blank_h = contract.held_probe_response(model.background_S, gamma)
        blank_w = contract.coded(model.background_S[:16, :16], gamma)
        coarse = Fixture(12, f, held=True)
        s12, w12, h12, coarse_audit = responses(coarse, theta["theta12"], f, gamma)
        by_freq.append((s, w, h, blank_h, blank_w, s12, w12, h12))
        audit.append(dict(fine=fine_audit, projected=coarse_audit, seconds=perf_counter()-wall))
        print(f"{case} {f:.1f} GHz fine+projected {perf_counter()-wall:.2f}s", flush=True)
    s, w, h, bh, bw, s12, w12, h12 = map(np.stack, zip(*by_freq))
    schedule = contract.acquisition_times(70)["coded"]
    sigma = schedule["thermal_sigma"]
    private = dict(**theta, tolerance=tolerance, fine_s=s, coarse_s=s12,
                   coded_clean=w[:-1], coded_blank=bw[:-1], coarse_coded=w12[:-1],
                   h1_clean=h[:-1], h1_blank=bh[:-1], coarse_h1=h12[:-1],
                   h2_clean=w[-1], h2_blank=bw[-1], coarse_h2=w12[-1])
    legal = {}
    for key in ("coded", "h1", "h2"):
        clean = private[key + "_clean"]
        destination = legal if key == "coded" else private
        destination[key + "_70"] = clean + sigma * thermal(rng, clean.shape, symmetric=key != "h1")
        destination[key + "_sigma_70"] = sigma
    contract.write_npz(RUN / "vault" / f"{case}.npz", **private)
    contract.write_json(RUN / "vault" / f"{case}_audit.json",
                        dict(case=case, seed=seed, schedule=schedule, solver=audit,
                             seconds=perf_counter()-t, cpu_seconds=process_time()-cpu))
    contract.write_npz(RUN / "legal" / f"{case}.npz", **legal)
    print(f"{case} observations ready after {perf_counter()-t:.1f}s", flush=True)


def run(case):
    inputs = (RUN / "legal" / f"{case}.npz", RUN / "vault" / f"{case}.npz",
              RUN / "vault" / f"{case}_audit.json")
    if all(p.is_file() for p in inputs):
        print(f"{case} already captured", flush=True)
        return
    try:
        generate(case)
    except Exception:
        path = RUN / "checks" / f"failed_{case}.log"
        with path.open("a", encoding="utf-8") as fp:
            traceback.print_exc(file=fp)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    for folder in ("legal", "vault", "checks"):
        (RUN / folder).mkdir(parents=True, exist_ok=True)
    design = RUN / "legal/design.npz"
    if not design.exists():
        shutil.copyfile(ROOT / ".artifacts" / PARENT.name / "legal/design.npz", design)
    with np.load(design) as config:
        assert config["codes"].shape == (24, 12)
        np.testing.assert_array_equal(np.r_[config["frequency_ghz"], config["hold_frequency_ghz"]], FREQ)
        for i, f in enumerate(FREQ):
            np.testing.assert_allclose(config["gamma"][i], contract.load_states(config["codes"], f))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, CASES))


if __name__ == "__main__":
    main()
