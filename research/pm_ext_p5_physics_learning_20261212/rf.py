"""P5 differential 5+1 on full four-port matrices. No training data or scoring labels here."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = "port_maxwell_highres_3d_benchmark_20261211"
FREQ = (2.4, 3., 3.6, 4.2)
I = np.eye(4)
UPPER = np.triu_indices(4)
RING = 2 * I - np.roll(I, 1, axis=1) - np.roll(I, -1, axis=1)
Y = np.stack([0*I, I, 2*I, np.diag([.25, .75, 1.5, 2.5]), .5*I + .5*RING])
CLOCK = time.perf_counter


def mirror(a):
    """Use only the acquired upper triangle, with ordinary transpose."""
    t = np.triu(a)
    return t + np.triu(a, 1).swapaxes(-1, -2)


def cayley(a):
    """50-ohm normalized admittance <-> S. The factors commute."""
    return np.linalg.solve(I + a, I - a)


def feeder(freqs):
    """e^(-iwt) form of circuit_twin.feed(f,4,1), with analytic line two-ports."""
    f = np.asarray(freqs, float)[:, None]
    p = np.arange(4)
    length = (318 + 19*p + 1.1 + 1.6*p) / 1000
    z = (50 + 1.8*np.cos(p + .5) - .85) / 50
    theta = length * (.75*(.135*np.sqrt(f) + .043*f) -
                      2j*np.pi*1e9*f*np.sqrt(2.05 + .026*(f/4)**2) / 299792458.)
    denominator = 2*np.cosh(theta) + (z + 1/z)*np.sinh(theta)
    r = I * ((z - 1/z)*np.sinh(theta)/denominator)[:, :, None]
    t = I * (2/denominator)[:, :, None]
    mix = np.broadcast_to(np.diag(np.linspace(.84, .89, 4)), r.shape).astype(complex).copy()
    for a, b in ((0, 1), (2, 3)):
        mix[:, a, b] = mix[:, b, a] = .1*np.exp(2j*np.pi*f[:, 0]*.19)
    return np.block([[r, t @ mix.swapaxes(-1, -2)],
                     [mix @ t, mix @ r @ mix.swapaxes(-1, -2)]])


def blocks(n):
    return n[..., :4, :4], n[..., :4, 4:], n[..., 4:, :4], n[..., 4:, 4:]


def terminate(h, s):
    """Scatter from the network physically terminated at its downstream ports."""
    a, b, c, d = blocks(h)
    return a + b @ s @ np.linalg.solve(I - d @ s, c)


def fit_chart(standards):
    """Row-major homogeneous equations [I,-W] N [Y; I] = 0. No reciprocity assumed."""
    standards = np.asarray(standards, complex)
    m = len(Y)
    if standards.shape[-3:] != (m, 4, 4):
        raise ValueError("five standards, each a complete 4x4 matrix, are required")
    left = np.concatenate([np.broadcast_to(I, standards.shape), -standards], axis=-1)
    right = np.concatenate([Y, np.broadcast_to(I, Y.shape)], axis=-2)
    design = np.einsum("...kia,kbj->...kijab", left, right).reshape(
        *standards.shape[:-3], 16*m, 64)
    _, s, vh = np.linalg.svd(design, full_matrices=False)
    if np.any(s[..., -2] <= np.finfo(float).eps * max(16*m, 64) * s[..., 0]):
        raise ValueError("rank < 63: unidentified chart")
    return vh[..., -1, :].conj().reshape(*standards.shape[:-3], 8, 8), s


def decode(n, wt):
    a, b, c, e = blocks(n)
    return np.linalg.solve(a - wt @ c, wt @ e - b)


def recover(standards, wt, blank):
    """Inverse uses observed standards, observed target OFF and known nominal blank."""
    n, s = fit_chart(standards)
    delta = decode(n, wt)
    return cayley(cayley(blank) + delta), s, n


def _check(y, blank, freqs):
    if tuple(freqs) != FREQ:
        raise ValueError(f"expected GHz frequencies {FREQ}")
    if any(np.shape(a) != (4, 24, 4, 4) for a in (y, blank)):
        raise ValueError("expected four bands x twenty-four codes x four ports x four ports")
    y, blank = [mirror(np.asarray(a, complex)) for a in (y, blank)]
    if not np.isfinite(y).all() or not np.isfinite(blank).all():
        raise ValueError("nonfinite upper triangle")
    return y, blank


def acquire(y, blank, freqs):
    h = feeder(freqs)
    w = terminate(h[:, None, None], cayley(cayley(blank)[:, :, None] + Y))
    wt = terminate(h[:, None], y)
    return mirror(w), mirror(wt)


def _upper(x):
    return x[..., UPPER[0], UPPER[1]]


def relative(x, den):
    return float(np.linalg.norm(_upper(x)) / np.linalg.norm(_upper(den)))


def replay(y, blank, freqs=FREQ):
    """Return calibrated S, untreated W and metadata. No post-feed noise on this path."""
    start = CLOCK()
    y, blank = _check(y, blank, freqs)
    w, wt = acquire(y, blank, freqs)
    t = CLOCK()
    calibrated, s, _ = recover(w, wt, blank)
    calibrated = mirror(calibrated)
    done = CLOCK()
    info = dict(calibration_s=done-t, simulate_s=t-start, total_s=done-start,
                cal_rel=relative(calibrated-y, y), raw_rel=relative(wt-y, y),
                cal_delta_rel=relative(calibrated-y, y-blank),
                raw_delta_rel=relative(wt-y, y-blank),
                max_abs=float(np.max(abs(calibrated-y))),
                max_kappa63=float(np.max(s[..., 0]/s[..., -2])),
                max_sigma64_over_sigma63=float(np.max(s[..., -1]/s[..., -2])))
    return calibrated, wt, info


def inverse_tangent(n, wt, dw, blank):
    """Directional derivative for fixed standards. No adjoint or conjugate."""
    a, b, c, e = blocks(n)
    x = decode(n, wt)
    dx = np.linalg.solve(a - wt @ c, dw @ (c @ x + e))
    u = cayley(blank) + x
    return -np.linalg.solve(I + u, dx @ (I + cayley(u)))


def _dlt_rank(w, y):
    left = np.concatenate([np.broadcast_to(I, w.shape), -w], axis=-1)
    right = np.concatenate([y, np.broadcast_to(I, y.shape)], axis=-2)
    design = np.einsum("kia,kbj->kijab", left, right).reshape(-1, 64)
    return int(np.linalg.matrix_rank(design))


def _noise(rng, shape):
    return mirror(rng.standard_normal(shape) + 1j*rng.standard_normal(shape))


def gl_audit():
    """Nonreciprocal complex chains need complete matrices. Never mirror these observations."""
    rng = np.random.default_rng(5121206)

    def gaussian(shape):
        return rng.standard_normal(shape) + 1j*rng.standard_normal(shape)

    def unitary():
        return np.linalg.qr(gaussian((96, 8, 8)))[0]

    # Stack voltage above current. Cascade on [I; Ub+Yoff+Yk].
    m = (unitary() * np.geomspace(1., 3., 8)) @ unitary()
    vb = I + .04*gaussian((96, 4, 4))
    x = .06*gaussian((96, 4, 4))
    off = -2j*np.pi*3.e9*35.e-15*50*I
    c = np.block([[I, -I], [I, I]])

    def apparatus(q):
        stack = np.concatenate([np.broadcast_to(I, q.shape), q], axis=-2)
        ba = (c @ m)[:, None] @ stack
        a, b = ba[..., 4:, :], ba[..., :4, :]
        return np.linalg.solve(a.swapaxes(-1, -2), b.swapaxes(-1, -2)).swapaxes(-1, -2), a

    obs, den = apparatus((vb + off)[:, None] + np.concatenate([
        np.broadcast_to(Y, (96, 5, 4, 4)), x[:, None]], axis=1))
    n, s = fit_chart(obs[:, :-1])
    got = decode(n, obs[:, -1])
    # Verify d Phi^{-1}, including the transformation back to normalized S.
    dw = .1*gaussian(x.shape)
    wt = obs[:, -1]
    eps = 1.e-5
    plus = cayley(vb + decode(n, wt+eps*dw))
    minus = cayley(vb + decode(n, wt-eps*dw))
    tangent = inverse_tangent(n, wt, dw, cayley(vb))
    return dict(n=96, chain_condition=float(np.linalg.cond(m).max()),
                max_chart_denominator_condition=float(np.linalg.cond(den).max()),
                max_kappa63=float(np.max(s[..., 0]/s[..., -2])),
                max_delta_relative=float(np.max(np.linalg.norm(got-x, axis=(-2,-1)) /
                                                np.linalg.norm(x, axis=(-2,-1)))),
                rank_with_ring=_dlt_rank(obs[0, :5], Y),
                rank_without_ring=_dlt_rank(obs[0, :4], Y[:4]),
                tangent_epsilon=eps,
                tangent_relative=float(np.linalg.norm(tangent-(plus-minus)/(2*eps)) /
                                       np.linalg.norm(tangent)))


def diagnostics(legal, out, evidence, compare_circuit=False):
    """Offline *reference-plane* assessment using only the four legal frequency bands."""
    start, cpu = CLOCK(), time.process_time()
    sys.path.insert(0, str(HERE.parent / BENCH))
    from contract import TARGETS, coded
    with np.load(legal/"design.npz") as config:
        f = config["frequency_ghz"]
        blank = mirror(np.array([coded(a, g) for a, g in zip(config["background_s"],
                                                             config["gamma"])]))
    out.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    h = feeder(f)
    referr = None
    if compare_circuit:
        sys.path.insert(0, str(HERE.parent / "port_maxwell_hardware_bench_20261209"))
        from circuit_twin import feed
        reference = feed(1e9*f, 4, 1).conj()
        referr = float(abs(h-reference).max())
    cross_db = 20*np.log10(abs(h[:, (4,5,6,7), (1,0,3,2)]))
    report = dict(frequency_GHz=f.tolist(), matched_crosstalk_dB=-20.,
                  through_cross_dB=cross_db.tolist(), spectral_norm=np.linalg.norm(h,2,axis=(1,2)).tolist(),
                  relative_reciprocity=float(np.linalg.norm(h-h.swapaxes(-1,-2))/np.linalg.norm(h)),
                  original_circuit_max_difference=referr, gl=gl_audit())
    motion_m = .1e-3*np.array([.35,-.20,.55,-.40])
    shift = np.exp(2j*np.pi*1e9*f[:,None]*np.sqrt(2.05)*motion_m / 299792458.)
    records, cases, array_bank = [], [], dict(feeder=h, nominal_blank=blank, standards_Y=Y, shift=shift)
    for idx, name in enumerate(TARGETS):
        with np.load(legal/f"{name}.npz") as zi:
            for snr in (70, 80):
                y, _ = _check(zi[f"coded_{snr}"], blank, f)
                sigma = float(zi[f"coded_sigma_{snr}"])
                obs_id = f"pm_highres3d_20261211_{name}_{snr}_coded"
                cal, wt, info = replay(y, blank, f)
                w, _ = acquire(y, blank, f)
                # Same standardized directions at paired SNR levels.
                rng = np.random.default_rng(5121206 + idx)
                ws = w + sigma*_noise(rng, w.shape)
                wn = wt + sigma*_noise(rng, wt.shape)
                wm = shift[:,None,:,None] * wt * shift[:,None,None,:]
                chart, s = fit_chart(w)
                noisy_chart, _ = fit_chart(ws)
                def estimate(n, target):
                    return mirror(cayley(cayley(blank) + decode(n, target)))
                branches = dict(cal=cal, raw=wt, standard_noise=estimate(noisy_chart,wt),
                                target_noise=estimate(chart,wn), both_noise=estimate(noisy_chart,wn),
                                drift=estimate(chart,wm))
                array_bank["standards_W"] = w
                for key, data in branches.items():
                    array_bank[f"{name}_{snr}_{key}"] = data
                case = dict(observation=obs_id, object=name, snr=snr, sigma=sigma, **info)
                deviations = {}
                for key, data in branches.items():
                    err = _upper(data-y)
                    deviations[key] = np.linalg.norm(err, axis=-1)
                    case[key+"_delta_rel"] = relative(data-y,y-blank)
                    case[key+"_sigma"] = float(np.mean(abs(err)**2)**.5/(np.sqrt(2)*sigma))
                cases.append(case)
                den = np.linalg.norm(_upper(y-blank), axis=-1)
                for i, freq in enumerate(f):
                    for k in range(24):
                        records.append(dict(observation=obs_id, frequency_GHz=freq, code_zero_based=k,
                                            delta_norm=den[i,k], sigma=sigma,
                                            kappa63=s[i,k,0]/s[i,k,-2], ratio64_63=s[i,k,-1]/s[i,k,-2],
                                            **{key+"_delta_rel":val[i,k]/den[i,k] for key,val in deviations.items()}))
    np.savez_compressed(out/"reference_plane.npz", **array_bank)
    for filename, rows in (("rf_blocks.csv", records), ("rf_cases.csv", cases)):
        with (evidence/filename).open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    report.update(blocks=len(records), cases=len(cases), max_abs=max(r["max_abs"] for r in cases),
                  max_kappa63=max(r["max_kappa63"] for r in cases),
                  max_ratio64_63=max(r["max_sigma64_over_sigma63"] for r in cases),
                  med_calibration_s=float(np.median([r["calibration_s"] for r in cases])),
                  actual_wall_s=CLOCK()-start, actual_cpu_s=time.process_time()-cpu)
    text = json.dumps(report, indent=2, allow_nan=False)
    (evidence/"rf_summary.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    base = HERE.parents[1]/".artifacts"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legal", type=Path, default=base/BENCH/"legal")
    parser.add_argument("--out", type=Path, default=base/HERE.name/"rf")
    parser.add_argument("--evidence", type=Path, default=HERE/"evidence")
    parser.add_argument("--compare-circuit", action="store_true",
                        help="requires scikit-rf through the original hardware script")
    cfg = parser.parse_args()
    diagnostics(cfg.legal, cfg.out, cfg.evidence, cfg.compare_circuit)
