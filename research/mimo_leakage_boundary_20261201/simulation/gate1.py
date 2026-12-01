"""Acquire opaque wave files, estimate from wave files, then score using archived truth."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from loaded_vie import LoadedVIE, interface, offdiag, regression_against_legacy
from measurement import (CHAINS, DWELL_S, ENERGY_J, NOISE_CASES, RECEIVER_SIGMAS,
                         LoadAction, acquire_runs, active_sources, load_protocol, predict, virtual_recover)

OUT = Path(__file__).resolve().parents[1] / "results" / "gate1"


def record(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sources(vie):
    """Simulator-only dielectric specimens; local electronics vary within each specimen."""
    rng = np.random.default_rng(6912651)
    rows = []
    sub = (np.arange(9) + .5) / 9 - .5
    sy, sx = np.meshgrid(sub, sub, indexing="ij")
    coords = vie.disk.centers[:, None, :] + (2 / vie.side) * np.stack((sx, sy), axis=-1).reshape(-1, 2)
    for obj in range(6):
        contrast = np.zeros(vie.side**2)
        center_x, center_y = rng.uniform(-.20, .20, 2)
        for inc in range(1 + obj % 3):
            x, y = rng.uniform(-.15, .15, 2) + [center_x, center_y]
            major, minor = rng.uniform(.13, .25), rng.uniform(.08, .19)
            angle = rng.uniform(0, 2*np.pi)
            d = coords - [x, y]
            u = d[..., 0] * np.cos(angle) + d[..., 1] * np.sin(angle)
            v = -d[..., 0] * np.sin(angle) + d[..., 1] * np.cos(angle)
            fac = np.mean((u / major)**2 + (v / minor)**2 <= 1, axis=1)
            contrast = np.maximum(contrast, rng.uniform(1.1, 4.4) * fac)
        for repeat in range(2):
            local = rng.uniform(1, 17, vie.size) + 1j*rng.uniform(-40, 40, vie.size)
            rows.append((f"g1_p{obj+1:02d}r{repeat+1}", contrast, local))
    return rows


def noisy(clean, rng, mask=None):
    realization = (rng.normal(size=clean.shape) + 1j*rng.normal(size=clean.shape))
    if mask is not None:
        realization *= mask[:, None, :]
    return np.array([clean + sig*realization for sig in RECEIVER_SIGMAS])


def acquire(out):
    start, cpu = perf_counter(), process_time()
    out.mkdir(parents=True, exist_ok=True)
    a, ideal = load_protocol(anchor=True)
    train = [i for i, s in enumerate(a) if not s.mode.endswith("held")]
    held = [i for i, s in enumerate(a) if s.mode.endswith("held")]
    ta, ha = [a[i] for i in train], [a[i] for i in held]
    active_train, active_held = active_sources(ta), active_sources(ha)
    w = LoadedVIE()
    physical, public_data, ledger = {}, {}, {}
    s0 = w.matched(w.setup(np.zeros(w.side**2)))
    direct = [LoadAction("direct_matched", "direct", np.zeros_like(s0))]
    rng = np.random.default_rng(924802)
    for tag, x, local in sources(w):
        state = w.setup(x, local)
        clean_d, log_d, amp_d = acquire_runs(w, state, direct, tuple(range(w.size)),
                                             independent_indices=(0,))
        clean_o, log_o, amp_o = acquire_runs(w, state, ta,
                                             independent_indices=(0, len(train)-1))
        clean_h, log_h, amp_h = acquire_runs(w, state, ha,
                                             independent_indices=(0,len(held)-1))
        extra = [LoadAction("open_circuit_audit", "audit", np.diag([0., 1., 0., 1., 1., 0., 1., 1.]))]
        _, log_extra, _ = acquire_runs(w, state, extra, audit=True, independent_indices=(0,))
        public_data[tag+"_direct"] = noisy(clean_d[0], rng)
        public_data[tag+"_virtual"] = noisy(clean_o, rng, active_train)
        public_data[tag+"_held"] = noisy(clean_h, rng, active_held)
        physical[tag+"_s"] = w.matched(state)
        physical[tag+"_series"] = local
        physical[tag+"_chi"] = x
        physical[tag+"_held_clean"] = clean_h
        physical[tag+"_direct_clean"] = clean_d[0]
        physical[tag+"_virtual_clean"] = clean_o
        ledger[tag] = dict(direct=log_d, virtual=log_o, held=log_h, supplementary=log_extra)
    np.savez_compressed(out/"blind_reads.npz", **public_data)
    np.savez_compressed(out/"scoring_truth.npz", **physical)
    np.savez_compressed(out/"public_protocol.npz", centers=w.disk.centers, positions=w.positions,
                        s_empty=s0, z_empty=w.z0, gain=w.gain, calibrated=np.array([v.gamma for v in a]),
                        ideal=np.array([g.gamma for g in ideal]), amp_direct=amp_d, amp_virtual=amp_o,
                        amp_held=amp_h, train=train, held=held, chains=CHAINS,
                        active_train=active_train, active_held=active_held)
    record(out/"ledger.json", dict(
        observation_id="g1_32_f400_perimeter8_legacy_disk_anchor_v2",
        model="2-D scalar TM equal-area disk VIE; annular perimeter feed geometry; analytic calibration",
        legacy_open_probe_max_abs_sqrtW=regression_against_legacy(),
        common_total_incident_J=ENERGY_J, dwell_s=DWELL_S,
        receiver_noise_cases=dict(zip(NOISE_CASES, RECEIVER_SIGMAS)),
        receiver_noise_definition="independent Gaussian per real component and receiver, identical noise direction within each repeat's noise sweep",
        actions=[dict(id=v.name,type=v.mode) for v in a], wall_s=perf_counter()-start,
        cpu_s=process_time()-cpu, acquisitions=ledger))


def fit(out):
    start, cpu = perf_counter(), process_time()
    with (np.load(out/"public_protocol.npz") as p, np.load(out/"blind_reads.npz") as b):
        s0, gammas, ideal, train, held = [p[k] for k in ("s_empty","calibrated","ideal","train","held")]
        all_results, fits = {}, {}
        active = p["active_train"]
        nind, nnoanchor = 36, 46
        for tag in [k.removesuffix("_direct") for k in b.files if k.endswith("_direct")]:
            rows = []
            for i, noise in enumerate(NOISE_CASES):
                d0 = b[tag+"_direct"][i]/p["amp_direct"]
                d = .5*(d0+d0.T)
                y = b[tag+"_virtual"][i]/p["amp_virtual"]
                diag, ld = virtual_recover(y[:nind], gammas[train][:nind], s0)
                nominal, ln = virtual_recover(y[:nnoanchor], gammas[train][:nnoanchor], s0, warm=diag)
                calibrated, lc = virtual_recover(y, gammas[train], s0, warm=nominal, active=active)
                uncalibrated, lu = virtual_recover(y, ideal[train], s0, warm=diag, active=active)
                g = np.ones(len(s0))
                g[1] = -1
                alternate = g[:, None]*calibrated*g[None,:]
                g[np.setdiff1d(np.arange(len(g)), CHAINS)] = -1
                global_alternate = g[:, None]*nominal*g[None,:]
                for key, val in [("direct_raw", d0), ("direct",d), ("diag",diag), ("virtual",calibrated),
                                 ("virtual_unanchored",nominal), ("global_alternate",global_alternate),
                                 ("virtual_uncalibrated",uncalibrated), ("sign_alternate",alternate)]:
                    all_results[f"{tag}_{noise}_{key}"] = val
                rows.append(dict(case=noise, independent_only=ld, virtual=lc, unanchored=ln, virtual_no_parasitic=lu))
            fits[tag] = rows
    np.savez_compressed(out/"fits.npz", **all_results)
    record(out/"fit_details.json", dict(fits=fits, wall_s=perf_counter()-start, cpu_s=process_time()-cpu))


def wave_error(test, truth):
    delta = test-truth
    mask = abs(truth) >= .01*np.max(abs(truth))
    mag, phase = abs(test[mask])-abs(truth[mask]), np.angle(test[mask]*truth[mask].conj(),deg=True)
    return dict(relative_complex_L2=float(np.linalg.norm(delta)/np.linalg.norm(truth)),
                RMS_complex_sqrtW=float(np.sqrt(np.mean(abs(delta)**2))),
                max_complex_sqrtW=float(np.max(abs(delta))),
                RMS_amplitude_sqrtW=float(np.sqrt(np.mean(mag**2))),
                median_abs_phase_deg=float(np.median(abs(phase))),
                p95_abs_phase_deg=float(np.quantile(abs(phase),.95)),
                amp_phase_entries=int(mask.sum()), total_entries=int(mask.size))


def score(out):
    with (np.load(out/"public_protocol.npz") as p, np.load(out/"blind_reads.npz") as b,
          np.load(out/"scoring_truth.npz") as oracle, np.load(out/"fits.npz") as fit_data):
        z0 = p["z_empty"]
        held = p["calibrated"][p["held"]]
        train = p["calibrated"][p["train"]]
        am, hm = p["active_train"], p["active_held"]

        def cube(s, gs, mask, amp):
            return np.array([predict(s, g, active=a) for g, a in zip(gs, mask)])*amp

        def valid(reads, mask):
            return reads.transpose(0,2,1)[mask]

        rows, perturbations = {}, {}
        for tag in [k.removesuffix("_direct") for k in b.files if k.endswith("_direct")]:
            s_true = oracle[tag+"_s"]
            z_true = interface(s_true)
            signal = np.linalg.norm(offdiag(z_true-z0))
            true_y = oracle[tag+"_held_clean"]
            y_train = oracle[tag+"_virtual_clean"]
            for ni, noise in enumerate(NOISE_CASES):
                key0=f"{tag}_{noise}_"
                ref={}
                for arm in ("direct", "direct_raw", "diag", "virtual", "virtual_unanchored", "global_alternate", "virtual_uncalibrated", "sign_alternate"):
                    s = fit_data[key0+arm]
                    z = interface(s)
                    est = cube(s, held, hm, p["amp_held"])
                    zerr = np.linalg.norm(offdiag(z-z_true))
                    ref[arm] = dict(
                        S_relative_error=float(np.linalg.norm(s-s_true)/np.linalg.norm(s_true)),
                        deembedded_error_ohm_fro=float(zerr), error_over_target_signal=float(zerr/signal),
                        matched_receiver=wave_error(s*p["amp_direct"], oracle[tag+"_direct_clean"]),
                        held_receiver_noiseless=wave_error(valid(est, hm),valid(true_y, hm)),
                        anchored_hold_noiseless=wave_error(valid(est[6:], hm[6:]),valid(true_y[6:], hm[6:])),
                        standard_hold_noiseless=wave_error(est[:6],true_y[:6]),
                        held_receiver_measured=wave_error(valid(est, hm),valid(b[tag+"_held"][ni], hm)),
                        max_singular_S=float(np.linalg.norm(s,2)),
                        minimum_real_Z_eig_ohm=float(np.linalg.eigvalsh((z+z.conj().T)/2)[0]))
                    if arm in ("diag","virtual","virtual_unanchored","global_alternate","sign_alternate"):
                        pred_train = cube(s, train, am, p["amp_virtual"])
                        ref[arm]["training_separate"] = dict(
                            independent=wave_error(pred_train[:36],y_train[:36]),
                            coupled=wave_error(pred_train[36:46],y_train[36:46]),
                            anchor=wave_error(valid(pred_train[46:],am[46:]),valid(y_train[46:],am[46:])))
                    if arm not in ("sign_alternate","global_alternate","direct_raw"):
                        perturbations.setdefault((tag[:-1],noise,arm),[]).append(offdiag(z))
                rows[(tag,noise)] = dict(tag=tag, noise_case=noise, true_target_signal_ohm=float(signal),
                    exact_offdiag_repeat_ohm=None, arms=ref)
        for row in rows.values():
            tag = row["tag"]
            sibling = tag[:-1]+("2" if tag[-1]=="1" else "1")
            row["exact_offdiag_repeat_ohm"] = float(np.linalg.norm(offdiag(
                interface(oracle[tag+"_s"])-interface(oracle[sibling+"_s"]))))
        summary = {}
        for noise in NOISE_CASES:
            entries = [row for (_, n), row in rows.items() if n==noise]
            by_arm={}
            for arm in ("direct","diag","virtual","virtual_unanchored","global_alternate","virtual_uncalibrated","sign_alternate"):
                vals = [row["arms"][arm] for row in entries]
                groups = [np.linalg.norm(v[0]-v[1]) / next(
                    row["true_target_signal_ohm"] for row in entries if row["tag"].startswith(obj))
                    for (obj, n, method), v in perturbations.items() if n==noise and method==arm]
                by_arm[arm] = dict(
                    median_S_relative_error=float(np.median([v["S_relative_error"] for v in vals])),
                    median_deembedded_error_ohm=float(np.median([v["deembedded_error_ohm_fro"] for v in vals])),
                    median_error_over_target_signal=float(np.median([v["error_over_target_signal"] for v in vals])),
                    max_error_over_target_signal=float(np.max([v["error_over_target_signal"] for v in vals])),
                    median_held_error_rel=float(np.median([v["held_receiver_noiseless"]["relative_complex_L2"] for v in vals])),
                    median_held_complex_RMS_sqrtW=float(np.median([v["held_receiver_noiseless"]["RMS_complex_sqrtW"] for v in vals])),
                    median_held_amp_RMS_sqrtW=float(np.median([v["held_receiver_noiseless"]["RMS_amplitude_sqrtW"] for v in vals])),
                    median_held_phase_p95_deg=float(np.median([v["held_receiver_noiseless"]["p95_abs_phase_deg"] for v in vals])),
                    median_local_perturbation_over_target_signal=float(np.median(groups)) if groups else None,
                    max_singular_S=float(max(v["max_singular_S"] for v in vals)),
                    min_hermitian_Z_eig_ohm=float(min(v["minimum_real_Z_eig_ohm"] for v in vals)))
            summary[noise]=by_arm
        record(out/"scores.json", dict(object_count=6, repeated_local_load_conditions=2,
            summary=summary, per_condition=list(rows.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["all","acquire","fit","score"])
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    with threadpool_limits(1):
        for op in ["acquire","fit","score"] if args.stage=="all" else [args.stage]:
            globals()[op](args.output)
