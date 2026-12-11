"""Score paid endpoints against sealed materials and genuinely held-out waves."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter
import a_pcb_acquire as acq
from a_pcb_fit import FIT_PATH, METHODS, Projector
from calibration import Chart, embedded
from evaluate import material_metrics
from imaging_score import save_csv
from network import load, upper, z_to_s
from touchstone_io import cascade_s, sym, y_to_s
import numpy as np
from scipy.linalg import svd

METRICS = ("rel_l2", "iou", "h1_clean_normalized", "h2_clean_normalized")


def rms(x):
    return float(np.sqrt(np.mean(np.abs(x)**2)))


def upsample(x):
    return x.repeat(2, axis=-3).repeat(2, axis=-2).repeat(2, axis=-1)


def hold_metrics(label, row, pred, clean, blank, noise, matrix):
    receive = upper if matrix else np.asarray
    pred, clean, blank, noise = map(receive, (pred, clean, blank, noise))
    signal = rms(clean - blank)
    error = rms(pred-clean)
    row.update({f"{label}_clean_rms": error, f"{label}_noisy_rms": rms(pred-clean-noise),
                f"{label}_receiver_rms": rms(noise), f"{label}_signal_rms": signal,
                f"{label}_clean_normalized": error/max(signal, 1e-30),
                f"{label}_full_wave_rms": rms(clean)})


def init():
    global LEGAL, WAVES, SEALED, H1, H2, H2G
    LEGAL = acq.get_arrays(acq.WORK / "legal_geometry.npz")
    WAVES = acq.get_arrays(acq.WORK / "legal_wave.npz")
    SEALED = acq.get_arrays(acq.WORK / "sealed.npz")
    H1 = acq.coil(acq.FIT_N, acq.F_HZ, 0., True)
    H2 = acq.coil(acq.FIT_N, acq.H2_HZ, 0., False)
    H2G = SEALED["h2_gamma"]


def score_one(job):
    ni, ci, mi, i, method, path = job
    cache = acq.WORK / "score_cache" / path.name
    if cache.is_file():
        data = acq.get_arrays(cache)
        return json.loads(data["row"].item()), data["x"], data["h1"], data["h2"]
    fit = acq.get_arrays(path)
    record = json.loads(fit["receipt"].item())
    cap, motion, noise = acq.CAPS[ci], acq.MOTION[mi], acq.NOISE[ni]
    nx = fit["x"]
    truth = SEALED["truth"][i]
    oi = np.ix_([12, 13], LEGAL["active"])
    z1 = H1.impedance(nx)
    z2 = H2.impedance(nx)
    h1 = z_to_s(z1)[0][oi]
    h2 = load(z_to_s(z2)[0], LEGAL["active"], H2G)[0]
    raw = SEALED["target"][ci, mi, i]
    wave = fit["p"]
    e = SEALED["receiver_eta"][i] * noise
    signal = rms(upper(raw - SEALED["empty"][ci, mi]))
    full = rms(upper(raw))
    actual = rms(upper(e))
    n_fit = acq.FIT_N
    spacing = acq.fft.parent.VECTOR_WIDTH / acq.REF_N
    cold_empty = SEALED["empty"][ci, 0]
    ub_age = SEALED["standard_by_termination"][ci, mi, 0]
    ut = SEALED["standard_by_termination"][ci, mi, i+1]
    method_std = fit["observed_standard"] if "observed_standard" in fit else WAVES[method][ci]
    row = {
        "observation_id": f"{LEGAL['objects'][i]}__pcb4_4000_n{acq.REF_N}_c{cap:03d}_m{int(100*motion):02d}_r{int(noise*1e6):03d}",
        "object": str(LEGAL["objects"][i]), "object_index": i+1,
        "cap_ff": cap, "motion_mm": motion, "receiver_rms_requested": noise, "method": method,
        "material_mesh": n_fit, "truth_mesh": acq.REF_N,
        "fft_contraction": record.get("fft_contraction", "numpy"),
        "linearized_evaluations": record["linearized_evals"], "independent_fit_complex_entries": acq.K * acq.P * (acq.P+1) // 2,
        **{key: record[key] for key in ("stop", "success", "n_iter", "n_eval", "seconds", "cpu_seconds",
                                        "shared_calibration_seconds", "shared_calibration_cpu_seconds")},
        **record["rf_audit"],
        "objective_initial": fit["trace"][0, 0], "objective_final": record["objective"],
        "fft_state_residual_max": np.max(fit["trace"][:, 3]),
        "train_clean_rms": rms(upper(wave-raw)), "train_noisy_rms": rms(upper(fit["p"]-WAVES["target"][ni, ci, mi, i])),
        "receiver_target_actual_rms": actual, "receiver_blank_actual_rms": rms(upper(WAVES["blank"][ni, ci, i] - SEALED["blank"][ci])),
        "target_full_wave_rms": full, "target_material_signal_rms": signal,
        "snr_full_wave_db": 20*np.log10(full/actual), "snr_material_difference_db": 20*np.log10(signal/actual),
        "empty_motion_p_rms": rms(upper(SEALED["empty"][ci, mi]-cold_empty)),
        "empty_drift_to_material_signal": rms(upper(SEALED["empty"][ci, mi]-cold_empty))/signal,
        "relative_standard_mismatch_at_moved_empty": rms(upper(ub_age-method_std))/rms(upper(ub_age)),
        "relative_standard_mismatch_at_target": rms(upper(ut-method_std))/rms(upper(ut)),
        "relative_standard_load_change_empty_to_target": rms(upper(ut-ub_age))/rms(upper(ut)),
        "voxels_at_lower_bound": int(np.count_nonzero(nx <= 1e-12)),
        "voxels_at_upper_bound": int(np.count_nonzero(nx >= acq.FIT["bound"]-1e-12)),
    }
    row.update(material_metrics(upsample(nx), truth, spacing**3))
    h1_clean, h2_clean = SEALED["h1"][mi, i], SEALED["h2"][mi, i]
    hold_metrics("h1", row, h1, h1_clean, SEALED["empty_h1"][mi], SEALED["h1_eta"][i]*noise, False)
    hold_metrics("h2", row, h2, h2_clean, SEALED["empty_h2"][mi], SEALED["h2_eta"][i]*noise, True)
    ext = SEALED["exterior"][ci, mi, i]
    row.update(external_clean_rms=rms(upper(fit["p_external"]-ext)),
               external_noisy_rms=rms(upper(fit["p_external"]-ext-SEALED["exterior_eta"][i]*noise)),
               external_full_wave_rms=rms(upper(ext)))
    row = {key: value.item() if isinstance(value, np.generic) else value for key, value in row.items()}
    acq.old.save_npz(cache, row=np.array(json.dumps(row)), x=nx, h1=h1, h2=h2)
    return row, nx, h1, h2


def score_projection():
    """Cell-average projection of fine truth and exact raw scores post-search."""
    rows = []
    n, l = acq.FIT_N, acq.REF_N
    v = (acq.fft.parent.VECTOR_WIDTH / l)**3
    pooled = SEALED["truth"].reshape(6, n, 2, n, 2, n, 2).mean(axis=(2, 4, 6))
    ext = LEGAL["external"]
    for mi, motion in enumerate(acq.MOTION):
        model = acq.coil(n, acq.F_HZ, motion, True)
        model_h2 = acq.coil(n, acq.H2_HZ, motion, False)
        select = np.ix_([12, 13], LEGAL["active"])
        for i, x in enumerate(pooled):
            z = model.impedance(x)
            z2 = model_h2.impedance(x)
            u = acq.uc(z, LEGAL["gamma"])
            h1 = z_to_s(z)[0][select]
            h2 = load(z_to_s(z2)[0], LEGAL["active"], H2G)[0]
            res1 = rms(h1-SEALED["h1"][mi, i])
            res2 = rms(upper(h2-SEALED["h2"][mi, i]))
            for ci, cap in enumerate(acq.CAPS):
                board = acq.hardware(cap)
                feed = acq.front_end(motion)
                p = acq.old.pcb_wave(feed, board[0], u)
                pred = np.stack([acq.old.pcb_wave(feed, board[j], u + load_j)
                                 for j, load_j in zip(acq.HOLD_STATES, ext, strict=True)], axis=1)
                rows.append(dict(motion_mm=motion, cap_ff=cap, object=str(LEGAL["objects"][i]),
                                 p_grid_projection_clean_rms=rms(upper(p-SEALED["target"][ci, mi, i])),
                                 h1_grid_projection_clean_rms=res1, h2_grid_projection_clean_rms=res2,
                                 p_external_grid_projection_clean_rms=rms(upper(pred-SEALED["exterior"][ci, mi, i])),
                                 **material_metrics(upsample(x), SEALED["truth"][i], v)))
    save_csv(acq.EVIDENCE / "a_grid_projection.csv", rows)
    acq.old.save_npz(acq.WORK / "grid_projection.npz", x=pooled)


def score_drift_projection():
    """Use a noiseless cold chart to decompose absent-motion drift at x=0."""
    model = acq.coil(acq.FIT_N, acq.F_HZ, 0., False)
    x = np.zeros(model.shape)
    jac = model.jacobian(model.field(x))
    eye = np.eye(acq.P)
    rows = []
    iupper = np.triu_indices(acq.P)
    for ci, cap in enumerate(acq.CAPS):
        board = WAVES["board"][ci]
        sample = embedded(board, LEGAL["u_blank"])
        # Convert exact cold feeder S to chart about the code's P0.
        # Schur elimination in S yields a+K(Q+y)^(-1)K^T.
        feeder = acq.front_end(0.)
        n = acq.P
        A, B, D = feeder[:n, :n], feeder[:n, n:], feeder[n:, n:]
        transfer = np.linalg.solve(eye + D, eye)
        kb = np.sqrt(2.) * B @ transfer
        a = A - B @ transfer @ B.T
        q = 2 * transfer - eye
        chart = Chart(np.broadcast_to(a, sample.shape), np.broadcast_to(kb, sample.shape), sym(q + sample))
        project = Projector(LEGAL, board, chart, acq.NOISE[0])
        blank, _, mapping = project.forward(model.empty, pullback=True)
        if rms(upper(blank-SEALED["empty"][ci, 0])) > 1e-10:
            raise ArithmeticError("exact cold chart projection audit")
        ij = jac.conj().reshape(len(model.empty), -1)
        left = (mapping.reshape(-1, len(model.empty)) @ ij).reshape(acq.K, n, len(model.empty), -1)
        dz = 4 * (left.transpose(0, 3, 1, 2) @ mapping[:, None].swapaxes(-1, -2)).transpose(0, 2, 3, 1)
        waves = dz[..., *iupper, :].reshape(-1, np.prod(model.shape))
        real = np.concatenate((waves.real, waves.imag))
        left_basis, values, _ = svd(real, full_matrices=False, check_finite=False)
        for mi, motion in enumerate(acq.MOTION):
            drift = upper(SEALED["empty"][ci, mi]-blank).ravel()
            residual = np.r_[drift.real, drift.imag]
            ref = np.linalg.norm(residual)
            u_moved = SEALED["uq"][mi, 0]
            u_cold = LEGAL["u_blank"]
            geom = acq.old.pcb_wave(acq.front_end(0.), board, u_moved) - blank
            phase = acq.old.pcb_wave(acq.front_end(motion), board, u_cold) - blank
            interaction = SEALED["empty"][ci, mi] - blank - phase - geom
            for noise in acq.NOISE:
                visible = values >= noise / np.sqrt(2.)
                projected = left_basis[:, visible] @ (left_basis[:, visible].T @ residual)
                rejected = residual - projected
                q_shift = SEALED["uq"][mi, 0]-LEGAL["u_blank"]
                rows.append(dict(cap_ff=cap, motion_mm=motion, receiver_rms_requested=noise,
                                 empty_drift_p_rms=rms(drift), empty_drift_q_admittance_rms=rms(upper(q_shift)),
                                 empty_drift_p_to_receiver_rms=rms(drift)/noise,
                                 geometry_only_empty_p_rms=rms(upper(geom)),
                                 feeder_only_empty_p_rms=rms(upper(phase)),
                                 geometry_feeder_interaction_p_rms=rms(upper(interaction)),
                                 effective_rank_at_unit_material_l2=int(np.count_nonzero(visible)),
                                 sigma_max=values[0], projection_fraction_squared=(np.linalg.norm(projected)/ref)**2 if mi else 0.,
                                 unprojected_rms=float(np.linalg.norm(rejected)/np.sqrt(len(drift)))))
    save_csv(acq.EVIDENCE / "a_empty_drift_projection.csv", rows)


def pairs(rows):
    summary = defaultdict(list)
    cold, same_motion, other = {}, {}, {}
    for row in rows:
        key = row["receiver_rms_requested"], row["object"], row["method"]
        if row["cap_ff"] == 0:
            same_motion[key + (row["motion_mm"],)] = row
            if row["motion_mm"] == 0:
                cold[key] = row
        other[row["observation_id"], row["method"]] = row

    for row in rows:
        key = row["receiver_rms_requested"], row["object"], row["method"]
        ident = row["observation_id"]
        row["absolutely_useful"] = row["rel_l2"] <= .65 and row["iou"] >= .45
        for label, ref in (("cold_zero", cold.get(key)), ("same_motion_zero", same_motion.get(key+(row["motion_mm"],)))):
            if ref is None:
                continue
            deg = []
            for metric in METRICS:
                candidate, base = row[metric], ref[metric]
                if metric == "iou":
                    change = 100*(1-candidate/base) if base else -100*candidate
                else:
                    change = 100*(candidate/base-1)
                row[f"{label}_{metric}_degradation_pct"] = change
                deg.append(change)
            row[f"{label}_max_paired_degradation_pct"] = max(deg)
            for threshold in (2, 5):
                row[f"{label}_passes_{threshold}"] = max(deg) <= threshold
        if row["method"] == "workpoint" and (ident, "coupon") in other:
            coupon = other[ident, "coupon"]
            row["paired_workpoint_minus_coupon_rel_l2"] = row["rel_l2"]-coupon["rel_l2"]
            row["paired_workpoint_minus_coupon_iou"] = row["iou"]-coupon["iou"]
            row["paired_workpoint_minus_coupon_h1_rms"] = row["h1_clean_rms"]-coupon["h1_clean_rms"]
            row["paired_workpoint_minus_coupon_h2_rms"] = row["h2_clean_rms"]-coupon["h2_clean_rms"]
        summary[(row["receiver_rms_requested"], row["motion_mm"], row["cap_ff"], row["method"])].append(row)

    stat_keys = ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "pred_volume", "truth_volume", "h1_clean_rms",
                 "h1_clean_normalized", "h2_clean_rms", "h2_clean_normalized", "train_clean_rms", "train_noisy_rms",
                 "external_clean_rms", "snr_full_wave_db", "snr_material_difference_db", "target_material_signal_rms",
                 "target_full_wave_rms", "empty_motion_p_rms", "empty_drift_to_material_signal", "seconds",
                 "receiver_target_actual_rms", "relative_standard_mismatch_at_target", "relative_standard_mismatch_at_moved_empty",
                 "paired_workpoint_minus_coupon_rel_l2", "paired_workpoint_minus_coupon_iou",
                 "paired_workpoint_minus_coupon_h1_rms", "paired_workpoint_minus_coupon_h2_rms")
    out = []
    for (noise, mm, cap, method), values in sorted(summary.items()):
        base = dict(receiver_rms_requested=noise, motion_mm=mm, cap_ff=cap, method=method,
                    objects=len(values), absolute_useful=sum(row["absolutely_useful"] for row in values),
                    converged=sum(row["success"] for row in values))
        for label in ("cold_zero", "same_motion_zero"):
            for threshold in (2,5):
                base[f"{label}_count_pass_{threshold}"] = sum(row.get(f"{label}_passes_{threshold}", False) for row in values)
            base[f"{label}_worst_degradation_pct"] = max(row.get(f"{label}_max_paired_degradation_pct", 0.) for row in values)
        for metric in stat_keys:
            have = [row[metric] for row in values if metric in row]
            if have:
                base[f"median_{metric}"] = float(np.median(have))
                base[f"min_{metric}"] = float(np.min(have))
                base[f"max_{metric}"] = float(np.max(have))
        out.append(base)
    return out


def run(workers, partial):
    t0 = perf_counter()
    (acq.WORK / "score_cache").mkdir(exist_ok=True)
    jobs = [(ni, ci, mi, i, method, FIT_PATH / f"{ni}_{ci}_{mi}_{i}_{method}.npz")
            for ni in range(len(acq.NOISE)) for ci in range(len(acq.CAPS))
            for mi in range(len(acq.MOTION)) for i in range(6) for method in METHODS]
    missing = [job[-1] for job in jobs if not job[-1].is_file()]
    if missing and not partial:
        raise FileNotFoundError(f"{len(missing)} prediction endpoints missing. First: {missing[0]}")
    if missing:
        pending_cells = {(job[0], job[1], job[2]) for job in jobs if not job[-1].is_file()}
        jobs = [job for job in jobs if (job[0], job[1], job[2]) not in pending_cells]
    with ProcessPoolExecutor(max_workers=workers, initializer=init) as pool:
        scored = list(pool.map(score_one, jobs, chunksize=4))
    rows = [row for row, *_ in scored]
    summary = pairs(rows)
    tag = "_partial" if missing else ""
    table_dir = acq.WORK if missing else acq.EVIDENCE
    save_csv(table_dir / f"a_4p_objects{tag}.csv", rows)
    save_csv(table_dir / f"a_4p_conditions{tag}.csv", summary)
    acq.old.save_npz(acq.WORK / f"scored_predictions{tag}.npz", x=np.stack([r[1] for r in scored]),
                     h1=np.stack([r[2] for r in scored]), h2=np.stack([r[3] for r in scored]),
                     identifier=np.array([r["observation_id"] for r in rows]),
                     method=np.array([r["method"] for r in rows]))
    print(f"scored {len(rows)} endpoints in {perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--projections", action="store_true")
    cli.add_argument("--partial", action="store_true")
    args = cli.parse_args()
    if args.projections:
        init()
        score_projection()
        score_drift_projection()
    else:
        run(args.workers, args.partial)
