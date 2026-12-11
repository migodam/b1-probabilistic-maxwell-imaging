"""Measure the q-plane working point with independent noise and pose mismatch."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from time import perf_counter, process_time

import a_pcb_acquire as acq
import a_pcb_fit as fit
import a_pcb_score as score
from calibration import embedded
from design import wave_noise
from network import upper
from touchstone_io import s_to_y, sym, y_to_s
import numpy as np

CI = acq.CAPS.index(20)
SEED = 202612110405
METHOD = "measured_q_workpoint"
DEST = acq.WORK / "workpoint_fit"
LEGAL = acq.WORK / "legal_workpoint_measurement.npz"


def prepare():
    geometry = acq.get_arrays(acq.WORK / "legal_geometry.npz")
    sealed = acq.get_arrays(acq.WORK / "sealed.npz")
    cold, target = sealed["uq"][:, 0], sealed["uq"][:, 1:]
    cold_waves = y_to_s(cold)
    rng = np.random.default_rng(SEED)
    eta = np.stack([wave_noise(rng, acq.K, acq.P) for _ in geometry["objects"]]) / np.sqrt(2.)
    actual = cold_waves[None, :, None] + np.asarray(acq.NOISE)[:, None, None, None, None, None] * eta[None, None]
    estimates = sym(s_to_y(actual))
    board = acq.hardware(20)
    declared = acq.bank(board, estimates)
    clean_standards = acq.bank(board, cold)
    rows = []
    for ni, noise in enumerate(acq.NOISE):
        for mi, mm in enumerate(acq.MOTION):
            for i, name in enumerate(geometry["objects"]):
                q = estimates[ni, mi, i]
                bank = declared[ni, mi, i]
                wave = actual[ni, mi, i]
                material_rms = score.rms(upper(target[mi, i] - cold[mi]))
                true_std_at_target = acq.bank(board, target[mi, i])
                rows.append(dict(
                    object=str(name), cap_ff=20, motion_mm=mm, reference_mismatch_mm=mm,
                    receiver_rms_requested=noise, q_monitor_seed=SEED,
                    q_monitor_complex_rms_measured=score.rms(upper(wave-cold_waves[mi])),
                    q_monitor_full_wave_rms=score.rms(upper(cold_waves[mi])),
                    q_monitor_admittance_error_at_measured_pose=score.rms(upper(q-cold[mi])),
                    q_monitor_admittance_error_at_cold_pose=score.rms(upper(q-cold[0])),
                    q_motion_registration_only_admittance_rms=score.rms(upper(cold[mi]-cold[0])),
                    q_material_admittance_rms=material_rms,
                    q_measurement_error_to_material=score.rms(upper(q-cold[mi]))/material_rms,
                    exact_cold_standards_error_at_target_rms=score.rms(upper(clean_standards[0]-true_std_at_target)),
                    measured_standards_error_at_actual_empty_rms=score.rms(upper(bank-clean_standards[mi])),
                    measured_standards_error_at_cold_empty_rms=score.rms(upper(bank-clean_standards[0])),
                    measured_standards_error_at_target_rms=score.rms(upper(bank-true_std_at_target)),
                    monitor_source_visits=acq.K*acq.P, nominal_p_source_visits=acq.K*acq.P*6,
                ))
    acq.old.save_npz(LEGAL, q_monitor=actual, u_observed=estimates, declared=declared)
    score.save_csv(acq.EVIDENCE / "a_workpoint_measurement.csv", rows)
    print(f"independently perturbed q monitor formed for {len(rows)} paired cases", flush=True)


def init():
    global MONITOR
    fit.init()
    MONITOR = acq.get_arrays(LEGAL)


def trial(job):
    ni, mi, i = job
    path = DEST / f"q_{ni}_{CI}_{mi}_{i}_{METHOD}.npz"
    if path.is_file():
        return path
    n, g, w, fs = acq.NOISE[ni], fit.GEOMETRY, fit.WAVES, fit.FIXTURE
    standard = MONITOR["declared"][ni, mi, i]
    measured_geometry = dict(g, u_blank=MONITOR["u_observed"][ni, mi, i])
    started, cpu = perf_counter(), process_time()
    chart, audits = fit.calibrate(standard, w["blank"][ni, CI, i], n)
    cal_sec, cal_cpu = perf_counter() - started, process_time() - cpu
    projector = fit.Projector(measured_geometry, w["board"][CI], chart, n)
    started, cpu = perf_counter(), process_time()
    objective = fit.Objective(fs, projector, w["target"][ni, CI, mi, i])
    x0 = np.full(fs.n**3, acq.FIT["initial"])
    best, stop, good, ntr, nlin = objective.minimize(x0, [(0., acq.FIT["bound"])] * len(x0))
    cost, _, _, _, x, raw, uq = best
    ext = projector.exterior(uq, standard, g["external"])
    details = dict(fft_contraction="native" if acq.fft.DYADIC else "numpy",
                   stop=stop, success=good, n_iter=ntr, n_eval=len(objective.trace), linearized_evals=nlin, objective=cost,
                   seconds=perf_counter()-started, cpu_seconds=process_time()-cpu,
                   shared_calibration_seconds=cal_sec, shared_calibration_cpu_seconds=cal_cpu,
                   rf_audit=dict(maximum_blank_rms=max(a["raw_wave_rms"] for a in audits),
                                 min_whitened_jac_sv=min(a["jacobian_sigma_min"] for a in audits),
                                 identifiable=sum(a["locally_identifiable"] for a in audits),
                                 fallback=sum(a["fallback"] for a in audits)))
    acq.old.save_npz(path, x=x.reshape(fs.shape), p=raw, u=uq, p_external=ext, observed_standard=standard,
                     trace=objective.trace, receipt=np.asarray(json.dumps(details)))
    return path


def center_pair(job):
    ni, mi, i = job
    result = score.score_one((ni, CI, mi, i, METHOD, DEST / f"q_{ni}_{CI}_{mi}_{i}_{METHOD}.npz"))
    baseline = score.score_one((ni, CI, mi, i, "workpoint", fit.FIT_PATH / f"{ni}_{CI}_{mi}_{i}_workpoint.npz"))
    new, original = result[0], baseline[0]
    for key in ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "train_noisy_rms", "h1_clean_rms",
                "h2_clean_rms", "external_clean_rms", "maximum_blank_rms"):
        new[f"exact_workpoint_{key}"] = original[key]
        new[f"measured_minus_exact_{key}"] = new[key] - original[key]
    return new, *result[1:]


def run(workers, mode):
    DEST.mkdir(exist_ok=True)
    (acq.WORK / "score_cache").mkdir(exist_ok=True)
    jobs = [(ni, mi, i) for ni in range(len(acq.NOISE)) for mi in range(len(acq.MOTION)) for i in range(6)]
    if mode in ("all", "prepare"):
        prepare()
    if mode in ("all", "fit"):
        with ProcessPoolExecutor(max_workers=workers, initializer=init) as pool:
            futures = [pool.submit(trial, job) for job in jobs]
            for count, future in enumerate(as_completed(futures), 1):
                path = future.result()
                if count % 6 == 0:
                    print(count, len(jobs), path.name, flush=True)
    if mode in ("all", "score"):
        with ProcessPoolExecutor(max_workers=workers, initializer=score.init) as pool:
            results = list(pool.map(center_pair, jobs))
        rows = [row for row, *_ in results]
        conditions = score.pairs(rows)
        for condition in conditions:
            for field in tuple(condition):
                if field.startswith(("cold_zero_", "same_motion_zero_")):
                    del condition[field]
            subset = [r for r in rows if all(r[key] == condition[key] for key in ("receiver_rms_requested","motion_mm"))]
            for key in ("rel_l2", "iou", "inside_rel_l2", "bg_rms", "train_noisy_rms", "h1_clean_rms",
                        "h2_clean_rms", "external_clean_rms", "maximum_blank_rms"):
                for metric in (f"exact_workpoint_{key}", f"measured_minus_exact_{key}"):
                    condition[f"median_{metric}"] = float(np.median([r[metric] for r in subset]))
        score.save_csv(acq.EVIDENCE / "a_workpoint_objects.csv", rows)
        score.save_csv(acq.EVIDENCE / "a_workpoint_conditions.csv", conditions)
        acq.old.save_npz(acq.WORK / "workpoint_scores.npz", x=np.stack([result[1] for result in results]),
                         h1=np.stack([result[2] for result in results]), h2=np.stack([result[3] for result in results]),
                         identifier=np.asarray([r["observation_id"] for r in rows]))
        print(f"scored {len(rows)} noisy/misregistered workpoint controls", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("all", "prepare", "fit", "score"), default="all")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    run(args.workers, args.mode)
