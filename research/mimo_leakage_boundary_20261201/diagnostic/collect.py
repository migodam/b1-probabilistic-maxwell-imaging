"""Generate new direct power-wave observations and store the scorer's key separately."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from diagnostic.design import (
    BANDS, DEV_COUNT, DWELL_S, GAIN_STD, GRADES, IF_NOISE_SQRT_W, LOAD_STD,
    PHASE_STD_RAD, PORTS, POWER_W, TEST_COUNT, WAVE_AMPLITUDE, calibration_shapes,
    hidden_load, holdout_gamma, local_series, specimen, target_cells,
)
from simulation.loaded_vie import LoadedVIE, interface, offdiag, shell_cells

STUDY = Path(__file__).resolve().parents[1]
UPPER = np.triu_indices(PORTS, 1)


def empty_calibration(out):
    """Public standards at both frequencies, plus independently acquired blanks."""
    start, cpu = perf_counter(), process_time()
    shape_list = list(calibration_shapes())
    blank, bank, materials, repeats = [], [], [], []
    for band in BANDS:
        w = LoadedVIE(32, band)
        gamma = np.zeros((PORTS, PORTS), complex)
        state0 = w.setup(np.zeros(w.disk.n))
        drive = WAVE_AMPLITUDE * np.eye(PORTS)
        blank.append(w.acquire(state0, gamma, drive, audit=False) / WAVE_AMPLITUDE)
        maps = np.array([np.zeros(w.disk.n)] + [target_cells(w.disk, shape) for shape in shape_list])
        if not len(materials):
            materials = maps
        bank.append([w.acquire(w.setup(m), gamma, drive, audit=False) / WAVE_AMPLITUDE for m in maps])
        band_repeats = []
        for i in range(128):
            rx, tx, _ = residuals(np.random.default_rng(18710 + 1000 * band + i))
            measured = w.acquire(state0, gamma, drive * tx[None, :], audit=False)
            band_repeats.append(read_receiver(measured, rx, np.random.default_rng(40960 + 1000 * band + i)))
        repeats.append(band_repeats)
    np.savez_compressed(out / "calibration.npz", blank=np.array(blank), library=np.array(bank),
                        material=materials, blank_repeats=np.swapaxes(repeats, 0, 1),
                        frequency_MHz=BANDS, gamma=np.array([holdout_gamma(f) for f in BANDS]))
    summary = dict(standards=len(materials), repeats_per_frequency=128,
                   direct_shots=(len(materials) + 128) * len(BANDS) * PORTS,
                   standard_arrays="high-SNR reference phantoms (zero residual in simulator)",
                   public_band_MHz=BANDS, wall_s=perf_counter()-start,
                   cpu_s=process_time()-cpu)
    summary["standard_equivalent_incident_J"] = summary["direct_shots"] * POWER_W * DWELL_S
    (out / "calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def residuals(rng):
    def error(count):
        return np.exp(rng.normal(0, GAIN_STD, count) + 1j * rng.normal(0, PHASE_STD_RAD, count))
    rx, tx = error(PORTS), error(PORTS)
    load = rng.normal(0, LOAD_STD, (5, 5)) + 1j * rng.normal(0, LOAD_STD, (5, 5))
    perturb = np.zeros((PORTS, PORTS), complex)
    perturb[3:, 3:] = (load + load.T) / 2
    return rx, tx, perturb


def read_receiver(waves, rx, rng):
    noise = IF_NOISE_SQRT_W * (rng.normal(size=waves.shape) + 1j * rng.normal(size=waves.shape))
    return (rx[:, None] * waves + noise) / WAVE_AMPLITUDE


def solve_case(w, spec, grade, target, measured, seed):
    """Make separate matched and holdout acquisitions with their physical loads."""
    count, band = grade.count, w.band
    exterior = shell_cells(w.disk, grade.thickness, grade.contrast, profile_seed=spec.shell_seed) \
        if grade.kind == "shell" else np.zeros(w.disk.n)
    chi = target + exterior
    series = local_series(spec, band, count=count)
    state = w.setup(chi, series)
    hidden_gamma = hidden_load(spec, band, count)
    gamma = np.zeros((w.size, w.size), complex)
    gamma[PORTS:, PORTS:] = hidden_gamma
    matched_drive = WAVE_AMPLITUDE * np.eye(w.size, PORTS)
    truth_wave = w.acquire(state, gamma, matched_drive, audit=False)
    exposed_s = truth_wave[:PORTS] / WAVE_AMPLITUDE
    z = interface(exposed_s)
    row = dict(chi=chi, series=series, position=w.positions, side=w.side, frequency_MHz=band,
               receiver=np.arange(3), ideal_z=z)
    if count:
        restricted_load = np.linalg.solve(np.eye(count)-hidden_gamma, 50 * (np.eye(count)+hidden_gamma))
        qhh = state.z[PORTS:, PORTS:] + restricted_load
        correction = state.z[:PORTS, PORTS:] @ np.linalg.solve(qhh, state.z[PORTS:, :PORTS])
        schur_error = float(np.linalg.norm(z - (state.z[:PORTS, :PORTS] - correction)))
        sigma_hidden = float(np.linalg.svd(qhh, compute_uv=False)[-1])
        coupling_bound = float(np.linalg.norm(state.z[:PORTS, PORTS:], 2)
                               * np.linalg.norm(state.z[PORTS:, :PORTS], "fro") / sigma_hidden)
    else:
        schur_error, sigma_hidden, coupling_bound = 0., 0., 0.
    row.update(schur_error_ohm=schur_error, sigma_hidden_ohm=sigma_hidden, bound_hidden_ohm=coupling_bound)
    if not measured:
        return z, row

    rx, tx, perturb = residuals(np.random.default_rng(seed))
    data = w.acquire(state, gamma, matched_drive * tx[None, :], audit=False)
    data = read_receiver(data[:PORTS], rx, np.random.default_rng(seed + 19))

    gamma[:PORTS, :PORTS] = holdout_gamma(band) + perturb
    held_drive = WAVE_AMPLITUDE * np.eye(w.size, 3) * tx[None, :3]
    held, audit = w.acquire(state, gamma, held_drive)
    held_observed = read_receiver(held[:3], rx[:3], np.random.default_rng(seed + 71))
    row.update(gamma=gamma, incident=held_drive, b=held, measured_b=held_observed,
               power_balance_W=audit["power_balance_max_W"],
               reciprocity=audit["antenna_reciprocity_rel"],
               passivity_ohm=audit["min_impedance_real_eig_ohm"],
               source_overlap_W=max(abs(np.asarray(audit["source_feedback_overlap_W"]))),
               normalized_measured_matched=data)
    return z, row


def sweep(split, out):
    """Generate and seal observations independently of the prediction process."""
    nlist = range(DEV_COUNT) if split == "dev" else range(DEV_COUNT, DEV_COUNT + TEST_COUNT)
    refs = {band: LoadedVIE(32, band) for band in BANDS}
    blank = np.array([w.z0 for w in refs.values()])
    labels, raw, held, audit_arrays, offline_z, offline_signal, offline_target = [], [], [], {}, [], [], []
    order = np.random.default_rng(662091 if split == "dev" else 186329)
    start, cpu = perf_counter(), process_time()
    used_ids = set()
    for i in nlist:
        spec = specimen(i)
        target = target_cells(refs[BANDS[0]].disk, spec)
        target_refs = np.array([w.setup(target).z for w in refs.values()])
        signal = target_refs - blank
        for j, grade in enumerate(GRADES):
            zs, reads, predictions, per_band = [], [], [], []
            for band in BANDS:
                w = (LoadedVIE(32, band, hidden_positions=spec.positions[:grade.count])
                     if grade.count else refs[band])
                z, detail = solve_case(w, spec, grade, target, True,
                                       seed=16210481 + 8191 * i + 70 * band)
                zs.append(z)
                reads.append(detail.pop("normalized_measured_matched"))
                predictions.append(detail["measured_b"])
                per_band.append(detail)
                # The raw oracle fixture includes physically applied load error and launch.
                if (i in (0, 12) and j in (0, 1, 4, 16)) or (i == 12 and j == len(GRADES)-1):
                    tag = f"specimen{i:02d}_{grade.name}_{band}MHz"
                    for key, val in detail.items():
                        audit_arrays[f"{tag}__{key}"] = val

            zall = np.array(zs)
            defect = zall - target_refs
            den = float(np.linalg.norm(signal[:, UPPER[0], UPPER[1]]) * np.sqrt(2))
            err = float(np.linalg.norm(defect[:, UPPER[0], UPPER[1]]) * np.sqrt(2))
            value = err / den
            obs_id = f"mlb2-{order.integers(1 << 52):013x}"
            assert obs_id not in used_ids
            used_ids.add(obs_id)
            raw.append(reads)
            held.append(predictions)
            offline_z.append(zall)
            offline_signal.append(signal)
            offline_target.append(target)
            labels.append(dict(id=obs_id, group=f"mlb2-assembly-{i:03d}", specimen=i,
                               grade=grade.name, kind=grade.kind, hidden=grade.count,
                               d_m=grade.thickness, chi=grade.contrast,
                               k400d=2*np.pi*400e6/3e8*grade.thickness,
                               signal_ohm=den, nonlocal_ohm=err, rho=value,
                               rho400=float(np.linalg.norm(offdiag(defect[0])) / np.linalg.norm(offdiag(signal[0]))),
                               rho460=float(np.linalg.norm(offdiag(defect[1])) / np.linalg.norm(offdiag(signal[1]))),
                               warning=int(value>=1),
                               schur_replay_ohm=max(d["schur_error_ohm"] for d in per_band),
                               sigma_hidden_ohm=min(d["sigma_hidden_ohm"] for d in per_band),
                               bound_hidden_ohm=float(np.linalg.norm([d["bound_hidden_ohm"] for d in per_band])),
                               balance_W=max(d["power_balance_W"] for d in per_band),
                               reciprocity=max(d["reciprocity"] for d in per_band),
                               min_passivity_ohm=min(d["passivity_ohm"] for d in per_band),
                               source_overlap_W=max(d["source_overlap_W"] for d in per_band)))
        if (i+1) % 4 == 0:
            print(f"{split} specimen {i:02d}: {len(labels)} grades, {perf_counter()-start:.1f} s", flush=True)
    noise_order = order.permutation(len(labels))
    ids = np.array([label["id"] for label in labels])
    by_order = lambda a: np.array(a)[noise_order]
    np.savez_compressed(out / f"{split}_observed.npz", id=by_order(ids), matched=by_order(raw),
                        held=by_order(held), frequency_MHz=BANDS,
                        holdout_gamma=np.array([holdout_gamma(f) for f in BANDS]))
    with (out / f"{split}_offline_labels.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=labels[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(labels)
    np.savez_compressed(out / f"{split}_offline_arrays.npz", id=ids, true_impedance=offline_z,
                        isolated_target_response=offline_signal, target_material=offline_target)
    np.savez_compressed(out / f"{split}_oracle_fixtures.npz", **audit_arrays)
    summary = dict(assemblies=len(nlist), grade_rows=len(labels), bands=BANDS, state_count=2,
                   shots_per_assembly_grade=len(BANDS)*(PORTS+3),
                   nominal_J_per_assembly_grade=len(BANDS)*(PORTS+3)*POWER_W*DWELL_S,
                   nominal_dwell_s=len(BANDS)*(PORTS+3)*DWELL_S,
                   max_balance_W=max(x["balance_W"] for x in labels),
                   max_reciprocity=max(x["reciprocity"] for x in labels),
                   min_impedance_positive_part_ohm=min(x["min_passivity_ohm"] for x in labels),
                   max_schur_replay_ohm=max(x["schur_replay_ohm"] for x in labels),
                   noise_sqrt_W_per_component=IF_NOISE_SQRT_W, local_gain_sigma=GAIN_STD,
                   local_phase_sigma_rad=PHASE_STD_RAD, gamma_sigma_per_component=LOAD_STD,
                   wall_s=perf_counter()-start, cpu_s=process_time()-cpu)
    assert summary["max_balance_W"] < 1e-11
    assert summary["max_reciprocity"] < 1e-10
    assert summary["min_impedance_positive_part_ohm"] > 0
    (out / f"{split}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


def refinement(out):
    selected = {"hidden_0", "hidden_1", "hidden_4", "shell_d010_chi4.5", "shell_d055_chi2",
                "shell_d055_chi4.5", "shell_d110_chi2", "shell_d110_chi4.5",
                "shell_d200_chi0.5", "shell_d200_chi4.5"}
    rows, raw = [], {}
    for side in (32, 64, 96):
        refs = {band: LoadedVIE(side, band) for band in BANDS}
        for i in (0, 12, 26):
            spec = specimen(i)
            target = target_cells(refs[BANDS[0]].disk, spec)
            target_ref = np.array([w.setup(target).z for w in refs.values()])
            signal = target_ref - np.array([w.z0 for w in refs.values()])
            for grade in GRADES:
                if grade.name not in selected:
                    continue
                zs = []
                for band in BANDS:
                    w = (LoadedVIE(side, band, hidden_positions=spec.positions[:grade.count])
                         if grade.count else refs[band])
                    keep_raw = i == 12 and band == 460 and grade.name == "shell_d110_chi4.5"
                    z, data = solve_case(w, spec, grade, target, keep_raw, seed=109028)
                    zs.append(z)
                    if keep_raw:
                        raw.update({f"n{side}_{grade.name}_{band}MHz__{k}": v for k, v in data.items()})
                e = np.array(zs) - target_ref
                defect = np.linalg.norm(e[:, UPPER[0], UPPER[1]]) * np.sqrt(2)
                ref = np.linalg.norm(signal[:, UPPER[0], UPPER[1]]) * np.sqrt(2)
                rows.append(dict(side=side, specimen=i, grade=grade.name, rho=defect/ref,
                                 nonlocal_ohm=defect, signal_ohm=ref))
            print(f"refined {side}² / specimen {i:02d}", flush=True)
    with (out / "refinement.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "refinement_oracle_fixtures.npz", **raw)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("calibrate", "dev", "test", "refine"))
    cli.add_argument("--out", type=Path, default=STUDY / "results")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        if args.stage == "calibrate":
            empty_calibration(args.out)
        elif args.stage == "refine":
            refinement(args.out)
        else:
            sweep(args.stage, args.out)
