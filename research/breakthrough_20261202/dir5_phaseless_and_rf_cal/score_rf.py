"""Independently replay all RF materials, loaded waves and unseen antenna probes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from common_dir5 import HERE, limit_threads, relerr, save_npz, write_csv, write_json

limit_threads()

import numpy as np
from scipy.linalg import solve, svdvals
from scipy.special import hankel1, jv
from scipy.stats import binomtest

from score_synth import dense_current, field_metrics, material_metrics

ARMS = ("one_nominal", "one_offdiag", "two_50", "two_15", "three", "one_oracle")
GAIN2 = 48.0
REFERENCE = 50.0


def point(k, a, b):
    return 0.25j * hankel1(0, k * np.linalg.norm(a[:, None] - b, axis=-1))


def discretization(size, width, k, feeds, probe):
    h = width / size
    axis = h * ((np.arange(size) + 0.5) - size / 2)
    x, y = np.meshgrid(axis, axis)
    grid = np.column_stack((x.ravel(), y.ravel()))
    lag = h * np.arange(1 - size, size)
    radius = np.hypot(lag[:, None], lag)
    mid = (size - 1, size - 1)
    radius[mid] = h
    ka = k * h / np.sqrt(np.pi)
    disk = .5j * np.pi * ka * jv(1, ka) * hankel1(0, k * radius)
    disk[mid] = .5j * np.pi * ka * hankel1(1, ka) - 1
    return point(k, grid, feeds), point(k, probe, grid), disk, (k * h)**2


def antenna_forward(material, disc, z_air, z_probe_air):
    inc, probe, disk, coeff = disc
    ids, efield_a, currents, defect = dense_current(material, inc, disk)
    z = z_air - 1j * GAIN2 * coeff * (inc[ids].T @ currents)
    p = z_probe_air - 1j * GAIN2 * coeff * (probe[:, ids] @ currents)
    return z, p, ids, efield_a, defect


def wave_from_reaction(antenna, drift):
    n = len(antenna)
    ident = np.eye(n)
    z = drift + antenna
    current = 2 * np.sqrt(REFERENCE / n) * solve(z + REFERENCE * ident, ident, check_finite=False)
    return ident / np.sqrt(n) - np.sqrt(REFERENCE) * current, current


def physical_series(drift):
    diagonal = np.diag(drift)
    return np.diag(np.maximum(diagonal.real, 0.0) + 1j * diagonal.imag)


def seal(root, online):
    manifest = json.loads((root / "RF_MANIFEST.json").read_text())
    jobs, absent = [], []
    for item in manifest["observations"]:
        obs = item["observation"]
        for arm in ARMS:
            array = online / obs / f"{arm}.npz"
            receipt = array.with_suffix(".json")
            if not array.is_file() or not receipt.is_file():
                absent.append(str(array))
            else:
                summary = json.loads(receipt.read_text())
                with np.load(array, allow_pickle=False) as z:
                    m = z["material"]
                    if m.shape != (32, 32) or not np.isfinite(m).all() or m.min() < 0 or m.max() > 20:
                        raise ValueError(f"Invalid boxed material {array}")
                    if not np.isfinite(z["antenna_lifted"]).all() or not np.isfinite(z["antenna_model"]).all():
                        raise ValueError(f"Nonfinite antenna {array}")
                jobs.append(dict(item, arm=arm, array=str(array.relative_to(root)),
                                 receipt=str(receipt.relative_to(root)), stop=summary["fit"]["stop"],
                                 cpu_budget_s=summary["cpu_budget_s"]))
    if absent:
        raise RuntimeError(f"RF freeze incomplete: {len(absent)} missing, first {absent[:4]}")
    write_json(root / "RF_PREDICTION_SEAL.json", dict(count=len(jobs), predictions=jobs))
    return jobs


def load_dict(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def rank_of_map(root, case, count, ids, fields, coeff):
    row, column = np.triu_indices(count)
    sensitivity = -1j * GAIN2 * coeff * (fields[:, row] * fields[:, column]).T
    upper_offdiag = row != column
    ranks = {}
    for name, data in (("complete", sensitivity), ("offdiag", sensitivity[upper_offdiag])):
        real_jacobian = np.vstack((data.real, data.imag))
        spectrum = svdvals(real_jacobian, check_finite=False)
        save_npz(root / "rf_results/spectra" / f"{case}__{name}.npz", singular_values=spectrum,
                 active_material_ids=ids, jacobian_dimensions=real_jacobian.shape)
        ranks[name] = int(np.count_nonzero(spectrum > 1e-9 * spectrum[0]))
        ranks[name+"_maximum"] = float(spectrum[0])
    return dict(parent=case, count=count, local_support_columns=len(ids), **ranks)


def score_observation(spec):
    root, group = spec
    base = group[0]
    public = load_dict(root / base["public_file"])
    count, case = base["array_ports"], base["analysis_parent"]
    truth = load_dict(root / "rf_inputs/offline" / f"{case}.npz")
    z, d, z_air, p0 = truth["antenna"], truth["series"], truth["z_air"], truth["probe_air"]
    disc = discretization(int(public["side"]), float(public["domain_width"]), float(public["k"]),
                          public["positions"], truth["probe_positions"])
    antenna_truth_coarse, probe_truth_coarse, active, interior, truth_defect = antenna_forward(truth["chi"], disc, z_air, p0)
    known_wave = truth["raw_clean"][0]
    held = truth["probe_clean"]
    held_scatter = (truth["probe_z"] - p0) @ truth["unshunted_antenna_currents"]
    norm_delta = np.linalg.norm(z - z_air)
    upper_offdiag = ~np.eye(count, dtype=bool)
    norm_offdiag_delta = np.linalg.norm((z - z_air)[upper_offdiag])
    clean_mismatch = dict(
        coarse_state_at_truth=truth_defect,
        coarse_fine_antenna_target_relative=float(np.linalg.norm(antenna_truth_coarse - z) / norm_delta),
        coarse_fine_probe_target_relative=relerr(probe_truth_coarse - p0, truth["probe_z"] - p0),
    )
    rank = None
    if base["noise_percent"] == 0 and base["object"] in ("s2d_005", "s2d_010"):
        incidence, _, kernel, coeff = disc
        side = int(public["side"])
        ix = np.arange(len(incidence))
        y, x = np.divmod(ix, side)
        green = kernel[y[:, None] - y[active] + side - 1, x[:, None] - x[active] + side - 1]
        fields = incidence + green @ (truth["chi"].ravel()[active, None] * interior)
        rank = rank_of_map(root, case, count, ix, fields, coeff)
    rows = []
    for arm in group:
        result = load_dict(root / arm["array"])
        ledger = json.loads((root / arm["receipt"]).read_text())
        prediction, probe, _, _, state_defect = antenna_forward(result["material"], disc, z_air, p0)
        fit_replay = relerr(prediction, result["antenna_model"])
        if state_defect > 1e-10 or fit_replay > 5e-8:
            raise ValueError(f"Independent original state mismatch {arm['array']}, {state_defect=}, {fit_replay=}")
        material = material_metrics(result["material"], truth["chi"])
        actual_keep = result["mask"]
        measured_z, measured_d = result["antenna_lifted"], result["drift_lifted"]
        if arm["arm"] == "one_offdiag":
            # The diagonal of the noisy open reaction was not fitted for
            # material. Use it for the legitimate post-fit nuisance readout.
            probe_drift = physical_series(measured_z - prediction)
        else:
            probe_drift = physical_series(measured_d)
        raw_pred, predicted_currents = wave_from_reaction(prediction, probe_drift)
        total_probe = probe @ predicted_currents
        scat_probe = (probe - p0) @ predicted_currents
        conditional_probe = (probe - p0) @ truth["unshunted_antenna_currents"]
        wave_gain = ledger["rf"]["wave_at_Z_norm_bounds_ohm"]
        lifts = ledger["rf"]["shunt_diagnostics"]
        counts = ledger["fit"]["counts"]
        row = dict(arm, **material, **clean_mismatch,
                   independent_state_defect=state_defect, online_port_prediction_defect=fit_replay,
                   antenna_recovery_relative=relerr(measured_z[actual_keep], z[actual_keep]),
                   antenna_recovery_over_target=float(np.linalg.norm((measured_z - z)[actual_keep]) /
                                                      (norm_delta if actual_keep.all() else norm_offdiag_delta)),
                   antenna_recovery_offdiag_over_target=float(np.linalg.norm((measured_z-z)[upper_offdiag]) /
                                                              norm_offdiag_delta),
                   antenna_recovery_absolute_ohm=float(np.linalg.norm((measured_z - z)[actual_keep])),
                   impedance_selection_all_channels=bool(actual_keep.all()),
                   antenna_fit_over_target=float(np.linalg.norm((prediction-measured_z)[actual_keep]) /
                                                 (norm_delta if actual_keep.all() else norm_offdiag_delta)),
                   antenna_signal_norm_ohm=float(norm_delta),
                   recovered_drift_relative=relerr(measured_d, d) if arm["arm"] != "one_offdiag" else None,
                   readout_physical_series_relative=relerr(probe_drift, d),
                   heldout_probe_transfer_scatter=relerr(probe - p0, truth["probe_z"] - p0),
                   heldout_probe_scatter_with_true_current=relerr(conditional_probe, held_scatter),
                   end_to_end_antenna_current_relative=relerr(predicted_currents, truth["unshunted_antenna_currents"]),
                   loaded_port_wave_relative=relerr(raw_pred, known_wave),
                   shunt_inverse_gain_upper=max((lift["z_sensitivity_per_impedance_diff"] for lift in lifts
                                                 if lift["z_sensitivity_per_impedance_diff"] is not None), default=None),
                   wave_to_impedance_gain_upper=max(wave_gain),
                   shunt_min_dissipation_ohm=ledger["rf"]["antenna_min_dissipation"],
                   acquired_states=ledger["rf"]["acquired_states"], shots=ledger["rf"]["source_shots"],
                   cpu_s=ledger["cpu_s"], wall_s=ledger["wall_s"],
                   recovery_cpu_s=ledger["rf"]["recovery_cpu_s"], material_audits=ledger["fit"]["accepted_evaluations"],
                   current_LU=counts.get("current_LU", 0), current_LU_rhs=counts.get("current_LU_complex_rhs", 0),
                   fft2_transform_count=int(counts.get("setup_fft", 0) + 2 * counts.get("fft_green_complex_rhs", 0)))
        row.update(field_metrics(total_probe.ravel(), held.ravel(), "probe_total"))
        row.update(field_metrics(scat_probe.ravel(), held_scatter.ravel(), "probe_scatter"))
        out = root / "rf_results/heldout" / arm["observation"] / f"{arm['arm']}.npz"
        save_npz(out, probe_impedance=probe, probes_total=total_probe, probes_scatter=scat_probe,
                 model_original_wave=raw_pred, series_used_for_prediction=probe_drift,
                 model_predicted_antenna_current=predicted_currents,
                 oracle_current_probe_scatter_diagnostic=conditional_probe)
        rows.append(row)
    return rows, rank


def summaries(rows):
    keys = ["l2", "inside_l2", "background_l2", "iou", "antenna_recovery_relative",
            "antenna_recovery_over_target", "antenna_recovery_offdiag_over_target", "recovered_drift_relative",
            "probe_scatter_complex", "probe_scatter_amplitude", "probe_total_complex", "probe_total_amplitude",
            "cpu_s", "wall_s", "recovery_cpu_s", "shunt_inverse_gain_upper", "wave_to_impedance_gain_upper",
            "loaded_port_wave_relative", "coarse_fine_antenna_target_relative", "coarse_fine_probe_target_relative",
            "current_LU", "fft2_transform_count"]
    summaries, contrasts = [], []
    for count in (8, 16, 24):
        for noise in (0, 1, 3):
            block = [r for r in rows if (r["array_ports"], r["noise_percent"]) == (count, noise)]
            for arm in ARMS:
                group = [r for r in block if r["arm"] == arm]
                vals = {key: [row[key] for row in group if row[key] is not None] for key in keys}
                summaries.append(dict(count=count, noise_percent=noise, arm=arm, n=len(group),
                                      **{key: float(np.median(v)) if v else None for key, v in vals.items()}))
            for arm in ("two_50", "two_15", "three"):
                target = {r["object"]: r for r in block if r["arm"] == arm}
                for control in ("one_offdiag", "one_oracle"):
                    comparator = {r["object"]: r for r in block if r["arm"] == control}
                    for key in ("inside_l2", "probe_scatter_complex"):
                        change = np.array([target[name][key] - comparator[name][key] for name in target])
                        wins, loses = (int(np.count_nonzero(change < -1e-8)), int(np.count_nonzero(change > 1e-8)))
                        contrasts.append(dict(count=count, noise=noise, arm=arm, control=control, metric=key,
                                              median_change=float(np.median(change)), wins=wins, loses=loses,
                                              tied=len(change) - wins - loses,
                                              sign_p_descriptive=float(binomtest(wins, wins+loses, .5, alternative="greater").pvalue)
                                              if wins + loses else None))
    return summaries, contrasts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--online", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    jobs = seal(args.root, args.online or args.root / "rf_online")
    grouped = {}
    for job in jobs:
        grouped.setdefault(job["observation"], []).append(job)
    scores, ranks = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row, rank in pool.map(score_observation, ((args.root, job) for job in grouped.values())):
            scores.extend(row)
            if rank is not None:
                ranks.append(rank)
    summary, contrast = summaries(scores)
    target = args.root / "rf_results"
    write_csv(target / "scores.csv", scores)
    write_csv(target / "summary.csv", summary)
    write_csv(target / "matched_pairs.csv", contrast)
    write_csv(target / "material_jacobian_ranks.csv", ranks)
    write_json(target / "verification.json", dict(
        independent_predictions=len(scores), independent_materials=12, masks="8 independent nonloading probes",
        blind_probe_currents="recomputed from inferred material, input-derived drift, and known incident power waves",
        max_forward_relative_defect=max(r["independent_state_defect"] for r in scores),
        max_online_antenna_prediction_defect=max(r["online_port_prediction_defect"] for r in scores),
        noiseless_exact_arms_max=max(r["antenna_recovery_relative"] for r in scores
                                     if r["noise_percent"] == 0 and r["arm"] in ("one_oracle", "two_50", "two_15", "three")),
        private_rf_array_inputs="opened after complete RF_PREDICTION_SEAL.json",
    ))


if __name__ == "__main__":
    main()
