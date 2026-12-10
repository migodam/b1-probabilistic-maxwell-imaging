"""Exact small-phase sensitivity of the instrument waves on the frozen Phase A packets."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path

from phase_sweep import AMPS, EVIDENCE, METHODS, OUT, PHASES, ROOT, WINDOWS, _gamma, bridge

import numpy as np
from threadpoolctl import threadpool_limits


def phase_tangent(scattering, active, gamma, phase_unit):
    """R^T diag(dGamma) R, with R the passive outgoing waves under active incidence."""
    passive = np.flatnonzero(~np.isin(np.arange(len(scattering)), active))
    sbb = scattering[np.ix_(passive, passive)]
    sba = scattering[np.ix_(passive, active)]
    transfer = np.linalg.solve(np.eye(len(passive)) - sbb * gamma[:, None, :],
                               np.broadcast_to(sba, (len(gamma), *sba.shape)))
    d_gamma = 1j * (np.pi / 180) * gamma * phase_unit
    return np.einsum("kpa,kp,kpb->kab", transfer, d_gamma, transfer, optimize=True)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out, evidence):
    freeze = json.loads((out / "freeze.json").read_text())
    rows = []
    for window, (geometry, snr) in WINDOWS.items():
        entry = freeze["coverage"][window]
        packet = out / "packets" / window
        fit = bridge._read_npz(packet / "fit.npz")
        chart_truth = bridge._read_npz(packet / "oracle_frontend.npz")
        capture_directory = ROOT / entry["capture"]
        # A capture created under an explicitly supplied --output travels with it.
        if window == "near75":
            capture_directory = out / "bridge_near_p4_k20_s75_r2_l1"
        with np.load(capture_directory / "bridge_sealed.npz", allow_pickle=False) as sample:
            truth_waves = sample["s_target_scoring"]
            true_instrument = sample["target_clean"]
        active = fit["active"]
        power_sigma = np.sqrt(2) * float(fit["target_sigma_real"])
        for index, scattering in enumerate(truth_waves):
            for method, amplitude in product(METHODS, AMPS):
                plane, _ = bridge._chart_for_arm(fit, chart_truth, index, method)

                def predict(theta):
                    gam = _gamma(fit, theta, amplitude)[index]
                    loaded = bridge.load(scattering, active, gam)[0]
                    return plane.predict(loaded)[0]

                gamma = _gamma(fit, 0., amplitude)[index]
                loaded = bridge.load(scattering, active, gamma)[0]
                local = phase_tangent(scattering, active, gamma, fit["phase_unit"][index])
                raw_zero, tangent = plane.predict(loaded, local[..., None])
                tangent = tangent[..., 0]
                step = .001
                finite = (predict(step) - predict(-step)) / (2 * step)
                rms = lambda matrices: bridge.rms(bridge.upper(matrices))
                gain = rms(tangent)
                relative_fd = rms(finite - tangent) / gain
                if not np.isfinite(relative_fd) or relative_fd > 1e-6:
                    raise ArithmeticError(f"Instrument phase tangent disagrees with its center difference in {window}")
                for phase in PHASES:
                    raw = predict(phase)
                    rows.append(dict(
                        window=window, geometry=geometry, snr_db=snr, amplitude_bound=amplitude,
                        method=method, phase_degree=phase, index=index,
                        object_id=str(fit["objects"][index]), source_observation_id=entry["observation_ids"][index],
                        thermal_sigma_complex=power_sigma, zero_tangent_raw_rms_per_degree=gain,
                        zero_tangent_thermal_units_per_degree=gain / power_sigma,
                        center_difference_relative=relative_fd,
                        phase_only_increment_rms=rms(raw - raw_zero),
                        phase_only_increment_over_thermal=rms(raw - raw_zero) / power_sigma,
                        total_mismatch_raw_rms=rms(raw - true_instrument[index]),
                        total_mismatch_over_thermal=rms(raw - true_instrument[index]) / power_sigma,
                    ))
    evidence.mkdir(parents=True, exist_ok=True)
    write_csv(evidence / "phase_wave_sensitivity.csv", rows)

    summary = []
    for window, (geometry, snr) in WINDOWS.items():
        for method, amplitude, phase in product(METHODS, AMPS, PHASES):
            group = [row for row in rows if
                     (row["window"], row["method"], row["amplitude_bound"], row["phase_degree"]) ==
                     (window, method, amplitude, phase)]
            comparison = [row for row in rows if
                          (row["window"], row["method"], row["amplitude_bound"], row["phase_degree"]) ==
                          ("near75", method, amplitude, phase)]
            assert [row["object_id"] for row in group] == [row["object_id"] for row in comparison]
            aggregate = dict(window=window, geometry=geometry, snr_db=snr,
                             amplitude_bound=amplitude, method=method, phase_degree=phase, n_objects=len(group))
            keys = ("zero_tangent_thermal_units_per_degree", "phase_only_increment_over_thermal",
                    "total_mismatch_over_thermal")
            for key in keys:
                v = np.array([row[key] for row in group])
                q1, median, q3 = np.quantile(v, [.25, .5, .75])
                aggregate.update({f"{key}_q1": q1, f"{key}_median": median, f"{key}_q3": q3})
                if window == "closed75" and key != "total_mismatch_over_thermal" and np.all(
                        [row[key] > 0 for row in comparison]):
                    ratios = v / [row[key] for row in comparison]
                    for name, value in zip(("q1", "median", "q3"), np.quantile(ratios, [.25, .5, .75])):
                        aggregate[f"{key}_closed_over_near75_{name}"] = value
                elif key != "total_mismatch_over_thermal":
                    for name in ("q1", "median", "q3"):
                        aggregate[f"{key}_closed_over_near75_{name}"] = None
            summary.append(aggregate)
    fields = list(dict.fromkeys(key for row in summary for key in row))
    write_csv(evidence / "phase_wave_sensitivity_summary.csv",
              [{key: row.get(key) for key in fields} for row in summary])
    print(f"{len(rows)} wave diagnostics; largest finite-difference relative error "
          f"{max(row['center_difference_relative'] for row in rows):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-root", type=Path, default=OUT)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.phase_root.resolve(), args.evidence.resolve())


if __name__ == "__main__":
    main()
