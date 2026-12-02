"""Quantify analytical reference closure with archived scattering known offline."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from prepare_fresnel import HERE, MULTIFREQ, SPECIMENS, save_json


def relative_residual(predicted, measure, normalization, mask):
    return float(np.linalg.norm((predicted - measure)[mask]) / np.linalg.norm(normalization[mask]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE / "scores")
    args = parser.parse_args()
    if not (args.measured / "INDEPENDENT_INPUT_AUDIT.json").is_file():
        raise ValueError("The measured input audit must be available for offline diagnostics.")
    started_wall, started_cpu = perf_counter(), process_time()

    rows = []
    for specimen in SPECIMENS:
        for ghz in MULTIFREQ:
            path = args.measured / "offline" / specimen.identifier / f"{ghz:02d}GHz.npz"
            with np.load(path, allow_pickle=False) as data:
                change_gauge = data["offline_blank_phase_gauge"].conj()[:, None]
                oracle_scattered = data["scattered"] * change_gauge
                analytic_ref = data["strict_offset"]
                exact_ref = data["empty_vna"].conj() * change_gauge
                measured_power = abs(data["total_vna"])**2
                signal_power = measured_power - abs(data["empty_vna"])**2
                analytic_prediction = abs(oracle_scattered + analytic_ref)**2
                exact_prediction = abs(oracle_scattered + exact_ref)**2
                for split in ("acquired", "train", "hold_tx", "hold_rx"):
                    mask = data[split]
                    rows.append(dict(
                        year=specimen.year, object_id=specimen.identifier, frequency_GHz=ghz,
                        split=split, count=int(mask.sum()),
                        analytic_reference_object_power_relative=relative_residual(
                            analytic_prediction, measured_power, signal_power, mask),
                        analytic_reference_total_power_relative=relative_residual(
                            analytic_prediction, measured_power, measured_power, mask),
                        exact_reference_object_power_relative=relative_residual(
                            exact_prediction, measured_power, signal_power, mask),
                    ))

    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "fresnel_blank_reference_closure.csv"
    temporary = csv_path.with_suffix(".pending")
    with temporary.open("w", newline="") as result:
        writer = csv.DictWriter(result, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    stats = {}
    for split in ("acquired", "train", "hold_tx", "hold_rx"):
        available = [r for r in rows if r["split"] == split]
        stats[split] = {}
        for scope in ("all", "2001", "2005"):
            ratings = [r for r in available if scope == "all" or r["year"] == scope]
            values = np.array([r["analytic_reference_object_power_relative"] for r in ratings])
            relative_to_total = np.array([r["analytic_reference_total_power_relative"] for r in ratings])
            stats[split][scope] = dict(
                count=len(values), minimum=float(values.min()), median=float(np.median(values)),
                maximum=float(values.max()), total_power_relative_median=float(np.median(relative_to_total)),
                exact_blank_maximum=max(r["exact_reference_object_power_relative"] for r in ratings),
            )
    save_json(args.output / "FRESNEL_BLANK_REFERENCE_DIAGNOSTIC.json", dict(
        role="offline only, using actual full-complex scatter as a counterfactual oracle, never used to fit or select",
        expression="|conj(q_s) Y_measured + b_analytic|²; q_s is the unit phase fixed by the original independent blank scan",
        normalization="L2 of measured object-induced total-power change P_total−P_blank, separately by port group",
        exact_control="Replace b_analytic by the recorded blank put in the same source phase gauge",
        statistics=stats, rows=len(rows), wall_seconds=perf_counter()-started_wall,
        cpu_seconds=process_time()-started_cpu,
    ))
    print(stats["acquired"])


if __name__ == "__main__":
    main()
