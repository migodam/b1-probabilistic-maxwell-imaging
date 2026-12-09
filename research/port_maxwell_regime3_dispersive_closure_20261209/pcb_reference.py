"""Replay circuit transfer under the parent's coupon contract and preserve 3D controls."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
PCB = HERE.parent / "port_maxwell_hardware_bench_20261209"
PEC = HERE.parent / "port_maxwell_parasitic_ceiling_break_20261209"
sys.path.insert(0, str(PCB))
from bench import STATES, write_json
from circuit_twin import CORNERS, external_loads, feed, make_board, resistor_fixture, series_isolation_db
from simulate import boards, fit_run, offline_extrapolation

FREQUENCIES = np.linspace(.5e9, 4e9, 141)
CAPS = (0, 2, 5, 10, 20, 40, 60, 100)
DRIFT_PCT = (.1, .2, .5, 1., -.2, -1.)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def references(out):
    seen = read_rows(PCB / "results" / "sweep.csv")
    # One whole band, three independent loads, three parasitic corners per
    # port count. These results start with a coupon containing the same bypass.
    selected = [
        row for row in seen if row["bypass_ff"] and float(row["bypass_ff"]) in CAPS
        and float(row["char_drift_pct"]) == 0
    ]
    for row in selected:
        capacitance = float(row["bypass_ff"])
        row["four_ghz_series_coupon_db"] = float(series_isolation_db(capacitance)) if capacitance else None
    save_rows(out / "pcb_reference_cap.csv", selected)
    controls = {"full_s65": "full_vna", "full_s85": "full_vna", "full_s95": "full_vna",
                "p2_k30": "native", "p4_k30": "native", "p4_k10_r2_l0_s95": "native"}
    past = []
    sources = ["scored_objects.csv", "pattern_sensitivity_budget120.csv"]
    for source in sources:
        for row in read_rows(PEC / "evidence" / source):
            if row["kind"] != "3d" or row["method"] != controls.get(row["condition"]):
                continue
            if row["condition"] == "p4_k10_r2_l0_s95" and source == "scored_objects.csv":
                continue
            result = {key: row[key] for key in (
                "condition", "object_id", "p", "k", "snr", "rel_l2", "iou",
                "h1_clean_norm", "h2_clean_norm", "fit_success", "nfev")}
            result["absolute_material_useful"] = (
                float(row["rel_l2"]) <= .65 and float(row["iou"]) >= .45)
            past.append({"source": source, **result})
    save_rows(out / "pcb_reference_3d_prior.csv", past)


def on_switch_only(n, pct):
    nominal = CORNERS["nominal"]
    corner = replace(nominal, ron_ohm=nominal.ron_ohm * (1 + pct / 100))
    return {name: make_board(FREQUENCIES, n, name, corner) for name in STATES}


def drift(out):
    began = perf_counter()
    rows = []
    for n in (2, 4):
        feeder = feed(FREQUENCIES, n, 1)
        old = boards(FREQUENCIES, n, "nominal", 0.)
        endloads = external_loads(FREQUENCIES, n)
        for mode in ("parent", "pure_ron"):
            for pct in (0., *DRIFT_PCT):
                ratio = pct / 100.
                online = (boards(FREQUENCIES, n, "nominal", 0., drift=ratio)
                          if mode == "parent" else on_switch_only(n, pct))
                for dut in range(3):
                    bg = resistor_fixture(FREQUENCIES, n, dut)
                    u = resistor_fixture(FREQUENCIES, n, dut, True)
                    score = fit_run(FREQUENCIES, old, online, feeder, bg, u, endloads, 9009+dut)
                    factor = offline_extrapolation(FREQUENCIES, old, online, n, endloads, feeder, bg, u)
                    rows.append({"ports": n, "dut": dut+1, "mode": mode, "drift_pct": pct,
                                 "blind_max_pct": score["worst_hold_pct"],
                                 "blind_increment_max_pct": score["worst_increment_pct"],
                                 "failed_bins": score["failed_bins"],
                                 "delta_q_y_max_pct": score.get("delta_q_y", {}).get("max_pct"),
                                 "independence_max_pct": factor["termination_dependence_pct"],
                                 "oracle_prediction_max_pct": factor["worst_hold_pct"]})
    save_rows(out / "pcb_reference_drift.csv", rows)
    write_json(out / "pcb_reference_drift_meta.json", {
        "seconds": perf_counter() - began, "rows": len(rows), "seconds_per_row": (perf_counter() - began)/len(rows),
        "scope": "same experiment-4 RLC devices and receivers, not measured boards",
        "ratio_definition": "fraction of the twin's baseline contact parameter; parent also moves resistors with same state jitter recipe",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "evidence")
    parser.add_argument("--references-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    references(args.output)
    if not args.references_only:
        drift(args.output)


if __name__ == "__main__":
    main()
