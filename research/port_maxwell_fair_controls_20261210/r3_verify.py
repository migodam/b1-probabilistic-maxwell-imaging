"""Read-only checks on released acquisition schedules and completed R3 arrays."""

import argparse
import csv
import json
from pathlib import Path

from r3_schedule import ARMS, BUDGETS, SCOPES, SWITCH_MS, conditions, formal_jobs, matched_park_jobs


HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def verify(evidence, artifacts):
    import numpy as np

    paths = artifacts / "cases"
    group = read_csv(evidence / "r3_equal_total_time.csv")
    objects = read_csv(evidence / "r3_equal_total_time_dut.csv")
    assert len(group) == 336 and len(objects) == 1008
    assert {row["dut"] for row in objects} == {"1", "2", "3"}
    study = json.loads((evidence / "r3_equal_total_time_run.json").read_text())
    assert study["completed_cases"] == len(formal_jobs()) == 192

    for job in formal_jobs():
        stem = paths / job.key
        receipt = json.loads(stem.with_suffix(".json").read_text())
        assert len(receipt["methods"]) == (3 if job.two_arm else 2)
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
            basis_shape = (141, job.ports, job.ports)
            assert data["chart_a"].shape == data["offline_truth"].shape == basis_shape
            assert data["candidate_roots"].shape[0] == 141 and data["passive_candidate_count"].min() >= 1
            expected_shape = (7 if job.two_arm else 8, *basis_shape)
            assert data["legal_raw_wave"].shape == data["receiver_noise_direction"].shape == expected_shape
            assert np.isfinite(data["legal_raw_wave"]).all()
            assert np.isfinite(data["offline_truth"]).all()
            clean = data["target_clean_wave_offline"]
            noise = data["receiver_noise_direction"]
            sigma0, sigma1 = receipt["sigma_anchor"], receipt["sigma_series"]
            assert np.array_equal(data["legal_raw_wave"][:5], (clean+noise*sigma0)[:5])
            assert np.array_equal(data["legal_raw_wave"][5:], (clean+noise*sigma1)[5:])
        frequencies = read_csv(stem.with_suffix(".csv"))
        assert len(frequencies) == 141 * len(receipt["methods"])
        for m in receipt["methods"]:
            rows = [r for r in frequencies if r["method"] == m["method"]]
            assert m["worst_delta_q_pct"] == max(float(row["q_delta_error_pct"]) for row in rows)
            assert m["wrong_branch_bins"] == sum(row["wrong_branch"] == "True" for row in rows)
            assert m["witness_rejected_all_multi_bins"] == sum(row["witness_rejected_all_multi"] == "True" for row in rows)
    for ledger, _ in conditions():
        lookup = {k: str(ledger[k]) for k in ("scope", "switch_ms", "triple_budget_multiplier", "ports", "arm")}
        matched = [r for r in group if all(r[k] == v for k, v in lookup.items())]
        assert len(matched) == (3 if ledger["arm"] == "ab" else 2)
        for row in matched:
            assert float(row["charged_total_ms"]) == ledger["charged_total_ms"]
            assert float(row["time_balance_residual_ms"]) == 0
            assert float(row["anchor_dwell_ms"]) == ledger["anchor_dwell_ms"]
            assert float(row["series_dwell_ms"]) == ledger["series_dwell_ms"]
    parity = json.loads((evidence / "r3_parent_raw_parity.json").read_text())
    assert len(parity["rows"]) == 18
    assert parity["maximum_absolute_difference"] <= 2e-15
    control = read_csv(evidence / "r3_matched_park_control.csv")
    assert len(control) == len(matched_park_jobs()) == 24
    band = [r for r in group if r["method"] == "band_gls"]
    index = {(r["scope"], r["switch_ms"], r["triple_budget_multiplier"], r["ports"], r["arm"]): r for r in band}
    earliest = []
    for scope in SCOPES:
        for switch in SWITCH_MS:
            for arm in ARMS:
                eligible = [
                    m for m in BUDGETS if all(
                        index[(scope, str(switch), str(m), str(n), arm)]["conditional_error_wrong_branch_pass"] == "True"
                        for n in (2, 4)
                    )
                ]
                earliest.append(dict(scope=scope, switch_ms=switch, arm=arm,
                                     earliest_triple_budget_multiplier=min(eligible, default=None)))
    methods = []
    for arm in ARMS:
        for n in (2, 4):
            subset = [r for r in band if r["arm"] == arm and r["ports"] == str(n)]
            gains = [float(index[(r["scope"], r["switch_ms"], r["triple_budget_multiplier"], r["ports"],
                                  "ab")]["worst_delta_q_pct"]) / float(r["worst_delta_q_pct"]) for r in subset]
            methods.append(dict(arm=arm, ports=n, minimum_equal_time_gain=min(gains), maximum_equal_time_gain=max(gains),
                                largest_raw_competitive_bins=max(int(r["ab_candidate_competitive_bins"]) for r in subset),
                                largest_retained_competitive_bins=max(int(r["retained_competitive_bins"]) for r in subset),
                                largest_witness_absolute_reject_bins=max(int(r["witness_rejected_all_bins"]) for r in subset),
                                largest_witness_absolute_reject_multi_bins=max(
                                    int(r["witness_rejected_all_multi_bins"]) for r in subset)))
    (evidence / "r3_acceptance.json").write_text(json.dumps({
        "earliest_error_and_zero_wrong_branch_conditions": earliest, "band_method_summary": methods,
        "cases_verified": len(formal_jobs()), "aggregate_rows_verified": len(group), "dut_rows_verified": len(objects),
        "exact_parent_raw_count": sum(r["exact_parent_wave"] for r in parity["rows"]),
        "wrong_branch_bins_any_method_and_group": max(int(r["wrong_branch_bins"]) for r in group),
    }, indent=2, allow_nan=False) + "\n")
    print("Verified 192 array/score cases, both equal-time ledgers, 24 fixed-fixture controls, 18 parent raw matches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE/"evidence")
    parser.add_argument("--artifacts", type=Path, default=HERE.parents[1]/".artifacts"/HERE.name/"r3_equal_total_time")
    args = parser.parse_args()
    verify(args.evidence, args.artifacts)
