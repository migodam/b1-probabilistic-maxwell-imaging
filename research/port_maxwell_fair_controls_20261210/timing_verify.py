"""Recompute per-code parity, timed medians and execution order from saved evidence."""

import argparse
from collections import Counter
import csv
from itertools import combinations
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


HERE = Path(__file__).resolve().parent
ART = HERE.parents[1] / ".artifacts" / HERE.name / "timing"
ARMS = dict(naive_per_code_vgf="naive", woodbury_block_vgf="woodbury",
            port_maxwell_oc_reuse="port_maxwell", woodbury_fused_port_control="fused")
CASES = {"closed_modal": (10, 15, 20), "vector": (10, 30, 60), "te": (10, 30, 60)}


def csv_rows(file):
    with file.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _verify_codes(evidence, work):
    parity = {(row["fixture"], int(row["patterns"]), int(row["code_index"]), row["left"], row["right"]): row
              for row in csv_rows(evidence / "timing_parity.csv")}
    all_pairs = 0
    all_errors = {"wave": 0., "jac": 0.}
    max_s = 0.
    for fixture, budgets in CASES.items():
        earlier = None
        for k in budgets:
            with np.load(work / f"timing_outputs_{fixture}_k{k}.npz", allow_pickle=False) as source:
                x, active, codes, gamma = (source[key] for key in ("contrast", "active", "codes", "gamma"))
                outputs = {arm: tuple(source[f"{arm}_{field}"] for field in ("wave", "jac")) for arm in ARMS}
            assert len(active) == 4 and len(codes) == k
            assert x.size == (324 if fixture == "te" else 216)
            assert len(set(map(tuple, codes.tolist()))) == k and gamma.shape == codes.shape
            if earlier is not None:
                old_x, old_active, old_codes, old_gamma = earlier
                for now, old in ((x, old_x), (active, old_active), (codes[:len(old_codes)], old_codes),
                                 (gamma[:len(old_codes)], old_gamma)):
                    np.testing.assert_array_equal(now, old)
            earlier = x, active, codes, gamma
            for arm in ARMS:
                raw_wave, raw_jac = outputs[arm]
                assert raw_wave.shape == (k, 4, 4) and raw_jac.shape == (k, 4, 4, x.size)
                assert np.isfinite(raw_wave).all() and np.isfinite(raw_jac).all()
                max_s = max(max_s, float(np.linalg.svd(raw_wave, compute_uv=False)[:, 0].max()))
            for (left, lw), (right, rw) in combinations(outputs.items(), 2):
                for j in range(k):
                    row = parity[(fixture, k, j, left, right)]
                    assert row["strict_pass"] == "True" and row["code"] == "".join(map(str, codes[j]))
                    for label, left_values, right_values in zip(("wave", "jac"), lw, rw, strict=True):
                        u, v = left_values[j], right_values[j]
                        delta = np.abs(u - v)
                        numerator = np.sum(delta**2) ** .5
                        denominator = min(np.sum(np.abs(u)**2), np.sum(np.abs(v)**2)) ** .5
                        ratio = numerator / denominator
                        assert np.isclose(ratio, float(row[f"{label}_relative"]), rtol=2e-13, atol=1e-30)
                        assert np.isclose(delta.max(), float(row[f"{label}_max_abs"]), rtol=2e-13, atol=1e-30)
                        assert ratio < 1e-13
                        all_errors[label] = max(all_errors[label], float(ratio))
                    all_pairs += 1
    assert all_pairs == len(parity) == 1470 and max_s <= 1 + 1e-12
    return {"per_code_method_pairs": all_pairs, "max_wave_relative": all_errors["wave"],
            "max_jac_relative": all_errors["jac"], "max_loaded_wave_singular_value": max_s}


def _verify_timings(evidence):
    runs = csv_rows(evidence / "timing_runs.csv")
    cases = csv_rows(evidence / "timing_woodbury_comparison.csv")
    assert len(cases) == sum(map(len, CASES.values()))
    groups = Counter((row["fixture"], int(row["patterns"])) for row in cases)
    assert len(groups) == 9 and all(groups[(fixture, k)] == 1 for fixture, ks in CASES.items() for k in ks)
    receipt = json.loads((evidence / "timing_receipt.json").read_text())
    repeats = int(receipt["repeats_excluding_full_warmup_per_arm_per_case"])
    assert repeats >= 8 and repeats % 8 == 0 and receipt["warmup_count_per_arm_per_case"] == 1
    for case in cases:
        group = [r for r in runs if all(r[key] == case[key] for key in ("fixture", "patterns"))]
        assert len(group) == repeats * len(ARMS) and case["strict_pass"] == "True"
        for arm, alias in ARMS.items():
            draw = [r for r in group if r["arm"] == arm]
            assert Counter(int(r["position"]) for r in draw) == dict.fromkeys(range(1, len(ARMS) + 1), repeats // len(ARMS))
            assert {int(r["repetition"]) for r in draw} == set(range(1, repeats + 1))
            for clock in ("wall", "cpu"):
                elapsed = np.array([float(r[f"{clock}_ms"]) for r in draw])
                assert np.all(elapsed > 0)
                assert np.median(elapsed) == float(case[f"{alias}_{clock}_median_ms"])
            if alias != "port_maxwell":
                value = float(case[f"{alias}_wall_median_ms"]) / float(case["port_maxwell_wall_median_ms"])
                assert value == float(case[f"pm_vs_{alias}"])
    assert len(runs) == 9 * repeats * len(ARMS) and receipt["online_runs"] == len(runs)
    return {"complete_cases": len(cases), "timed_repeats_per_arm_case": repeats, "online_runs": len(runs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence")
    parser.add_argument("--work", type=Path, default=ART)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    check = _verify_codes(args.evidence, args.work)
    if not args.audit_only:
        check.update(_verify_timings(args.evidence))
    print(json.dumps(check, indent=2))
