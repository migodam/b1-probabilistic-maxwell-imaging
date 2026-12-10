"""Re-score the saved A endpoints without Maxwell states, optimization or fitting."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name / "phase_sweep"


def rms(x):
    return np.sqrt(np.mean(np.abs(x)**2))


def upper(x):
    a, b = np.triu_indices(x.shape[-1])
    return x[..., a, b]


def read_arrays(path, keys):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in keys}


def sources(window, freeze):
    capture = ROOT / freeze["coverage"][window]["capture"]
    cfg = json.loads((capture / "bridge_contract.json").read_text())
    sealed = read_arrays(ROOT / cfg["source"] / "sealed.npz",
                         ("truth", "h1_clean", "h1_raw", "h2_clean", "h2_raw"))
    physical = read_arrays(capture / "bridge_sealed.npz", ("target_clean", "target_thermal_direction"))
    legal = read_arrays(capture / "bridge_legal.npz", ("target_raw", "target_sigma_real"))
    if not np.allclose(legal["target_raw"]-physical["target_clean"],
                       float(legal["target_sigma_real"])*physical["target_thermal_direction"],
                       atol=3e-15, rtol=0):
        raise ValueError("Instrument noise direction differs from archived thermal construction")
    return sealed, physical, legal


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def audit_tables(records, folder, freeze):
    groups = {}
    for r in records:
        key = r["window"], float(r["amplitude_bound_frac"]), r["method"], float(r["phase_bound_deg"])
        groups.setdefault(key, {})[r["object_id"]] = r
    stats = read_csv(folder / "phase_q_sensitivity.csv")
    pairs = read_csv(folder / "phase_q_sensitivity_pairs.csv")
    max_stat, max_pair, max_old = 0., 0., 0.
    count_stats = count_pairs = count_old = 0
    for s in stats:
        key = s["window"], float(s["amplitude_bound_frac"]), s["method"], float(s["phase_bound_deg"])
        group = list(groups[key].values())
        if len(group) != 6 or int(s["n_scored"]) != 6:
            raise ValueError(f"Missing independent material in {key}")
        for field, value in s.items():
            name, _, suffix = field.rpartition("_")
            if name not in group[0] or suffix not in ("q1", "median", "q3") or not value:
                continue
            computed = np.quantile([float(r[name]) for r in group], {"q1":.25, "median":.5, "q3":.75}[suffix])
            max_stat = max(max_stat, abs(float(value)-computed))
            count_stats += 1
    for r in pairs:
        amp, method, phase, near = float(r["amplitude_bound_frac"]), r["method"], float(r["phase_bound_deg"]), r["open_window"]
        left, right = groups["closed75",amp,method,phase], groups[near,amp,method,phase]
        ids = sorted(left)
        assert len(ids) == 6 and ids == sorted(right)
        def values(window, angle, field):
            return np.array([float(groups[window,amp,method,angle][i][field]) for i in ids])
        lc, ro = values("closed75",phase,"rel_l2"), values(near,phase,"rel_l2")
        checks = {"closed_minus_open_rel_l2_median_gap": np.median(lc)-np.median(ro),
                  "closed_minus_open_rel_l2_median_paired_gap": np.median(lc-ro)}
        for window, tag in (("closed75", "closed"), (near, "open")):
            for metric, label in (("rel_l2","rel_l2"),("iou","iou"),("instrument_mismatch_at_fine_truth_over_sigma_complex","instrument"),
                                  ("instrument_mismatch_at_fine_truth_rms", "instrument_raw_rms")):
                x, z = values(window,phase,metric), values(window,0.,metric)
                checks[f"{tag}_{label}_median_increase_from_zero"] = np.median(x) - np.median(z)
                checks[f"{tag}_{label}_median_paired_increase_from_zero"] = np.median(x-z)
        for field, v in checks.items():
            max_pair = max(max_pair, abs(float(r[field])-v))
            count_pairs += 1
    for window in ("closed75", "near80"):
        olds = read_csv(ROOT / freeze["coverage"][window]["capture"] / "bridge_scores.csv")
        for old in olds:
            if old["method"] not in ("native_5plus1","oracle_characterized_gamma"):
                continue
            new = groups[window,.005,old["method"],2.][old["object_id"]]
            assert new["compound_observation_id"] == old["compound_observation_id"] and new["nfev"] == old["nfev"]
            for k in ("rel_l2","iou","h1_clean_rms","h1_noisy_rms","h2_clean_rms","h2_noisy_rms",
                      "instrument_mismatch_at_fine_truth_over_sigma_complex"):
                max_old = max(max_old, abs(float(new[k])-float(old[k])))
                count_old += 1
    if max(max_stat, max_pair, max_old) > 1e-9:
        raise ArithmeticError(f"Table mismatch {max_stat}, {max_pair}, {max_old}")
    return {"summary_groups": len(stats), "summary_quantile_values": count_stats, "paired_groups": len(pairs),
            "paired_difference_values": count_pairs, "historical_anchor_fields": count_old,
            "max_quantile_discrepancy": max_stat, "max_paired_discrepancy": max_pair, "max_historical_anchor_discrepancy": max_old}


def audit_refinement(records, folder):
    """Rebuild every sign, prefix and re-entry from six-object material scores."""
    main_grid = read_csv(folder / "phase_q_sensitivity_objects.csv")
    coarse = sorted({float(r["phase_bound_deg"]) for r in main_grid})
    full = {}
    for r in main_grid + records:
        key = r["window"], float(r["amplitude_bound_frac"]), r["method"], float(r["phase_bound_deg"])
        group = full.setdefault(key, {})
        if r["object_id"] in group:
            raise ValueError(f"Repeated mother for {key}")
        group[r["object_id"]] = float(r["rel_l2"])
    if any(len(v) != 6 for v in full.values()):
        raise ValueError("Incomplete material set")
    medians = {key: float(np.median(list(v.values()))) for key, v in full.items()}
    boundaries = read_csv(folder / "phase_boundaries_measured.csv")
    redlines = read_csv(folder / "phase_redlines_measured.csv")
    expected_transitions = set()
    for w,a,m in {k[:3] for k in medians}:
        tests = [("Rel_L2_gate", t) for t in (.45,.50)]
        if w != "closed75":
            tests.append(("closed75_minus_open", None))
        for test,target in tests:
            def coarse_margin(p):
                return medians[w,a,m,p]-target if target is not None else medians["closed75",a,m,p]-medians[w,a,m,p]
            for lo,hi in zip(coarse,coarse[1:]):
                if (coarse_margin(lo) <= 0) != (coarse_margin(hi) <= 0):
                    expected_transitions.add((w,a,m,test,target,lo,hi))
    observed = set()
    steps = 0
    for b in boundaries:
        w, a, m = b["window"], float(b["amplitude_bound_frac"]), b["method"]
        gate = b["test"] == "Rel_L2_gate"
        def margin(angle):
            val = medians[w,a,m,angle]
            return val-float(b["threshold_rell2"]) if gate else medians["closed75",a,m,angle]-val
        lo, hi = float(b["precursor_lo_deg"]), float(b["precursor_hi_deg"])
        observed.add((w,a,m,b["test"],float(b["threshold_rell2"]) if gate else None,lo,hi))
        if coarse.index(hi) != coarse.index(lo)+1 or (margin(lo) <= 0) == (margin(hi) <= 0):
            raise ValueError(f"Coarse sign discrepancy {b}")
        while hi-lo > .03125:
            mid = (lo+hi)/2
            if (margin(mid) <= 0) == (margin(lo) <= 0):
                lo = mid
            else:
                hi = mid
            steps += 1
        if not np.allclose([lo,hi,margin(lo),margin(hi)],
                           [float(b[k]) for k in ("bracket_lo_deg","bracket_hi_deg","margin_lo","margin_hi")],
                           rtol=0, atol=1e-14):
            raise ValueError(f"Final bracket discrepancy {b}")
    if observed != expected_transitions or len(observed) != len(boundaries):
        raise ValueError("Missing or duplicated sign transitions")
    for r in redlines:
        group = r["window"], float(r["amplitude_bound_frac"]), r["method"]
        target = float(r["threshold_rell2"])
        angles = sorted(k[-1] for k in medians if k[:3] == group)
        good = [p for p in angles if medians[group+(p,)] <= target]
        bad = [p for p in angles if p not in good]
        first_bad = min(bad,default=None)
        prefix = max((p for p in good if first_bad is None or p<first_bad),default=None)
        largest = max(good,default=None)
        expected = [prefix,first_bad,largest,max(set(good).intersection(coarse),default=None)]
        keys = ["sampled_prefix_pass_deg","first_sample_failure_deg","maximum_passing_tested_deg","maximum_passing_coarse_deg"]
        if expected != [float(r[k]) if r[k] else None for k in keys] or len(angles) != int(r["n_sampled_angles"]):
            raise ValueError(f"Redline discrepancy {r}")
        if (largest is not None and first_bad is not None and largest>first_bad) != (r["reentry"] == "True"):
            raise ValueError(f"Re-entry discrepancy {r}")
    return dict(actual_boundaries=len(boundaries), measured_bisection_steps=steps, redlines=len(redlines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=HERE / "evidence/phase_q_sensitivity_objects.csv")
    parser.add_argument("--receipt", type=Path, default=HERE / "evidence/astra_phase_replay.json")
    args = parser.parse_args()
    with args.rows.open(newline="") as h:
        records = list(csv.DictReader(h))
    freeze = json.loads((OUT / "freeze.json").read_text())
    bank = {w: sources(w, freeze) for w in {r["window"] for r in records}}
    largest = {}
    count = 0
    seen = set()
    for r in records:
        if r["score_status"] != "scored":
            continue
        window, i = r["window"], int(r["index"])
        key = window, r["method"], float(r["amplitude_bound_frac"]), float(r["phase_bound_deg"]), i
        if key in seen:
            raise ValueError(f"Duplicate arm {key}")
        seen.add(key)
        sealed, physical, legal = bank[window]
        endpoint = ROOT / r["endpoint_artifact"]
        holds = OUT / "holdout_predictions" / window / endpoint.name
        truth = sealed["truth"][i]
        fit = read_arrays(endpoint, ("x", "receipt"))
        x = fit["x"].reshape(truth.shape)
        receipt = json.loads(fit["receipt"].item())
        if not receipt["in_budget"] or receipt["object_id"] != r["object_id"]:
            raise ValueError(f"Unpaid or mismatched endpoint {key}")
        raw = read_arrays(holds, ("H1", "H2", "fine_truth_instrument"))
        residual = x - truth
        mask, predicted = truth >= .35, x >= .35
        metrics = {"rel_l2": np.linalg.norm(residual)/np.linalg.norm(truth),
                   "inside_rel_l2": np.linalg.norm(residual[mask])/np.linalg.norm(truth[mask]),
                   "bg_rms": rms(x[~mask]),
                   "iou": np.count_nonzero(mask & predicted)/np.count_nonzero(mask | predicted)}
        for name in ("H1", "H2"):
            readout = upper if name == "H2" else np.asarray
            for kind in ("clean", "noisy"):
                suffix = "clean" if kind == "clean" else "raw"
                d = rms(readout(raw[name]) - readout(sealed[f"{name.lower()}_{suffix}"][i]))
                metrics[f"{name.lower()}_{kind}_rms"] = d
                metrics[f"{name.lower()}_{kind}_over_sigma_complex"] = d / 2e-4
        instrument = rms(upper(raw["fine_truth_instrument"] - physical["target_clean"][i]))
        metrics["instrument_mismatch_at_fine_truth_rms"] = instrument
        metrics["instrument_mismatch_at_fine_truth_over_sigma_complex"] = instrument / (float(legal["target_sigma_real"])*np.sqrt(2))
        for k, v in metrics.items():
            largest[k] = max(largest.get(k, 0.), abs(float(r[k])-float(v)))
        count += 1
    if not count or max(largest.values()) > 1e-9:
        raise ArithmeticError(f"{count} replayed, differences {largest}")
    report = {"csv_source": str(args.rows.resolve().relative_to(ROOT)), "declared_rows": len(records),
              "recomputed_paid_endpoints": count, "independent_objects": len({r["object_id"] for r in records}),
              "replayed_from": "saved x, raw H1/H2, independent sealed material/waves, fine truth instrument "
                               "prediction and original clean receiver data; no new solver call",
              "maximum_absolute_difference_vs_csv": largest}
    if args.rows.name == "phase_refined_endpoints.csv":
        report["independent_refined_sign_checks"] = audit_refinement(records, args.rows.parent)
    elif len(records) == 504:
        report["independent_table_and_historical_checks"] = audit_tables(records, args.rows.parent, freeze)
    args.receipt.write_text(json.dumps(report, indent=2) + "\n")
    print("replayed", count, "max discrepancy", max(largest.values()))


if __name__ == "__main__":
    main()
