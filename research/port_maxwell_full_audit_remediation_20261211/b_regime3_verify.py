"""Check case completeness, archived raw waves, and reported scores from saved arrays."""
import csv
from collections import Counter
from itertools import product
import json
from time import perf_counter

from b_regime3_run import (DESIGN, EVIDENCE, F, OUTPUT, SIGMA, approved_alarm_threshold, chi2,
                           frozen_jobs, np, parent_path)

METHOD = "third_arm_band_gls"


def verify_case(job):
    case = OUTPUT/"cases"/job["obs"]
    receipt = json.loads((case/"result.json").read_text())
    if receipt["job"] != job:
        raise AssertionError(case)
    band_rows = [r for r in receipt["rows"] if r["method"] == METHOD]
    n = job["n"]
    old_limit = chi2.ppf(.99,n*(n+1))
    new_limit = approved_alarm_threshold(n)
    with np.load(case/"raw.npz",allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["frequency_hz"], F)
        legal = raw["legal_raw_wave"]
        np.testing.assert_array_equal(legal, raw["offline_clean_wave"] + SIGMA*raw["receiver_noise_direction"])
        if job["phase"] in ("tolerance","positive_control"):
            with np.load(parent_path(n,job["index"]+1),allow_pickle=False) as old:
                np.testing.assert_array_equal(raw["receiver_noise_direction"],old["receiver_noise_direction"])
                if job["percent"] == job["a"] == job["b"] == 0:
                    np.testing.assert_array_equal(legal,old["legal_raw_wave"])
        for row in band_rows:
            with np.load(case/f'{row["model_assumption"]}.npz',allow_pickle=False) as fits:
                np.testing.assert_array_equal(fits["offline_target_q"],raw["offline_target_q"])
                np.testing.assert_array_equal(fits["offline_background_q"],raw["offline_background_q"])
                np.testing.assert_array_equal(fits["heldout_x_truth"],raw["offline_x_holdout"])
                q_error = 100*np.linalg.norm(fits[f"{METHOD}_q"]-raw["offline_target_q"],axis=(-2,-1))/np.linalg.norm(
                    raw["offline_target_q"]-raw["offline_background_q"],axis=(-2,-1))
                np.testing.assert_array_equal(q_error,fits[f"{METHOD}_q_error_pct"])
                x_residual = np.linalg.norm(fits[f"{METHOD}_heldout_x_prediction"]-raw["offline_x_holdout"],axis=(-2,-1))
                x_baseline = np.linalg.norm(raw["offline_x_holdout"],axis=(-2,-1))
                x_error = 100*(x_residual/x_baseline)
                np.testing.assert_array_equal(x_error,fits[f"{METHOD}_heldout_x_error_pct"])
                np.testing.assert_allclose([row["q_delta_worst_pct"],row["x_held_worst_pct"]],
                                           [q_error.max(),x_error.max()],rtol=1e-14)
                best = np.nanmin(fits["c_candidate_score"],axis=1)
                np.testing.assert_array_equal(best,fits["c_best_score"])
                multi = fits["enumerated_roots"] > 1
                false = multi & (fits[f"{METHOD}_branch_pick"] != fits["offline_true_branch"])
                counts = [np.count_nonzero(mask) for mask in (
                    best > old_limit, best > new_limit, multi, false, (q_error > 5) & (best <= new_limit))]
                fields = ("c_old_all_reject_bins","c_revised_all_reject_bins","enumerable_multiple_bins",
                          "false_selected_branch_bins","q_over5_without_revised_alarm_bins")
                assert counts == [row[k] for k in fields], case
    return len(band_rows)


def main():
    start = perf_counter()
    frozen = frozen_jobs("all")
    counts = Counter()
    for case in frozen:
        counts[case["phase"]] += verify_case(case)
    assert counts == {"tolerance":294,"new_dut":6,"fresh_parent_noise":6,"positive_control":6}
    with (EVIDENCE/"b_tolerance_paired.csv").open() as stream:
        paired = list(csv.DictReader(stream))
    assert len(paired) == 100 and all(int(r["bins"])==423 and int(r["objects"])==3 for r in paired)
    with (EVIDENCE/"b_historical_rejection_forensics.csv").open() as stream:
        historical = list(csv.DictReader(stream))
    assert len(historical)==48 and len(set((r["ports"],r["dut"],r["frequency_ghz"]) for r in historical))==12
    assert sum(r["revised_rejected_all"]=="True" for r in historical)==1
    with (EVIDENCE/"b_alarm_nonlinear_validation.csv").open() as stream:
        alarm = list(csv.DictReader(stream))
    n_bands = {(r["ports"],r["group"]):int(r["band_count"]) for r in alarm}
    for n,(group,expected) in product(("2","4"), (
        ("independent_noise_null_parent",3), ("independent_load_nominal",3),
        ("paired_cap_only_2pct",6), ("paired_cap_only_5pct",6), ("paired_contact_only",12),
        ("paired_cap_plus_contact",48), ("paired_alternative_C_plus_10pct",3),
        ("matched_same_perturbed_fixture",72))):
        assert n_bands[n,group] == expected
    result = dict(raw_acquisition_cases=len(frozen), verified_solves=dict(counts),
                  verified_tolerance_cells=len(paired), bins_per_cell=423, parent_archives_exact_nominal_parity=6,
                  physically_distinct_historical_rejections=12, historical_rejected_rows=48,
                  historical_rejections_remaining=1, runtime_s=perf_counter()-start)
    print(json.dumps(result, indent=2))
    (EVIDENCE/"b_regime3_verification.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__=="__main__":
    main()
