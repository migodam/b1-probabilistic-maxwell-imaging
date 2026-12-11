"""Recompute the historic C witness and compare preregistered scanwise alarms."""
import argparse
import csv
from functools import lru_cache
from itertools import product
import json
from time import perf_counter

from b_regime3_run import (ARCHIVE, EVIDENCE, F, OUTPUT, SOURCE, STATES, Local, approved_alarm_threshold,
                           board, chi2, feed, np, parent_path, port_id, receive, resistor_fixture,
                           write_csv)
from bench import get_ideal
from branch_model import Root, anchor_covariance, chart_tangent, noise_variance
from calibration import _embed, _pack, fit_chart
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from scipy.stats import beta
from simulate import SIGMA, loads_at

DWELLS = (1, 2, 4, 16)
NULL_SEEDS = {"2p_calibration": 111311, "2p_validation": 111312,
              "4p_calibration": 111313, "4p_validation": 111314}


def chart_and_local(known, ideal, block, raw):
    chart, audit = fit_chart(known, raw[:len(STATES)], ideal)
    return Local(chart, block, raw[len(STATES)+1:]), audit


def project(local, u, known, sigma):
    r, j = local.rj(u)
    m = local.size
    transfer = np.concatenate((-j[m:] @ np.linalg.pinv(j[:m], rcond=1e-11), np.eye(m)), axis=1)
    covariance_raw = np.diag(noise_variance(local.n, sigma, local.state_count))
    covariance_full = local.raw_covariance(u, known, sigma)
    full = np.linalg.cholesky(transfer @ covariance_full @ transfer.T)
    receiver = np.linalg.cholesky(transfer @ covariance_raw @ transfer.T)
    only_c = np.sqrt(np.diag(covariance_raw)[m:])
    return transfer, full, receiver, only_c, r


def vector_score(whitener, vec):
    weighted = solve_triangular(whitener, vec, lower=True)
    return float(weighted @ weighted)


def nonlinear_residual(known, ideal, model, raw, init):
    local, audit = chart_and_local(known, ideal, model, raw)
    cut = local.size
    fit = least_squares(lambda v: local.rj(local.unpack(v))[0][:cut], local.pack(init),
                        jac=lambda v: local.rj(local.unpack(v))[1][:cut], x_scale="jac",
                        ftol=1e-12, xtol=1e-12, gtol=1e-13, max_nfev=40)
    u = local.unpack(fit.x)
    return local, u


def forensics(known, ideal, model, clean, raw, truth, local, chosen, sigma):
    transfer, full, receiver, only_c, r = project(local, chosen, known, sigma)
    m = local.size
    clean_local, clean_u = nonlinear_residual(known, ideal, model, clean, truth)
    r0, j0 = clean_local.rj(clean_u)
    direct_residual = -_pack((raw[len(STATES)+1:] - clean[len(STATES)+1:])[..., *local.upper])
    anchor_residual = _pack((raw[:len(STATES)] - clean[:len(STATES)])[..., *local.upper])
    anchor_j0 = chart_tangent(clean_local.chart, known)
    actual0 = _embed(clean_local.blocks, clean_u)
    series_j = chart_tangent(clean_local.chart, actual0[1:] - actual0[0])
    anchor_effect = series_j @ np.linalg.pinv(anchor_j0, rcond=1e-11) @ anchor_residual
    line_transfer = np.concatenate((-j0[m:] @ np.linalg.pinv(j0[:m], rcond=1e-11),
                                    np.eye(m)), axis=1)
    combined = line_transfer @ (r0 + direct_residual + anchor_effect)
    only_anchor_linear = line_transfer @ anchor_effect
    only_receiver_linear = line_transfer @ direct_residual
    only_B_linear = line_transfer @ np.r_[direct_residual[:m], np.zeros(m)]
    only_C_linear = direct_residual[m:]
    raw_receiver = np.concatenate((clean[:len(STATES)], raw[len(STATES):]))
    raw_anchor = np.concatenate((raw[:len(STATES)], clean[len(STATES):]))
    receiver_local, receiver_u = nonlinear_residual(known, ideal, model, raw_receiver, truth)
    anchor_local, anchor_u = nonlinear_residual(known, ideal, model, raw_anchor, truth)
    exact_all = transfer @ r
    clean_c = r0[m:]
    receiver_c = receiver_local.rj(receiver_u)[0][m:]
    anchor_c = anchor_local.rj(anchor_u)[0][m:]
    exact_no_interaction = receiver_c + anchor_c - clean_c
    all_score = vector_score(full, exact_all)
    linear_score = vector_score(full, combined)
    anchor_white = solve_triangular(full, only_anchor_linear, lower=True)
    receiver_white = solve_triangular(full, only_receiver_linear, lower=True)
    anchor_full_cov = anchor_covariance(local.chart, known, sigma)
    return dict(
        exact_score=all_score, linear_score=linear_score,
        abs_score_change_nonlinearity=abs(all_score - linear_score),
        nonlinear_remainder_sigma_norm=float(np.sqrt(vector_score(full, exact_all - combined))),
        clean_structure_score=vector_score(full, clean_c),
        raw_c_only_variance_score=float(np.linalg.norm(exact_all/only_c)**2),
        ab_propagated_receiver_variance_score=vector_score(receiver, exact_all),
        full_anchor_plus_receiver_variance_score=all_score,
        linear_anchor_contribution_score=float(anchor_white @ anchor_white),
        linear_bc_receiver_contribution_score=float(receiver_white @ receiver_white),
        linear_b_only_contribution_score=vector_score(full, only_B_linear),
        linear_c_only_contribution_score=vector_score(full, only_C_linear),
        signed_anchor_bc_cross_term=float(2*anchor_white @ receiver_white),
        exact_anchor_only_score=vector_score(full, anchor_c),
        exact_receiver_only_score=vector_score(full, receiver_c),
        exact_anchor_receiver_interaction_sigma_norm=float(np.sqrt(vector_score(full, r[m:] - exact_no_interaction))),
        propagated_anchor_trace_share=float((np.linalg.norm(full,"fro")**2 -
                                             np.linalg.norm(receiver,"fro")**2)/np.linalg.norm(full,"fro")**2),
        clean_ab_substitution_pct=float(100*np.linalg.norm(clean_u-truth)/np.linalg.norm(truth)),
        chart_parameter_cov_trace=float(np.trace(anchor_full_cov)),
    )


def historical():
    started = perf_counter()
    legacy_path = SOURCE/"evidence"/"branch_witness_flags.csv"
    with legacy_path.open(newline="") as stream:
        reported = {(int(r["ports"]), int(r["dut"]), int(r["dwell"]), float(r["frequency_ghz"]))
                    for r in csv.DictReader(stream) if r["arm"] == "0.5" and r["stress"] == "common_covariance"}
    all_rows, rejected_rows = [], []
    for n, dut in product((2, 4), range(1, 4)):
        characterized = board(n)
        online = board(n, online=True)
        target = resistor_fixture(F, n, dut-1, True)
        true_clean = receive(online, feed(F, n, 2), target)
        known = loads_at(characterized, np.broadcast_to(np.eye(n), target.shape))
        ideal = get_ideal(known)
        arms = np.stack([characterized[k] for k in ("off", "series", "series_witness")], axis=1)
        for dwell in DWELLS:
            original = parent_path(n, dut, dwell)
            fixed_cov = ARCHIVE/f"branch_common_gls_{n}p_dut{dut}_{dwell}x.npz"
            with np.load(original, allow_pickle=False) as record, np.load(fixed_cov, allow_pickle=False) as ref:
                root_table = record["candidate_roots"]
                raw = record["legal_raw_wave"]
                sigma = SIGMA/np.sqrt(dwell)
                difference = raw - sigma*record["receiver_noise_direction"] - true_clean
                if np.max(np.abs(difference)) > 5e-14:
                    raise AssertionError(f"Unreproducible raw wave {original.name}")
                fitted = ref["fixed_covariance_band_gls"]
                q_error = 100*np.linalg.norm(fitted-target, axis=(-2,-1))/np.linalg.norm(
                    target-ref["offline_background"], axis=(-2,-1))
                hold = 100*ref["fixed_covariance_band_gls_raw_holdout_error"]
            old_limit = float(chi2.ppf(.99, n*(n+1)))
            new_limit = approved_alarm_threshold(n)
            for k, f in enumerate(F):
                local, audit = chart_and_local(known[k], ideal[k], arms[k], raw[:,k])
                roots = [Root("archived numerical A/B", u, 0., True, 0.)
                         for u in root_table[k] if np.isfinite(u).all()]
                best, count, _, gap, scores = local.witness(roots, known[k], sigma, return_scores=True)
                row = dict(observation_id=port_id(n, dut, dwell), file=original.name, ports=n, dut=dut,
                           dwell=dwell, frequency_ghz=f/1e9, enumerated_roots=len(roots), old_accepted=count,
                           best_score=float(scores[best]), next_score=float(np.sort(scores)[1]) if len(scores)>1 else "",
                           next_minus_best=float(np.sort(scores)[1]-scores[best]) if len(scores)>1 else "",
                           witness_distance_sigma=float(gap) if len(scores)>1 else "",
                           nominal_point_99_cut=old_limit, revised_scan_95_cut=new_limit,
                           old_rejected_all=count == 0, revised_rejected_all=bool(scores[best] > new_limit),
                           q_delta_pct=float(q_error[k]), held_x_peak_pct=float(hold[k]),
                           chart_success=bool(audit["success"] and audit["locally_identifiable"]))
                all_rows.append(row)
                if count == 0:
                    _, _, rerooted = local.roots(mixed=f >= 3.3e9)
                    root_replay = local.witness(rerooted, known[k], sigma, return_scores=True)
                    if len(rerooted) != len(roots) or root_replay[1] != count:
                        raise AssertionError(f"Re-enumerated root rejection differs at {row}")
                    np.testing.assert_allclose(np.sort(root_replay[-1]), np.sort(scores), rtol=1e-8, atol=1e-9)
                    closest = int(np.argmin([np.linalg.norm(r.u-target[k]) for r in roots]))
                    row_extra = forensics(known[k], ideal[k], arms[k], true_clean[:,k], raw[:,k],
                                          target[k], local, roots[best].u, sigma)
                    if abs(row_extra["exact_score"] - row["best_score"]) > 1e-9:
                        raise AssertionError("C raw score reconstructed incorrectly")
                    line = row | row_extra | {"best_is_nearest_enumerated_to_truth": best == closest,
                                              "independently_reenumerated_roots": len(rerooted)}
                    rejected_rows.append(line)
            print("history", n, dut, dwell, flush=True)
    reproduced = {(r["ports"],r["dut"],r["dwell"],r["frequency_ghz"]) for r in rejected_rows}
    if reproduced != reported:
        raise AssertionError(f"Witness flag mismatch: missed {reported-reproduced}; extra {reproduced-reported}")
    write_csv(EVIDENCE/"b_historical_all_frequency_witness.csv", all_rows)
    write_csv(EVIDENCE/"b_historical_rejection_forensics.csv", rejected_rows)
    result = dict(computed_rows=len(all_rows), rejected_rows=len(rejected_rows), legacy_flags=len(reported),
                  reproduced_exactly=True, seconds=perf_counter()-started)
    (EVIDENCE/"b_historical_receipt.json").write_text(json.dumps(result, indent=2)+"\n")


def binomial_interval(flags, total):
    a = float(beta.ppf(.025, flags, total-flags+1)) if flags else 0.
    b = float(beta.ppf(.975, flags+1, total-flags)) if flags < total else 1.
    return a,b


def null_reference():
    rows = []
    make = {}
    for n in (2, 4):
        # Under the linearized model a Cholesky-whitened independent C innovation
        # has d independent standard-normal entries. The chi-square draws are
        # their exact squared norms, with no curves or branch truth in the gate.
        d = n*(n+1)
        cal_seed, val_seed = (NULL_SEEDS[f"{n}p_{k}"] for k in ("calibration", "validation"))
        cal = np.random.default_rng(cal_seed).chisquare(d, size=(19999, len(F)))
        val = np.random.default_rng(val_seed).chisquare(d, size=(20000, len(F)))
        k = int(np.ceil(.95*(len(cal)+1)))
        rank_cut = float(np.partition(cal.max(axis=1), k-1)[k-1])
        make[f"n{n}_cal_max"] = cal.max(axis=1)
        make[f"n{n}_val_max"] = val.max(axis=1)
        for name, cut in (("historic_pointwise_99", chi2.ppf(.99, d)),
                          ("null_rank_calibrated_scan_95", rank_cut),
                          ("revised_bonferroni_scan_95", approved_alarm_threshold(n))):
            flags = int(np.sum(val.max(axis=1) > cut))
            lo, hi = binomial_interval(flags, len(val))
            rows.append(dict(ports=n, degrees=d, rule=name, threshold=float(cut), calibration_sweeps=len(cal),
                             validation_sweeps=len(val), seed_calibration=cal_seed, seed_validation=val_seed,
                             validation_scan_flags=flags, validation_flag_rate=flags/len(val),
                             validation_flag_rate_ci95_lower=lo, validation_flag_rate_ci95_upper=hi,
                             validation_bin_flags=int(np.sum(val > cut)),
                             validation_bins=int(val.size)))
    (OUTPUT/"alarm_null").mkdir(exist_ok=True)
    np.savez_compressed(OUTPUT/"alarm_null"/"nominal_maxima.npz", **make)
    write_csv(EVIDENCE/"b_alarm_calibration.csv", rows)


def group(detail, membership):
    rows = []
    for batch, filt in membership:
        for n in (2,4):
            dut = [r for r in detail if r["ports"] == n and filt(r)]
            if not dut:
                continue
            old, new = (sum(r[f"c_{k}_all_reject_bins"] > 0 for r in dut) for k in ("old", "revised"))
            lo, hi = binomial_interval(new, len(dut))
            independent = len(set(row["dut"] for row in dut))
            row = dict(group=batch, ports=n, independent_objects=independent, band_count=len(dut),
                       frequency_count=sum(r["bins"] for r in dut), old_flagged_sweeps=old, revised_flagged_sweeps=new,
                       old_flagged_bins=sum(r["c_old_all_reject_bins"] for r in dut),
                       revised_flagged_bins=sum(r["c_revised_all_reject_bins"] for r in dut),
                       revised_sweep_rate=new/len(dut), revised_sweep_ci95_lower=lo if len(dut)==independent else "",
                       revised_sweep_ci95_upper=hi if len(dut)==independent else "",
                       false_branch_bins=sum(r["false_selected_branch_bins"] for r in dut),
                       q_error_over5_bins=sum(r["q_gt_5pct_bins"] for r in dut),
                       q_error_over5_no_revised_flag_bins=sum(r["q_over5_without_revised_alarm_bins"] for r in dut))
            rows.append(row)
    return rows


def nonlinear_validation():
    detail = []
    for path in sorted((OUTPUT/"cases").glob("*/result.json")):
        receipt = json.loads(path.read_text())
        detail.extend(r for r in receipt["rows"] if r["method"] == "third_arm_band_gls")
    stale = lambda r: r["phase"] == "tolerance" and r["model_assumption"] == "stale"
    contact = lambda r: r["contact_a_ohm"] != 0 or r["contact_b_ohm"] != 0
    membership = [
        ("independent_noise_null_parent", lambda r: r["phase"] == "fresh_parent_noise"),
        ("independent_load_nominal", lambda r: r["phase"] == "new_dut"),
        ("paired_cap_only_2pct", lambda r: stale(r) and not contact(r) and abs(r["cap_error_pct"]) == 2),
        ("paired_cap_only_5pct", lambda r: stale(r) and not contact(r) and abs(r["cap_error_pct"]) == 5),
        ("paired_contact_only", lambda r: stale(r) and contact(r) and r["cap_error_pct"] == 0),
        ("paired_cap_plus_contact", lambda r: stale(r) and contact(r) and r["cap_error_pct"] != 0),
        ("paired_alternative_C_plus_10pct", lambda r: r["phase"] == "positive_control"),
        ("matched_same_perturbed_fixture", lambda r: r["phase"] == "tolerance" and r["model_assumption"] == "matched"
         and (r["cap_error_pct"] != 0 or contact(r))),
    ]
    write_csv(EVIDENCE/"b_alarm_nonlinear_validation.csv", group(detail, membership))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("history", "calibration", "validation", "all"))
    conf = parser.parse_args()
    if conf.stage in ("history", "all"):
        historical()
    if conf.stage in ("calibration", "all"):
        null_reference()
    if conf.stage in ("validation", "all"):
        nonlinear_validation()


if __name__ == "__main__":
    main()
