"""Development-only band-regularization diagnosis, after exposing six-load scores."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from b_regime3_run import (DESIGN, EVIDENCE, F, OUTPUT, SIGMA, Local, approved_alarm_threshold,
                           band_gls, board, estimate, np, score, write_csv)
from calibration import Chart
from scipy.linalg import solve_triangular

BAND = "third_arm_band_gls"
LOCAL = "third_arm_local_gls"


def fit_score(local, u, lower):
    value, _ = local.rj(u)
    weighted = solve_triangular(lower, value, lower=True)
    return float(weighted @ weighted)


def leave_frequency_out(locals_, local_q, factors, known):
    """Hold out B and C jointly every seventh bin, retaining five calibration anchors."""
    m = locals_[0].size
    results = np.empty(len(locals_))
    held = np.arange(len(locals_))
    for fold in range(7):
        excluded = held % 7 == fold
        included = np.flatnonzero(~excluded)
        seed = local_q.copy()
        for k in np.flatnonzero(excluded):
            j = int(np.searchsorted(included, k))
            if j == 0:
                seed[k] = seed[included[j]]
            elif j == len(included):
                seed[k] = seed[included[j-1]]
            else:
                a, b = included[j-1], included[j]
                seed[k] = (seed[a]*(b-k) + seed[b]*(k-a))/(b-a)
        legal_locals = [Local(local.chart, local.board, np.zeros_like(local.waves)) if excluded[i]
                        else local for i, local in enumerate(locals_)]
        whitener = [np.zeros((2*m,2*m)) if excluded[i] else solve_triangular(
            lower, np.eye(2*m), lower=True) for i, lower in enumerate(factors)]
        fitted, _, _ = band_gls(legal_locals, seed, whitener)
        for k in np.flatnonzero(excluded):
            local = locals_[k]
            # This is a scaled residual diagnostic. X and q truth are still sealed here.
            cov = local.raw_covariance(fitted[k], known[k], SIGMA)
            results[k] = fit_score(local, fitted[k], np.linalg.cholesky(cov))
    return results


def diagnosis(design):
    n = design["ports"]
    path = OUTPUT/"cases"/(design["id"]+"__matched_1x")
    started = perf_counter()
    with np.load(path/"raw.npz", allow_pickle=False) as raw, np.load(path/"matched.npz", allow_pickle=False) as saved:
        models = saved["legal_characterized_board"]
        observations = raw["legal_raw_wave"][-2:].transpose(1,0,2,3)
        charts = [Chart(a,k,q) for a,k,q in zip(saved["legal_chart_a"], saved["legal_chart_k"],
                                               saved["legal_chart_q"], strict=True)]
        locals_ = [Local(chart, model, observation) for chart,model,observation in
                   zip(charts, models, observations, strict=True)]
        known = saved["legal_known_anchors"]
        roots, pick = saved["candidate_roots"], saved["witness_selected_branch"]
        factors = [np.linalg.cholesky(local.raw_covariance(roots[k,pick[k]], known[k], SIGMA))
                   for k,local in enumerate(locals_)]
        scores = {
            key: np.asarray([fit_score(at,u,lower) for at,u,lower in zip(
                locals_,saved[f"{key}_q"],factors,strict=True)]) for key in (LOCAL,BAND)
        }
        criterion = approved_alarm_threshold(n)
        chosen = LOCAL if scores[BAND].max() > criterion and scores[LOCAL].max() < scores[BAND].max() else BAND
        lfo = leave_frequency_out(locals_, saved[f"{LOCAL}_q"], factors, known)
        clean_fit = estimate(n, board(n), raw["offline_clean_wave"], .5, SIGMA, common_covariance=True)
        truth, background, held = (raw[k] for k in ("offline_target_q","offline_background_q","offline_x_holdout"))
        clean_rows, clean_points = score(clean_fit, truth, background, held, n, SIGMA, include_ab=False)
        clean_map = {r["method"]:r for r in clean_rows}
        out = dict(observation_id=design["id"]+"__matched_1x", ports=n, diagnostic_score_cut=criterion,
                   chosen_development_method=chosen, leave_frequency_out_max_score=float(lfo.max()),
                   leave_frequency_out_median_score=float(np.median(lfo)),
                   leave_frequency_out_bins=len(lfo), actual_noiseless_sigma=0.,
                   assumed_sigma_for_exact_clean_replay=SIGMA, seconds_case=perf_counter()-started)
        peak_point = int(np.argmax(saved[f"{BAND}_q_error_pct"]))
        out.update(band_worst_ghz=float(F[peak_point]/1e9),
                   band_worst_bin_bare_q_absolute_normalized_y=float(np.linalg.norm(
                       saved[f"{BAND}_q"][peak_point]-truth[peak_point])),
                   band_worst_bin_delta_truth_normalized_y=float(np.linalg.norm(truth[peak_point]-background[peak_point])),
                   band_worst_bin_total_truth_normalized_y=float(np.linalg.norm(truth[peak_point])),
                   band_worst_bin_q_error_pct=float(saved[f"{BAND}_q_error_pct"][peak_point]),
                   local_q_error_at_band_worst_bin_pct=float(saved[f"{LOCAL}_q_error_pct"][peak_point]))
        for method, alias in ((LOCAL,"local"),(BAND,"band")):
            out.update({f"{alias}_noisy_q_max_pct": float(saved[f"{method}_q_error_pct"].max()),
                        f"{alias}_noisy_x_max_pct": float(saved[f"{method}_heldout_x_error_pct"].max()),
                        f"{alias}_noisy_joint_max_score":float(scores[method].max()),
                        f"{alias}_noisy_joint_bins_over_development_cut": int(np.sum(scores[method] > criterion)),
                        f"{alias}_exact_clean_q_max_pct": clean_map[method]["q_delta_worst_pct"],
                        f"{alias}_exact_clean_x_max_pct": clean_map[method]["x_held_worst_pct"],
                        f"{alias}_exact_clean_false_branch_bins": clean_map[method]["false_selected_branch_bins"]})
        np.savez_compressed(path/"development_bias_diagnostics.npz", frequency_hz=F, legal_lfo_score=lfo,
                            legal_joint_local_score=scores[LOCAL], legal_joint_band_score=scores[BAND],
                            **{k:v for k,v in clean_points.items() if k != "frequency_hz"})
    print(design["id"], {k:v for k,v in out.items() if k.endswith("clean_q_max_pct") or k.startswith("chosen")}, flush=True)
    return out


def main():
    with ProcessPoolExecutor(max_workers=2) as workers:
        rows = list(workers.map(diagnosis, DESIGN["new_circuits"]))
    write_csv(EVIDENCE/"b_dispersive_bias_diagnostics.csv", rows)


if __name__=="__main__":
    main()
