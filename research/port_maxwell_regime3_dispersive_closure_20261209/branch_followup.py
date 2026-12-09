"""Independent path exclusion, unmeasured A/B smoothing and fixture stresses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from itertools import product
from pathlib import Path
from time import perf_counter

from branch_history import F, HERE, np
from branch_model import Local, RESISTIVE, Root, band_gls, series_board, track
from branch_study import ARTIFACTS, DWELLS, estimate, score, write_csv

from bench import STATES, get_ideal
from calibration import fit_chart
from scipy.linalg import solve_triangular
from scipy.stats import chi2
from simulate import SIGMA, feed, loads_at, noise, resistor_fixture, wave


def _path_cost(path, index, scores):
    # Exact objective implemented by track, including its Frobenius
    # admissibility prior scales. Statistical evidence is reported separately.
    scale = np.sqrt(path.shape[-1])
    d1 = (.80 * .025 * scale)**2
    d2 = (.18 * .025 * scale)**2
    return float(sum(value[i] for value, i in zip(scores, index, strict=True))
                 + np.linalg.norm(np.diff(path, axis=0))**2 / d1
                 + np.linalg.norm(np.diff(path, n=2, axis=0))**2 / d2)


def _margin(candidates, node_scores):
    best, indices = track(candidates, node_scores)
    cost = _path_cost(best, indices, node_scores)
    margin = np.full(len(indices), np.inf)
    for k, roots in enumerate(candidates):
        if len(roots) <= 1:
            continue
        alternative = [value.copy() for value in node_scores]
        alternative[k][indices[k]] = 1e20
        path, branch = track(candidates, alternative)
        margin[k] = _path_cost(path, branch, node_scores) - cost
    return best, indices, margin


def _reopen(n, index, arm, dwell, directory):
    """Reopen legal parent waves and saved finite AB candidates only."""
    tag = "ab" if arm is None else arm
    path = Path(directory) / f"{n}p_dut{index+1}_{tag}_{dwell}x_original.npz"
    with np.load(path, allow_pickle=False) as record:
        roots = [[Root("saved", u, 0., True, 0.) for u in row if np.isfinite(u).all()]
                 for row in record["candidate_roots"]]
        raw = record["legal_raw_wave"]
    characterized = series_board(n, arm)
    known = loads_at(characterized, np.broadcast_to(np.eye(n), (len(F), n, n)))
    ideal = get_ideal(known)
    anchor = raw[:len(STATES)].transpose(1, 0, 2, 3)
    waves = raw[len(STATES)+1:].transpose(1, 0, 2, 3)
    states = ("off", "series") + (("series_witness",) if arm is not None else ())
    boards = np.stack([characterized[key] for key in states], axis=1)
    charts = [fit_chart(known[i], anchor[i], ideal[i]) for i in range(len(F))]
    locals_ = [Local(chart, b, w) for (chart, _), b, w in zip(charts, boards, waves, strict=True)]
    result = dict(locals=locals_, roots=roots, known=known, methods={}, seconds_local=0., seconds_total=0.,
                  wideband_stop=None, steps=None, historic_competitive=np.zeros(len(F), dtype=bool),
                  chart_failed=np.array([not (a["success"] and a["locally_identifiable"]) for _, a in charts]))
    return result


def _followup(job):
    n, i, arm, dwells, artifacts, scratch = job
    rows, points = [], []
    for dwell in dwells:
        started = perf_counter()
        result = _reopen(n, i, arm, dwell, artifacts)
        result["seconds_local"] = perf_counter() - started
        roots, locals_, known = (result[key] for key in ("roots", "locals", "known"))
        sigma = SIGMA / np.sqrt(dwell)
        if arm is None:
            node_scores = [np.zeros(len(at)) for at in roots]
            candidate, branches, margins = _margin(roots, node_scores)
            whiteners = [solve_triangular(np.linalg.cholesky(local.raw_covariance(u, loads, sigma)),
                                          np.eye(local.size), lower=True)
                         for local, u, loads in zip(locals_, candidate, known, strict=True)]
            smoothed, steps, stop = band_gls(locals_, candidate, whiteners)
            result.update(methods={"continued_ab_gls": smoothed}, wideband_stop=stop, steps=steps)
        else:
            ws = [local.witness(at, loads, sigma, return_scores=True)
                  for local, at, loads in zip(locals_, roots, known, strict=True)]
            node_scores = [values[-1] for values in ws]
            candidate, branches, margins = _margin(roots, node_scores)
            result.update(methods={"witness_continued_path": candidate},
                          witness_info=np.asarray([values[:-1] for values in ws]),
                          gls_competitive=np.zeros(len(F), dtype=bool))
        result["seconds_total"] = perf_counter() - started
        out, details, data = score(n, i, arm, dwell, result, "original", 2, 0.)
        chi = chi2.ppf(.99, locals_[0].size)
        cut = np.asarray([len(a) > 1 for a in roots])
        heldout = np.array([
            (np.sort(w)[1] - np.sort(w)[0]) if len(w) > 1 else np.inf for w in node_scores
        ])
        out[0].update(prior_conditional_competitive_bins=int(np.sum(cut & (margins <= chi))),
                      witness_likelihood_competitive_bins=int(np.sum(cut & (heldout <= chi))),
                      minimum_finite_path_margin=float(margins[cut].min()) if cut.any() else None,
                      margin_reference_chi2=float(chi))
        for k, row in enumerate(details):
            row.update(admissible_path_branch=int(branches[k]),
                       path_selection_margin=margins[k], witness_likelihood_margin=heldout[k],
                       conditional_path_competitor=bool(cut[k] and margins[k] <= chi))
        rows.extend(out); points.extend(details)
        tag = "ab" if arm is None else arm
        np.savez_compressed(Path(scratch) / f"paths_{n}p_dut{i+1}_{tag}_{dwell}x.npz",
                            node_minimum=np.asarray([s.min() for s in node_scores]),
                            witness_likelihood_margin=heldout, path_selection_margin=margins, **data)
        print(n, i+1, arm, dwell, out[0]["q_delta_max_pct"],
              out[0]["prior_conditional_competitive_bins"], flush=True)
    return rows, points


def _stress(job):
    n, i, corner, actual_pf, fit_pf, model_corner, artifacts = job
    ref = series_board(n, fit_pf, corner=model_corner)
    phys = series_board(n, actual_pf, online=True, corner=corner)
    target = resistor_fixture(F, n, i, True)
    acquired_names = (*STATES, "off", "series", "series_witness")
    wiring = feed(F, n, 2)
    clean = [wave(wiring, phys[key], target) for key in acquired_names]
    rng = np.random.default_rng(5009 + i)
    direction = np.stack([noise(np.zeros_like(x), rng, 1.) for x in clean])
    dwell = 1
    sigma = SIGMA / np.sqrt(dwell)
    measured = clean + direction * sigma
    result = estimate(n, ref, measured, fit_pf, sigma)
    model_status = "characterized" if (actual_pf, corner) == (fit_pf, model_corner) else "nominal_mismatch"
    rows, points, arrays = score(n, i, fit_pf, dwell, result, model_status, 2, 0., online_board_override=phys)
    for collection in (rows, points):
        for row in collection:
            row.update(corner=corner, characterized_corner=model_corner, true_cap_pf=actual_pf,
                       characterized_cap_pf=fit_pf, model_status=model_status)
    np.savez_compressed(Path(artifacts)/f"variation_{n}p_dut{i+1}_{corner}_{actual_pf}_{model_status}.npz",
                        legal_raw_wave=measured, receiver_noise_direction=direction, **arrays)
    print("variant", n, i+1, corner, actual_pf, model_status,
          [round(r["q_delta_max_pct"], 2) for r in rows if r["method"].startswith("third")], flush=True)
    return rows, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("paths", "robustness"), default="paths")
    parser.add_argument("--input", type=Path, default=ARTIFACTS)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--output", type=Path, default=HERE/"evidence")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "paths":
        jobs = [(n, i, arm, DWELLS if arm is None else (1, 2), args.input, args.artifacts)
                for n, i, arm in product((2, 4), range(3), (None, RESISTIVE, .5))]
        worker = _followup
    else:
        jobs = []
        for n, i, corner in product((2, 4), range(3), ("low_parasitic", "high_parasitic")):
            cap = .45 if (i + n//2 + (corner == "high_parasitic")) % 2 else .55
            jobs.extend(((n, i, corner, cap, cap, corner, args.artifacts),
                         (n, i, corner, cap, .5, "nominal", args.artifacts)))
        worker = _stress
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(worker, jobs))
    write_csv(args.output/f"branch_{args.mode}_objects.csv", [row for rows, _ in results for row in rows])
    write_csv(args.artifacts/f"branch_{args.mode}_frequencies.csv", [row for _, points in results for row in points])


if __name__ == "__main__":
    main()
