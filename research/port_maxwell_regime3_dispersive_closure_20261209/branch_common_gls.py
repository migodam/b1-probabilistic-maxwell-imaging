"""Audit false competition from candidate-dependent GLS whitening."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

from branch_history import F, HERE, np
from branch_followup import _reopen
from branch_model import band_gls
from branch_study import ARTIFACTS, DWELLS, score, write_csv

from simulate import SIGMA


def _run(job):
    n, i, artifacts = job
    rows, points = [], []
    for dwell in DWELLS:
        start = perf_counter()
        result = _reopen(n, i, .5, dwell, artifacts)
        roots, locals_, known = (result[key] for key in ("roots", "locals", "known"))
        sigma = SIGMA / np.sqrt(dwell)
        selected, whiteners, audits, competition = [], [], [], []
        for local, at, loads in zip(locals_, roots, known, strict=True):
            info = local.witness(at, loads, sigma, return_scores=True)
            u, whitener, competing, _ = local.refined(at, loads, sigma, covariance_reference=at[info[0]].u)
            selected.append(u)
            whiteners.append(whitener)
            audits.append(info[:-1])
            competition.append(competing)
        result["seconds_local"] = perf_counter() - start
        refined, steps, stop = band_gls(locals_, selected, whiteners)
        result.update(methods={"fixed_covariance_local_gls": np.asarray(selected),
                               "fixed_covariance_band_gls": refined},
                      historic_competitive=np.asarray([len(at) > 1 for at in roots]),
                      witness_info=np.asarray(audits), gls_competitive=np.asarray(competition),
                      seconds_total=perf_counter()-start, steps=steps, wideband_stop=stop)
        obs, binwise, arrays = score(n, i, .5, dwell, result, "common_covariance", 2, 0.)
        rows.extend(obs)
        points.extend(binwise)
        np.savez_compressed(Path(artifacts) / f"branch_common_gls_{n}p_dut{i+1}_{dwell}x.npz", **arrays)
        print(n, i+1, dwell, [(round(r["q_delta_max_pct"], 3), r["wrong_branch_bins"],
                              r["retained_competitive_bins"]) for r in obs], flush=True)
    return rows, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--output", type=Path, default=HERE/"evidence")
    args = parser.parse_args()
    jobs = [(n, i, args.artifacts) for n, i in product((2, 4), range(3))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = list(pool.map(_run, jobs))
    write_csv(args.output/"branch_common_gls_objects.csv", [r for rows, _ in result for r in rows])
    write_csv(args.artifacts/"branch_common_gls_frequencies.csv", [r for _, bins in result for r in bins])


if __name__ == "__main__":
    main()
