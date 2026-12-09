"""Two fixed independent receiver noise draws on all six, same DUT and drift."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from branch_history import HERE, np
from branch_study import ARTIFACTS, acquired, estimate, score, write_csv
from simulate import SIGMA


SEEDS = (60191, 70301)


def _worker(task):
    n, i, seed, artifacts = task
    board, clean, direction = acquired(n, i, .5, 0., 2, seed_base=seed)
    rows, points = [], []
    for dwell in (1, 2):
        sigma = SIGMA / np.sqrt(dwell)
        legal = clean + direction * sigma
        fitted = estimate(n, board, legal, .5, sigma, common_covariance=True)
        for method in ("historical_ab", "continued_ab"):
            del fitted["methods"][method]
        overview, frequency_rows, arrays = score(n, i, .5, dwell, fitted, f"noise{seed}", 2, 0.)
        for collection in (overview, frequency_rows):
            for row in collection:
                row["noise_seed"] = seed + i
        rows.extend(overview)
        points.extend(frequency_rows)
        np.savez_compressed(Path(artifacts)/f"branch_noise_{n}p_dut{i+1}_{seed}_{dwell}x.npz",
                            legal_raw_wave=legal, receiver_noise_direction=direction, **arrays)
        print(seed, n, i+1, dwell, [(round(r["q_delta_max_pct"], 3), r["wrong_branch_bins"],
                                   r["retained_competitive_bins"], r["witness_rejected_all_bins"])
                                  for r in overview], flush=True)
    return rows, points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", type=Path, default=HERE/"evidence")
    p.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = p.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(n, i, seed, args.artifacts) for seed, n, i in product(SEEDS, (2, 4), range(3))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_worker, jobs))
    write_csv(args.output/"branch_noise_objects.csv", [r for rows, _ in results for r in rows])
    write_csv(args.artifacts/"branch_noise_frequencies.csv", [r for _, bins in results for r in bins])


if __name__ == "__main__":
    main()
