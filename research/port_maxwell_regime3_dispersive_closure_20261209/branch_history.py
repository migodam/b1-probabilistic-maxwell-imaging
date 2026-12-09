"""Read-only reproduction of the parent series-dwell circuit experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "port_maxwell_hardware_bench_20261209"
sys.path.insert(0, str(PARENT))

from simulate import SIGMA, boards, external_loads, feed, fit_run, resistor_fixture

F = np.linspace(.5e9, 4e9, 141)


def _run(job):
    n, third, index = job
    start = perf_counter()
    old = boards(F, n, "nominal", 0, witness=third)
    online = boards(F, n, "nominal", 0, jump="cap", witness=third)
    bg = resistor_fixture(F, n, index)
    truth = resistor_fixture(F, n, index, True)
    wiring, holds = feed(F, n, 2), external_loads(F, n)
    rows = []
    for dwell in (1, 2, 4, 16):
        result = fit_run(F, old, online, wiring, bg, truth, holds, 5009 + index,
                         downstream=True, witness=third, noise_rms=SIGMA / np.sqrt(dwell))
        rows.append({
            "ports": n, "dut": index + 1, "third_arm": third, "dwell_multiplier": dwell,
            "blind_max_pct": result["worst_hold_pct"],
            "delta_q_max_pct": result.get("delta_q_y", {}).get("max_pct"),
            "failed_bins": result["failed_bins"],
            "competing_series_bin_ghz": result["competing_series_bin_ghz"],
            "series_flagged_bins": result["series_flagged_bins"],
            "passive_bare": result["bare_passivity"],
        })
        print("history", n, third, index + 1, dwell, rows[-1]["delta_q_max_pct"], flush=True)
    return rows, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=HERE / "evidence" / "branch_history.json")
    args = parser.parse_args()
    jobs = [(n, third, index) for n in (2, 4) for third in (False, True) for index in range(3)]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(_run, jobs))
    rows = [row for group, _ in outcomes for row in group]
    archived = json.loads((PARENT / "results" / "series_dwell.json").read_text())["rows"]
    current = {(r["ports"], r["dut"], r["third_arm"], r["dwell_multiplier"]): r for r in rows}
    errors = {}
    for metric in ("blind_max_pct", "delta_q_max_pct", "failed_bins", "passive_bare"):
        errors[metric] = max(abs(row[metric] - current[(row["ports"], row["dut"], row["third_arm"],
                                                       row["dwell_multiplier"])][metric]) for row in archived)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "scope": "Exact parent fit_run with original seed, wires, 141 frequencies and six DUT; added 2× dwell",
        "rows": rows, "parent_archive_rows": len(archived), "maximum_absolute_parent_delta": errors,
        "seconds_each_grid": [elapsed for _, elapsed in outcomes], "seconds": perf_counter() - start,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
