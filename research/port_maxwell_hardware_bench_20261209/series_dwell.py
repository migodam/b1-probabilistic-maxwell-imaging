"""Paired integration-noise check at the fixed H-3 circuit settings."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from bench import write_json
from simulate import SIGMA, boards, external_loads, feed, fit_run, resistor_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/series_dwell.json"))
    args = parser.parse_args()
    f = np.linspace(.5e9, 4e9, 141)
    t0 = perf_counter()
    rows = []
    for n in (2, 4):
        wiring = feed(f, n, 2)
        holds = external_loads(f, n)
        for third in (False, True):
            a = boards(f, n, "nominal", 0, witness=third)
            b = boards(f, n, "nominal", 0, jump="cap", witness=third)
            for index in range(3):
                u0 = resistor_fixture(f, n, index)
                u1 = resistor_fixture(f, n, index, True)
                for dwell in (1, 4, 16):
                    score = fit_run(
                        f, a, b, wiring, u0, u1, holds, 5009+index, downstream=True,
                        witness=third, noise_rms=SIGMA/np.sqrt(dwell),
                    )
                    rows.append({
                        "ports": n, "dut": index+1, "third_arm": third,
                        "dwell_multiplier": dwell, "sigma_input": SIGMA/np.sqrt(dwell),
                        "blind_max_pct": score["worst_hold_pct"],
                        "delta_q_max_pct": score.get("delta_q_y", {}).get("max_pct"),
                        "failed_bins": score["failed_bins"],
                        "passive_bare": score["bare_passivity"],
                    })
    write_json(args.output, {"scope": "paired independent receiver noise scaling; no drift reduction assumed",
                             "rows": rows, "seconds": perf_counter()-t0})


if __name__ == "__main__":
    main()
