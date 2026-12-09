"""Audit combined geometry and component shifts against the load-reuse budget."""

import argparse
from pathlib import Path

import numpy as np

from bench import write_json
from circuit_twin import CORNERS, external_loads, feed, resistor_fixture, series_isolation_db
from simulate import boards, offline_extrapolation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/layout_margin.json"))
    args = parser.parse_args()
    rows = []
    f = np.linspace(.5e9, 4e9, 141)
    for n in (2, 4):
        bank = external_loads(f, n)
        upstream = feed(f, n, 1)
        terminations = [(resistor_fixture(f, n, k), resistor_fixture(f, n, k, True)) for k in range(3)]
        for corner in CORNERS:
            for cap in (0., 1., 2., 5., 20., 100.):
                off = boards(f, n, corner, cap)
                for drift in (.001, .002, .003, .005):
                    on = boards(f, n, corner, cap, drift=drift)
                    observations = [
                        offline_extrapolation(f, off, on, n, bank, upstream, bg, target)
                        for bg, target in terminations
                    ]
                    rows.append({"ports": n, "corner": corner, "bypass_ff": cap,
                                 "four_ghz_coupon_iso_db": float(series_isolation_db(cap)) if cap else None,
                                 "drift_pct": drift*100,
                                 "worst_load_difference_pct":
                                 max(x["termination_dependence_pct"] for x in observations),
                                 "worst_oracle_raw_wave_pct": max(x["worst_hold_pct"] for x in observations)})
    write_json(args.output, {"observation_count": len(rows),
                             "note": "noiseless known-feed factorization check; no material refit",
                             "rows": rows})


if __name__ == "__main__":
    main()
