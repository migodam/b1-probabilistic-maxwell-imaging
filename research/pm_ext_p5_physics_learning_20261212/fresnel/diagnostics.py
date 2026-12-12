"""Post-score volume error decomposition on published nominal shapes only."""
from pathlib import Path
import argparse
import csv

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parent)
    folder = parser.parse_args().report
    rows = []
    with np.load(folder/"maps.npz", allow_pickle=False) as maps:
        for target, peak in (("TwoCubes", 1.35), ("CubeSpheres", 1.6)):
            nominal = maps[target+"_gt"]
            air, core = nominal <= peak*1e-12, nominal >= peak*(1-1e-12)
            boundary = ~(air | core)
            for arm in ("DBIM", "B"):
                x = maps[target+"_"+arm]
                delta2 = (x-nominal)**2
                denom = float((nominal**2).sum())
                metrics = {}
                for name, mask in (("air", air), ("core", core), ("boundary", boundary)):
                    metrics[name+"_cells"] = int(mask.sum())
                    metrics[name+"_error2_over_nominal2"] = float(delta2[mask].sum()) / denom
                rows.append(dict(target=target, arm=arm, nominal_chi=peak, max_chi=x.max(),
                                 max_chi_in_air=x[air].max(),
                                 air_above_threshold=int((x[air] >= .5).sum()),
                                 above_threshold=int((x >= .5).sum()),
                                 above_nominal_peak=int((x > peak).sum()), **metrics))
    with (folder/"diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
