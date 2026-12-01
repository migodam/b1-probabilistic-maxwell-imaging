"""Measure the independent forward signature of filling the four known shells."""
from argparse import ArgumentParser
import csv
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from te_acquire import K, PITCH_FINE, SHELL, shape_masks
from te_fvm import TEFluxReference


ROOT = Path(__file__).resolve().parent


def defect(new, original):
    return float(np.linalg.norm(new - original) / np.linalg.norm(original))


def known_shell_signals(data, output):
    solver = TEFluxReference(PITCH_FINE, k=K)
    rows = []
    for index, specimen in enumerate(SHELL):
        object_id = f"dfi26-{index + 1:03d}"
        with np.load(data / "offline" / f"{object_id}.npz", allow_pickle=False) as record:
            theta, xy, pol = (record[key] for key in ("all_theta", "all_rx_xy", "all_rx_pol"))
            actual = record["obs_clean"]
            held = np.ix_(record["rx_idx_hold"], record["tx_idx_hold"])
        views = {"double_holdout": held}
        for aperture in ("full", "half"):
            with np.load(data / "train" / f"{object_id}__{aperture}__n10.npz", allow_pickle=False) as fit:
                views[aperture] = np.ix_(fit["rx_idx"], fit["tx_idx"])
        peak_eps = specimen[-1]
        for fraction in (0.25, 1.0):
            def filled(x, y):
                eps, void, family = shape_masks(x, y, index)
                return np.where(void, 1 + fraction * (peak_eps - 1), eps), void, family

            start, cpu = perf_counter(), process_time()
            fields, diagnostics = solver.solve(filled, theta, samples=12)
            changes = solver.receivers(fields["scattered_h"], xy, pol)
            residual = max(diagnostics["relative_residuals"])
            if residual > 1e-8:
                raise ValueError(f"Unconverged independent fill replay {object_id} {fraction}")
            row = {"object": object_id, "wall_eps": peak_eps, "fill_fraction": fraction,
                   **{name: defect(changes[view], actual[view]) for name, view in views.items()},
                   "state_residual": residual, "wall_seconds": perf_counter() - start,
                   "cpu_seconds": process_time() - cpu}
            rows.append(row)
            print(object_id, fraction, row["full"], row["half"], flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation/cavity_visibility.csv")
    args = parser.parse_args()
    known_shell_signals(args.data, args.output)
