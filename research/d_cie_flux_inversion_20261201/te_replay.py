"""Offline port replay and discretization-mismatch checks for saved TE data."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from te_acquire import K, PITCH_FINE, SIDE
from te_fvm import TEFluxReference
from te_operator import TEOperator


def relative_error(field, reference):
    return float(np.linalg.norm(field - reference) / np.linalg.norm(reference))


@lru_cache(maxsize=3)
def coarse_setup(n, side, k):
    return TEOperator(n, side, k)


@lru_cache(maxsize=3)
def fine_setup(pitch, k):
    return TEFluxReference(pitch, k=k)


def coarse_prediction(eps, theta, rx_xy, rx_pol, side=SIDE, k=K):
    """Predict physical scattered E jointly on any requested source/port bank."""
    op = coarse_setup(eps.shape[0], side, k)
    incident = op.incident(theta)
    field, diagnostics = op.solve(eps, incident, rtol=2e-9)
    if any(row["gmres_info"] != 0 or row["relative_residual"] > 1e-8 for row in diagnostics):
        raise RuntimeError("Coarse physical replay failed")
    polarization = (eps - 1)[..., None, None] * field
    scattered = op.receivers(rx_xy, rx_pol) @ polarization.reshape(-1, len(theta))
    return scattered, diagnostics


def fine_prediction(eps, theta, rx_xy, rx_pol, pitch=PITCH_FINE, side=SIDE, k=K):
    """Replay the piecewise-constant candidate on the independent fine H_z grid."""
    eps = np.asarray(eps)
    if eps.ndim != 2 or eps.shape[0] != eps.shape[1] or not np.all(np.isfinite(eps)) or np.any(eps < 1):
        raise ValueError("Expected a square scalar relative-permittivity map with eps_r>=1")
    if side > SIDE:
        raise ValueError("The independent reference is configured for at most a two-wavelength object ROI")
    n = eps.shape[0]
    h = side / n

    def gridded_shape(x, y):
        x, y = np.broadcast_arrays(x, y)
        ix = np.floor((x + side / 2) / h).astype(int)
        iy = np.floor((y + side / 2) / h).astype(int)
        inside = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        material = np.ones_like(x)
        material[inside] = eps[iy[inside], ix[inside]]
        return material, np.zeros_like(inside), "coarse_piecewise_constant"

    op = fine_setup(pitch, k)
    fields, diagnostics = op.solve(gridded_shape, theta, samples=12)
    return op.receivers(fields["scattered_h"], rx_xy, rx_pol), diagnostics


def check_oracle(data, output, include_fine=False, ids=None):
    rows = []
    for offline_path in sorted((data / "offline").glob("dfi26-*.npz")):
        if ids is not None and offline_path.stem not in ids:
            continue
        with np.load(offline_path, allow_pickle=False) as reference:
            method_predictions = {
                "coarse_dyadic": coarse_prediction(
                    reference["truth"], reference["all_theta"], reference["all_rx_xy"], reference["all_rx_pol"],
                )[0],
            }
            if include_fine:
                method_predictions["fine_fv_on_coarse_truth"] = fine_prediction(
                    reference["truth"], reference["all_theta"], reference["all_rx_xy"], reference["all_rx_pol"],
                )[0]
            for method, prediction in method_predictions.items():
                row = {"object_id": str(reference["object_id"]), "family": str(reference["family"]), "model": method}
                for geometry in ("full", "half"):
                    with np.load(data / "train" / f"{row['object_id']}__{geometry}__n05.npz") as fit:
                        indices = np.ix_(fit["rx_idx"], fit["tx_idx"])
                    row[f"{geometry}_relative_oracle_mismatch"] = relative_error(
                        prediction[indices], reference["obs_clean"][indices]
                    )
                hold = np.ix_(reference["rx_idx_hold"], reference["tx_idx_hold"])
                row["hold_relative_oracle_mismatch"] = relative_error(prediction[hold], reference["obs_hold_clean"])
                rows.append(row)
                print(row, flush=True)
    if not rows:
        raise ValueError(f"No offline references found under {data}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-fine", action="store_true")
    parser.add_argument("--objects", help="Optional comma-separated numeric object IDs")
    args = parser.parse_args()
    ids = None if args.objects is None else {f"dfi26-{int(index):03d}" for index in args.objects.split(",")}
    check_oracle(args.data, args.output, args.include_fine, ids)
