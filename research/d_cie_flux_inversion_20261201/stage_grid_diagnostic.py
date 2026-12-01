"""Build a diagnostic inverse grid while reusing identical fit observations."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from te_acquire import sample_geometry, save_npz, shape_masks
from te_replay import coarse_prediction, relative_error
from te_operator import TEOperator


def staged_inputs(source, output, n, object_indices, stage):
    rows = []
    manifest = []
    for index in object_indices:
        oid = f"dfi26-{index:03d}"
        offline = source / "offline" / f"{oid}.npz"
        if not offline.exists():
            continue
        with np.load(offline, allow_pickle=False) as stored:
            reference = {key: stored[key] for key in stored.files}
        side, k = float(reference["side"]), float(reference["k"])
        op = TEOperator(n, side, k)
        shape = lambda x, y: shape_masks(x, y, index - 1)
        truth, fraction, void = sample_geometry(op.x, op.y, op.h, shape, 24)
        if stage:
            reference.update(
                n=n, x=op.x, y=op.y, truth=truth, material_fraction=fraction, cavity_fraction=void,
                material_strict=fraction >= 1 - 1e-10,
                void_strict=(void >= 1 - 1e-10) & (fraction == 0),
                background_strict=fraction == 0, interface_fraction=(fraction > 0) & (fraction < 1),
            )
            save_npz(output / "offline" / f"{oid}.npz", **reference)
        prediction, diagnostics = coarse_prediction(
            truth, reference["all_theta"], reference["all_rx_xy"], reference["all_rx_pol"], side, k,
        )
        baseline = reference["obs_clean"]
        unseen = np.ix_(reference["rx_idx_hold"], reference["tx_idx_hold"])
        for aperture in ("full", "half"):
            filename = f"{oid}__{aperture}__n10.npz"
            original = source / "train" / filename
            with np.load(original, allow_pickle=False) as stored:
                fit = {key: stored[key] for key in stored.files}
            actual = np.ix_(fit["rx_idx"], fit["tx_idx"])
            row = {
                "n": n, "object_id": oid, "family": str(reference["family"]), "aperture": aperture,
                "fit_oracle_relative_mismatch": relative_error(prediction[actual], baseline[actual]),
                "hold_oracle_relative_mismatch": relative_error(prediction[unseen], baseline[unseen]),
                "max_relative_physical_residual": max(item["relative_residual"] for item in diagnostics),
            }
            rows.append(row)
            print(row, flush=True)
            if stage:
                fit["n"] = n
                target = output / "train" / filename
                save_npz(target, **fit)
                manifest.append({
                    "case_id": str(fit["case_id"]), "n": n,
                    "source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
                    "staged_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    "identical_observation_sha256": hashlib.sha256(fit["obs"].tobytes()).hexdigest(),
                })
    if not rows:
        raise ValueError(f"No matching complete objects under {source}")
    write_csv(output / "oracle_mismatch.csv", rows)
    if manifest:
        write_csv(output / "reused_observations.csv", manifest)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=36)
    parser.add_argument("--objects", default="4,8,12,16")
    parser.add_argument("--oracle-only", action="store_true")
    args = parser.parse_args()
    ids = map(int, args.objects.split(","))
    staged_inputs(args.source, args.output, args.n, ids, not args.oracle_only)
