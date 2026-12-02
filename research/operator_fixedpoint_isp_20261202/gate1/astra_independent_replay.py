"""Replay selected Gate-1 holdouts directly from the total electric field.

Run with the environment used for Gate 1. The JSON report goes to stdout.
Inputs are resolved relative to this script so it also works in a release.
"""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ARMS = ("dbim_tv", "hard_cie", "soft_cie", "cayley_cie", "cayley_rrr")
FOLDS = ("source_only", "receiver_only", "double")


def main():
    with (HERE / "scoring" / "metrics.csv").open() as handle:
        rows = {
            (row["case"], row["arm"], row["band"]): row
            for row in csv.DictReader(handle)
            if row["endpoint"] == "selected" and row["band"] != "pooled"
        }
    manifest = json.loads((HERE / "data" / "manifest.json").read_text())
    cases = {case["id"]: case for case in manifest["cases"]}
    discrepancies = []
    state_residuals = []
    band_replays = 0
    start = perf_counter()

    with threadpool_limits(limits=1):
        for case in sorted({key[0] for key in rows}):
            for band in cases[case]["bands"]:
                filename = f"{case}--{band}.npz"
                with (
                    np.load(HERE / "data" / "offline" / filename) as offline,
                    np.load(HERE / "data" / "online" / filename) as online,
                ):
                    incident = offline["B"]
                    receiver = offline["S"]
                    measurement = offline["Y"]
                    masks = [offline[fold] for fold in FOLDS]
                    kernel = online["kernel0"]
                    shape = online["shape"]
                    loss_factor = 1 + 1j * float(online["loss"])
                    if (np.any(masks[0] & masks[1]) or np.any(masks[0] & masks[2])
                            or np.any(masks[1] & masks[2])):
                        raise ValueError(f"Overlapping holdout masks in {filename}")

                    for arm in ARMS:
                        with np.load(HERE / "runs" / case / f"{arm}.npz") as run:
                            material = run["selected_m"].ravel()
                        active = np.flatnonzero(material)
                        chi = loss_factor * material[active]
                        band_replays += 1
                        if active.size:
                            iy, ix = np.unravel_index(active, shape)
                            green = kernel[
                                (iy[:, None] - iy[None, :]) % kernel.shape[0],
                                (ix[:, None] - ix[None, :]) % kernel.shape[1],
                            ]
                            # Act on E with I-GX; scale the columns of G.
                            lhs = -(green * chi[None, :])
                            lhs[np.diag_indices(len(chi))] += 1
                            total = solve(lhs, incident[active], check_finite=False,
                                          assume_a="gen")
                            defect = total - incident[active] - green @ (chi[:, None] * total)
                            state_residuals.append(
                                np.linalg.norm(defect) / np.linalg.norm(incident[active])
                            )
                            prediction = receiver[:, active] @ (chi[:, None] * total)
                        else:
                            prediction = np.zeros_like(measurement)
                            state_residuals.append(0.0)
                        for fold, mask in zip(FOLDS, masks):
                            error = (np.linalg.norm((prediction - measurement)[mask])
                                     / np.linalg.norm(measurement[mask]))
                            reference = float(rows[case, arm, band][fold])
                            discrepancies.append((abs(error - reference), case, arm, band, fold))

    maximum, case, arm, band, fold = max(discrepancies)
    result = {
        "selected_materials": len({(case, arm) for case, arm, _ in rows}),
        "frequency_band_replays": band_replays,
        "frequency_holdouts": len(discrepancies),
        "max_abs_reported_relative_difference": float(maximum),
        "max_total_E_equation_relative_residual": float(max(state_residuals)),
        "worst_difference_at": {"case": case, "arm": arm, "band": band, "fold": fold},
        "offline_wall_s": perf_counter() - start,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
