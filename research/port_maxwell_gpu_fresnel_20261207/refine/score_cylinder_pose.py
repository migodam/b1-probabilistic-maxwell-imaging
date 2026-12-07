"""Score the post-exposure cylinder pose replay after both predictions are sealed."""

import argparse
import json
from pathlib import Path

import numpy as np

from fresnel_geometry_score import score_geometry
from score_t4_release import operator_cost, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--sealed", type=Path, required=True)
    parser.add_argument("--vault", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=Path, required=True, help="Frozen fit-only mirror height receipt")
    args = parser.parse_args()
    height = json.loads(args.height.read_text())
    design = args.online / "target-02_predict_keys.npz"
    cal = json.loads((args.online / "calibration.json").read_text())
    arms = ("air", "radial_grid")
    receipts = {}
    for seed in arms:
        folder = args.sealed / f"cylinder_pose_{seed}" / "iop_processed" / "target-02" / "dbim_continuation"
        if not all((folder / name).is_file() for name in ("sealed_receipt.json", "prediction.npz", "material.npz")):
            raise RuntimeError(f"Wait for both new prediction seals before scoring: {seed}")
        receipt = json.loads((folder / "sealed_receipt.json").read_text())
        if ((receipt["view"], receipt["target"], receipt["arm"], receipt["n"],
             receipt["budget_s"], receipt["state_solver"], receipt["coarse_seed"])
                != ("iop_processed", "target-02", "dbim_continuation", 24, 210, "jacobi_fast", seed)
                or receipt["calibration_id"] != cal["calibration_id"]
                or receipt["calibration_id"] != height["calibration_id"]
                or not np.isclose(receipt["center_z_mm"], 1000 * height["height_m"])):
            raise ValueError(f"Seal differs from the declared replay: {seed}")
        maximum = max(row["original_vie_residual_max"] for row in receipt["prediction_metadata"])
        if not np.isfinite(maximum) or maximum > 1e-5:
            raise ValueError(f"Physical prediction failed its original residual gate: {seed}")
        receipts[seed] = (folder, receipt, maximum)

    args.out.mkdir(parents=True, exist_ok=True)
    output = []
    for seed, (folder, receipt, maximum) in receipts.items():
        complex_scores = score(design, folder / "prediction.npz", args.vault / "target-02_held.npz", "iop_scatter", None)
        with np.load(folder / "material.npz", allow_pickle=False) as arrays:
            geometry = score_geometry(arrays["epsilon_real"], "Cylinder", receipt["width_mm"],
                                      plot=args.out / f"cylinder_pose_{seed}.png")
        geometry["grid_and_nominal_reference_center_z_mm"] = receipt["center_z_mm"]
        output.append({
            "exposure": "after_first_blind_release", "seed": seed,
            "center_z_mm": receipt["center_z_mm"], "calibration_id": receipt["calibration_id"],
            "fit_rel_l2": receipt["fit_receipt"]["final_training_rel_l2"],
            "prediction_original_vie_max": maximum, "geometry": geometry, "complex_scores": complex_scores,
            "fit_budget_s": receipt["budget_s"], "fit_seconds": receipt["fit_s"], "total_seconds": receipt["total_s"],
            "cost": operator_cost(receipt["overall_mvp_ledger"]), "device": receipt["device"],
            "coarse_seed_trials": receipt["fit_receipt"]["coarse_frequency_prefix"].get("seed_trials", []),
            "fit_receipt": receipt["fit_receipt"],
        })
    path = args.out / "scorecard.json"
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


if __name__ == "__main__":
    main()
