"""Score the post-exposure cylinder pose replay after the predictions are sealed."""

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
    parser.add_argument("--include-resolved", action="store_true", help="Require the fine single-tone bootstrap seal too")
    args = parser.parse_args()
    height = json.loads(args.height.read_text())
    design = args.online / "target-02_predict_keys.npz"
    cal = json.loads((args.online / "calibration.json").read_text())
    arms = [("air", "air", 12, 5000, False), ("radial_grid", "radial_grid", 12, 5000, False)]
    if args.include_resolved:
        arms.append(("resolved_bootstrap", "radial_grid", 24, 4000, True))
    receipts = {}
    for name, seed, grid, upper, refine_residual in arms:
        folder = args.sealed / f"cylinder_pose_{name}" / "iop_processed" / "target-02" / "dbim_continuation"
        if not all((folder / leaf).is_file() for leaf in ("sealed_receipt.json", "prediction.npz", "material.npz")):
            raise RuntimeError(f"Wait for all prediction seals before scoring: {name}")
        receipt = json.loads((folder / "sealed_receipt.json").read_text())
        if ((receipt["view"], receipt["target"], receipt["arm"], receipt["n"],
             receipt["budget_s"], receipt["state_solver"], receipt["coarse_seed"])
                != ("iop_processed", "target-02", "dbim_continuation", 24, 210, "jacobi_fast", seed)
                or (receipt.get("bootstrap_grid",12), receipt.get("bootstrap_max_mhz",5000)) != (grid, upper)
                or receipt.get("refine_residual", False) != refine_residual
                or receipt["calibration_id"] != cal["calibration_id"]
                or receipt["calibration_id"] != height["calibration_id"]
                or not np.isclose(receipt["center_z_mm"], 1000 * height["height_m"])):
            raise ValueError(f"Seal differs from the declared replay: {name}")
        maximum = max(row["original_vie_residual_max"] for row in receipt["prediction_metadata"])
        if not np.isfinite(maximum) or maximum > 1e-5:
            raise ValueError(f"Physical prediction failed its original residual gate: {name}")
        receipts[name] = (folder, receipt, maximum)

    args.out.mkdir(parents=True, exist_ok=True)
    output = []
    for name, (folder, receipt, maximum) in receipts.items():
        complex_scores = score(design, folder / "prediction.npz", args.vault / "target-02_held.npz", "iop_scatter", None)
        with np.load(folder / "material.npz", allow_pickle=False) as arrays:
            geometry = score_geometry(arrays["epsilon_real"], "Cylinder", receipt["width_mm"],
                                      plot=args.out / f"cylinder_pose_{name}.png",
                                      box_center_z_mm=receipt["center_z_mm"])
        geometry["grid_and_nominal_reference_center_z_mm"] = receipt["center_z_mm"]
        output.append({
            "exposure": "after_first_blind_release", "arm": name, "seed": receipt["coarse_seed"],
            "center_z_mm": receipt["center_z_mm"], "calibration_id": receipt["calibration_id"],
            "fit_rel_l2": receipt["fit_receipt"]["final_training_rel_l2"],
            "prediction_original_vie_max": maximum, "geometry": geometry, "complex_scores": complex_scores,
            "fit_budget_s": receipt["budget_s"], "fit_seconds": receipt["fit_s"], "total_seconds": receipt["total_s"],
            "cost": operator_cost(receipt["overall_mvp_ledger"]), "device": receipt["device"],
            "correction_attempted_rhs": sum(v.get("residual_correction_rhs", 0) for v in receipt["overall_mvp_ledger"].values()),
            "correction_qualified_rhs": sum(v.get("residual_correction_qualified_rhs", 0) for v in receipt["overall_mvp_ledger"].values()),
            "coarse_seed_trials": receipt["fit_receipt"]["coarse_frequency_prefix"].get("seed_trials", []),
            "fit_receipt": receipt["fit_receipt"],
        })
    path = args.out / "scorecard.json"
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


if __name__ == "__main__":
    main()
