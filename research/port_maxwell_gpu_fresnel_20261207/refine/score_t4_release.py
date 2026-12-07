"""Score a completed 18-arm Fresnel release using the separate local vault."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from fresnel_geometry_score import TARGETS, score_geometry

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from fresnel_score import score


VIEWS = {"raw_difference":"raw_difference", "iop_processed":"iop_scatter"}
ARMS = ("dbim", "cie", "chaumet")


def out_of_band_tp(keys):
    return np.isin(keys[:, 0], (7500, 7750, 8000)) & (keys[:, 4] == 1)


def operator_cost(ledger):
    def total(key):
        return sum(row.get(key,0) for row in ledger.values())

    bulk = total("bulk_rhs_mvp")
    all32 = total("active_rhs_mvp")
    audit = total("fp64_rhs_mvp")
    legacy_cpu_audit = 0 if audit else total("fp64_audit_rhs")
    return {"physical_fp32":all32-bulk,"bulk_fp32":bulk,"physical_fp64":audit,
            "legacy_physical_cpu_fp64":legacy_cpu_audit,"total":all32+audit+legacy_cpu_audit,
            "padded_fp32":total("padded_rhs_mvp"),"padded_fp64":total("fp64_padded_rhs_mvp"),
            "adjoint_green_fp32":total("explicit_adjoint_rhs"),
            "cached_refresh_rhs":total("recycle_refresh_rhs_saved"),
            "warm_start_rhs":total("warm_start_rhs"),"exact_port_reuse_rhs":total("exact_port_reuse_rhs")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed",type=Path,required=True)
    parser.add_argument("--online",type=Path,required=True)
    parser.add_argument("--vault",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--include-plain",action="store_true")
    parser.add_argument("--include-continuation",action="store_true")
    parser.add_argument("--readout",type=Path)
    args = parser.parse_args()
    triples = list(product(VIEWS,TARGETS,ARMS))
    if args.include_plain:
        triples.append(("iop_processed","target-02","dbim_plain"))
    if args.include_continuation:
        triples.extend(("iop_processed",target,"dbim_continuation") for target in TARGETS)
    missing = ["/".join(row) for row in triples
               if not all((args.sealed.joinpath(*row)/name).is_file()
                          for name in ("sealed_receipt.json","prediction.npz","material.npz"))]
    if missing:
        raise RuntimeError(f"Complete the prediction seals before opening scoring labels: {missing}")
    receipts, fine_receipts = {}, {}
    calibrations = {view:json.loads((args.online/view/"calibration.json").read_text()) for view in VIEWS}
    for view,target,arm in triples:
        folder = args.sealed / view / target / arm
        receipt = json.loads((folder/"sealed_receipt.json").read_text())
        if (receipt["view"],receipt["target"],receipt["arm"])!=(view,target,arm):
            raise ValueError("Prediction and seal identify different targets or algorithms")
        if receipt["calibration_id"]!=calibrations[view]["calibration_id"]:
            raise ValueError("Prediction seal must use the scored calibration version")
        receipts[view,target,arm] = receipt
        if args.readout is not None and view=="iop_processed" and arm!="dbim_plain":
            refined = args.readout / target / arm
            if not all((refined/name).is_file() for name in ("sealed_receipt.json","prediction.npz")):
                raise RuntimeError(f"Complete the fine projection before opening scoring labels: {refined}")
            fine = json.loads((refined/"sealed_receipt.json").read_text())
            if (fine["view"],fine["target"],fine["arm"],fine["calibration_id"],
                fine["original_grid"],fine["forward_grid"]) != (view,target,arm,receipt["calibration_id"],24,48):
                raise ValueError("Fine projection must use the same candidate and calibration")
            fine_receipts[view,target,arm] = fine
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for (view,target,arm),receipt in receipts.items():
        folder = args.sealed / view / target / arm
        observed = score(args.online/view/f"{target}_predict_keys.npz",folder/"prediction.npz",
                         args.vault/f"{target}_held.npz",VIEWS[view],None)
        slug = f"{view}_{target}_{arm}"
        with np.load(folder/"material.npz",allow_pickle=False) as data:
            geometry = score_geometry(data["epsilon_real"],target,receipt["width_mm"],
                                      loss_at_6_ghz=data["loss_at_6_ghz"],plot=args.out/f"{slug}.png")
            material_max = float(np.max(data["epsilon_real"]))
        result = {"view":view,"target":TARGETS[target],"arm":arm,"fit_budget_s":receipt["budget_s"],
                  "calibration_id":receipt["calibration_id"],
                  "fit_seconds":receipt["fit_s"],"total_seconds":receipt["total_s"],
                  "fit_rel_l2":receipt["fit_receipt"]["final_training_rel_l2"],
                  "stop_reason":receipt["fit_receipt"]["stop_reason"],
                  "max_permittivity":material_max,"complex_blind":observed,"geometry":geometry,
                  "fit_mvp":operator_cost(receipt["fit_mvp_ledger"]),
                  "overall_mvp":operator_cost(receipt["overall_mvp_ledger"]),
                  "prediction_original_vie_max":max(r["original_vie_residual_max"]
                                             for r in receipt["prediction_metadata"]),
                  "slices":f"{slug}.png"}
        fine = fine_receipts.get((view,target,arm))
        if fine is not None:
            refined = args.readout / target / arm
            result["fine_readout"] = {
                "forward_grid":fine["forward_grid"],"seconds":fine["wall_seconds"],
                "mvp":operator_cost(fine["ledger"]),
                "prediction_original_vie_max":max(r["original_vie_residual_max"]
                                                  for r in fine["prediction_metadata"]),
                "complex_blind":score(args.online/view/f"{target}_predict_keys.npz",
                                      refined/"prediction.npz",args.vault/f"{target}_held.npz",
                                      VIEWS[view],None,select_keys=out_of_band_tp),
            }
        results.append(result)
    (args.out/"scorecard.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
