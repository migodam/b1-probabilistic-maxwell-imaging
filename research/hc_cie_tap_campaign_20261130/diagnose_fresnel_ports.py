"""Diagnose measured field discrepancy after sealing the material predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from campaign_inputs import FRESNEL_2005_IDS,HERE,load_heldout


def comparison(predicted,measured):
    prediction_norm=np.linalg.norm(predicted)
    measurement_norm=np.linalg.norm(measured)
    inner_product=np.vdot(predicted,measured)
    gain=inner_product/prediction_norm**2 if prediction_norm else 0j
    correlation=abs(inner_product)/(prediction_norm*measurement_norm) if prediction_norm else 0.
    residual=np.linalg.norm(gain*predicted-measured)/measurement_norm
    identity=abs(residual**2-(1.-correlation**2))
    if identity>1e-9:
        raise AssertionError("The least-squares complex gain identity failed")
    return dict(uncalibrated_error=float(np.linalg.norm(predicted-measured)/measurement_norm),
                energy_amplitude_ratio=float(prediction_norm/measurement_norm),
                complex_direction_similarity=float(correlation),diagnostic_gain=[float(gain.real),float(gain.imag)],
                best_scalar_error=float(residual),identity_error=float(identity))


def diagnose(receipts,predictions,arm):
    with receipts.open(newline="",encoding="utf-8") as stream:
        rows={r["obs_key"]:r for r in csv.DictReader(stream) if r["arm"]==arm}
    out={}
    for key in FRESNEL_2005_IDS:
        row=rows[key]
        held=load_heldout(key,"source")
        trace=predictions/f"{key}__{arm}__{row['backend']}.npz"
        with np.load(trace,allow_pickle=False) as proof:
            if not np.array_equal(held.mask,proof["source_mask"]):
                raise ValueError(f"Sealed prediction mask differs for {key}")
            values=proof["source_pred"]
            complete=comparison(values[held.mask],held.Y[held.mask])
            keep=proof["source_reciprocal_mask"]
            deduplicated=comparison(values[keep],held.Y[keep])
        out[key]=dict(training_error=float(row["train_res"]),source=complete,
                      reciprocal_dedup=deduplicated)
    return {"arm":arm,"scope":"offline after seal, no correction of selected materials or scores","cases":out}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,required=True)
    parser.add_argument("--predictions",type=Path,default=HERE/"results/heldout_predictions")
    parser.add_argument("--arm",default="avl_repaired")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(diagnose(args.csv,args.predictions,args.arm),indent=2)+"\n")
