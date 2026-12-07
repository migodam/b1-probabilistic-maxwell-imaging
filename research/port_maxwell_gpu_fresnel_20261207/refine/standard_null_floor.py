"""Measure cross-polarized instrument discrepancy on a physical TwoSpheres null."""

import argparse
import json
from pathlib import Path

import numpy as np

from twospheres_calibrate import angular_masks, load, unpack


def rms(z):
    return float(np.sqrt(np.mean(abs(z)**2)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standard",type=Path)
    parser.add_argument("frozen",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    target=load(args.standard)
    views=("raw_difference","iop_processed")
    calibration={name:json.loads((args.frozen/(name+".json")).read_text()) for name in views}
    result={}
    with np.load(args.frozen/"standard_predictions.npz",allow_pickle=False) as reference:
        for f in np.unique(target[0]["keys"][:,0]):
            angles,wave,ok=unpack(target,f)
            physical=reference[f"physical_{f}"]
            equator=(angles[:,1]==90)&ok[:,1]
            _,_,held=angular_masks(angles)
            row={"physical_tp_over_pp_rms":rms(physical[equator,1])/rms(physical[equator,0]),"views":{}}
            for j,name in enumerate(views):
                item=calibration[name]
                pp=physical[:,0].conj() if item["conjugate_model"] else physical[:,0]
                leak=complex(*item["by_frequency"][str(f)]["leak_tp_from_pp"])
                raw=wave[:,1,j]
                corrected=raw-leak*pp
                groups={}
                for label,chosen in (("held_both_angles",equator&held),("all_equatorial",equator)):
                    groups[label]={"rows":int(chosen.sum()),"tp_observed_rms":rms(raw[chosen]),
                                   "tp_rms_after_standard_leak_subtraction":rms(corrected[chosen])}
                row["views"][name]=groups
            result[str(f)]=row
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
