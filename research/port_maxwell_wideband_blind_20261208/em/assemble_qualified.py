"""Assemble legal packets from only the existing independently refined references."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from acquisition import independent_noise, qualify_pair
from blind_models import OBS_BLOCKS, SIGMA, apply_load, make_array, select_array, upper_indices
from phantoms import make_object


METHODS = ("pulse_surface", "spectral")


def load_grid(directory, name, block, method):
    candidates = {}
    schemes = (method, "spectral_surface") if method == "spectral" else (method,)
    for scheme in schemes:
        prefix = f"{name}__{block}_{scheme}_"
        for path in directory.glob(prefix + "*.npz"):
            if path.stem[len(prefix):].isdigit():
                candidates[int(path.stem[len(prefix):])] = path
    rows = []
    for n,path in sorted(candidates.items())[-2:]:
        with np.load(path, allow_pickle=False) as archive:
            row = {k: archive[k] for k in archive.files}
            row["archive"] = path.name
            rows.append((n,row))
    return rows


def gap_stats(first, second, array, block):
    groups = qualify_pair(first,second,array,block)
    return groups, max(row["grid_sigma"] for row in groups)


def save_npz(path, records):
    temporary = path.with_suffix(f".{os.getpid()}.partial.npz")
    np.savez_compressed(temporary,**records)
    temporary.replace(path)


def assess_case(args, sample, index):
    spectra, qual = {}, {}
    legal, colocated, private = {}, {}, {}
    fixture = make_array(.025)
    for band, block in enumerate(OBS_BLOCKS):
        array = select_array(fixture,block)
        seq = {method: load_grid(args.path/"reference",sample,block,method) for method in METHODS}
        if any(len(grids)<2 for grids in seq.values()):
            qual[block] = {"qualified":False,"why":"missing_two_references",
                           "available":{method:[n for n,_ in gs] for method,gs in seq.items()}}
            continue
        comparisons = {}
        worst = 0.
        for method, ((low,a),(high,b)) in seq.items():
            groups,maximum=gap_stats(a,b,array,block)
            comparisons[method]={"low":low,"high":high,"max_sigma":maximum,"groups":groups,
                                 "archives":[a["archive"],b["archive"]]}
            worst=max(worst,maximum)
        pulse=seq[METHODS[0]][-1][1]
        n, highest=seq[METHODS[1]][-1]
        groups, maximum = gap_stats(pulse,highest,array,block)
        comparisons["independent"]={"max_sigma":maximum,"groups":groups}
        worst=max(worst,maximum)
        passive=all(float(r["minimum_hermitian_impedance"])>0 and float(r["maximum_raw_scattering_sv"])<1
                    for grids in seq.values() for _,r in grids)
        valid = worst<=.25 and passive
        qual[block]={"qualified":valid,"max_sigma":worst,"strictly_passive":passive,"comparisons":comparisons}
        if valid:
            spectra[block] = n
            measured=highest["waves"] + independent_noise(highest["waves"],9078+index*100+band)
            i,j=upper_indices(array,block)
            private.update({f"{block}_fine_waves":highest["waves"][:,i,j],f"{block}_observed":measured[:,i,j],
                            f"{block}_dz":highest["dz"],f"{block}_zb":highest["z"]})
            if block.startswith("T"):
                legal[block]=measured[:,i,j]
                i,j=upper_indices(array,block,arm="co_only")
                colocated[block]=measured[:,i,j]
                reference, _ = apply_load(highest["z"], np.zeros_like(highest["z"]), array, block)
                legal[f"{block}_standards"] = colocated[f"{block}_standards"] = reference
    all_pass = all(row["qualified"] for row in qual.values())
    if all_pass and args.seal:
        metadata = dict(observation_id=sample,sigma=SIGMA,gap=.025,loss=.25,reference=1.,
                        fixed_tuner=False,qualified=True,reference_n=np.array([spectra[key] for key in OBS_BLOCKS]))
        private.update({"truth_"+key:value for key,value in make_object(index,"blind").items()})
        for folder, records in (("legal", {**metadata,**legal}),("co_only",{**metadata,**colocated}),("sealed",private)):
            path=args.packets/folder
            path.mkdir(parents=True,exist_ok=True)
            target=path/f"{sample}.npz"
            if not target.exists():
                save_npz(target,records)
    return {"qualified":all_pass,"blocks":qual}


def run(args):
    report = {}
    for index in range(6):
        sample=f"pmwb3d_blind_{index:02d}"
        report[sample]=assess_case(args,sample,index)
    args.packets.mkdir(parents=True,exist_ok=True)
    temporary = args.packets / f"qualification.{os.getpid()}.partial.json"
    temporary.write_text(json.dumps(report,indent=2)+"\n")
    temporary.replace(args.packets / "qualification.json")
    for sample,record in report.items():
        print(sample,{block:round(row["max_sigma"],4) if "max_sigma" in row else row["why"]
                      for block,row in record["blocks"].items()},f"qualified={record['qualified']}",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path",type=Path,required=True)
    parser.add_argument("--packets",type=Path,required=True)
    parser.add_argument("--seal",action="store_true")
    run(parser.parse_args())
