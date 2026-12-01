"""Check exact archived measurements and verify ground-truth provenance after sealing."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from part1_io import HERE, PARENT, read_json, save_npz, write_json
from campaign_inputs import load_case, load_truth
from score_part1 import as_reference_grid, verify_seals


def input_contract(roster):
    archived = [r for r in roster if r["bundle"]=="archive"]
    regridded = []
    changes = []
    for row in archived:
        key=row["id"]
        previous=load_case(key,bundle=PARENT/"supplement_online")
        current=load_case(key,bundle=HERE/"inputs/archive")
        same = all(np.array_equal(getattr(previous,name),getattr(current,name))
                   for name in ("Y","mask","source_ids","receiver_ids"))
        assert same and previous.delta == current.delta
        if current.shape != previous.shape:
            assert row["block"] in ("r13","r14") and current.shape==(16,16) and previous.shape==(24,24)
            assert current.metadata["forward_side"]==24 and current.metadata["cross_grid"]
            assert abs(current.roi_L-previous.roi_L)<1e-14 and current.k0==previous.k0
            regridded.append(key)
            changes.extend(current.metadata["native_matrix_relative_replay_error"])
        else:
            assert all(np.array_equal(getattr(previous,name),getattr(current,name))
                       for name in ("B","S","m_init","centers","_kernel0"))
    if len(regridded)!=56:
        raise ValueError("Unexpected number of historical observations originally matched-discretization")
    return dict(archived_inputs=len(archived), exactly_preserved_Y_mask_and_port_ids=len(archived),
                historical_inverse_grid_rebuilt=len(regridded), regridded_ids=regridded,
                archived_native_rebuild_max_rel=max(changes), holdouts_opened=False)


def offline_contract(roster, out):
    fresh = {r["object_id"] for r in roster if r["group"]=="primary"}
    dev = {r["object_id"] for r in roster if r["group"]=="development"}
    old = {r["object_id"]:r["id"] for r in roster if r["group"] in ("austria","history")}
    assert not fresh&dev and len(fresh)==20 and len(dev)==7 and len(old)==97
    material = {}
    truth_npz={}
    stored={}
    for obj,key in old.items():
        ground=load_truth(key)
        host=.1 if obj.startswith(("r13","r14")) else 0
        m=as_reference_grid(ground,48)
        material[obj]=m>(.1*m.max() if not host else .6)
    for row in roster:
        if row["group"] in ("history","austria"):
            truth_npz[row["id"]]=load_truth(row["id"])
    save_npz(out/"archive_truth.npz",**truth_npz)
    for group,ids in (("primary",fresh),("development",dev)):
        for key in sorted(ids):
            file=HERE/"sealed"/group/(key+".npz")
            stored[key]=data=read_json(file.with_suffix(".json"))
            with np.load(file,allow_pickle=False) as payload:
                m=as_reference_grid(payload["material_coarse"],48)
            material[key]=m>.1*m.max()
    max_iou, pair = -1, None
    duplicates=[]
    for obj in sorted(fresh):
        for another in sorted(material):
            if (another in fresh and obj>=another):
                continue
            x,y=material[obj],material[another]
            ratio=float((x&y).sum()/(x|y).sum())
            if ratio>max_iou:
                max_iou, pair=ratio,(obj,another)
            if ratio==1.:
                duplicates.append((obj,another))
    assert not duplicates
    new=[stored[key] for key in sorted(fresh)]
    fine = [row["fine_solve"]["solves"][-1]["max_original_state_relres"] for row in new]
    assert max(fine)<=1e-8
    assert all(3.<=row["actual_peak_fine"]<=6.5 for row in new)
    d=[row["fine_support_diameter_in_wavelengths"]/row["design"]["electrical"] for row in new]
    return dict(fresh_count=len(fresh), dev_count=len(dev), historical_objects_with_Austria=len(old),
                exactly_duplicated_48grid_supports=duplicates, maximum_unaligned_support_IoU=max_iou,
                maximum_IoU_pair=pair, true_target_diameter_over_window=[min(d),max(d)],
                minimum_actual_peak_chi=min(row["actual_peak_fine"] for row in new),
                maximum_actual_peak_chi=max(row["actual_peak_fine"] for row in new),
                fine_original_state_max=max(fine),
                fine_solver_methods=Counter(row["fine_solve"]["solves"][-1]["method"] for row in new),
                induced_current_departure_born=[row["relative_induced_current_departure_born"] for row in new],
                measured_field_departure_born=[row["relative_field_departure_born"] for row in new])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-only", action="store_true")
    args=p.parse_args()
    roster=read_json(HERE/"ROSTER.json")["observations"]
    result=input_contract(roster)
    out=HERE/"results"
    if not args.archive_only:
        verify_seals(HERE/"production",[r for r in roster if r["group"]!="development"])
        result["offline"]=offline_contract(roster,HERE/"sealed")
    write_json(out/("ARCHIVE_INPUT_AUDIT.json" if args.archive_only else "DATA_AUDIT.json"),result)
    print(f"{result['archived_inputs']} archived measurements retain exact Y, mask and port IDs")


if __name__=="__main__":
    main()
