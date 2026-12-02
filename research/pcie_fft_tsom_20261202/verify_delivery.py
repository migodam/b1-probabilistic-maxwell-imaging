"""Check which promised prediction, scoring and verification slots actually exist."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from time import time

from pcie_data import list_cases


HERE=Path(__file__).resolve().parent
ARMS=("hard","p_hard","fft_hard","soft","p_soft","fft_soft","nie_native","som","dbim")
GATE=ARMS[:7]
AUX=ARMS[:6]
QUERIES=("austria","historical","p1","fresnel")


def read(path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def verify_rows(root, observations, arms):
    completed, errors, missing = [], [], []
    for obs in observations:
        for arm in arms:
            base=root/obs["case_id"]/arm
            if base.with_suffix(".json").is_file() and base.with_suffix(".npz").is_file():
                completed.append((obs["case_id"],arm))
            elif (root.parent/"failures"/obs["case_id"]/f"{arm}.json").is_file():
                errors.append((obs["case_id"],arm))
            else:
                missing.append((obs["case_id"],arm))
    return dict(expected=len(observations)*len(arms),prediction_receipts=len(completed),
                known_failures=errors, missing=missing)


def scoring_summary(phase, queue):
    root=HERE/"scoring"/phase/queue
    alternate=HERE/"scoring_reconciled"/phase/queue
    if queue=="historical" and (alternate/"summary.json").is_file():
        root=alternate
    d=read(root/"summary.json")
    rows=root/"selected_metrics.csv"
    if d and rows.is_file():
        with rows.open(encoding="utf-8", newline="") as stream:
            values=list(csv.DictReader(stream))
        d["verified_full_paid_rows"]=sum(r["criterion"]=="full_paid" and r["status"]=="verified" for r in values)
        d["full_paid_rows"]=sum(r["criterion"]=="full_paid" for r in values)
    return d


def main():
    fixed_root=HERE/"production_reconciled/fixed"
    fixed_root=fixed_root if fixed_root.is_dir() else HERE/"production/fixed"
    result=dict(timestamp_unix=time(), single={}, large={})
    for queue in QUERIES:
        observations=list_cases(queue)
        group=dict(observations=len(observations), independent_objects=len({r["object_id"] for r in observations}))
        for phase, location, arms in (("fixed", fixed_root, ARMS),("gate", HERE/"production/gate",GATE)):
            group[phase]=verify_rows(location,observations,arms) | {"score":scoring_summary(phase,queue)}
        result["single"][queue]=group
    coarse=list_cases("fresnel")
    result["fresnel_coarse"]={
        phase:verify_rows(HERE/"production_fresnel_coarse"/phase,coarse,AUX)
        | {"score":read(HERE/"scoring_fresnel_coarse"/phase/"fresnel/summary.json")}
        for phase in ("fixed","gate")}
    for view in ("6_96","6_128","8_128"):
        root=HERE/"large"/view
        scored=read(HERE/"score_large"/view/"SCORE_SUMMARY.json")
        n=len([p for p in root.glob("*/*/*/*.json") if not p.name.endswith(".error.json")])
        result["large"][view]=dict(expected=264,prediction_receipts=n,score=scored)
    result["evidence"]={name:(HERE/"verification"/f"{name}.json").is_file() for name in
                        ("current_math_fp64","refresh_bounds","large_basis_extension","dbim_box","portable_multiband")}
    result["spectral_receipts"]=len(list((HERE/"spectrum").glob("*.json")))
    result["fixed_material_receipts"]=len(list((HERE/"fixed_current").glob("*/*.json")))
    target=HERE/"DELIVERY_STATUS.json"
    part=target.with_suffix(".tmp")
    part.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    part.replace(target)
    for queue, row in result["single"].items():
        print(queue,[(p,row[p]["prediction_receipts"],row[p]["expected"]) for p in ("fixed","gate")])
    print("RTX",[(v,row["prediction_receipts"],row["expected"]) for v,row in result["large"].items()])


if __name__=="__main__":
    main()
