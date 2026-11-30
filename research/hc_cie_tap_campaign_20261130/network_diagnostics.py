"""Paired diagnostics for physical correction and lossless network selection."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import mean,median

from campaign_inputs import AUSTRIA_IDS,FRESNEL_2005_IDS,R13_IDS,R14_IDS,SRAP_FULL,SRAP_HALF


def index(paths):
    out={}
    for path in paths:
        with path.open(newline="",encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key=(row["obs_key"],row["arm"])
                if key in out:
                    raise ValueError(f"Repeated scored observation and arm {key}")
                out[key]=row
    return out


def material_id(key):
    if key in AUSTRIA_IDS:
        return "Austria"
    if key in FRESNEL_2005_IDS:
        return key.split("_",1)[0]
    if key.startswith("fresnel_"):
        return re.sub(r"_\d+GHz__.*","",key)
    return key.split("__",1)[0]


def usable(row,name):
    try:
        value=float(row[name])
    except (KeyError,ValueError,TypeError):
        return None
    return value if abs(value)<float("inf") else None


def metric_stat(table,keys,network,backbone,delivered,short,raw,candidate,sign=1.):
    pairs=[]
    for key in keys:
        row=table.get((key,network))
        if row is None:
            continue
        long=table.get((key,backbone),{})
        x=[usable(row,k) for k in (short,raw,candidate,delivered)]
        actual=usable(long,delivered)
        if any(v is None for v in x):
            continue
        pairs.append(dict(obs_key=key,material=material_id(key),accepted=row["nn_accepted"]=="True",
                          short=x[0],raw=x[1],corrected=x[2],delivered=x[3],long=actual,
                          first_network=usable(row,"first_network_"+delivered),
                          middle_physics=usable(row,"middle_physics_"+delivered)))
    if not pairs:
        return None
    columns=("short","first_network","middle_physics","raw","corrected","delivered","long")
    contrasts=(("raw","short"),("corrected","raw"),("delivered","corrected"),
               ("delivered","short"),("delivered","long"),("corrected","short"),
               ("first_network","short"),("middle_physics","first_network"),
               ("raw","middle_physics"))
    effects={}
    for test,ref in contrasts:
        objects=defaultdict(list)
        for row in pairs:
            if row[test] is not None and row[ref] is not None:
                objects[row["material"]].append(sign*(row[ref]-row[test]))
        if objects:
            scores=[mean(vals) for vals in objects.values()]
            effects[f"{test}_via_{ref}"]={
                "mean_by_material":mean(scores),"median_by_material":median(scores),
                "materials":len(scores),"wins":sum(v>0 for v in scores),
                "ties":sum(v==0 for v in scores),"losses":sum(v<0 for v in scores)}
    accepted=[row for row in pairs if row["accepted"]]
    rejected=[row for row in pairs if not row["accepted"]]
    discarded=sum(sign*(r["short"]-r["corrected"])>0 for r in rejected)
    harmful=sum(sign*(r["short"]-r["corrected"])<0 for r in accepted)
    discrepancy=max(abs(r["delivered"]-r["corrected" if r["accepted"] else "short"]) for r in pairs)
    return dict(views=len(pairs),objects=len({r["material"] for r in pairs}),accepted=len(accepted),
                rejected_with_improvement=discarded,accepted_with_degradation=harmful,
                guarded_output_identity_error=discrepancy,
                medians={k:median(values) for k in columns if (values:=[p[k] for p in pairs if p[k] is not None])},
                paired_effects=effects,per_observation=pairs)


def diagnostics(table,backbone):
    keys=sorted({key for key,arm in table if arm=="avl_cie_net"})
    groups={
        "native_96":R13_IDS+R14_IDS+SRAP_FULL+SRAP_HALF,
        "r13_r14":R13_IDS+R14_IDS,
        "austria":AUSTRIA_IDS,
        "fresnel_2005":FRESNEL_2005_IDS,
        "fresnel_balanced":tuple(k for k in keys if k.startswith("fresnel_")),
        "pressure":tuple(k for k in keys if k.startswith("tap_pressure_")),
        "new_r13_r14_aperture":tuple(k for k in keys if "__paired_" in k),
        "noise":tuple(k for k in keys if "__noise" in k or "__tap_noise" in k),
        "all_srap":tuple(k for k in keys if k.startswith("s2d_")),
    }
    metrics=("rel_l2","int_l2","bg_l2","iou","held_source_res","held_source_reciprocal_res","held_receiver_res")
    out={}
    for label,obs in groups.items():
        actual={}
        for metric in metrics:
            terminal="candidate_" if metric.startswith("held_") else "terminal_"
            result=metric_stat(table,obs,"avl_cie_net",backbone,metric,"short_"+metric,
                               "raw_"+metric,terminal+metric,-1. if metric=="iou" else 1.)
            if result:
                actual[metric]=result
        if actual:
            out[label]=actual
    return {"backbone":backbone,"statistical_unit":"material or measured specimen",
            "effect_sign":"positive improves the metric","groups":out}


def long_guard_counterfactual(table,backbone,prediction_roots):
    """Reselect only between already-paid long physics and the corrected proposal."""
    result={}
    for key,arm in table:
        if arm!="avl_cie_net" or (key,backbone) not in table:
            continue
        network,long=table[key,arm],table[key,backbone]
        name=f"{key}__{arm}__{network['backend']}.json"
        path=next((root/name for root in prediction_roots if (root/name).is_file()),None)
        if path is None:
            continue
        receipt=json.loads(path.read_text(encoding="utf-8"))
        corrected=[row["phi"] for row in receipt["audits"]
                   if row.get("network_stage") in {"final_lossless","raw_network"} and row.get("qualified")]
        candidate=min(corrected) if corrected else None
        long_phi=float(long["phi"])
        use_network=candidate is not None and candidate<long_phi
        metrics={}
        for name in ("rel_l2","int_l2","bg_l2","iou","held_source_res",
                     "held_source_reciprocal_res","held_receiver_res"):
            long_metric=usable(long,name)
            qualifier="candidate_" if name.startswith("held_") else "terminal_"
            candidate_metric=usable(network,qualifier+name)
            selected=candidate_metric if use_network else long_metric
            if long_metric is not None and selected is not None:
                metrics[name]=dict(long=long_metric,candidate=candidate_metric,selected=selected)
        result[key]=dict(accepted=use_network,long_phi=long_phi,candidate_phi=candidate,metrics=metrics,
                         charged_wall_s=float(network["wall_s"])+float(long["wall_s"]),
                         charged_CPU_s=float(network["CPU_s"])+float(long["CPU_s"]),
                         charged_FFT_2D=int(network["FFT_2D"])+int(long["FFT_2D"]),
                         charged_LU=int(network["LU"])+int(long["LU"]))
    return {"scope":"retrospective original-physics selection among previously paid candidates",
            "counts_all_preparation_and_evaluation_for_both_methods":True,"observations":result}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores",type=Path,nargs="+",required=True)
    parser.add_argument("--backbone",default="avl_repaired")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--predictions",type=Path,action="append",default=[])
    args=parser.parse_args()
    source=index(args.scores)
    rows=diagnostics(source,args.backbone)
    if args.predictions:
        rows["long_guard_counterfactual"]=long_guard_counterfactual(source,args.backbone,args.predictions)
    args.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
