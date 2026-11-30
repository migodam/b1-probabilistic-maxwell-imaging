"""Score sealed D1 predictions with the prior campaign's offline interfaces."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter,process_time
import traceback

from run_d1 import ROOT,STAGE,ARMS
from inventory import cohorts,csv_write,inp,load_archive,material,old_prediction,read,write
import numpy as np

from cpu_reference import score_material
from eval_all_benchmarks import score_measured

METRICS=("rel_l2","int_l2","bg_l2","iou","train_res","held_source_primary","held_receiver_res")
NEW_METHODS=tuple(ARMS)
OLD_METHOD="old_router"


def prediction_file(directory,key,arm):
    return directory/f"{key}__{arm}.npz"


def status(directory,canonical):
    receipt=read(directory/"RUN_RECEIPT.json")
    if receipt["observations"]!=len(canonical) or receipt["worker_count"]!=1:
        raise RuntimeError("wrong frozen GPU job set")
    failures=defaultdict(list)
    for file in sorted((directory/"failures").glob("*.json")):
        d=read(file)
        failures[d["obs_key"],d["arm"]].append(d)
    for key,arm in product(canonical,tuple(ARMS)):
        p=prediction_file(directory,key,arm)
        if not (p.is_file() and p.with_suffix(".json").is_file()) and (key,arm) not in failures:
            raise RuntimeError(f"prediction has no terminal outcome for {key}/{arm}")
    return failures


def extract(path):
    with np.load(path,allow_pickle=False) as a:
        seed=np.asarray(a["material"],dtype=float).reshape(-1)
        terminal=np.asarray(a["material_final"],dtype=float).reshape(-1)
    return seed,terminal


def _float(s):
    if s is None or s=="":
        return None
    val=float(s)
    return val if np.isfinite(val) else None


def score_new(item):
    key,arm,path,out,measured,host=item
    w,c=perf_counter(),process_time()
    receipt=read(path.with_suffix(".json"))
    if receipt["status"]!="SEALED" or receipt["obs_key"]!=key or receipt["arm"]!=arm:
        raise RuntimeError(f"mispaired prediction {path}")
    if receipt["updates"]!=300 or receipt["steps"]!=100 or receipt["stride"]!=50:
        raise RuntimeError(f"wrong solve schedule {path}")
    if receipt["device"]!="cuda" or receipt["requested_device"]!="cuda":
        raise RuntimeError(f"wrong hardware contract {path}")
    seed,terminal=extract(path)
    extra={}
    if measured:
        proof=out/"heldout_predictions"/path.name
        metrics=score_measured(key,seed,proof)
        terminal_metrics=metrics if np.array_equal(seed,terminal) else score_measured(key,terminal)
        metrics["held_source_primary"]=metrics.get("held_source_reciprocal_res",metrics["held_source_res"])
        terminal_metrics["held_source_primary"]=terminal_metrics.get(
            "held_source_reciprocal_res",terminal_metrics["held_source_res"])
    else:
        truth=inp.load_truth(key)
        metrics=score_material(seed,truth,host)
        terminal_metrics=score_material(terminal,truth,host)
        extra=dict(peak=float(seed.max()),dynamic_range=float(seed.max()-seed.min()))
    physical={k:receipt[k] for k in ("wall_s","CPU_s","input_wall_s","device_interval_s",
       "e2e_wall_s","gpu_peak_bytes","updates","best_step","train_res","phi","dtype",
       "nominal_optical_depth","applied_optical_depth")}
    physical.update({k:receipt["dose"][k] for k in ("visibility","born_field_power_ratio",
                                                       "k0L","sigma_work","minor_singular")})
    good=[a for a in receipt["audits"] if a["qualified"]]
    last=receipt["audits"][-1]
    counts=receipt["counts"]
    physical.update(qualified_audits=len(good),failed_audits=len(receipt["audits"])-len(good),
                    final_audit_qualified=last["qualified"],initial_phi=good[0]["phi"],
                    maximum_state_residual=max(a["state_residual"] for a in good),
                    attempted_audits=len(receipt["audits"]),no_progress=receipt["best_step"]==0,
                    projection_setup_wall_s=sum(stage["setup_wall_s"] for stage in receipt["stages"]),
                    receiver_fp64_svd=counts.get("DR_receiver_fp64_SVD",0),
                    LU=counts.get("LU",0),
                    forward_rhs=counts.get("physical_forward_RHS",0),
                    stop_reason="300_update_cap")
    return dict(arm=arm,canonical_id=key,observation_id=key,object_id=material(key),status="SCORED",
                source="new_single_worker_CUDA",alias=False,measured=measured,
                host=host,**physical,**metrics,**extra,
                **{f"terminal_{k}":v for k,v in terminal_metrics.items()},
                scoring_CPU_s=process_time()-c,scoring_wall_s=perf_counter()-w)


def score_job(item):
    wall,cpu=perf_counter(),process_time()
    try:
        return score_new(item)
    except Exception:
        key,arm,_,out,measured,host=item
        folder=out/"scoring_failures"
        folder.mkdir(exist_ok=True)
        failure=folder/f"{key}__{arm}.json"
        write(failure,dict(error=traceback.format_exc()))
        return dict(arm=arm,canonical_id=key,observation_id=key,object_id=material(key),
                    status="SCORING_FAILED",source="new_single_worker_CUDA",alias=False,
                    measured=measured,host=host,error_path=str(failure),
                    scoring_wall_s=perf_counter()-wall,scoring_CPU_s=process_time()-cpu)


def archived_row(key,canon,origin):
    fields=tuple(k for k in METRICS+("held_source_reciprocal_res","held_source_res","heldout_res",
        "phi","wall_s","CPU_s","input_wall_s","device_interval_s","updates","best_step",
        "qualified_audits","failed_audits","initial_optical_depth","k0L","gpu_peak_bytes",
        "terminal_rel_l2","terminal_iou","terminal_int_l2","terminal_bg_l2","LU") if k!="held_source_primary")
    vals={k:_float(origin.get(k)) for k in fields}
    pri=next((vals[k] for k in ("held_source_reciprocal_res","held_source_res","heldout_res")
              if vals[k] is not None),None)
    return dict(arm=OLD_METHOD,canonical_id=canon,observation_id=key,object_id=material(key),status="SCORED",
                source="old_exact_archive:"+origin["scored_file"],alias=key!=canon,
                measured=origin["measured"]=="True",host=_float(origin.get("host")),
                dtype=origin["actual_dtype"],branch=origin["physics_branch"],
                hard_visibility=origin.get("visibility_retained")=="True",
                archive_dispatch_workers=int(origin.get("dispatcher_workers") or 1),
                final_audit_qualified=origin.get("terminal_audit_qualified")=="True",
                held_source_primary=pri,no_progress=vals["best_step"]==0,
                stop_reason="archived_schedule_cap",**vals)


def bootstrap(differences):
    n=len(differences)
    if n<2:
        return None
    rng=np.random.default_rng(2026113001)
    replicate=np.mean(differences[rng.integers(n,size=(10000,n))],axis=1)
    return np.quantile(replicate,[.025,.975]).tolist()


def compare(group,lookup,arm,control,key):
    left,right={},{}
    included=[]
    for obs in group:
        a=lookup.get((obs,arm),{}).get(key)
        b=lookup.get((obs,control),{}).get(key)
        if a is None or b is None:
            continue
        o=material(obs)
        included.append(obs)
        left.setdefault(o,[]).append(a)
        right.setdefault(o,[]).append(b)
    units={o:float(np.mean(left[o])-np.mean(right[o])) for o in left}
    differences=np.asarray(tuple(units.values()))
    if not len(differences):
        return None
    sign=1 if key=="iou" else -1
    return dict(observations=len(included),objects=len(left),delta_mean=float(differences.mean()),
                delta_median=float(np.median(differences)),delta_boot95=bootstrap(differences),
                wins=int(np.count_nonzero(sign*differences>1e-12)),
                losses=int(np.count_nonzero(sign*differences<-1e-12)),
                ties=int(np.count_nonzero(abs(differences)<=1e-12)),
                candidate_median=float(np.median([x for a in left.values() for x in a])),
                control_median=float(np.median([x for a in right.values() for x in a])),
                paired_object_deltas=units)


def summarize(all_rows, matrix, fleet):
    lookup={(r["observation_id"],r["arm"]):r for r in all_rows if r["status"]=="SCORED"}
    comparisons={}
    for arm,control in (("continuous",OLD_METHOD),("continuous","zero"),("zero",OLD_METHOD)):
        tab=comparisons[f"{arm}_vs_{control}"]={}
        for group,ids in matrix.items():
            tab[group]={k:t for k in METRICS if
                        (t:=compare(ids,lookup,arm,control,k)) is not None}
    quality={}
    for label in ("native96","matched_full_half","native_R13","native_R14","Austria6"):
        quality[label]={}
        for arm in (OLD_METHOD,*ARMS):
            by_obj=defaultdict(list)
            for obs in matrix[label]:
                row=lookup.get((obs,arm))
                if row and row["rel_l2"] is not None:
                    by_obj[material(obs)].append([row["rel_l2"],row["iou"]])
            mean=[np.mean(v,axis=0) for v in by_obj.values()]
            quality[label][arm]=dict(objects=len(mean),
                high_quality=int(sum(err<=.5 and iou>=.7 for err,iou in mean)),
                runaway=int(sum(err>1.5 for err,iou in mean)))
    costs={}
    for arm in (OLD_METHOD,*ARMS):
        rows=[r for r in all_rows if r["status"]=="SCORED" and r["arm"]==arm and not r["alias"]]
        costs[arm]={k:float(sum(q[k] for q in rows if q.get(k) is not None)) for k in
                    ("wall_s","CPU_s","device_interval_s","updates","qualified_audits","failed_audits")}
        costs[arm].update(count=len(rows),no_progress=sum(r["no_progress"] for r in rows),
                          wall_median_s=float(np.median([r["wall_s"] for r in rows])) if rows else None,
                          projection_setup_wall_s=sum(r.get("projection_setup_wall_s",0.) for r in rows),
                          receiver_fp64_svd=sum(r.get("receiver_fp64_svd",0) for r in rows))
    return dict(coverage=fleet,pairs=comparisons,quality=quality,cost=costs)


def attempts(predictions):
    out={"official_dispatch":read(predictions/"RUN_RECEIPT.json")}
    for tag in ("preclip_attempt01","gram_attempt02"):
        folder=predictions.parent/f"predictions_{tag}"
        receipts=[]
        if folder.is_dir():
            for row in folder.glob("*.json"):
                d=read(row)
                if d.get("status")=="SEALED":
                    receipts.append(d)
        out[tag]=dict(receipts=len(receipts),completed_arm_wall_s=sum(r["wall_s"] for r in receipts),
                      completed_arm_CPU_s=sum(r["CPU_s"] for r in receipts),
                      stopped_inflight_arm_cost=None)
    out["official_cuda_qualification_wall_s"]=sum(r["wall_s"] for r in
        read(ROOT/"qualification/PROXIMAL_CUDA.json"))
    out["official_cpu_qualification_wall_s"]=sum(r["wall_s"] for r in
        read(ROOT/"qualification/PROXIMAL_CPU.json"))
    return out


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--predictions",type=Path,default=ROOT/"predictions_cuda")
    p.add_argument("--out",type=Path,default=ROOT/"results")
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    manifest,archive=load_archive()
    ids=manifest["ids"]
    entries=manifest["observations"]
    canonical=tuple(k for k in ids if entries[k].get("stored_as",k)==k)
    failed=status(args.predictions,canonical)
    args.out.mkdir(parents=True,exist_ok=True)
    # No offline evaluator has been called before validating all sealed outcomes.
    reference=list(archived_row(k,entries[k].get("stored_as",k),archive[k]) for k in ids)
    jobs=[]
    for k,arm in product(canonical,tuple(ARMS)):
        path=prediction_file(args.predictions,k,arm)
        if path.is_file() and path.with_suffix(".json").is_file():
            jobs.append((k,arm,path,args.out,entries[k]["measured"],_float(archive[k].get("host"))
                         or (.1 if k.startswith(("r13_","r14_")) else 0.)))
    w,c=perf_counter(),process_time()
    pool=ProcessPoolExecutor(max_workers=args.workers)
    try:
        computed=list(pool.map(score_job,jobs))
    finally:
        pool.shutdown()
    scored={(r["canonical_id"],r["arm"]):r for r in computed}
    for k in ids:
        can=entries[k].get("stored_as",k)
        if can!=k:
            for arm in ARMS:
                if (can,arm) in scored:
                    computed.append(scored[can,arm] | dict(observation_id=k,alias=True))
    rows=reference+computed
    for k,arm in product(ids,tuple(ARMS)):
        can=entries[k].get("stored_as",k)
        if (can,arm) not in scored:
            rows.append(dict(observation_id=k,canonical_id=can,arm=arm,
                             object_id=material(k),alias=can!=k,status="FAILED",
                             source="new_single_worker_CUDA",failure_attempts=len(failed[can,arm])))
    assert len(rows)==3*len(ids)
    csv_write(args.out/"SCORES.csv",rows)
    summary=summarize(rows,cohorts(),dict(observation_ids=len(ids),physical_observations=len(canonical),
                             new_predictions=len(scored),failed_predictions=len(canonical)*2-len(scored),
                             history_predictions=len(canonical),
                             failed_scoring=sum(r["status"]=="SCORING_FAILED" for r in scored.values()),
                             scoring_wall_s=perf_counter()-w,
                             parent_CPU_s=process_time()-c,
                             total_score_CPU_s=sum(x["scoring_CPU_s"] for x in scored.values())))
    write(args.out/"PAIRED.json",summary)
    write(args.out/"EXECUTION_LEDGER.json",attempts(args.predictions))
    unit_rows=[dict(contrast=contrast,group=group,metric=metric,object_id=key,delta=change)
               for contrast,groups in summary["pairs"].items()
               for group,metrics in groups.items()
               for metric,stat in metrics.items()
               for key,change in stat["paired_object_deltas"].items()]
    csv_write(args.out/"PAIRED_OBJECTS.csv",unit_rows)
    print(summary["coverage"],flush=True)


if __name__=="__main__":
    main()
