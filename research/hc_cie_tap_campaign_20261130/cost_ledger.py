"""Paid online compute and separately charged dataset generation."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path


def total(d):
    fields=("CPU_s","wall_s","device_interval_s","FFT_2D","LU",
            "fp64_audit_retries","failed_audits","n_jobs","updates",
            "gpu_peak_bytes","selection_before_terminal","terminal_audit_not_qualified")
    groups=defaultdict(Counter)
    raw_counts=defaultdict(Counter)
    for path in d.glob("*.json"):
        data=json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data,dict) or "arm" not in data or "obs_key" not in data:
            continue
        counters=data.get("counts",{})
        q=groups[data["arm"]]
        raw_counts[data["arm"]].update(counters)
        q["n_jobs"]+=1
        q["gpu_peak_bytes"]=max(q["gpu_peak_bytes"],data.get("gpu_peak_bytes") or 0)
        for field in ("CPU_s","wall_s","device_interval_s","FFT_2D","LU","updates"):
            q[field]+=data.get(field) or 0
        q["startup_s"]+=data.get("cuda_context_s_if_first") or 0
        q["fp64_audit_retries"]+=counters.get("fp64_audit_retries",0)
        audits=data.get("audits",[])
        q["failed_audits"]+=sum(not x.get("qualified") for x in audits)
        q["terminal_audit_not_qualified"]+=bool(audits and not audits[-1].get("qualified"))
        q["selection_before_terminal"]+=data.get("best_step",data["updates"])<data["updates"]
    failures,recovered=[],[]
    for p in (d/"failures").glob("*.json"):
        job=json.loads(p.read_text(encoding="utf-8-sig"))
        target=recovered if (d/p.name).exists() else failures
        target.append({k:job.get(k) for k in ("obs_key","arm","wall_s","CPU_s","error")})
    totals={key:sum(values[key] for values in groups.values()) for key in fields if key!="gpu_peak_bytes"}
    totals["gpu_peak_bytes"]=max((values["gpu_peak_bytes"] for values in groups.values()),default=0)
    return dict(by_method=groups,totals=totals,operator_counts_by_method=raw_counts,
                unfinished_failures=failures,recovered_failure_costs=recovered)


def generation(directory):
    unique={}
    projection={}
    for path in (directory/"forward").glob("*.json"):
        row=json.loads(path.read_text(encoding="utf-8-sig"))
        owner=row.get("shared_state_owner",path.stem)
        unique.setdefault(owner,row)
        if "projection_wall_s" in row:
            projection.setdefault(path.stem.rsplit("_",1)[0],row)
    counts=Counter()
    for item in unique.values():
        counts.update(item["counts"])
    failed=[]
    source=directory/"manifest.json"
    if source.is_file():
        failed=json.loads(source.read_text())["generation_failures"]
    unresolved={item["keys"][0] for item in failed}
    recovered=[]
    for receipt in (directory/"failed_forward").glob("*.json"):
        if receipt.stem not in unresolved:
            recovered.append(json.loads(receipt.read_text(encoding="utf-8-sig")))
    return dict(forward_jobs=len(unique),forward_wall_s=sum(x["wall_s"] for x in unique.values()),
                forward_CPU_s=sum(x["cpu_s"] for x in unique.values()),
                projection_wall_s=sum(x["projection_wall_s"] for x in projection.values()),
                projection_CPU_s=sum(x["projection_cpu_s"] for x in projection.values()),
                counts=counts,failed_forward_jobs=failed,recovered_forward_attempts=recovered)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",action="append",type=Path,default=[])
    p.add_argument("--generation",action="append",type=Path,default=[])
    p.add_argument("--weights",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report={
        "online_boundary":"observation read, host/device copies, precompute, optimization, original train-port audits, readback",
        "online_runs":{d.name:total(d) for d in a.runs},
        "offline_generation":{d.name:generation(d) for d in a.generation},
        "elapsed_wall_summary":"sum of per-run clock intervals; whole batch durations are in dispatch logs",
        "training":json.loads(a.weights.read_text()) if a.weights else None,
    }
    a.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
