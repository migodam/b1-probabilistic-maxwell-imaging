"""Route only new observations and methods; reuse exact archive/pair aliases."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys

from campaign_inputs import HERE,STAGE1_IDS,SUPPLEMENT_IDS
from eval_all_benchmarks import dump


CLASSICAL=("bp","nie","hard_cie","soft_cie")
LEARNED=("bp_unet","soft_postunet","avl_cie_net")


def plan(bundle,archive=None,*,method="avl_repaired",all_gpu=False,weights=False):
    raw=json.loads((bundle/"manifest.json").read_text(encoding="utf-8"))
    if set(raw["ids"]) != set(SUPPLEMENT_IDS):
        raise ValueError("The supplement bundle is incomplete")
    if archive is None:
        matching = {k for k in raw["ids"] if k.startswith("s2d_") or
                    (k.startswith("austria_") and "__noise" in k)}
    else:
        with archive.open(newline="",encoding="utf-8") as f:
            matching={r["obs_key"] for r in csv.DictReader(f) if r["arm"]=="soft_cie"}
    net=list(LEARNED) if weights else []
    fresh_matched=list(CLASSICAL if all_gpu else ("soft_cie",))+[method]+net
    fresh_new=list(CLASSICAL)+[method]+net
    fresh_stage1=list(CLASSICAL[:3] if all_gpu else ())+net
    aliases,match,new,existing={},{},{},{}
    for key in raw["ids"]:
        if key in STAGE1_IDS:
            if fresh_stage1:
                existing[key]=fresh_stage1
            continue
        record=raw["observations"][key]
        stored=record.get("stored_as",key)
        if stored!=key:
            aliases[key]=stored
        elif key in matching:
            match[key]=fresh_matched
        else:
            new[key]=fresh_new
    return {"aliases":aliases,"with_archive":match,"new_inputs":new,
            "stage1_existing":existing,
            "runs":sum(len(v) for group in (match,new,existing) for v in group.values())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--no-run",action="store_true")
    parser.add_argument("--method",choices=("avl_repaired","avl_repaired_warm"),required=True)
    parser.add_argument("--all-gpu",action="store_true")
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--group",choices=("stage1_existing","with_archive","new_inputs"),action="append")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--gamma",type=float,default=10.)
    args=parser.parse_args()
    if args.workers<1:
        parser.error("workers must be positive")
    schedule=plan(args.bundle,args.archive,method=args.method,all_gpu=args.all_gpu,weights=bool(args.weights))
    dump(args.out/"supplement_plan.json",schedule)
    groups=args.group or ("stage1_existing","with_archive","new_inputs")
    print({key:len(schedule[key]) for key in ("aliases",*groups)},flush=True)
    print(f"{sum(len(arms) for group in groups for arms in schedule[group].values())} "
          "canonical observation/method jobs in this dispatch.",flush=True)
    if args.no_run:
        return 0
    exit_codes=[]
    for group in groups:
        if not schedule[group]:
            continue
        arms=next(iter(schedule[group].values()))
        obs=tuple(schedule[group])
        workers=min(len(obs),args.workers)
        commands=[]
        for shard in range(workers):
            command=[
                sys.executable,"-B",str(HERE/"eval_all_benchmarks.py"),"solve",
                "--ids",",".join(obs[shard::workers]),"--arms",",".join(arms),
                "--bundle",str(args.bundle),"--out",str(args.out),"--gamma",str(args.gamma),
                "--backend","cuda_graph","--dispatch-tag",f"{group}_{shard}",
                "--dispatch-workers",str(workers),
            ]
            if args.weights is not None:
                command.extend(("--weights",str(args.weights)))
            commands.append(command)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            exit_codes.extend(result.returncode for result in pool.map(subprocess.run,commands))
    return max(exit_codes,default=0)

if __name__=="__main__":
    raise SystemExit(main())
