"""Verify the portable Fresnel reconstruction against all exact legacy views."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from part1_io import HERE, read_json, write_json
from campaign_inputs import load_case, load_heldout, FRESNEL_2005_IDS
from fresnel_restore.bundle import restore
from fresnel_restore.offline import load_measured
from score_part1 import verify_seals


def compare(new, old):
    fields=("B","S","Y","centers","_kernel0")
    test={}
    for name in fields:
        a,b=getattr(new,name),getattr(old,name)
        scale=np.linalg.norm(b)
        gap=float(np.linalg.norm(a-b)/(scale if scale else 1.))
        if not np.isfinite(gap) or gap>2e-11:
            raise ValueError(f"Restored Fresnel {old.id} differs from original {name}: {gap}")
        test[name]=dict(relative_gap=gap,bitwise=bool(np.array_equal(a,b)))
    for name in ("mask","source_ids","receiver_ids"):
        if not np.array_equal(getattr(new,name),getattr(old,name)):
            raise ValueError(f"Restored Fresnel {old.id} changed physical {name}")
    if new.shape!=old.shape or abs(new.k0-old.k0)>1e-13 or abs(new.dx-old.dx)>1e-15:
        raise ValueError(f"Restored Fresnel geometry differs in {old.id}")
    return test


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_2001",type=Path)
    p.add_argument("raw_2005",type=Path)
    p.add_argument("--work",type=Path,default=HERE/"dispatch/fresnel_restore_verification")
    args=p.parse_args()
    start,cpu=perf_counter(),process_time()
    roster=[r for r in read_json(HERE/"ROSTER.json")["observations"] if r["group"]!="development"]
    verify_seals(HERE/"production",roster)
    target=args.work/"online"
    vault=args.work/"offline"
    restore(args.raw_2001,args.raw_2005,target,vault)
    comparisons=[]
    for obs in (r for r in roster if r["group"]=="fresnel"):
        key=obs["id"]
        current=load_case(key,bundle=HERE/"inputs/archive")
        restored,splits=load_measured(vault,key,("source",) if key in FRESNEL_2005_IDS else ("source","receiver"))
        comparisons.append(dict(observation_id=key,split="train",arrays=compare(restored,current)))
        for split,case in splits.items():
            previous=load_heldout(key,split)
            comparisons.append(dict(observation_id=key,split=split,arrays=compare(case,previous)))
    maxgap=max(v["relative_gap"] for row in comparisons for v in row["arrays"].values())
    nonbit=sum(not v["bitwise"] for row in comparisons for v in row["arrays"].values())
    result=dict(train=22,held=len(comparisons)-22,array_max_relative_gap=maxgap,
                arrays_non_bitwise=nonbit,all_masks_and_ports_exact=True,rows=comparisons,
                wall_s=perf_counter()-start,cpu_s=process_time()-cpu)
    write_json(HERE/"results/FRESNEL_RESTORE_AUDIT.json",result)
    print(f"Restored {result['train']} training, {result['held']} held cases; max relative array gap {maxgap:.3e}")


if __name__=="__main__":
    main()
