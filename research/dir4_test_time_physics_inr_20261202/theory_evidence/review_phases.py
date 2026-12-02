"""Re-select every reached stage and finalist in a sealed, wall-clock-bounded study."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def stage_counts(values):
    return dict(sorted(Counter(values).items()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--scores",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    seal=json.loads((args.run/"seal.json").read_text())
    by={}
    for p in seal["pairs"]:
        ident,method=p["id"],p["method"]
        r=json.loads((args.run/"lanes"/ident/(method+".json")).read_text())
        legal=[v for v in r["rows"] if v.get("qualified") and v["wall"]<=r["budget"]]
        if not legal:
            by[ident,method]=dict(lane=r["metadata"]["lane"],unit=r["metadata"]["unit"],qualified=0)
            continue
        win=min(legal,key=lambda v:v["loss"])
        active=[v for v in legal if v.get("stage") is not None and v.get("phase") is not None]
        by[ident,method]=dict(lane=r["metadata"]["lane"],unit=r["metadata"]["unit"],
                               budget=r["budget"],qualified=len(legal),audit=win["audit"],
                               paid=win["wall"],train=float(np.sqrt(2*win["loss"])),
                               max_reached_phase=max((v["stage"]+1 for v in active),default=None),
                               selected_phase=win["stage"]+1 if win.get("phase") is not None else None)
    merged=0
    if args.scores:
        with args.scores.open() as fr:
            for r in csv.DictReader(fr):
                rec=by.get((r["id"],r["method"]))
                if not rec or float(r["prefix"])!=rec.get("budget"):
                    continue
                if not np.isclose(float(r["train"]),rec["train"],rtol=1e-10,atol=1e-12):
                    raise ValueError("Offline scoreboard selected a different original-port candidate")
                for field in ("material","inside","background","joint"):
                    if r.get(field):
                        rec[field]=float(r[field])
                merged+=1
    phases=defaultdict(list)
    for (ident,method),rec in by.items():
        if rec.get("selected_phase") is not None:
            phases[rec["lane"],method].append(rec)
    summary=[dict(lane=lane,method=method,count=len(grp),
                  reached=stage_counts([r["max_reached_phase"] for r in grp]),
                  selected=stage_counts([r["selected_phase"] for r in grp]))
             for (lane,method),grp in sorted(phases.items())]
    pairs=[]
    for left,right in (("rff_matched","fourier_matched"),("rff","rff_fixed"),
                       ("rff","pixel_tv"),("rff","dbim_tv"),("rff","soft_cie"),
                       ("rff_q3","rff"),("rff_matched","rff_frozen")):
        for lane in ["base","austria"]:
            actual=[(by[ident,left],by[ident,right]) for ident,method in by if method==left
                    and by[ident,left]["lane"]==lane and (ident,right) in by]
            for field in ("train","material","inside","background","joint"):
                available=[(a[field],b[field]) for a,b in actual if field in a and field in b]
                if not available:
                    continue
                aa,bb=np.asarray(available).T
                diff=aa-bb
                pairs.append(dict(lane=lane,method=left,reference=right,metric=field,n=len(available),
                                  mean_left=float(aa.mean()),mean_right=float(bb.mean()),
                                  mean_delta=float(diff.mean()),wins=int((diff<0).sum()),
                                  ties=int((diff==0).sum()),losses=int((diff>0).sum())))
    phase_rows=[dict(id=ident,method=method,**r) for (ident,method),r in sorted(by.items())]
    result=dict(seal_size=len(seal["pairs"]),budgets=sorted({r["budget"] for r in by.values() if "budget" in r}),
                rows=phase_rows,
                max_reached_means_candidate_completed_original_physics_before_deadline=True,
                groups=summary,paired=pairs,score_rows_checked=merged)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
