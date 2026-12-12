"""Offline clock and trajectory comparison after the three independent seals exist."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from qualify import PLAN,strict,np,packet,read
LABEL = {"target-01": "TwoCubes", "target-03": "CubeSpheres"}
ARMS = tuple(strict.ARMS)
REPS = ("first", "repeat")
REFS = ("C", "N", "D")
LIMIT = 198.
TOL = 1.e-11


def export(path, rows):
    assert rows
    cols = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def csvrows(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(x,y):
    assert abs(x-y)<TOL,(x,y)


def same(a,b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes()==b.tobytes()


def score_tp(file, keys, obs):
    q = packet(file)
    assert np.array_equal(q["keys"],keys)
    z = q["waveform"]
    assert np.iscomplexobj(z) and z.shape == obs.shape == (6561,)
    assert np.isfinite(z).all()
    return np.linalg.norm(z-obs)/np.linalg.norm(obs)


def read_table(path):
    return {(q["target"],q["selection"],q["arm"]):q for q in csvrows(path)}


def status(rows, field):
    score={a:q[field] if q else None for a,q in rows.items()}
    if any(v is None for v in score.values()):
        return dict(complete=False,C_minus_B_pp=None,N_minus_B_pp=None,D_minus_B_pp=None,B_beats_all=None,ranking=None)
    c,n,d=(100*(score[a]-score["B"]) for a in REFS)
    rank=" < ".join(" = ".join(a for a in ARMS if score[a]==s) for s in sorted(set(score.values())))
    return dict(complete=True,C_minus_B_pp=c,N_minus_B_pp=n,D_minus_B_pp=d,B_beats_all=c>0 and n>0 and d>0,ranking=rank)


def pair_row(rep,label,rows,**tag):
    summary=dict(instance=rep,target=label,**tag)
    for a in ARMS:
        row=rows[a] or {}
        for field in ("step","fine_updates","accepted_s","source","primary_s","diagnostic_readout_s",
                      "own_tp","same_state_reference_tp","diagnostic_tp"):
            summary[a+"_"+field]=row.get(field)
    summary.update({"own_"+key:value for key,value in status(rows,"own_tp").items()})
    summary.update(status(rows,"diagnostic_tp"))
    return summary


def at(arms,t):
    return {a:next((v for v in reversed(arms[a]) if v["accepted_s"]<=t),None) for a in ARMS}


def clock_rows(rep,label,arms,snapshots,intervals,totals):
    for s in PLAN["clocks_s"]:
        rows=at(arms,s)
        q=pair_row(rep,label,rows,cutoff_s=s)
        for a,row in rows.items():
            before=bool(row and row["primary_s"] is not None and row["primary_s"]<=s)
            q[a+"_primary_on_disk"]=before
            q[a+"_tp_on_disk"]=row["own_tp"] if before else None
        q["all_primary_on_disk"]=all(q[a+"_primary_on_disk"] for a in ARMS)
        snapshots.append(q)
    cuts=sorted({0.,LIMIT}|{r["accepted_s"] for a in ARMS for r in arms[a]})
    pieces=[]
    for left,right in zip(cuts,cuts[1:]):
        rows=at(arms,left)
        q=pair_row(rep,label,rows,start_s=left,end_s=right,duration_s=right-left)
        intervals.append(q)
        pieces.append(q)
    close(sum(z["duration_s"] for z in pieces),LIMIT)
    for prefix,scope in [("own_","own_wave_only"),("","include_identical_state_readout")]:
        used=[z for z in pieces if z[prefix+"complete"]]
        cover=sum(z["duration_s"] for z in used)
        shared=sum(z["duration_s"] for z in used if z[prefix+"B_beats_all"])
        row=dict(instance=rep,target=label,scope=scope,available_s=cover,
                 unavailable_s=LIMIT-cover,B_beats_all_s=shared,
                 B_beats_all_fraction=shared/cover if cover else None)
        for ref in REFS:
            d=prefix+ref+"_minus_B_pp"
            row["B_beats_"+ref+"_s"]=sum(z["duration_s"] for z in used if z[d]>0)
            row["B_ties_"+ref+"_s"]=sum(z["duration_s"] for z in used if z[d]==0)
            row["B_loses_"+ref+"_s"]=sum(z["duration_s"] for z in used if z[d]<0)
            close(sum(row[f"B_{q}_{ref}_s"] for q in ("beats","ties","loses")),cover)
        totals.append(row)


def chart_target(label,trajectory,gates,step_rows,main_rows,changes):
    joint=min(len(points) for arms in trajectory.values() for points in arms.values())
    for rep,arms in trajectory.items():
        common=min(len(points) for points in arms.values())
        for i in range(common):
            rows={a:q[i] for a,q in arms.items()}
            assert all(q["step"]==i+1 for q in rows.values())
            step_rows.append(pair_row(rep,label,rows,step=i+1,common_within=i+1==common,
                                      common_across=i+1==joint))
        main={a:q[-1] for a,q in arms.items()}
        end=pair_row(rep,label,main,all_eligible=all(q["own_primary_eligible"] for q in main.values()))
        assert end["own_complete"] and end["complete"]
        g=gates[rep][label]
        assert end["all_eligible"]==(g["all_eligible"]=="True")
        for a,q in main.items():
            close(q["own_tp"],float(g[a]))
        for ref in REFS:
            k=ref+"_minus_B_pp"
            close(end[k],float(g[k]))
        end.update(historical_T4=float(g["T4"]),T4_minus_B_pp=float(g["T4_minus_B_pp"]),
                   passes_CND=g["passes_C_N_D"]=="True",passes_CNDT4=g["passes_all"]=="True")
        main_rows.append(end)
        for choice,step in [("within",common),("across",joint)]:
            for ref in REFS:
                r1=arms[ref][step-1]
                b1=arms["B"][step-1]
                yes=r1["diagnostic_tp"] is not None and b1["diagnostic_tp"] is not None
                last=end[ref+"_minus_B_pp"]
                matched=100*(r1["diagnostic_tp"]-b1["diagnostic_tp"]) if yes else None
                change_ref=100*(main[ref]["own_tp"]-r1["diagnostic_tp"]) if yes else None
                change_B=100*(main["B"]["own_tp"]-b1["diagnostic_tp"]) if yes else None
                if yes:
                    close(last,matched+change_ref-change_B)
                changes.append(dict(instance=rep,target=label,reference=ref,choice=choice,
                    joint_step=step,reference_end_step=main[ref]["step"],B_end_step=main["B"]["step"],
                    earlier_reference_source=r1["source"],earlier_B_source=b1["source"],
                    main_gain_pp=last,matched_gain_pp=matched,reference_change_pp=change_ref,
                    B_change_pp=change_B,movement_pp=change_ref-change_B if yes else None))
