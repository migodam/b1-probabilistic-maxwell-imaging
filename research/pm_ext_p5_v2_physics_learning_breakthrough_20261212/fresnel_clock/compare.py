"""Offline clock and trajectory comparison after the three independent seals exist."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from seals import (BASE, HERE, OLD, PLAN, verify, write_manifest, strict, np,
                   packet, read, reversed_order)

LABEL = {"target-01": "TwoCubes", "target-03": "CubeSpheres"}
ARMS = ("C", "B", "D")
REPS = ("first", "repeat")
REFS = ("C", "D")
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


def states_for(t, label, a, folders, reports, added, keys, measured, tables, pairs):
    """Only compare the same accepted index. Never upload or regenerate a historical material."""
    book = {}
    r1, r2 = (reports[rep][t,a][0] for rep in REPS)
    assert r1["calibration_id"]==r2["calibration_id"]
    assert np.array_equal(packet(folders["first"]/t/a/"primary.npz")["keys"],
                          packet(folders["repeat"]/t/a/"primary.npz")["keys"])
    assert np.array_equal(packet(folders["first"]/t/a/"fit.npz")["keys"],
                          packet(folders["repeat"]/t/a/"fit.npz")["keys"])
    for j in range(1,max(r1["primary_step"],r2["primary_step"])+1):
        agreed = False
        both = j<=min(r1["primary_step"],r2["primary_step"])
        if both:
            x,y=(packet(folders[rep]/t/a/f"step{j:02d}.npz") for rep in REPS)
            agreed=same(x["x"],y["x"])
            v,w=(r["fine"]["accepted"][j] for r in (r1,r2))
            pairs.append(dict(target=label,arm=a,step=j,first_kind=v["kind"],repeat_kind=w["kind"],
                first_s=v["elapsed_s"],repeat_s=w["elapsed_s"],time_shift_s=w["elapsed_s"]-v["elapsed_s"],
                first_primary=r1["primary_step"],repeat_primary=r2["primary_step"],
                identical_material=agreed,identical_pp=same(x["fit"],y["fit"]),
                material_max_diff=np.max(abs(x["x"]-y["x"])),pp_max_diff=np.max(abs(x["fit"]-y["fit"]))))
        source_files={}
        for rep in REPS:
            r,post=reports[rep][t,a]
            if j>r["primary_step"]:
                continue
            p=folders[rep]/t/a
            pts=r["fine"]["accepted"]
            step=pts[j]
            tp=None
            reference=None
            extra=None
            disk_s=None
            available=True
            if j==r["primary_step"]:
                mode="primary"
                path=p/"primary.npz"
                disk_s=r["total_s"]
            elif j==post["common"]:
                mode="common"
                path=p/"common.npz"
                extra=post["common_extra"]["total_s"]
            elif rep=="repeat":
                mode="post"
                item=added[t,a,j]
                path=p/item["file"]
                extra=item["extra"]["total_s"]
            elif agreed:
                # An exact match allows a separate readout of this state, never
                # a new own-instance score or evidence for its on-time delivery.
                mode="same_state_repeat"
                path=folders["repeat"]/t/a/added[t,a,j]["file"]
                available=False
                reference=score_tp(path,keys,measured)
            else:
                mode="unavailable"
                available=False
            if available:
                source_files[rep]=path
                tp=score_tp(path,keys,measured)
            if j==r["primary_step"]:
                close(tp,float(tables[rep][label,"primary",a]["out_tp"]))
            if j==post["common"]:
                close(tp,float(tables[rep][label,"common",a]["out_tp"]))
            diag=tp if tp is not None else reference
            row=dict(instance=rep,target=label,arm=a,step=j,kind=step["kind"],
                   fine_updates=sum(q["kind"] not in ("air","seed") for q in pts[:j+1]),
                   accepted_s=step["elapsed_s"],fit_pp=step["fit_rel"],original_residual=step["max_residual"],
                   source=mode,primary_s=disk_s,diagnostic_readout_s=extra,
                   own_tp=tp,same_state_reference_tp=reference,diagnostic_tp=diag,
                   own_primary_step=r["primary_step"],own_primary_eligible=r["eligible"])
            book[rep,j]=row
        if both:
            rows=[book[rep,j] for rep in REPS]
            v,w=(z["own_tp"] for z in rows)
            pairs[-1].update(first_own_tp=v,repeat_own_tp=w,
                             both_measured_delta_pp=100*(w-v) if v is not None and w is not None else None)
            if v is not None and w is not None:
                V,W=(packet(source_files[rep])["waveform"] for rep in REPS)
                pairs[-1].update(identical_tp=same(V,W),tp_max_diff=np.max(abs(V-W)))
                if agreed:
                    close(v,w)
            else:
                pairs[-1].update(identical_tp=None,tp_max_diff=None)
    return book


def status(rows, field):
    score={a:q[field] if q else None for a,q in rows.items()}
    if any(v is None for v in score.values()):
        return dict(complete=False,C_minus_B_pp=None,D_minus_B_pp=None,B_beats_both=None,ranking=None)
    c,d=(100*(score[a]-score["B"]) for a in REFS)
    rank=" < ".join(" = ".join(a for a in ARMS if score[a]==s) for s in sorted(set(score.values())))
    return dict(complete=True,C_minus_B_pp=c,D_minus_B_pp=d,B_beats_both=c>0 and d>0,ranking=rank)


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
        shared=sum(z["duration_s"] for z in used if z[prefix+"B_beats_both"])
        row=dict(instance=rep,target=label,scope=scope,available_s=cover,
                 unavailable_s=LIMIT-cover,B_beats_both_s=shared,
                 B_beats_both_fraction=shared/cover if cover else None)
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
                   passes_CD=g["passes_C_D"]=="True",passes_CDT4=g["passes_all"]=="True")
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


def preconditions(args):
    second,added,files=verify(args.work)
    previous,_=strict.verify(args.previous)
    first=read(args.previous/"all_sealed.json")
    current=read(args.work/"all_sealed.json")
    assert first["end_epoch"]<current["start_epoch"]
    previous_device=read(args.previous/"device.json")
    current_device=read(args.work/"device.json")
    device_pair={k:[previous_device[k],current_device[k]] for k in (
        "cpu_model","logical_cores","os","numpy","python","torch","scipy","threads","interop")}
    return {"first":previous,"repeat":second},added,files,device_pair


def draw_data(args):
    now=perf_counter()
    reports,added,files,devices=preconditions(args)
    # Import the unchanged scorer only after the local receipt audits.
    import score as original
    if args.vault is None:
        args.vault=original.VAULT
    assert args.out.resolve() not in (OLD.resolve(),args.work.resolve(),args.previous.resolve())
    with reversed_order():
        original.run(args)
    write_manifest(args.work,files,args.out/"manifest.txt")
    dirs={"first":OLD,"repeat":args.out}
    folders={"first":args.previous,"repeat":args.work}
    tables={rep:read_table(d/"summary.csv") for rep,d in dirs.items()}
    gates={rep:{q["target"]:q for q in csvrows(d/"gates.csv")} for rep,d in dirs.items()}
    all_states,pairs,snapshots,intervals,durations=[],[],[],[],[]
    step_rows,main_rows,changes=[],[],[]
    for t,label in LABEL.items():
        obs=original.raw_target(args.vault,label)
        keep=obs["group"]=="out_tp"
        keys=obs["keys"][keep]
        measured=obs[original.OBS][keep]
        assert keys.shape==(6561,5) and len(np.unique(keys,axis=0))==len(keys)
        tr={k:{} for k in REPS}
        for a in ARMS:
            book=states_for(t,label,a,folders,reports,added,keys,measured,tables,pairs)
            for rep in REPS:
                seq=[book[rep,j] for j in range(1,reports[rep][t,a][0]["primary_step"]+1)]
                assert all(q["accepted_s"]<=LIMIT for q in seq)
                all_states.extend(seq)
                tr[rep][a]=seq
        for rep,arms in tr.items():
            clock_rows(rep,label,arms,snapshots,intervals,durations)
        chart_target(label,tr,gates,step_rows,main_rows,changes)
    for name,rows in [
        ("state_scores",all_states),("prefix_checks",pairs),("fixed_time",snapshots),
        ("intervals",intervals),("duration",durations),("fixed_steps",step_rows),
        ("primary_compare",main_rows),("endpoint_changes",changes)]:
        export(args.out/(name+".csv"),rows)
    extra=[q["extra"] for q in added.values() if q["extra"]]
    seal=read(args.work/"clock_sealed.json")
    parent=read(args.work/"all_sealed.json")
    assert len(main_rows)==4 and len(snapshots)==16
    assert sum(q["common_within"] for q in step_rows)==4
    assert sum(q["common_across"] for q in step_rows)==4
    for end in main_rows:
        final,=[s for s in snapshots if s["instance"]==end["instance"] and
               s["target"]==end["target"] and s["cutoff_s"]==LIMIT]
        for a in ARMS:
            close(end[a+"_own_tp"],final[a+"_own_tp"])
    out=dict(seals_verified=True,independent_objects=2,new_objects=0,instances=2,
         main_comparisons=len(main_rows),strict_CD_both_replicated=all(q["passes_CD"] for q in main_rows),
         strict_CDT4_both_replicated=all(q["passes_CDT4"] for q in main_rows),
         within_step_all_pass=all(bool(q["B_beats_both"]) for q in step_rows if q["common_within"]),
         across_step_all_pass=all(bool(q["B_beats_both"]) for q in step_rows if q["common_across"]),
         fixed_time_diagnostic_all_complete=all(q["complete"] for q in snapshots),
         fixed_time_diagnostic_all_pass=all(bool(q["B_beats_both"]) for q in snapshots),
         fixed_time_with_own_tp_all_complete=all(q["own_complete"] for q in snapshots),
         fixed_time_with_own_tp_all_pass=all(bool(q["own_B_beats_both"]) for q in snapshots),
         common_states=len(pairs),same_material=sum(q["identical_material"] for q in pairs),
         same_fit=sum(q["identical_pp"] for q in pairs),
         own_tp_pairs=sum(q["identical_tp"] is not None for q in pairs),
         identical_tp_pairs=sum(q["identical_tp"] is True for q in pairs),
         original_primary_attempts=len(main_rows)*len(ARMS),
         original_primary_eligible=sum(r["eligible"] for v in reports.values() for r,_ in v.values()),
         strict_files=len(files)-len(extra)-1,all_files=len(files),additional_tp_predictions=len(extra),
         post_supplement_s=seal["end_epoch"]-seal["start_epoch"],
         extra_tp_readout_s=sum(q["total_s"] for q in extra),
         extra_max_residual=max((r["max_residual"] for q in extra for r in q["tones"]),default=None),
         new_run_start_to_last_seal_s=seal["end_epoch"]-parent["start_epoch"],
         device_pair=devices,offline_recompute_s=perf_counter()-now)
    print(json.dumps(out,indent=2,allow_nan=False))
    (args.out/"clock_result.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=BASE)
    parser.add_argument("--previous",type=Path,default=strict.STORE)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--vault",type=Path)
    draw_data(parser.parse_args())
