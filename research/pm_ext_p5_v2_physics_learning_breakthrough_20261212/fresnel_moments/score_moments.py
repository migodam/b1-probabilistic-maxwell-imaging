"""Offline only. Audit all twelve arms and all accepted TP states before importing the scorer."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from time import perf_counter
import json

from qualify import (HERE, OLD, CLOCK, BASE, ORDERS, PLAN, both, ordering,
                     np, packet, read, strict, write_manifest)
import compare as clock
from compare import LABEL, ARMS, export, csvrows, close, same


def strict_scores(args):
    records,traces,files=both(args.work)
    assert all(len(v)==6 for v in records.values())
    assert len(files)==len(set(files))
    assert args.out.resolve() not in {p.resolve() for p in [OLD,CLOCK,args.work]}
    args.out.mkdir(parents=True,exist_ok=True)
    write_manifest(args.work,files,args.out/"manifest.txt")
    # No measurement, old score or reference material was opened before this point.
    import score as parent
    args.vault=args.vault or parent.VAULT
    tables,gates={},{}
    for tag in ORDERS:
        d=args.out/tag
        with ordering(tag):
            parent.run(Namespace(work=args.work/tag,out=d,vault=args.vault))
        tables[tag]=clock.read_table(d/"summary.csv")
        gates[tag]={v["target"]:v for v in csvrows(d/"gates.csv")}
        write_manifest(args.work/tag,[p for p in files if p.is_relative_to(args.work/tag)],d/"manifest.txt")
    return parent,records,traces,files,tables,gates


def one_arm(folder,tag,t,a,record,steps,keys,obs,table):
    r,post=record
    rows=[]
    for pt in r["fine"]["accepted"][1:]:
        idx=pt["step"]
        tr=steps[t,a,idx]
        filename=tr["file"]
        disk=extra=None
        if idx==r["primary_step"]:
            assert filename=="primary.npz"
            source="primary"
            disk=r["total_s"]
        elif idx==post["common"]:
            assert filename=="common.npz"
            source="common"
            extra=post["common_extra"]["total_s"]
        else:
            source="post"
            extra=tr["extra"]["total_s"]
        path=folder/t/a/filename
        tp=clock.score_tp(path,keys,obs)
        if idx==r["primary_step"]:
            close(tp,float(table[LABEL[t],"primary",a]["out_tp"]))
        if idx==post["common"]:
            close(tp,float(table[LABEL[t],"common",a]["out_tp"]))
        rows.append(dict(instance=tag,target=LABEL[t],arm=a,step=idx,kind=pt["kind"],
                     fine_updates=sum(q["kind"] not in ("air","seed")
                         for q in r["fine"]["accepted"][:idx+1]),accepted_s=pt["elapsed_s"],
                     fit_pp=pt["fit_rel"],peak=pt["peak"],support=pt["support"],
                     original_residual=pt["max_residual"],source=source,primary_s=disk,
                     readout_file=filename,diagnostic_readout_s=extra,
                     own_tp=tp,same_state_reference_tp=None,diagnostic_tp=tp,
                     own_primary_step=r["primary_step"],own_primary_eligible=r["eligible"]))
    return rows


def check_prefix(work,trace,t,a,pairs):
    for j,(u,v) in enumerate(zip(trace["forward"][a],trace["reverse"][a]),1):
        assert u["step"]==v["step"]==j
        x,y=(packet(work/tag/t/a/f"step{j:02d}.npz") for tag in ORDERS)
        A,B=(packet(work/q/t/a/trace[q][a][j-1]["readout_file"])["waveform"] for q in ORDERS)
        pairs.append(dict(target=LABEL[t],arm=a,step=j,first_kind=u["kind"],repeat_kind=v["kind"],
              first_s=u["accepted_s"],repeat_s=v["accepted_s"],time_shift_s=v["accepted_s"]-u["accepted_s"],
              first_primary=u["own_primary_step"],repeat_primary=v["own_primary_step"],
              identical_material=same(x["x"],y["x"]),identical_pp=same(x["fit"],y["fit"]),
              material_max_diff=np.max(abs(x["x"]-y["x"])),pp_max_diff=np.max(abs(x["fit"]-y["fit"])),
              first_own_tp=u["own_tp"],repeat_own_tp=v["own_tp"],
              both_measured_delta_pp=100*(v["own_tp"]-u["own_tp"]),
              identical_tp=same(A,B),tp_max_diff=np.max(abs(A-B))))


def proposal_trace(tag,t,a,record):
    r,_=record
    accepted=0
    for event in r["fine"]["trace"]:
        for trial in event["trials"]:
            if trial["accepted"]:
                accepted+=1
            if "inr" not in trial and "fixed" not in trial:
                continue
            q=trial.get("inr",trial.get("fixed"))
            before,after=q["chi_candidate_peak"],q["chi_prior_peak"]
            yield dict(instance=tag,target=LABEL[t],arm=a,direction=event["step"],
                 attempt=trial["attempt"],accepted=trial["accepted"],tones=trial.get("ntones",0),
                 accepted_step=accepted if trial["accepted"] else None,
                 chi_candidate_peak=before,chi_prior_peak=after,peak_change=after-before,
                 mass=q["mass"],second=q["second"],gradient2=q["gradient2"],amplitude=q["amplitude"],
                 prior_mass=q["prior_mass"],prior_mass_change=q["prior_mass"]-q["mass"],
                 candidate_support=q["candidate_support"],prior_full=q["prior_full"],prior_edge=q["prior_edge"],
                 threshold=q["threshold"],fit_weighted_mse=q["fit_weighted_mse"],
                 chi_displacement=q["displacement"],relative_displacement=q["relative_displacement"],
                 generator_s=q["seconds"],inner_s=q["inner_seconds"],
                 working_prior_norm=trial.get("working_prior_norm"),
                 applied_prior_norm=trial.get("applied_prior_norm"),gain=trial.get("gain"))


def previous_B(state):
    # Existing exposed summaries only. Neither old material nor old TP arrays are imported.
    previous={("forward" if r["instance"]=="first" else "reverse",r["target"],int(r["step"])):r
              for r in csvrows(CLOCK/"state_scores.csv") if r["arm"]=="B"}
    current={(r["instance"],r["target"],r["step"]):r for r in state if r["arm"]=="B"}
    matched,terminal=[],[]
    for tag in ORDERS:
        archive={"forward":OLD,"reverse":CLOCK}[tag]
        pts={(q["target"],int(q["step"])):q for q in csvrows(archive/"accepted.csv")
                if q["grid"]=="24" and q["arm"]=="B"}
        for label in LABEL.values():
            old_last=max(k for o,t,k in previous if (o,t)==(tag,label))
            now_last=max(k for o,t,k in current if (o,t)==(tag,label))
            common=min(old_last,now_last)
            for mode,k,l in ([("primary",old_last,now_last)]+[("step",j,j) for j in range(1,common+1)]):
                v,w=previous[tag,label,k],current[tag,label,l]
                prev_peak=float(pts[label,k]["peak"])
                old=float(v["diagnostic_tp"]) if v["diagnostic_tp"] else None
                row=dict(instance=tag,target=label,comparison=mode,old_step=k,new_step=l,
                     old_last=old_last,new_last=now_last,matched_at_limit=mode=="step" and k==common,
                     old_tp=old,new_tp=w["own_tp"],old_minus_new_pp=100*(old-w["own_tp"]) if old is not None else None,
                     old_peak=prev_peak,new_peak=w["peak"],peak_reduction=prev_peak-w["peak"],
                     old_pp=float(v["fit_pp"]),new_pp=w["fit_pp"],
                     old_accepted_s=float(v["accepted_s"]),new_accepted_s=w["accepted_s"],
                     old_tp_source=v["source"],new_tp_source=w["source"])
                if mode=="primary":
                    assert v["source"]==w["source"]=="primary"
                    row.update(old_wall_s=float(v["primary_s"]),new_wall_s=w["primary_s"])
                    terminal.append(row)
                else:
                    matched.append(row)
    return terminal,matched


def evaluate(args):
    start=perf_counter()
    scorer,records,traces,files,tables,gates=strict_scores(args)
    all_states,pairs,snapshots,intervals,durations=[],[],[],[],[]
    steps,main,changes,priors=[],[],[],[]
    assert clock.PLAN["clocks_s"]==PLAN["clocks_s"]
    for t,label in LABEL.items():
        raw=scorer.raw_target(args.vault,label)
        keep=raw["group"]=="out_tp"
        keys=raw["keys"][keep]
        obs=raw[scorer.OBS][keep]
        assert keys.shape==(6561,5) and len(np.unique(keys,axis=0))==len(keys)
        trajectory={k:{} for k in ORDERS}
        for tag in ORDERS:
            for a in ARMS:
                pts=one_arm(args.work/tag,tag,t,a,records[tag][t,a],traces[tag],keys,obs,tables[tag])
                all_states.extend(pts)
                trajectory[tag][a]=pts
                priors.extend(proposal_trace(tag,t,a,records[tag][t,a]))
            clock.clock_rows(tag,label,trajectory[tag],snapshots,intervals,durations)
        for a in ARMS:
            check_prefix(args.work,trajectory,t,a,pairs)
        clock.chart_target(label,trajectory,gates,steps,main,changes)
    from fraction_scoring import compare_records,proposal_stats
    joint=compare_records(args.out,args.work,scorer,all_states,main,steps,tables)
    proposal_stats(args.out,priors)
    terminal,matched=previous_B(all_states)
    for leaf,rows in [
            ("state_scores",all_states),("prefix_checks",pairs),("fixed_time",snapshots),
            ("intervals",intervals),("duration",durations),("fixed_steps",steps),
            ("primary_compare",main),("endpoint_changes",changes),("prior_candidates",priors),
            ("historical_B",terminal),("historical_B_steps",matched)]:
        export(args.out/(leaf+".csv"),rows)
    import round6, moment_audit
    joint.update(round6.compare(args.out))
    joint.update(moment_audit.export_records(args.work,records,args.out))
    joint["mechanism_guard_all"]=joint["mechanism_waves_all"] and joint["mechanism_round6_all"]
    import probe
    joint.update(probe.run(args.work,args.out))
    caps=[]
    for tag in ORDERS:
        root=args.work/tag
        initial,post,extra=[read(root/x) for x in ("primary_sealed.json","all_sealed.json","clock_sealed.json")]
        tails=[q["extra"] for q in traces[tag].values() if q["extra"]]
        caps.append(dict(instance=tag,eligible=sum(int(r["eligible"]) for r,_ in records[tag].values()),
             primary_batch_s=initial["sealed_epoch"]-initial["start_epoch"],
             full_and_matched_s=post["end_epoch"]-post["primary_epoch"],
             all_states_additional_s=extra["end_epoch"]-extra["start_epoch"],
             total_batch_s=extra["end_epoch"]-initial["start_epoch"],
             extra_tp_predictions=len(tails),extra_tp_s=sum(q["total_s"] for q in tails),
             max_extra_residual=max((r["max_residual"] for q in tails for r in q["tones"]),default=None),
             accepted_nonair_states=len(traces[tag]),files=sum(f.is_relative_to(root) for f in files)))
    export(args.out/"batch.csv",caps)
    assert len(main)==4 and len(snapshots)==16
    assert sum(q["common_within"] for q in steps)==sum(q["common_across"] for q in steps)==4
    assert all(q["own_complete"] for q in snapshots if q["cutoff_s"]==198)
    summary=dict(**joint,seals_verified=True,independent_objects=2,new_objects=0,instances=len(ORDERS),
        original_primary_attempts=len(main)*3,original_primary_eligible=sum(q["eligible"] for q in caps),
        strict_CD_both_replicated=all(q["passes_CD"] for q in main),
        strict_CDT4_both_replicated=all(q["passes_CDT4"] for q in main),
        within_step_all_pass=all(q["B_beats_both"] for q in steps if q["common_within"]),
        across_step_all_pass=all(q["B_beats_both"] for q in steps if q["common_across"]),
        fixed_time_diagnostic_all_pass=all(q["B_beats_both"] for q in snapshots),
        fixed_time_complete=sum(q["complete"] for q in snapshots),
        common_states=len(pairs),identical_material=sum(q["identical_material"] for q in pairs),
        identical_pp=sum(q["identical_pp"] for q in pairs),identical_tp=sum(q["identical_tp"] for q in pairs),
        all_files=len(files),devices={tag:read(args.work/tag/"device.json") for tag in ORDERS},
        offline_recompute_s=perf_counter()-start)
    (args.out/"clock_result.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="devices"},allow_nan=False))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=BASE)
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--vault",type=Path)
    evaluate(p.parse_args())
