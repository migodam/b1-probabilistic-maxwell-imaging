"""Offline only. Refuse to read any measurement before all eight primary and replay seals."""
if __name__=="__main__":
    raise SystemExit("Run score_transfer.py to verify all sixteen arms before reading measurements.")
from audit import HERE,ROOT,STORE,ORDER,TARGETS,ARMS,TRIPLE,verify,packet,read,np
from pathlib import Path
from time import perf_counter
import argparse,csv,json,sys
sys.path.insert(0,str(HERE.parents[1]/"port_maxwell_full_audit_remediation_20261211"))
from d_fresnel_audit import (FRAMES,TARGETS as LABELS,raw_target,expected_design,GROUPS,
                             nominal_fraction,geometry_scores,scores_by_group,align_wave)

OBS="iop_processed"
VAULT=ROOT/".artifacts/port_maxwell_gpu_fresnel_20261207"
OLD=HERE.parents[1]/"port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv"
PAIRS=[("C","B"),("C","D"),("D","B"),("N","B"),("C","N"),("D","N")]


def export(path,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf8") as stream:
        w=csv.DictWriter(stream,fieldnames=cols,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def times(target,a,r,post):
    log=r["fine"]
    fit=log["accepted"]
    attempts=[b for e in log["trace"] for b in e["trials"]]
    tag=dict(target=target,arm=a)
    timing=log["timing"]
    forecast=next((e for e in log["trace"]+attempts if e.get("forecast_stop")),None)
    common=post["common_extra"]
    trial_costs=dict(**tag,eligible=r["eligible"],start_epoch=r["start_epoch"],
        fit_limit_s=r["fit_limit_s"],budget_s=r["budget_s"],coarse_steps=len(r["coarse"]["accepted"])-1,
        primary_step=r["primary_step"],fine_updates=sum(e["kind"] not in ("air","seed") for e in fit),
        common=post["common"],last_accepted_s=fit[-1]["elapsed_s"],
        stop=log["stop"],fit_s=r["fit_s"],fit_late_s=r["fit_late_s"],
        storage_release_s=r["ready_s"]-r["fit_s"],ready_s=r["ready_s"],
        tp_s=r["primary"]["seconds"],primary_s=r["total_s"],
        slack_s=max(0.,210-r["total_s"]),late_s=r["late_s"],cpu_s=r["total_cpu_s"],
        coarse_s=r["coarse"]["elapsed_s"],build_s=timing["build_s"],direction_s=timing["direction_s"],
        neural_s=timing.get("neural_s",0.),fixed_s=timing.get("fixed_s",0.),filter_s=timing["filter_s"],
        audit_s=timing["audit_s"],pretrain_s=0.,forecast_s=(forecast or {}).get("estimate_s"),
        remaining_s=(forecast or {}).get("remaining_s"),forecast_from=(forecast or {}).get("estimate_source"),
        completed_audits=sum(t.get("ntones")==13 for t in attempts),
        rejected_complete=sum(not t["accepted"] and t.get("ntones")==13 for t in attempts),
        incomplete_audits=sum(0<t.get("ntones",0)<13 for t in attempts),
        rejected_tones=sum(t.get("ntones",0) for t in attempts if not t["accepted"]),
        guided=sum(t["kind"] in ["INR","fixed"] for t in fit),
        fallback=sum(t["kind"]=="fallback" for t in fit),
        max_fit_residual=max(t["max_residual"] for t in fit),
        max_tangent_residual=max(t.get("tangent_residual",0.) for t in log["trace"]),
        max_primary_residual=max(t["max_residual"] for t in r["primary"]["tones"]),
        offline_17_s=post["full"]["seconds"],offline_common_s=common["total_s"] if common else 0.,
        max_replay_residual=max(t["max_residual"] for t in post["full"]["tones"]),
        replay_gap=post["relative_tp_replay"],load_start=r["start_resources"]["load_1_5_15"][0],
        load_end=r["resources"]["load_1_5_15"][0],process_mib=r["resources"]["process_peak_MiB"])
    for name in ("lu","rx","tx","corrections","green_blocks","fp64_audit"):
        trial_costs[name]=sum(d[name] for d in log["ledger"].values())
    trial_costs.update(log["calls"])
    grams=[q["inr"]["metric"] for q in attempts if "metric" in q.get("inr",{})]
    probes=sum(len(q["tones"]) for q in grams)
    trial_costs.update(gram_calls=len(grams),probe_jv=probes,probe_jh=probes,
        total_jv=trial_costs["jv"]+probes,total_jh_excluding_air=trial_costs["jh"]+probes,
        gram_s=sum(q["total_s"] for q in grams),gram_check_s=sum(q["audit_s"] for q in grams),
        cnn_or_fixed_s=sum(q.get("inr",q.get("fixed",{})).get("inner_seconds",0.) for q in attempts),
        delayed_complete=sum(q.get("ntones")==13 and q.get("elapsed_s",0)>198 for q in attempts))

    heartbeat=[dict(**tag,f_MHz=z["f"],n=z["n"],max_residual=z["max_residual"],seconds=z["seconds"],
                    completed_s=z["completed_s"],**z["counts"]) for z in r["primary"]["tones"]]
    path=[]
    attempts=[]
    for group in ("coarse","fine"):
        stage=r[group]
        path.extend(dict(**tag,**row) for row in stage["accepted"])
        for event in stage["trace"]:
            head=dict(**tag,grid=12 if group=="coarse" else 24,
                      **{k:v for k,v in event.items() if k!="trials"})
            if not event["trials"]:
                attempts.append(head)
            for attempt in event["trials"]:
                row=dict(head)
                g=attempt.get("inr",attempt.get("fixed",{}))
                row.update({"trial_"+k:v for k,v in attempt.items() if k not in ("inr","fixed")})
                row.update({"guide_"+k:v for k,v in g.items() if k!="metric"})
                attempts.append(row)
    return trial_costs,heartbeat,path,attempts


def compare(label,mode,left,right,obs,keys,base,new):
    ec,eb=np.abs(base-obs)**2,np.abs(new-obs)**2
    ref=abs(obs)**2
    step=new-base
    cost=np.vdot(step,step).real/ref.sum()
    interaction=2*np.vdot(base-obs,step).real/ref.sum()
    shift=(eb.sum()-ec.sum())/ref.sum()
    assert abs(cost+interaction-shift)<1.e-11
    # Exact trust radius of the ranking with endpoints fixed in complex measurement space.
    # Positive squared improvement is (||a-y||² - ||b-y||²)/||y||².
    signed_margin=-shift/(2*np.sqrt(cost)) if cost>0 else 0.
    witness=obs-signed_margin*step/np.sqrt(cost) if cost>0 else obs
    tie_gap=abs(np.linalg.norm(base-witness)-np.linalg.norm(new-witness))/np.linalg.norm(obs)
    assert tie_gap<1.e-10
    def gain(mask):
        return 100*(np.sqrt(ec[mask].sum())-np.sqrt(eb[mask].sum()))/np.sqrt(ref[mask].sum())
    tag=dict(target=label,selection=mode,reference=left,candidate=right)
    agg=dict(**tag,base_error=np.sqrt(ec.sum()/ref.sum()),new_error=np.sqrt(eb.sum()/ref.sum()),
        difference_pp=gain(slice(None)),displacement=np.sqrt(cost),displacement2=cost,
        interaction=interaction,delta_squared=shift,signed_radius=signed_margin,
        absolute_radius=abs(signed_margin),tie_gap=tie_gap)
    # Hold endpoints fixed. Restrict perturbations to one complex gain across all
    # frequencies or one per frequency. No gain is ever fit or applied at scoring.
    for kind,groups in [("common_gain",[np.ones(len(keys),dtype=bool)]),
                         ("per_tone_gain",[keys[:,0]==f for f in TRIPLE])]:
        direction=np.zeros_like(step)
        for ix in groups:
            level=obs[ix]
            direction[ix]=level*(np.vdot(level,step[ix])/np.vdot(level,level))
        proj2=np.vdot(direction,direction).real/ref.sum()
        if proj2>0:
            radius=abs(shift)/(2*np.sqrt(proj2))
            tie=obs+shift*direction/(2*proj2)
            gap=abs(np.linalg.norm(base-tie)-np.linalg.norm(new-tie))/np.linalg.norm(obs)
            assert gap<1.e-10
        else:
            radius,gap=(float("inf"),None) if shift else (0.,0.)
        agg[kind+"_radius"]=radius
        agg[kind+"_gap"]=gap
    assert agg["common_gain_radius"]+1.e-11>=agg["per_tone_gain_radius"]
    assert agg["per_tone_gain_radius"]+1.e-11>=agg["absolute_radius"]
    blocks=[]
    for name,cols in [("tx",[1,2]),("rx",[3]),("freq",[0])]:
        names,inverse=np.unique(keys[:,cols],axis=0,return_inverse=True)
        win,leave=[],[]
        for i,k in enumerate(names):
            sel=inverse.ravel()==i
            contrib=(ec[sel]-eb[sel]).sum()/ref.sum()
            win.append(contrib>0)
            leave.append(gain(~sel))
            blocks.append(dict(**tag,axis=name,block=k[0],polar=k[1] if name=="tx" else "",
                count=sel.sum(),contribution=contrib,delete_pp=leave[-1]))
        agg[name+"_improved"]=sum(win)
        agg[name+"_n"]=len(names)
        agg[name+"_delete_min"]=min(leave)
        agg[name+"_delete_max"]=max(leave)
    return agg,blocks


def run(args):
    start=perf_counter()
    root=args.work
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    # Qualification precedes any read of measurements, shape references, or historical scores.
    records,names=verify(root)
    costs,tones,path,attempts=[],[],[],[]
    for t,a in ORDER:
        r,post=records[t,a]
        u,v,w,z=times(LABELS[t],a,r,post)
        costs.append(u);tones.extend(v);path.extend(w);attempts.extend(z)
    export(out/"costs.csv",costs)
    export(out/"timed_tones.csv",tones)
    export(out/"accepted.csv",path)
    export(out/"attempts.csv",attempts)
    with OLD.open() as f:
        history={r["target"]:float(r["out_tp_rel_l2"]) for r in csv.DictReader(f)
                 if r["view"]==OBS and r["arm"]=="dbim_continuation" and float(r["z_mm"])==0.}
    summary,waves,geometry,comparison,blocks,gates,matched=[],[],[],[],[],[],[]
    maps={}
    for t in TARGETS:
        label=LABELS[t]
        obs=raw_target(args.vault,label)
        target_keys=expected_design(obs)
        keep=obs["group"]=="out_tp"
        measured=obs[OBS][keep]
        tp=obs["keys"][keep]
        assert len(tp)==6561
        gt=nominal_fraction(label,24,160)*(FRAMES[label]["epsilon"]-1)
        maps[label+"_reference"]=gt
        pos=np.array(FRAMES[label]["slices_mm"])
        maps[label+"_mm"]=pos
        maps[label+"_idx"]=np.floor((pos+80)/(160/24)+1e-10).astype(int)
        result={}
        common=records[t,"C"][1]["common"]
        for a in ARMS:
            p=root/t/a
            r,post=records[t,a]
            fit=packet(p/"fit.npz")
            assert np.array_equal(fit["keys"],obs["keys"][obs["group"]=="fit_pp"])
            h=packet(p/f"held{post['step']:02d}.npz")
            assert np.array_equal(h["keys"],target_keys)
            main=packet(p/"primary.npz")
            assert np.array_equal(main["keys"],tp)
            for mode in ("primary","common"):
                k=post["step"] if mode=="primary" else common
                full=mode=="primary"
                actual=packet(p/f"step{k:02d}.npz")
                if full:
                    # Score primary TP only from the primary seal. Supplemental file supplies other groups.
                    mask=~(np.isin(h["keys"][:,0],TRIPLE)&(h["keys"][:,4]==1))
                    selected=dict(keys=np.vstack([fit["keys"],h["keys"][mask],main["keys"]]),
                                  waveform=np.r_[actual["fit"],h["waveform"][mask],main["waveform"]])
                    groups=GROUPS[:6]
                else:
                    signal=main if k==post["step"] else packet(p/"common.npz")
                    assert np.array_equal(signal["keys"],tp)
                    selected=dict(keys=np.vstack([fit["keys"],signal["keys"]]),
                                  waveform=np.r_[actual["fit"],signal["waveform"]])
                    groups=("fit_pp","out_tp")
                w=scores_by_group(selected,obs,OBS,groups)
                pooled={q["group"]:q for q in w if q["frequency_MHz"]=="pooled"}
                tag=dict(target=label,selection=mode,arm=a,step=k)
                waves.extend({**tag,**q} for q in w)
                point=r["fine"]["accepted"][k]
                assert abs(pooled["fit_pp"]["relative_l2"]-point["fit_rel"])<1e-10
                pred=align_wave(selected,tp)
                assert np.isfinite(pred).all()
                result[a,mode]=pred
                norm2=np.vdot(measured,measured).real
                modulus=np.linalg.norm(abs(pred)-abs(measured))**2/norm2
                phase=2*(np.sum(abs(pred)*abs(measured))-np.vdot(pred,measured).real)/norm2
                assert abs(modulus+phase-pooled["out_tp"]["relative_l2"]**2)<1.e-10
                x=actual["x"]
                maps[label+"_"+a+("" if full else "_common")]=x
                detail=geometry_scores(x,label,160)
                geometry.extend({**tag,**q} for q in detail)
                material,=[q for q in detail if q["threshold_chi"]==.5 and q["axis"]=="volume"
                           and q["variant"]=="figure"]
                metrics={k:material[k] for k in ("contrast_rel_l2","iou","inside_epsilon_rmse",
                  "inside_epsilon_mean","outside_epsilon_rms_over_air","nominal_measure",
                  "predicted_measure","iou_ceiling")}
                summary.append(dict(**tag,observation_id="fresnel3d_"+label+"_"+OBS,
                    eligible=(r["eligible"] if full else ""),accepted_s=point["elapsed_s"],
                    clock_s=(r["total_s"] if full else ""),support=point["support"],peak=float(x.max()),
                    **{k:v["relative_l2"] for k,v in pooled.items()},
                    tp_rms=pooled["out_tp"]["complex_rms"],n_tp=pooled["out_tp"]["n"],
                    tp_modulus2=modulus,tp_phase2=phase,**metrics))
        for left,right in PAIRS:
            for mode in ("primary","common"):
                aggregate,block=compare(label,mode,left,right,measured,tp,result[left,mode],result[right,mode])
                comparison.append(aggregate)
                blocks.extend(block)
            for k in range(common+1):
                v,w=(packet(root/t/a/f"step{k:02d}.npz") for a in [left,right])
                matched.append(dict(target=label,reference=left,candidate=right,step=k,
                    difference_x=np.linalg.norm(w["x"]-v["x"]),
                    difference_pp=np.linalg.norm(w["fit"]-v["fit"]),
                    exact_x=np.array_equal(w["x"],v["x"]),exact_pp=np.array_equal(w["fit"],v["fit"])))
        e={a:np.linalg.norm(result[a,"primary"]-measured)/np.linalg.norm(measured) for a in ARMS}
        ok=all(records[t,a][0]["eligible"] for a in ARMS)
        passed=ok and e["B"]<min(e["C"],e["D"],e["N"])
        gates.append(dict(target=label,all_eligible=ok,**e,T4=history[label],
            C_minus_B_pp=100*(e["C"]-e["B"]),D_minus_B_pp=100*(e["D"]-e["B"]),N_minus_B_pp=100*(e["N"]-e["B"]),
            T4_minus_B_pp=100*(history[label]-e["B"]),passes_C_N_D=passed,
            passes_all=passed and e["B"]<history[label]))
    export(out/"summary.csv",summary)
    export(out/"waves.csv",waves)
    export(out/"material.csv",geometry)
    export(out/"paired.csv",comparison)
    export(out/"blocks.csv",blocks)
    export(out/"gates.csv",gates)
    export(out/"matched.csv",matched)
    np.savez_compressed(out/"maps.npz",**maps)
    batch=read(root/"all_sealed.json")
    overview=dict(eligible=sum(r[0]["eligible"] for r in records.values()),
                  matched_pass=bool(all(g["passes_C_N_D"] for g in gates)),
                  all_pass=bool(all(g["passes_all"] for g in gates)),files=len(names),
                  primary_batch_s=batch["primary_epoch"]-batch["start_epoch"],
                  full_batch_s=batch["end_epoch"]-batch["start_epoch"],
                  offline_score_s=perf_counter()-start)
    (out/"result.json").write_text(json.dumps(overview,indent=2)+"\n")
    (out/"manifest.txt").write_text("".join(f"{v.relative_to(root).as_posix()}\n" for v in sorted(names)))
    print(overview,flush=True)
