"""Mechanism records derived from sealed traces and scores only."""
from compare import LABEL,export,csvrows,close
from qualify import HERE,ORDERS,np


def errors(out,records):
    proposals=[]
    progress=[]
    tones=[]
    for tag in ORDERS:
        for (target,a),(r,_) in records[tag].items():
            if a!="B":continue
            idx=0
            for event in r["fine"]["trace"]:
                for trial in event["trials"]:
                    idx+=int(trial["accepted"])
                    info=trial.get("inr")
                    if info is None:continue
                    metric=info["metric"]
                    meta=dict(instance=tag,target=LABEL[target],direction=event["step"],
                              attempt=trial["attempt"],accepted=trial["accepted"],
                              accepted_step=idx if trial["accepted"] else None)
                    values={k:v for k,v in metric.items() if k not in ("tones","steps","after_adam","after_mass")}
                    stages={}
                    for name,scores in [("first",metric["steps"][0]),("adam",metric["after_adam"]),
                                        ("mass",metric["after_mass"])]:
                        for k,v in scores.items():stages[name+"_"+k]=v
                    proposals.append(dict(**meta,**values,**stages,
                        total_prior_s=info["seconds"],inner_s=info["inner_seconds"],
                        candidate_amplitude=info["amplitude"],applied_norm=trial.get("applied_prior_norm"),
                        filtered_solve_steps=trial.get("filter_steps"),audit_tones=trial.get("ntones",0)))
                    for k,row in enumerate([*metric["steps"],metric["after_adam"]]):
                        progress.append(dict(**meta,adam_steps=k,**row))
                    for row in metric["tones"]:
                        tones.append(dict(**meta,**row,trace_fraction=row["trace"]/metric["trace"] if metric["trace"] else None))
    export(out/"metric.csv",proposals)
    export(out/"metric_steps.csv",progress)
    if tones:export(out/"metric_tones.csv",tones)
    return dict(metric_calls=len(proposals),metric_accepted=sum(q["accepted"] for q in proposals),
        inactive_metric=sum(not q["active"] for q in proposals),
        maximum_jv_error=max(q["jv_error"] for q in proposals),
        maximum_normal_error=max(q["normal_error"] for q in proposals),
        maximum_trace_error=max(q["trace_error"] for q in proposals),
        gram_total_s=sum(q["total_s"] for q in proposals),
        inner_total_s=sum(q["inner_s"] for q in proposals),
        pp_loss_reduced_by_adam=sum(q["adam_pp"]<q["first_pp"] for q in proposals),
        pp_loss_reduced_after_mass=sum(q["mass_pp"]<q["first_pp"] for q in proposals))


def same_network(out):
    """All same-network pairs with the greatest common index recorded before inspecting scores."""
    items=csvrows(out/"fraction_scores.csv")
    old=csvrows(HERE.parent/"fresnel_trajectory"/"state_scores.csv")
    rows=[]
    for tag in ORDERS:
        for name in LABEL.values():
            def select(data,arm):
                return {int(q["step"]):q for q in data if (q["instance"],q["target"],q["arm"])==(tag,name,arm)}
            b,n,h=select(items,"B"),select(items,"N"),select(old,"B")
            end=min(max(b),max(n))
            prior=min(max(h),end)
            for i in range(1,end+1):
                d=dict(instance=tag,target=name,step=i,common_pair=i==end,
                       common_with_history=i==prior,final_B=max(b),final_N=max(n),final_round6=max(h))
                for key in ("fit_pp","own_tp","fraction_rel","chi_rel","peak","accepted_s"):
                    v,w=float(b[i][key]),float(n[i][key])
                    d["B_"+key],d["N_"+key]=v,w
                    if key in ("fit_pp","own_tp","fraction_rel","chi_rel"):
                        d["N_minus_B_"+key+"_pp"]=100*(w-v)
                if i in h:
                    for key in ("fit_pp","own_tp","peak","accepted_s"):
                        d["round6_"+key]=float(h[i][key])
                    d["round6_minus_N_tp_pp"]=100*(float(h[i]["own_tp"])-d["N_own_tp"])
                rows.append(d)
    export(out/"same_network.csv",rows)
    return dict(common_network_pairs=len(rows),common_network_wins=sum(
        q["N_minus_B_own_tp_pp"]>0 for q in rows if q["common_pair"]),
        maximum_replay_delta_N_tp_pp=max(abs(q["round6_minus_N_tp_pp"]) for q in rows
                                          if q["common_with_history"]))


def report(out,records):
    return dict(**errors(out,records),**same_network(out))


def network_waves(work,t,paths,keys,y):
    """At each common index, decompose the change of squared complex TP error."""
    from audit import packet
    denom=float(np.vdot(y,y).real)
    rows=[]
    for tag in ORDERS:
        b=paths[tag]["B"]
        n=paths[tag]["N"]
        for q,p in zip(b,n):
            assert q["step"]==p["step"]
            def wave(state):
                w=packet(work/tag/t/state["arm"]/state["readout_file"])
                assert np.array_equal(w["keys"],keys)
                return w["waveform"]
            B,N=wave(q),wave(p)
            def components(v):
                modulus=np.linalg.norm(abs(v)-abs(y))**2/denom
                phase=2*(np.dot(abs(v),abs(y))-np.vdot(v,y).real)/denom
                return modulus,phase
            bm,bp=components(B)
            nm,op=components(N)
            close(q["own_tp"]**2,bm+bp)
            close(p["own_tp"]**2,nm+op)
            shift=B-N
            power=np.vdot(shift,shift).real/denom
            alignment=2*np.vdot(N-y,shift).real/denom
            gain=p["own_tp"]**2-q["own_tp"]**2
            close(gain,-power-alignment)
            close(gain,nm-bm+op-bp)
            radius=gain/(2*np.sqrt(power)) if power>0 else None
            if radius is not None:
                tie=y-radius*shift/np.sqrt(power)
                close(np.linalg.norm(B-tie)/np.sqrt(denom),np.linalg.norm(N-tie)/np.sqrt(denom))
            rows.append(dict(instance=tag,target=LABEL[t],step=q["step"],
                own_tp_B=q["own_tp"],own_tp_N=p["own_tp"],
                N_minus_B_pp=100*(p["own_tp"]-q["own_tp"]),squared_gain=gain,
                movement_squared=power,interaction=alignment,modulus_squared_gain=nm-bm,
                phase_squared_gain=op-bp,signed_relative_tie_radius=radius))
    return rows
