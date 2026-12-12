"""Matched B proposals with and without the coherent PP loss, never used for fitting."""
def compare(root):
    from qualify import HERE,ORDERS
    from compare import LABEL,export,csvrows,close

    def paths(d):
        stats={(r["instance"],r["target"],int(r["step"])):r
            for r in csvrows(d/"state_scores.csv") if r["arm"]=="B"}
        for q in csvrows(d/"fraction_scores.csv"):
            if q["arm"]!="B":continue
            r=stats[q["instance"],q["target"],int(q["step"])]
            for key in ("own_tp","peak","fit_pp","accepted_s"):close(float(r[key]),float(q[key]))
            for key in ("fraction_rel","chi_rel","mass_bias","signed_volume_bias"):
                r[key]=q[key]
        return stats

    # Both seals are checked by score_moments before this comparison can occur.
    previous=paths(HERE.parent/"fresnel_trajectory")
    current=paths(root)
    matched=[]
    brief=[]
    for label in LABEL.values():
        lasts={(i,tag):max(k for o,t,k in p if (o,t)==(tag,label))
               for tag in ORDERS for i,p in enumerate([previous,current])}
        across=min(lasts.values())
        for tag in ORDERS:
            old,now=lasts[0,tag],lasts[1,tag]
            pair=min(old,now)
            def row(mode,i,j):
                q=previous[tag,label,i]
                r=current[tag,label,j]
                record=dict(instance=tag,target=label,mode=mode,old_step=i,new_step=j,
                    old_last=old,new_last=now,within=pair,across=across)
                for field in ("own_tp","fit_pp","peak","fraction_rel","chi_rel","mass_bias",
                              "signed_volume_bias","accepted_s","fine_updates","source","kind",
                              "original_residual","primary_s","own_primary_eligible"):
                    record["old_"+field]=q[field]
                    record["new_"+field]=r[field]
                for field in ("own_tp","fit_pp","fraction_rel","chi_rel"):
                    record["old_minus_new_"+field+"_pp"]=100*(float(q[field])-float(r[field]))
                record["tp_improved"]=record["old_minus_new_own_tp_pp"]>0
                if mode=="primary":
                    assert q["source"]==r["source"]=="primary"
                return record
            for k in range(1,pair+1):matched.append(row("step",k,k))
            brief.extend([row("primary",old,now),row("within",pair,pair),row("across",across,across)])
    export(root/"round6_B.csv",brief)
    export(root/"round6_steps.csv",matched)
    shared=[q for q in brief if q["mode"]=="across"]
    assert len(shared)==4
    return dict(mechanism_round6_all=all(q["tp_improved"] for q in shared),
                mechanism_round6_wins=sum(q["tp_improved"] for q in shared))
