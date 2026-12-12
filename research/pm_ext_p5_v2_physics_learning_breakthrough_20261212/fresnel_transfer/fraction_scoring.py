"""Offline evaluation on the sealed real-valued reconstructions.

All grouped residuals are normalized by the same norm per object. The geometric
projection is a scoring operation only and is never re-sent to a forward solver.
"""
import numpy as np
from qualify import PLAN,HERE,ORDERS,packet
from compare import LABEL,ARMS,export,csvrows,close


def fractional(x,nominal,a0):
    r=x/a0
    f=np.clip(r,0.,1.)
    over=r-f
    delta=f-nominal
    denom=np.vdot(nominal,nominal)
    masks={"air": nominal<=1.e-12,"interior":nominal>=1.-1.e-12}
    masks["interface"]=~(masks["air"]|masks["interior"])
    assert np.min(nominal)>=-1.e-12 and np.max(nominal)<=1.+1.e-12
    def sq(y):return float(np.vdot(y,y)/denom)
    s=sq(delta)
    t=sq(over)
    u=float(2*np.vdot(delta,over)/denom)
    err=sq(r-nominal)
    close(s+t+u,err)
    assert min(s,t,u)>-1.e-12
    # Secondary diagnostic only: separate a global multiplicative bias exactly.
    coeff=float(np.vdot(r,nominal)/denom)
    scale_loss=(coeff-1.)**2
    orthogonal=sq(r-coeff*nominal)
    close(err,orthogonal+scale_loss)
    full=dict(global_ratio=coeff,scale_loss2=scale_loss,orthogonal2=orthogonal,
              chi_rel=np.sqrt(err),fraction_rel=np.sqrt(s),fraction2=s,over2=t,cross2=u,
              a0=a0,mean_over=float(np.mean(over)),peak=float(np.max(x)),
              nominal_volume_cells=float(nominal.sum()),fraction_volume_cells=float(f.sum()),
              signed_volume_bias=float(f.sum()/nominal.sum()-1.),mass=float(x.sum()),
              mass_bias=float(x.sum()/a0/nominal.sum()-1.))
    for key,mask in masks.items():
        full[key+"_n"]=int(mask.sum())
        full[key+"_fraction2"]=sq(delta[mask])
        full[key+"_chi2"]=sq((r-nominal)[mask])
        full[key+"_over2"]=sq(over[mask])
    close(sum(full[k+"_fraction2"] for k in masks),s)
    close(sum(full[k+"_chi2"] for k in masks),err)
    return full


def primary_history():
    values=[]
    for archive in PLAN["historical"]:
        root=HERE.parent/archive
        for r in csvrows(root/"summary.csv"):
            if r["selection"]!="primary":continue
            assert r["eligible"]=="True" and float(r["clock_s"])<=210
            assert int(r["n_tp"])==6561 and r["target"] in LABEL.values() and r["arm"] in ARMS
            values.append(dict(archive=archive,target=r["target"],arm=r["arm"],step=int(r["step"]),
              eligible=r["eligible"],wall_s=float(r["clock_s"]),tp=float(r["out_tp"]),
              contrast_rel_l2=float(r["contrast_rel_l2"]),iou=float(r["iou"])))
    assert len(values)==len(set((q["archive"],q["target"],q["arm"]) for q in values))==48
    return values


def compare_records(out,work,scorer,all_states,main,steps,tables):
    history=primary_history()
    export(out/"historical_endpoints.csv",history)
    geom=[]
    bylabel={label:t for t,label in LABEL.items()}
    references={}
    for label in LABEL.values():
        a0=scorer.FRAMES[label]["epsilon"]-1.
        nominal=scorer.nominal_fraction(label,24,160)
        references[label]=nominal,a0
    for q in all_states:
        order,label,arm,idx=[q[k] for k in ("instance","target","arm","step")]
        folder=work/order/bylabel[label]/arm
        x=packet(folder/f"step{idx:02d}.npz")["x"]
        rec=fractional(x,*references[label])
        close(rec["peak"],q["peak"])
        if q["source"]=="primary":
            close(rec["chi_rel"],float(tables[order][label,"primary",arm]["contrast_rel_l2"]))
        geom.append(dict(instance=order,target=label,arm=arm,step=idx,source=q["source"],
            kind=q["kind"],fit_pp=q["fit_pp"],own_tp=q["own_tp"],accepted_s=q["accepted_s"],**rec))
    export(out/"fraction_scores.csv",geom)
    index={(r["instance"],r["target"],r["arm"],r["step"]):r for r in geom}
    coupled=[]
    for mode,points in [("primary",main),("within",[r for r in steps if r["common_within"]]),
                        ("across",[r for r in steps if r["common_across"]])]:
        for r in points:
            order,label=r["instance"],r["target"]
            arms={a:index[order,label,a,r[a+"_step"]] for a in ARMS}
            row=dict(instance=order,target=label,mode=mode)
            for a,pt in arms.items():
                for name in ("step","fraction_rel","chi_rel","own_tp","peak","mass_bias","signed_volume_bias"):
                    row[a+"_"+name]=pt[name]
                close(r[a+"_own_tp"],pt["own_tp"])
            for a in "CND":
                row[a+"_minus_B_fraction"]=arms[a]["fraction_rel"]-arms["B"]["fraction_rel"]
                row[a+"_minus_B_tp_pp"]=100*(arms[a]["own_tp"]-arms["B"]["own_tp"])
            row["wins_fraction"]=all(row[a+"_minus_B_fraction"]>0 for a in "CND")
            row["wins_tp"]=all(row[a+"_minus_B_tp_pp"]>0 for a in "CND")
            row["wins_both"]=row["wins_fraction"] and row["wins_tp"]
            coupled.append(row)
    export(out/"joint_scores.csv",coupled)
    for r in main:
        label=r["target"]
        candidates=[q for q in history if q["target"]==label]
        best=min(q["tp"] for q in candidates)
        ids=[q["archive"]+"/"+q["arm"] for q in candidates if q["tp"]==best]
        v=r["B_own_tp"]
        target=PLAN["nominal_gates"][label]
        r.update(nominal_target=target,nominal_minus_B_pp=100*(target-v),
            historical_strict_best=best,historical_strict_method=" | ".join(ids),
            best_minus_B_pp=100*(best-v),passes_nominal=r["all_eligible"] and v<target,
            passes_best=r["all_eligible"] and v<best,
            passes_full=r["passes_CNDT4"] and v<target and v<best)
    return dict(strict_all=all(r["passes_full"] for r in main),
       strict_beats_nominal_all=all(r["passes_nominal"] for r in main),
       strict_beats_history_all=all(r["passes_best"] for r in main),
       mechanism_fraction_all=all(r["wins_fraction"] for r in coupled if r["mode"]=="across"),
       mechanism_waves_all=all(r["wins_tp"] for r in coupled if r["mode"]=="across"),
       mechanism_joint_all=all(r["wins_both"] for r in coupled if r["mode"]=="across"),
       maximum_decomposition_error=max(abs(q["chi_rel"]**2-q["fraction2"]-q["over2"]-q["cross2"]) for q in geom))


def proposal_stats(out,priors):
    """Audit proposal mass and distinguish it from post-filter accepted mass."""
    g=csvrows(out/"fraction_scores.csv")
    info=[]
    first=[]
    for tag in ORDERS:
        for label in LABEL.values():
            common=[]
            for arm in "BND":
                key=(tag,label,arm)
                pts=[r for r in g if (r["instance"],r["target"],r["arm"])==key]
                a=float(pts[0]["a0"])
                qs=[r for r in priors if (r["instance"],r["target"],r["arm"])==key]
                if qs:common.append(qs[0])
                for q in qs:
                    m=q["mass"]
                    naive=q["second"]/m if m>0 else 0.
                    after=q["amplitude"]
                    r=dict(instance=tag,target=label,arm=arm,direction=q["direction"],
                       attempt=q["attempt"],tones=q["tones"],accepted=q["accepted"],
                       accepted_step=q["accepted_step"],a0=a,uncorrected=naive,
                       estimated_A=after,uncorrected_error=naive-a,corrected_error=after-a,
                       abs_error_reduction=abs(naive-a)-abs(after-a),candidate_mass=m,
                       pre_filter_mass_error=q["prior_mass_change"]/max(1.e-30,m),
                       candidate_peak=q["chi_candidate_peak"],prior_peak=q["chi_prior_peak"])
                    if q["accepted"]:
                        pt,=[p for p in pts if int(p["step"])==q["accepted_step"]]
                        assert pt["kind"]==("INR" if arm in "BN" else "fixed")
                        v=float(pt["mass"])
                        r.update(accepted_mass=v,post_filter_relative_shift=(v-m)/max(m,1.e-30),
                           accepted_peak=float(pt["peak"]),fraction_rel=pt["fraction_rel"],own_tp=pt["own_tp"])
                    else:
                        r.update(accepted_mass=None,post_filter_relative_shift=None,accepted_peak=None,
                                 fraction_rel=None,own_tp=None)
                    info.append(r)
            if len(common)==3:
                b,n,d=common
                keys=("chi_candidate_peak","mass","second","gradient2","amplitude","candidate_support")
                equal=all(b[key]==n[key]==d[key] for key in keys)
                x=dict(instance=tag,target=label,candidate_moments_equal=equal)
                for pt in (b,n,d):
                    for key in keys+("prior_mass","prior_full","prior_edge","fit_weighted_mse",
                                     "chi_displacement","applied_prior_norm","accepted"):
                        x[pt["arm"]+"_"+key]=pt[key]
                first.append(x)
    export(out/"amplitude.csv",info)
    if first:export(out/"initial_pair.csv",first)
