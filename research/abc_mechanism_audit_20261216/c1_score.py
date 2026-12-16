"""Offline-only adjudication, valid only for the complete sealed prediction list."""
from c1_run import (C,F,CC,FF,W,DATA,LOCK,EPS,LOSSES,BIASES,METHODS,KEYS,CNT,folder,
                    np,rf,pr,fl,rel,write,table,physical_load,source,json)

def n(mask):
    return int(np.count_nonzero(mask))

def frac(a,b):
    return 100*a/b if b else None

def med(a):
    return float(np.median(a)) if len(a) else None

def stats(x,label):
    v=np.percentile(x,[50,95,100]) if len(x) else [None]*3
    return {f"{label}_{p}_pct":a for p,a in zip(("median","p95","max"),v)}

def scores(d,h):
    return {**stats(d,"dU"),**stats(h,"wave"),"over1":n(d>1),"over5":n(d>5),
            "over1_pct":frac(n(d>1),len(d)),"over5_pct":frac(n(d>5),len(d))}

def compare(a,b):
    return float(np.max(np.abs(a-b)))

def history():
    """Recompute archived scores without re-optimizing either historical solver."""
    ref1=table(F/"evidence"/"classical.csv")
    ref2=table(C/"evidence"/"minimum.csv")
    rows=[]
    for key in KEYS:
        fname=f"{key}_reciprocal.npz"
        cname=f"c1_{key}_five_1_0"
        z1=rf.unpack(FF/"kits"/"input"/fname)
        z2=rf.unpack(CC/"legal"/(cname+".npz"))
        a1=rf.unpack(FF/"kits"/"prediction"/fname)
        a2=rf.unpack(CC/"pred"/(cname+".npz"))
        t1=rf.unpack(FF/"kits"/"truth"/fname)
        t2=rf.unpack(CC/"truth"/(key+".npz"))
        inp=max(compare(z1["bg"].swapaxes(0,1),z2["w"]),compare(z1["w"],z2["z"]),
                compare(z1["loads"],z2["y"]),compare(z1["hold"],z2["hold"]))
        out=max(compare(t1["q"]-t1["base"],t2["dy"]),compare(t1["held"],t2["test"]))
        assert max(inp,out)<1e-12
        raw1=next(r for r in ref1 if r["method"]=="shared-CSp" and r["key"]==key and r["front"]=="reciprocal")
        raw2=next(r for r in ref2 if r["id"]==cname)
        for version,name,y,h,refy,refh in (
            ("historical_upper_triangle","tmtt13_kit_"+fname[:-4],a1["shared-CSp_dy"],a1["shared-CSp_x"],raw1["dy"],raw1["x"]),
            ("unified_full_symmetric",cname,a2["pred"],a2["held"],raw2["med"],raw2["wave_med"])):
            d=rf.err(y,t2["dy"])
            w=rf.err(h,t2["test"])
            audit=max(abs(med(d)-float(refy)),abs(med(w)-float(refh)))
            assert audit<1e-10
            rows.append(dict(version=version,device=key,id=name,N=len(d),freq_min_Hz=z1["f"][0],
                        freq_max_Hz=z1["f"][-1],common_input_max_abs=inp,common_truth_max_abs=out,
                        archive_gap_pp=audit,**scores(d,w)))
    for version in sorted(set(r["version"] for r in rows)):
        v=[r for r in rows if r["version"]==version]
        assert len(v)==5 and sum(r["N"] for r in v)==665
        rows.append(dict(version=version,device="median_of_5_medians",id="",N=sum(r["N"] for r in v),
                    dU_median_pct=med([r["dU_median_pct"] for r in v]),
                    wave_median_pct=med([r["wave_median_pct"] for r in v]),
                    dU_max_pct=max(r["dU_max_pct"] for r in v),wave_max_pct=max(r["wave_max_pct"] for r in v)))
    write("C_history.csv",rows)

def prepare(name,j,loss):
    # Hidden channels and truth are loaded here, after checking the lock.
    z=rf.unpack(CC/"legal"/(name+".npz"))
    t=rf.unpack(CC/"truth"/(name+".npz"))
    old=rf.unpack(CC/"pred"/(name+".npz"))
    states,noise,held,dy,test=pr.circuit(610121+j)
    solver,repeated=source(610121+j)
    g=10**(-loss/10)
    audit=dict(id=name,loss_dB=loss,seed=610121+j,
               rel_clean=rel(g*states,t["W"]),rel_all_noisy=rel(g*states+noise,z["W"]),
               rel_noise=rel(noise,z["W"]-t["W"]),rel_replay_noise=rel(noise,repeated),
               rel_dU=rel(dy,t["dy"]),rel_hold=rel(g*held,t["held"]),rel_test=rel(test,z["hold"]))
    assert max(v for k,v in audit.items() if k.startswith("rel_"))<1e-10
    x=t["W"][:,[0,1,2,5]]
    z4=z["W"][:,[0,1,2,5]]
    first,second=fl.fit_lc(z["s"],x)
    label=t["W"][:,3]
    choose=rf.norm(rf.wave(first,pr.LABEL)-label)>rf.norm(rf.wave(second,pr.LABEL)-label)
    true=np.where(choose[:,None,None],second,first)
    twin=np.where(choose[:,None,None],first,second)
    T=rf.wave(true,pr.LABEL)
    A=rf.wave(twin,pr.LABEL)
    separation=rf.norm(T-A)
    H=fl.lc(z["s"])[1]
    H=np.stack([H,H[:,::-1]*[-1,1]],axis=2)
    no=pr.oplocal(rf.sym(x-z4)).max(1)
    audit.update(clean_label_abs=rf.norm(T-label).max(),ref_distance_min=separation.min(),
                 clean_both=n(fl.snorm(second)<=1),eps_violation=n(no>EPS),noise_max=no.max())
    assert audit["clean_label_abs"]<1e-9 and audit["ref_distance_min"]>1e-10
    return dict(truth=t,old=old,label=label,hold=z["hold"],solver=solver,noise=repeated,
                no=no,ref=rf.blocks(true)[-1]@H,H=H,T=T,A=A,separation=separation,truth_chart=true),audit

def direction(r,o):
    # Original categorical diagnostic at zero bias.
    def sign(m):
        v=rf.blocks(m)[-1]@r["H"]
        inner=np.sum(v.conj()*r["ref"],axis=1).real
        return inner.prod(axis=1)
    main,other=sign(o["m"]),sign(o["alt"])
    wrong=other>0
    # Under a misspecified model, use only unambiguous matching of both predictions.
    t,a,s=r["T"],r["A"],r["separation"]
    m,b=o["label_first"],o["label_other"]
    mt,ma=rf.norm(m-t)/s,rf.norm(m-a)/s
    bt,ba=rf.norm(b-t)/s,rf.norm(b-a)/s
    good=(mt<.5)&(ba<.5)&(main>0)&(other<0)
    bad=(ma<.5)&(bt<.5)&(main<0)&(other>0)
    assert not np.any(good&bad)
    return dict(wrong_exact=wrong,proxy=np.where(good,0,np.where(bad,1,-1)).astype(np.int8),
                m_true=mt,m_twin=ma,other_true=bt,other_twin=ba,
                hdot_main=main,hdot_other=other,
                label_err=rf.err(o["label_first"],r["label"]),label_alt_err=rf.err(o["label_other"],r["label"]))

def evaluate(name,j,loss,part,bp,r):
    tag=folder(part,bp)
    pred=rf.unpack(W/"pred"/tag/(name+".npz"))
    meas=rf.unpack(W/"legal"/tag/(name+".npz"))
    ref=r["truth"]
    issue=pred["issue"]
    assert np.array_equal(issue,(pred["primary"]<=1)&(pred["lower"]>1+1e-9))
    for suffix in ("","_h"):
        a=pred["adaptive"+suffix]
        b=np.where(issue[:,None,None],pred["forced4"+suffix],pred["mixed5"+suffix])
        assert compare(a,b)<1e-11
    load=physical_load(part,bp)
    assert np.array_equal(load,meas["Y4"])
    clean=10**(-loss/10)*r["solver"](load)
    assert rel(meas["lc"],clean+r["noise"][:,5])<1e-13
    # Independent check of the circuit replay through the nominal hidden-label chart.
    a,_,c,e=rf.blocks(r["truth_chart"])
    w_nom=ref["W"][:,5]
    change=(a-w_nom@c)@(load-pr.YL[:,3])@np.linalg.inv(c@load+e)
    fd_err=pr.oplocal(change-(clean-w_nom))
    assert fd_err.max()<1.e-10
    diff=pr.oplocal(rf.sym(meas["lc"]-w_nom))
    # For exact total perturbations exclude the replaced nominal noise column.
    common=pr.oplocal(rf.sym(r["noise"][:,:3])).max(1)
    eff=np.maximum(diff,common)
    vals=dict(freq_GHz=pr.GRID,issue=issue,lower=pred["lower"],primary=pred["primary"],
              receiver=r["no"],lft_check_abs=fd_err,lc_absolute_mismatch=pr.oplocal(clean-ref["W"][:,5]),effective=eff,
              **direction(r,pred))
    if bp:
        # These two exact candidates do not exist in the nominal model under mismatch.
        vals.pop("wrong_exact")
    for m in METHODS:
        vals[m]=rf.err(pred[m],ref["dy"])
        vals[m+"_h"]=rf.err(pred[m+"_h"],ref["held"])
        assert np.isfinite(vals[m]).all() and np.isfinite(vals[m+"_h"]).all()
    vals["other"]=rf.err(pred["alt_y"],ref["dy"])
    vals["other_h"]=rf.err(pred["alt_h"],ref["held"])
    d=W/"scores"/tag
    d.mkdir(parents=True,exist_ok=True)
    rf.save(d/(name+".npz"),**vals)
    return vals,pred

def check_original(name,pred,vals,old,audit,tab,aud):
    mapp={"forced4":"lc","ring":"ring","adaptive":"fallback"}
    wave_diff=max(compare(pred[m+s],old[a+s]) for m,a in mapp.items() for s in ("","_h"))
    audit.update(max_pred_abs=wave_diff,max_M_abs=compare(pred["m"],old["m"]),
                 max_alt_abs=compare(pred["alt"],old["other"]),
                 max_lower_abs=compare(pred["lower"],old["low"]),
                 issue_disagreements=n(pred["issue"]!=old["issue"]),issued=n(pred["issue"]),
                 forced_wrong=n(vals["wrong_exact"]),issued_wrong=n(vals["wrong_exact"]&pred["issue"]))
    assert max(audit[k] for k in ("max_pred_abs","max_M_abs","max_alt_abs","max_lower_abs","issue_disagreements"))<1e-9
    rows=[x for x in tab if x["id"]==name]
    a=next(x for x in aud if x["id"]==name)
    for ours,archive in (("issued","issued"),("issued_wrong","issued_wrong"),("forced_wrong","wrong"),
                         ("eps_violation","noise_violations"),("clean_both","clean_both")):
        assert int(a[archive])==audit[ours]
    check=[]
    for m,key in mapp.items():
        row=next(x for x in rows if x["method"]==key)
        for attr,v in zip(("med","q95","max","wave_med","wave_q95","wave_max"),
                          np.r_[np.percentile(vals[m],[50,95,100]),np.percentile(vals[m+"_h"],[50,95,100])]):
            check.append(abs(float(row[attr])-v))
    audit["max_archive_gap_pp"]=max(check)
    assert audit["max_archive_gap_pp"]<1e-9

def decisions(base,d):
    issue=d["issue"]
    N=issue.size
    n4=n(issue)
    n5=N-n4
    mask=d["lower"]>1+1e-9
    a=d["adaptive"]
    y=d["forced4"]
    i=(d["effective"]>EPS)
    p=d["proxy"]
    mismatch=("wrong_exact" not in d)
    out=dict(**base,N=N,exclude=n(mask),preferred_nonpassive=n(d["primary"]>1),
             issued=n4,issue_pct=frac(n4,N),decline=n5,decline_pct=frac(n5,N),
             issued_fixtures=n(issue.any(1)),lft_check_max=d["lft_check_abs"].max(),
             lc_wave_bias_max=d["lc_absolute_mismatch"].max(),raw_noise_exceeds=n(d["receiver"]>EPS),
             effective_exceeds=n(i),issued_effective_exceeds=n(i&issue),
             forced_exact_wrong=None if mismatch else n(d["wrong_exact"]),
             issued_exact_wrong=None if mismatch or not n4 else n(d["wrong_exact"]&issue),
             proxy_unresolved=n(p<0),proxy_wrong=n(p>0),
             issued_proxy_unresolved=n((p<0)&issue),issued_proxy_wrong=n((p>0)&issue),
             issued_proxy_assigned=n((p>=0)&issue),
             issued_proxy_wrong_assigned_pct=frac(n((p>0)&issue),n((p>=0)&issue)),
             issued_proxy_unresolved_pct=frac(n((p<0)&issue),n4),
             issued_exact_wrong_pct=None if mismatch else frac(n(d["wrong_exact"]&issue),n4),
             label_median_pct=med(d["label_err"][issue]),
             issued_dU_median_pct=med(y[issue]),issued_wave_median_pct=med(d["forced4_h"][issue]),
             issued_dU_p95_pct=np.percentile(y[issue],95) if n4 else None,
             issued_dU_max_pct=np.max(y[issue]) if n4 else None,
             mean_bin_reads=6-n4/N,mean_sweep_reads=6-issue.all(1).mean())
    for k in (1,5):
        out[f"issued_over{k}"]=n((y>k)&issue)
        out[f"issued_over{k}_pct"]=frac(n((y>k)&issue),n4)
        out[f"issued_over{k}_fixtures"]=n(((y>k)&issue).any(1))
        out[f"declined_still_over{k}"]=n((a>k)&~issue)
        out[f"declined_still_over{k}_pct"]=frac(n((a>k)&~issue),n5)
        out[f"declined_rescued{k}"]=n((a<=k)&(y>k)&~issue)
        out[f"declined_harmed{k}"]=n((a>k)&(y<=k)&~issue)
        out[f"policy_over{k}"]=n(a>k)
        out[f"policy_over{k}_pct"]=frac(n(a>k),N)
        assert out[f"policy_over{k}"]==out[f"issued_over{k}"]+out[f"declined_still_over{k}"]
    return out

def counts(base,index,allow,costs):
    nf=len(allow)
    N=allow.size
    count6=n(~allow.all(1))
    bins=6*N-n(allow)
    full=5*N+81*count6
    rows=[costs[(base["part"],base["bias_bp"],f"new_{j:02d}_{base['loss_dB']:02d}")] for j in index]
    return dict(**base,fixtures=nf,N=N,approved=n(allow),full_six_fixtures=count6,
                freq_total=bins,freq_mean=bins/N,freq_saved_pct=100*(1-bins/(6*N)),
                sweep_total=full,sweep_mean=full/N,sweep_saved_pct=100*(1-full/(6*N)),
                forced4_total=5*N,any_fixed5_total=6*N,
                decision_cpu_ms=1000*sum(float(r["diag_cpu_s"]) for r in rows),
                decision_wall_ms=1000*sum(float(r["diag_wall_s"]) for r in rows),
                adaptive_cpu_ms=1000*sum(float(r["cpu_s"]) for r in rows))

def paired_support(base,d,before):
    # Secondary paired decomposition. No change to predictions or release decisions.
    exact=before["issue"]
    mask=d["issue"]
    both=mask & exact
    row=dict(**base,N=mask.size,shared=n(both),new_issue=n(mask&~exact),lost_issue=n(exact&~mask),
             stayed_declined=n(~mask&~exact),fixtures_common=n(both.any(1)))
    for thr in (1,5):
        old=before["forced4"]>thr
        new=d["forced4"]>thr
        row.update({f"old_over{thr}":n(both&old),f"new_over{thr}":n(both&new),
                    f"worsened{thr}":n(both&new&~old),f"recovered{thr}":n(both&old&~new),
                    f"new_issue_over{thr}":n(mask&~exact&new),f"lost_issue_over{thr}":n(exact&~mask&old),
                    f"worsened{thr}_fixtures":n((both&new&~old).any(1))})
        assert n(mask&new)==row[f"new_over{thr}"]+row[f"new_issue_over{thr}"]
    return row

def cost_summary(fit):
    rows=[]
    for m in METHODS:
        v=[r for r in fit if r["method"]==m]
        assert len(v)==756
        fields=("N","gn_steps","chart_current","chart_trial","gn_reject","gn_no_step",
                "cert_wave","pred_wave","fwd_blocks","timeout")
        rows.append(dict(method=m,settings=len(v),
            **{k:sum(int(x[k]) for x in v) for k in fields},
            **{k:sum(float(x[k]) for x in v) for k in ("cpu_s","wall_s","diag_cpu_s","diag_wall_s")},
            max_rss_MiB_process=max(float(x["rss_MiB_process_max"]) for x in v)))
    write("C1_cost_totals.csv",rows)

def score():
    if not LOCK.exists():
        raise RuntimeError("Run fit first")
    locked=json.loads(LOCK.read_text())
    ids={(x["part"],x["bias_bp"],x["id"]):x for x in locked["files"]}
    assert len(ids)==len(locked["files"])==len(BIASES)*36
    for part,bp in BIASES:
        for name,j,loss in pr.names():
            z=ids[part,bp,name]
            assert z["path"]==f"pred/{folder(part,bp)}/{name}.npz" and z["n"]==81
            assert (W/z["path"]).exists()
    CNT.reset()
    tab=table(C/"evidence"/"new.csv")
    aud=table(C/"evidence"/"new_audit.csv")
    fit=table(W/"fit_cost.csv" if (W/"fit_cost.csv").exists() else DATA/"C1_fit_cost.csv")
    costs={(a["part"],int(a["bias_bp"]),a["id"]):a for a in fit if a["method"]=="adaptive"}
    assert len(costs)==len(ids)
    cost_summary(fit)
    refs={}
    origin={}
    common=[]
    audit=[]
    for name,j,loss in pr.names():
        refs[name],a=prepare(name,j,loss)
        audit.append(a)
    byname={z["id"]:z for z in audit}
    accepted,tail,sweep,items,example,paired=[],[],[],[],[],[]
    for part,bp in BIASES:
        for loss in LOSSES:
            base=dict(part=part,bias_bp=bp,bias_pct=bp/100,loss_dB=loss)
            rr=[]
            for j in range(12):
                name=f"new_{j:02d}_{loss:02d}"
                r=refs[name]
                vals,pred=evaluate(name,j,loss,part,bp,r)
                assert n(vals["issue"])==ids[part,bp,name]["issued"]
                if bp==0:
                    check_original(name,pred,vals,r["old"],byname[name],tab,aud)
                    assert compare(pred["mixed5"],pred["known5"])==0
                rr.append(vals)
                sweep.append(counts(dict(**base,id=name),[j],vals["issue"][None,:],costs))
            d={k:np.stack([o[k] for o in rr]) for k in rr[0]}
            if bp==0:
                origin[loss]=d
            else:
                common.append(paired_support(base,d,origin[loss]))
                assert compare(origin[loss]["ring"],d["ring"])==0
                assert compare(origin[loss]["ring_h"],d["ring_h"])==0
            accepted.append(decisions(base,d))
            issue=d["issue"]
            sweep.append(counts(dict(**base,id="all"),range(12),issue,costs))
            for group,g in [("all",np.ones_like(issue)),("issued",issue),("declined",~issue)]:
                for method in METHODS:
                    y=d[method]
                    h=d[method+"_h"]
                    vals=[]
                    hv=[]
                    for j in range(12):
                        use=g[j]
                        a=y[j,use]
                        b=h[j,use]
                        if len(a):
                            vals.append(med(a))
                            hv.append(med(b))
                        items.append(dict(**base,id=f"new_{j:02d}_{loss:02d}",subset=group,
                                    method=method,N=len(a),**scores(a,b)))
                    tail.append(dict(**base,subset=group,method=method,N=n(g),N_fixtures=len(vals),
                                **scores(y[g],h[g]),**stats(vals,"fixture_dU"),**stats(hv,"fixture_wave")))
                for first,other in [("adaptive","ring"),("adaptive","forced4"),("mixed5","ring"),("known5","mixed5")]:
                    diffs=np.array([med(d[first][j,g[j]])-med(d[other][j,g[j]]) for j in range(12) if g[j].any()])
                    paired.append(dict(**base,subset=group,candidate=first,comparison=other,N_fixtures=len(diffs),
                                       win=n(diffs< -1e-10),tie=n(abs(diffs)<=1e-10),loss=n(diffs>1e-10),
                                       median_difference_pp=med(diffs)))
            if n(issue):
                k=np.argmax(np.where(issue,d["forced4"],-np.inf))
                j,m=np.unravel_index(k,issue.shape)
                row=dict(**base,id=f"new_{j:02d}_{loss:02d}",freq_GHz=pr.GRID[m],zero_based_bin=m)
                for key in ("lower","primary","receiver","effective","proxy","label_err","forced4","forced4_h",
                            "other","other_h","ring","mixed5","known5"):
                    row[key]=d[key][j,m]
                example.append(row)
        if bp==0:
            assert [a["issued"] for a in accepted]==[835,271,0]
            assert sum(a["issued_wrong"]+a["eps_violation"] for a in audit)==0
            print("C1 anchor",sum(a["issued"] for a in audit),"max pred abs",max(a["max_pred_abs"] for a in audit),flush=True)
            write("C_anchor.csv",audit)
    for name,rows in [("acceptance",accepted),("tail",tail),("sweep_cost",sweep),("fixture",items),
                      ("examples",example),("paired",paired),("common",common)]:
        write("C_"+name+".csv",rows)
    history()
    print("C1 verified 12 fixtures, 36 measurements,",len(ids),"sealed settings,",
          81*len(ids),"paired readout positions",flush=True)
