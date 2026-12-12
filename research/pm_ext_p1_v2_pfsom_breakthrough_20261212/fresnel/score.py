"""Offline verification of measured and nominal scores. Never put this in the online bundle."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
from pathlib import Path
import sys, json, csv
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=Path(os.environ.get("FRESNEL_SEALS",ROOT/".artifacts"/HERE.parent.name/HERE.name))
AUDIT=ROOT/"research/port_maxwell_full_audit_remediation_20261211"
OLD=ROOT/".artifacts/port_maxwell_gpu_fresnel_20261207"
EV=HERE/"evidence"
PROTOCOLS=("angles","main")
CASES=("target-01","target-03")
VIEW="iop_processed"
GROUPS=("cross_only","in_pp","in_tp","out_pp","out_tp")
sys.path.insert(0,str(AUDIT))
from d_fresnel_audit import (read_json, read_npz, write_csv, raw_target, volume_scores,
    TARGETS, FRAMES, cached_fractions, align_wave, scores_by_group, wave_scores, expected_design)


def manifest(protocol):
    meta=read_json(OUT/protocol/"manifest.json")
    meta["files"]=list(meta["files"])
    return meta


def arms():
    return tuple(manifest("main")["arms"])


def check_seals():
    handlers=arms()
    assert handlers[0]=="dbim" and len(handlers)>1
    cards=[]
    for protocol in PROTOCOLS:
        root=OUT/protocol
        cfg=manifest(protocol)
        run=read_json(root/"complete.json")
        assert cfg["protocol"]==protocol and tuple(cfg["arms"])==handlers
        assert tuple(cfg["targets"])==CASES and run["status"]=="sealed"
        cards.append(run["device"])
        for name in ("check_metric.py","profile_metric.py","remote.py"):
            assert name in cfg["files"] and (HERE/name).is_file()
        for case in CASES:
            folder=root/case
            init=read_npz(folder/"initial.npz")["material"]
            pre=read_json(folder/"shared.json")
            assert init.shape==(2,24,24,24) and np.isfinite(init).all()
            assert (folder/"score_only.npz").is_file() and (folder/"test.json").is_file()
            for arm in handlers:
                p=folder/arm
                rec=read_json(p/"fit.json")
                assert rec["arm"]==arm and rec["case"]==case
                assert rec["selected_s"]<cfg["budget"]==rec["budget"] and rec["rho"]<=1.e-5
                assert rec["shared_s"]==pre["charged_s"]
                fit=read_npz(p/"training.npz")
                x=fit["material"]
                assert x.shape==(2,24,24,24)
                assert np.all((x>=0)&(x<=7)) and np.all(x[1]==0)
                assert np.isfinite(fit["waveform"]).all()
                if rec["log"]:
                    z=read_npz(p/"path.npz")["x"]
                    assert len(z)==len(rec["log"]) and np.array_equal(z[0],init[0])
                    assert all(np.diff([r["meta"]["fit_objective"] for r in rec["log"]])<0)
                    if rec["selected_step"]>=0:
                        assert np.array_equal(z[rec["selected_step"]],x[0])
                for n in ([24,48] if protocol=="main" else [24]):
                    w=read_npz(p/f"prediction{n}.npz")
                    r=read_json(p/f"readout{n}.json")
                    assert r["arm"]==arm and r["case"]==case and r["grid"]==n
                    assert r["rho"]<=1.e-5
                    assert np.isfinite(w["waveform"]).all()
                    assert len(w["keys"])==len(w["waveform"])==(
                        (45927 if n==24 else 6561) if protocol=="main" else 538)
    assert len(set(cards))==1
    return cards[0]


def roles(keys):
    tx=keys[:,1]==0
    rx=keys[:,3]%60==0
    return np.select([tx&rx,tx,rx],["both","source","receiver"],default="training")


def spectrum(raw):
    h=raw["born_gram"]
    assert h.shape==(216,216)
    s,u=np.linalg.eigh((h+h.T)/2)
    s,u=np.sqrt(np.maximum(s[::-1],0)),u[:,::-1]
    assert s[0]>0
    return s,u


def project(x,ref,s,u):
    # The block indicator has unit norm. It contributes 1/8 at each of 64 sites.
    d=x.astype(np.float64)-ref
    target=np.vdot(ref,ref).real
    total=np.vdot(d,d).real/target
    a=d.reshape(6,4,6,4,6,4).sum(axis=(1,3,5)).ravel()/8
    b=(u.T@a)**2/target
    strong=s>.10*s[0]
    weak=(s>1.e-6*s[0])&~strong
    dark=~(strong|weak)
    outside=total-np.vdot(a,a).real/target
    close=float(abs(total-b.sum()-outside))
    assert close<1.e-11 and outside>=-1e-12
    return dict(projected_rel_l2=np.sqrt(total),strong_abs=b[strong].sum(),weak_abs=b[weak].sum(),
                unres_abs=b[dark].sum(),outside_block_abs=outside,
                weak_share=b[weak].sum()/max(total,1e-30),strong_count=int(strong.sum()),
                weak_count=int(weak.sum()),unres_count=int(dark.sum()),material_closure=close)


def receive(key, y, fit, scores):
    # One small left-singular factorization per actual receiver mask, shared across arms.
    responses=list(fit)+["data"]
    R=np.column_stack([fit[k]["waveform"]-y for k in fit]+[y])
    accum=np.zeros((3,len(responses)))
    counts=np.zeros(3,dtype=int)
    for f in np.unique(key[:,0]):
        obs=key[:,0]==f
        k,r=key[obs],R[obs]
        G=scores[f"gram_{f}"]
        angles=scores[f"angles_{f}"]
        _,uid=np.unique(k[:,1:3],axis=0,return_inverse=True)
        for j in np.unique(uid):
            mask=uid==j
            a=np.searchsorted(angles,k[mask,3])
            assert np.array_equal(angles[a],k[mask,3])
            v,U=np.linalg.eigh(G[np.ix_(a,a)])
            p=v>.01*v[-1]
            w=(v>np.finfo(float).eps*len(v)*v[-1])&~p
            amp=np.abs(U.conj().T@r[mask])**2
            for i,m in enumerate((p,w,~(p|w))):
                counts[i]+=int(m.sum())
                accum[i]+=amp[m].sum(axis=0)
    total=(abs(R)**2).sum(axis=0)
    power=total[-1]
    details={}
    for j,name in enumerate(responses):
        a,b,c=accum[:,j]
        gap=abs(total[j]-a-b-c)/power
        assert gap<1.e-10
        details[name]=dict(rx_strong_abs=a/power,rx_weak_abs=b/power,rx_unres_abs=c/power,
            rx_weak_share=b/max(total[j],1e-30),rx_strong_count=counts[0],rx_weak_count=counts[1],
            rx_unres_count=counts[2],rx_closure=gap,rx_total=total[j]/power)
    return details


def counts(ledger):
    return {key:sum(row.get(key,0) for row in ledger.values())
            for key in ("active_rhs_mvp","fp64_rhs_mvp","padded_rhs_mvp","fp64_padded_rhs_mvp")}


def edge_costs(x,aux,arm):
    # Diagnostic only. It is evaluated at the entire accepted trajectory, never used to select an endpoint.
    if "gate_0" not in aux:
        return {}
    z=x.astype(np.float64)
    cols = [z]+[np.diff(z,axis=k) for k in range(3)]
    raw,weighted,total,count,high = 0.,0.,0.,0,0
    delta=[]
    for j,col in enumerate(cols):
        g=aux[f"gate_{j}"]
        c=(5.e-5 if j==0 else 1.e-3)/z.size
        t=col**2
        u=g*t
        if arm=="root":
            rho=2*t/(1+np.sqrt(1+u))
        else:
            rho=np.where(g>0,np.log1p(u)/np.where(g>0,g,1.),t)
        raw+=c*t.sum()
        weighted+=c*rho.sum()
        total+=u.sum()
        count+=u.size
        high+=(u>=1).sum()
        delta.append(u.ravel())
    assert weighted<=raw+1e-14
    u=np.concatenate(delta)
    return dict(prior_raw=.5*raw,prior_gated=.5*weighted,
                prior_relative_decrease=1-weighted/raw if raw>0 else 0.,
                gate_argument_mean=total/count,gate_argument_max=u.max(),
                gate_argument_q99=np.quantile(u,.99),gate_at_least_one=int(high),
                active_rows=count)


def paired(protocol,label,base,raw,xref,fitmask):
    """Paired material and complex-wave distances before collapsing to scalar scores."""
    key=raw["keys"]
    paths=[base/arm for arm in ("dbim","root")]
    stop=[read_json(p/"fit.json")["selected_step"] for p in paths]
    x=[read_npz(p/"training.npz")["material"][0].astype(float) for p in paths]
    scale=np.linalg.norm(xref)
    matched=min(stop)
    delta_same=None
    if matched>=0:
        a,b=[read_npz(p/"path.npz")["x"][matched].astype(float) for p in paths]
        delta_same=np.linalg.norm(a-b)/scale
    tags=dict(protocol=protocol,target=label,dbim_step=stop[0],root_step=stop[1],
              material_delta=np.linalg.norm(x[0]-x[1])/scale,
              common_step=matched,common_delta=delta_same,max_chi_delta=np.max(abs(x[0]-x[1])))
    groups=[("training",24,fitmask)]
    if protocol=="main":
        groups += [(g,24,raw["group"]==g) for g in GROUPS]
        groups += [("out_tp",48,raw["group"]=="out_tp")]
    else:
        pos=(raw["group"]=="fit_pp")&(key[:,0]==4000)
        which=roles(key)
        groups += [(g,24,pos&(which==g)) for g in ("receiver","source","both")]
    records=[]
    saved={}
    for g,n,mask in groups:
        k=key[mask]
        y=raw[VIEW][mask]
        fname="training.npz" if g=="training" else f"prediction{n}.npz"
        if fname not in saved:
            saved[fname]=[read_npz(p/fname) for p in paths]
        a,b=[align_wave(t,k) for t in saved[fname]]
        ref=np.linalg.norm(y)
        ra,rb,delta=np.linalg.norm(a-y)/ref,np.linalg.norm(b-y)/ref,np.linalg.norm(a-b)/ref
        assert abs(rb-ra)<=delta+1.e-13
        records.append(dict(**tags,group=g,grid=n,count=len(y),dbim=ra,root=rb,
                       root_minus_dbim=rb-ra,wave_delta_over_observed=delta))
    return records


def main():
    device=check_seals()
    EV.mkdir(exist_ok=True)
    all_rows={k:[] for k in ("main","angles","trajectory","waves","receiver_partition",
                              "spectrum","accounting","operators","events","paired","cross_projection","cost")}
    def append(key,**values):
        all_rows[key].append(values)
    manifests={protocol:manifest(protocol) for protocol in PROTOCOLS}
    for protocol in PROTOCOLS:
        root=OUT/protocol
        for case in CASES:
            label=TARGETS[case]
            base=root/case
            raw=raw_target(OLD,label)
            ref=cached_fractions(label,24,160,"figure")
            eps=FRAMES[label]["epsilon"]
            xref=(eps-1)*ref
            fitmask=raw["group"]=="fit_pp"
            if protocol=="angles":
                idx=fitmask&(raw["keys"][:,0]==4000)
                ang=roles(raw["keys"])
                fitmask=idx&(ang=="training")
                design=raw["keys"][idx&~fitmask]
            else:
                design=expected_design(raw)
            k=raw["keys"][fitmask]
            y=raw[VIEW][fitmask]
            score=read_npz(base/"score_only.npz")
            test=read_json(base/"test.json")
            s,u=spectrum(score)
            append("operators",target=label,protocol=protocol,device=device,
                   **{a:b for a,b in test.items() if a!="tangent"},**test["tangent"])
            for j,ss in enumerate(s):
                append("spectrum",protocol=protocol,target=label,index=j+1,sigma=ss,relative=ss/s[0])
            pre=read_json(base/"shared.json")
            src=read_npz(OLD/"online_verified"/VIEW/(case+"_fit.npz"))
            use=np.ones(len(src["keys"]),dtype=bool)
            if protocol=="angles":
                use=(src["keys"][:,0]==4000)&(roles(src["keys"])=="training")
            assert np.array_equal(src["keys"][use],k)
            assert np.array_equal(src["waveform"][use],y)
            all_fit={a:read_npz(base/a/"training.npz") for a in arms()}
            assert all(np.array_equal(t["keys"],k) for t in all_fit.values())
            rx=receive(k,y,all_fit,score)
            all_rows["paired"].extend(paired(protocol,label,base,raw,xref,fitmask))
            if protocol=="main":
                h1_s,h1_u=spectrum(read_npz(OUT/"angles"/case/"score_only.npz"))
                for key in arms():
                    append("cross_projection",target=label,method=key,diagnostic="main_material_in_H1_basis",
                           **project(all_fit[key]["material"][0],xref,h1_s,h1_u))
            for a,block in rx.items():
                append("receiver_partition",protocol=protocol,target=label,method=a,**block)
            for arm in arms():
                tag=dict(protocol=protocol,target=label,method=arm)
                folder=base/arm
                fit=all_fit[arm]
                meta=read_json(folder/"fit.json")
                train=wave_scores(fit["waveform"],y)
                x=fit["material"][0].astype(np.float64)
                coarse=read_npz(folder/"prediction24.npz")
                assert np.array_equal(design,coarse["keys"])
                assert abs(train["relative_l2"]-meta["train_relative"])<1e-6
                geom=volume_scores(x,ref,eps,(160/24)**3)
                parts=project(x,xref,s,u)
                assert abs(geom["contrast_rel_l2"]-parts["projected_rel_l2"])<1e-10
                read24=read_json(folder/"readout24.json")
                row=dict(**tag,observation_id=f"fresnel3d_{label}_{VIEW}",device=device,
                         fit_n=train["n"],fit_rel_l2=train["relative_l2"],**geom,**parts,**rx[arm],
                         interior_rel_l2=geom["inside_epsilon_rmse"]/(eps-1),peak_chi=float(x.max()),
                         budget=meta["budget"],selected_step=meta["selected_step"],stop=meta["stop"],
                         selected_s=meta["selected_s"],fit_s=meta["fit_seconds"],shared_s=meta["shared_s"],
                         exclusive_s=meta["exclusive_s"],fit_residual=meta["rho"],read24_s=read24["seconds"],
                         read24_residual=read24["rho"],metric_s=meta["diagnostic"].get("metric_s",0))
                for key,value in meta["diagnostic"].items():
                    if not isinstance(value,list):
                        row["design_"+key]=value
                aux=read_npz(folder/"profile.npz") if (folder/"profile.npz").is_file() else {}
                row.update(edge_costs(x,aux,arm))
                if meta["log"]:
                    z=read_npz(folder/"path.npz")["x"]
                    for j,(a,event) in enumerate(zip(z,meta["log"])):
                        params=event["meta"]
                        append("trajectory",**tag,step=j,paid=event["accepted"],time_s=event["clock"],
                               objective=params["fit_objective"],train=params["weighted_fit_relative_l2"],
                               rho=params["original_vie_residual_max"],**project(a,xref,s,u),
                               **edge_costs(a,aux,arm),
                               **volume_scores(a.astype(float),ref,eps,(160/24)**3))
                for event in meta["history"]:
                    append("events",**tag,**{name:value for name,value in event.items() if not isinstance(value,dict)})
                charges=[("shared",pre["charged_s"],pre["mvp_ledger"]),
                         ("fit",meta["exclusive_s"],meta["training_ledger"]),
                         ("readout24",read24["seconds"],read24["ledger"])]
                if protocol=="angles":
                    for g in ("receiver","source","both"):
                        use=idx&(ang==g)
                        val=wave_scores(align_wave(coarse,raw["keys"][use]),raw[VIEW][use])
                        row[g]=val["relative_l2"]
                        row[g+"_n"]=val["n"]
                        append("waves",**tag,group=g,grid=24,frequency_MHz=4000,**val)
                else:
                    fine=read_npz(folder/"prediction48.npz")
                    read48=read_json(folder/"readout48.json")
                    assert np.array_equal(fine["keys"],raw["keys"][raw["group"]=="out_tp"])
                    charges.append(("readout48",read48["seconds"],read48["ledger"]))
                    row.update(read48_s=read48["seconds"],read48_residual=read48["rho"])
                    denom=np.linalg.norm(raw[VIEW][raw["group"]=="out_tp"])
                    row["fine_coarse_over_observed"]=float(np.linalg.norm(
                        fine["waveform"]-align_wave(coarse,fine["keys"]))/denom)
                    for n,arr,groups in ((24,coarse,GROUPS),(48,fine,("out_tp",))):
                        for data in scores_by_group(arr,raw,VIEW,groups):
                            append("waves",**tag,grid=n,**data)
                            if data["frequency_MHz"]=="pooled":
                                row[f'{data["group"]}_{n}']=data["relative_l2"]
                for phase,t,ledger in charges:
                    append("accounting",**tag,phase=phase,wall=t,**counts(ledger))
                row["total_s"]=sum(t for phase,t,l in charges)
                row["fit_mvp"]=sum(counts(l)[v] for _,_,l in charges[:2] for v in ("active_rhs_mvp","fp64_rhs_mvp"))
                append(protocol,**row)
                print(protocol,label,arm,"weak",round(parts["weak_abs"],6),
                      "holdout",round(row.get("receiver",row.get("out_tp_24")),6))
    for protocol in PROTOCOLS:
        for case in CASES:
            rows=[r for r in all_rows[protocol] if r["target"]==TARGETS[case]]
            shared=rows[0]["shared_s"]
            expense=shared+sum(r["exclusive_s"] for r in rows)
            coarse=sum(r["read24_s"] for r in rows)
            fine=sum(r.get("read48_s",0) for r in rows)
            append("cost",protocol=protocol,target=TARGETS[case],shared_s=shared,
                   training_shared_once=expense,readout24_s=coarse,readout48_s=fine,
                   physical_sum_s=expense+coarse+fine,charged_sum_s=sum(r["total_s"] for r in rows))
    for key,rows in all_rows.items():
        write_csv(EV/(key+".csv"),rows)
    for protocol in PROTOCOLS:
        manifests[protocol]["run"]=read_json(OUT/protocol/"complete.json")
    manifests["main"]["continuation"] = dict(
        script="resume_main.py",
        reason="the 4-cubed single-tone unit test was given interleaved frequencies",
        changed="small self-test only, use first tone before selecting 73 rows",
        original_target_01="both trained materials and all 24/48 predictions retained unchanged",
        elapsed_scope="complete.json clock covers the resumed process only; each fit and readout has its own receipt")
    (EV/"online.json").write_text(json.dumps(manifests,indent=2)+"\n")
    with (AUDIT/"evidence/d_fresnel_summary.csv").open() as h:
        reference=[r for r in csv.DictReader(h) if r["arm"]=="dbim_continuation" and r["target"] in
                   {TARGETS[k] for k in CASES}]
    write_csv(EV/"reference.csv",reference)


if __name__=="__main__":
    main()
