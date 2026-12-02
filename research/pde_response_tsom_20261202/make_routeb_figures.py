"""Render paid trajectories, same-color material panels and layered mechanism plots."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from routeb_data import _on_grid, load_score_references, load_training, training_roster
from routeb_tables import HERE, rows, off_rows, SEEDS

OUT = HERE/"figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42, "axes.titleweight":"bold"})
ORDER=("fourier_hard","pde_hard","fourier_soft","pde_soft","classic_hard","nie_native","som","dbim")
COLORS={"fourier_hard":"#1b5f9a","pde_hard":"#d25440","fourier_soft":"#4686aa",
        "pde_soft":"#e58d54","classic_hard":"#686f78","nie_native":"#399487","som":"#844a9a",
        "dbim":"#222a46","implicit_pde_hard":"#6c5199","a_metric_hard":"#1c9d80",
        "explicit_fourier_hard":"#3862a5"}
NAMES={"fourier_hard":"Fourier Hard","pde_hard":"PDE Hard","fourier_soft":"Fourier Soft","pde_soft":"PDE Soft",
       "classic_hard":"Classic Hard","nie_native":"NIE","som":"SOM","dbim":"DBIM",
       "implicit_pde_hard":"PDE implicit","a_metric_hard":"Route A Gram","explicit_fourier_hard":"Fourier explicit"}


def save(fig, key):
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"{key}.{ext}",dpi=240,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def operator():
    fig, (ax,bx) = plt.subplots(1,2,figsize=(9,3.3),layout="constrained")
    for (color,label), (_, data) in zip(
            (("#0b6987","Austria 4"),("#814562","Austria 7"),("#479768","6λ multi-ring"),
             ("#d35745","4λ cavity")),off_rows("layer1")):
        rr=[r for r in data["rows"] if r["arm"]=="pde9" and r["reference"]=="oracle"]
        x=[r["gamma_times_L"] for r in rr]
        ax.plot(x,[r["seed_defect"] for r in rr],marker="o",ms=4,c=color,label=label)
        bx.plot(x,[r["response_error"] for r in rr],marker="o",ms=4,c=color,label=label)
    ax.axhline(1,color=".6",ls=":",lw=1)
    ax.set(ylabel=r"$\Vert (I-AP)F_c \Vert_F / \Vert F_c\Vert_F$",xlabel=r"Auxiliary loss $\gamma L$",title="Defect in the original Maxwell operator")
    bx.set(ylabel=r"$\Vert (P-A^{-1}) F_c\Vert_F / \Vert A^{-1} F_c \Vert_F$",xlabel=r"Auxiliary loss $\gamma L$",title="Deviation from the exact response")
    bx.legend(frameon=False,ncol=2,fontsize=8)
    save(fig,"operator_loss")


def mechanism():
    dat=rows(HERE/"LAYER2_OBJECT_SUMMARY.csv")
    fig,axs=plt.subplots(2,2,figsize=(9.1,5.1),sharex=True,layout="constrained")
    columns=(("relative_cie_state","Weighted-state ratio"),("material_interior_nrmse","Target-interior readout ratio"))
    palette={"oracle":"#5a8fac","early":"#d26343"}
    weights=np.arange(len(SEEDS))
    for a0,kind in enumerate(("Hard","Soft")):
        for b0,(metric,title) in enumerate(columns):
            ax=axs[a0,b0]
            for i,ref in enumerate(("oracle","early")):
                selected={r["seed"]:r for r in dat if r["channel"]==kind and r["arm"]=="pde9" and r["reference"]==ref}
                ax.bar(weights+(.32*i-.16),[float(selected[seed][metric]) for seed in SEEDS],.31,
                       color=palette[ref],label="Oracle material" if ref=="oracle" else "Paid early material")
            ax.axhline(1,color=".3",lw=1,ls="--")
            if b0==0:
                ax.axhline(.9,color=".6",lw=.7,ls=":")
            ax.set_xticks(weights,("Low Fourier","Annular","Projected residual","Full residual"),rotation=20)
            ax.set_title(kind+" · "+title)
            ax.set_ylabel("PDE / equal-rank Fourier")
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,fontsize=8,loc="outside upper center",ncols=2)
    save(fig,"reference_sensitivity")


def full_spectrum():
    items=list((HERE/"development/full_schur").glob("*.npz"))
    if not items:
        return
    fig,axs=plt.subplots(1,len(items),figsize=(3.4*len(items),3.35),squeeze=False,layout="constrained")
    for a,f in zip(axs[0],sorted(items)):
        with np.load(f,allow_pickle=False) as value:
            for side in ("hard","soft"):
                for method,c in (("fourier","#1b5f9a"),("pde9","#d25440"),("exact","#79539a")):
                    y=value[f"early_{method}_{side}"]
                    a.semilogy(np.linspace(0,1,len(y)),np.maximum(y,1e-20),c=c,
                               ls="-" if side=="hard" else "--",label=f"{method} {side}",lw=1.25)
        a.set(xlabel="Eigenvalue quantile",title=f.stem.replace("__full10","").replace("_"," "))
    axs[0,0].set_ylabel("Real material Schur eigenvalue")
    axs[0,-1].legend(frameon=False,fontsize=6)
    save(fig,"full_material_schur")


def panel(queue, ids, name, contrast_max=None):
    scores=rows(HERE/"scoring"/queue/"selected_metrics.csv")
    if not scores:
        return
    sel={(r["observation_id"],r["arm"]):r for r in scores
         if r["criterion"]=="full_paid" and r["comparison"]=="all" and r["status"]=="verified"}
    ids=[k for k in ids if any((k,a) in sel for a in ORDER)]
    if not ids:
        return
    has_truth=queue!="fresnel"
    arm_labels=(("truth",)+ORDER if has_truth else ORDER)
    fig,axs=plt.subplots(len(ids),len(arm_labels),figsize=(1.50*len(arm_labels),1.62*len(ids)),
                         squeeze=False,layout="constrained")
    for row,case_id in enumerate(ids):
        case=load_training(case_id)
        reference=load_score_references(case_id)[0] if has_truth else None
        for col,arm in enumerate(arm_labels):
            ax=axs[row,col]
            if row==0:
                ax.set_title(NAMES.get(arm,"Reference"),fontsize=8)
            info=sel.get((case_id,arm))
            if arm=="truth":
                image=reference
            elif info is not None:
                with np.load(HERE/"online"/case_id/(arm+".npz"),allow_pickle=False) as data:
                    image=data["candidate_chi"][int(info["candidate_index"])].reshape(case.shape)
            else:
                image=np.full(case.shape,np.nan)
            vmax=contrast_max or case.upper
            raster=ax.imshow(image,cmap="magma",vmin=0,vmax=vmax,origin="lower",interpolation="nearest")
            ax.set(xticks=[],yticks=[])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if col==0:
                label=case_id.replace("austria_","").replace("fresnel_2005_","").replace("fresnel_2001_","")
                ax.set_ylabel(label.replace("__","\n"),fontsize=6)
            if info:
                if has_truth and info.get("rel_l2"):
                    legend=f'L2 {float(info["rel_l2"]):.2f}'
                elif info.get("held_source_rel"):
                    legend=f'Held Tx {float(info["held_source_rel"]):.2f}'
                    if info.get("held_receiver_rel"):
                        legend+=f' / Rx {float(info["held_receiver_rel"]):.2f}'
                else:
                    legend=f'Train {float(info["train_rel"]):.2f}'
                ax.text(.5,-.035,legend,ha="center",va="top",transform=ax.transAxes,fontsize=6.5)
    bar=fig.colorbar(raster,ax=axs[:,-1],fraction=.09,shrink=.73,pad=.03)
    bar.set_label(r"Real contrast $\chi$")
    save(fig,name)


def convergence():
    ids=("austria_eps4_400MHz","austria_eps3p5_400MHz_limited180",
         "va1_hold_011__full10","fresnel_2005_FoamTwinDielTM_6GHz__interleaved")
    relevant=("fourier_hard","pde_hard","implicit_pde_hard","a_metric_hard","fourier_soft","pde_soft")
    fig,axs=plt.subplots(2,4,figsize=(13.4,5.9),layout="constrained")
    for col,case_id in enumerate(ids):
        title=("Austria εr=4","Austria 180°","Part 1 cavity","Fresnel Twin 6 GHz")[col]
        for arm in relevant:
            p=HERE/"development/online"/case_id/(arm+".json")
            if not p.is_file():
                continue
            d=json.loads(p.read_text())
            aud=[q for q in d["audits"] if q["qualified"] and q["within_wall_budget"]]
            time=[q["elapsed_wall_s"]+d["observation_load_s"] for q in aud]
            auc=[q["train_res"] for q in aud]
            axs[0,col].plot(time,auc,marker=".",color=COLORS[arm],ms=3,lw=1.3,label=NAMES[arm])
            with np.load(p.with_suffix(".npz"),allow_pickle=False) as data:
                stages=data["update_stage"]
                values=data["aux_joint"]
                for s in np.unique(stages):
                    idx=stages==s
                    if len(values[idx])>0:
                        normalized=values[idx]/max(values[idx][0],1e-30)
                        axs[1,col].plot(data["update_wall_s"][idx]+d["observation_load_s"],normalized,
                                        c=COLORS[arm],lw=1.1,label=NAMES[arm] if s==0 else None)
        axs[0,col].set_title(title)
        axs[1,col].set_xlabel("Paid wall s")
    axs[0,0].set_ylabel("Original Maxwell train residual")
    axs[1,0].set_ylabel("Auxiliary objective / first stage update")
    axs[0,0].legend(frameon=False,fontsize=6)
    save(fig,"mac_paid_trajectories")


def macro():
    cid="austria_eps4_400MHz"
    arms=("fourier_hard","pde_hard","fourier_soft","pde_soft")
    fig,axs=plt.subplots(4,4,figsize=(6.7,6.0),layout="constrained")
    for j,arm in enumerate(arms):
        p=HERE/"online"/cid/(arm+".json")
        rr=json.loads(p.read_text())
        with np.load(p.with_suffix(".npz"),allow_pickle=False) as a:
            ids=[0]+[max((x["candidate_index"] for x in rr["audits"] if x["stage"]==s),default=0) for s in range(3)]
            for i,(ax,k) in enumerate(zip(axs[j],ids)):
                color=ax.imshow(a["candidate_chi"][k].reshape(32,32),cmap="magma",vmin=0,vmax=20,origin="lower")
                ax.set(xticks=[],yticks=[])
                if i==0:
                    ax.set_ylabel(NAMES[arm])
                if j==0:
                    ax.set_title("Start" if i==0 else f"Stage {i}")
                step=rr["audits"][k]["step"]
                ax.text(.5,-.02,f"{step} updates",ha="center",va="top",transform=ax.transAxes,fontsize=6)
    fig.colorbar(color,ax=axs[:,-1],shrink=.8,label=r"$\chi$")
    save(fig,"austria_macro_path")


def material_time():
    pairs=(("austria","austria_eps4_400MHz"),("austria","austria_eps3p5_400MHz_limited180"),
           ("part1","va1_hold_011__full10"))
    pairs=[p for p in pairs if (HERE/"scoring"/p[0]/"summary.json").is_file()]
    if not pairs:
        return
    fig,axs=plt.subplots(1,len(pairs),figsize=(4.1*len(pairs),3.3),squeeze=False,layout="constrained")
    for ax,(queue,cid) in zip(axs[0],pairs):
        case=load_training(cid)
        m0=load_score_references(cid)[0]
        for arm in ORDER:
            p=HERE/"online"/cid/(arm+".json")
            if not p.is_file():
                continue
            d=json.loads(p.read_text())
            with np.load(p.with_suffix(".npz"),allow_pickle=False) as data:
                material=data["candidate_chi"]
            active=[r for r in d["audits"] if r["qualified"] and r["within_wall_budget"]]
            time=[r["elapsed_wall_s"]+d["observation_load_s"] for r in active]
            error=[np.linalg.norm(_on_grid(material[r["candidate_index"]],case.side,m0.shape[0])-m0)
                   /np.linalg.norm(m0) for r in active]
            ax.plot(time,error,color=COLORS[arm],lw=1.25,marker=".",ms=3,label=NAMES[arm])
        ax.set(title=cid.replace("austria_","").replace("va1_hold_011__","Part 1 cavity · "),xlabel="Paid wall s")
    axs[0,0].set_ylabel("Relative material L2")
    handles, labels = axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,fontsize=7,loc="outside upper center",ncols=4)
    save(fig,"paid_material_trajectories")


def forest():
    pairs=("pde_hard:fourier_hard","pde_soft:fourier_soft")
    entries=[]
    for queue in ("austria","part1","historical","fresnel"):
        m="held_source_rel" if queue=="fresnel" else "rel_l2"
        pp=rows(HERE/"scoring"/queue/"paired_summary.csv")
        for pair in pairs:
            found=next((r for r in pp if r["criterion"]=="common_wall" and r["comparison"]==pair
                        and r["scope"]==pair and r["metric"]==m and r["queue"]==queue and r["mean_delta"]),None)
            if found:
                entries.append((queue+" · "+("Hard" if "hard" in pair else "Soft"),found))
    if not entries:
        return
    fig,ax=plt.subplots(figsize=(7.2,2.3+.34*len(entries)),layout="constrained")
    for i,(lab,row) in enumerate(entries):
        b=float(row["mean_delta"])
        lo,hi=row["CI95_low"],row["CI95_high"]
        marker=COLORS["pde_hard" if "Hard" in lab else "fourier_hard"]
        ax.plot([b],[i],"o",color=marker,ms=5)
        if lo and hi:
            ax.hlines(i,float(lo),float(hi),color=marker,lw=2)
        ax.text(b,i-.25,"n="+row["objects"],fontsize=7,ha="center")
    ax.axvline(0,color=".35",ls="--",lw=1)
    ax.set(yticks=np.arange(len(entries)),yticklabels=[v[0] for v in entries],
           xlabel="PDE minus Fourier: material L2 or Fresnel held-source residual",
           title="Strict common paid wall, paired by physical object")
    ax.invert_yaxis()
    save(fig,"strict_wall_pairs")


def large_panels():
    roots=[(HERE/"development/multiband","Mac development","mac_dev")]
    returned=HERE/"dispatch/returned/routeb_narrowed_v1"
    for view in ("routeb_6_96","routeb_6_128","routeb_8_128"):
        if (HERE/"scoring"/view/"summary.json").is_file():
            roots.append((returned/view,"RTX 4060",view))
    for folder, description, tag in roots:
        grouped={}
        for file in sorted(folder.rglob("*.json")):
            receipt=json.loads(file.read_text())
            if "frequencies" not in receipt or "stages" not in receipt:
                continue
            key=(receipt["observation"],receipt["side"],receipt["schedule"])
            grouped.setdefault(key,[]).append((file,receipt))
        for sequence,(key, group) in enumerate(grouped.items()):
            cid, side, schedule=key
            frequencies=group[0][1]["frequencies"]
            fig,axs=plt.subplots(len(group),len(frequencies),figsize=(2.05*len(frequencies),1.83*len(group)),
                                 squeeze=False,layout="constrained")
            for row,(path,receipt) in enumerate(group):
                stage={s["frequency"]:s for s in receipt["stages"]}
                with np.load(path.with_suffix(".npz"),allow_pickle=False) as data:
                    for col,freq in enumerate(frequencies):
                        ax=axs[row,col]
                        name=f"f{freq}_material"
                        if name in data:
                            image=data[name]
                            n=int(np.sqrt(image.size))
                            color=ax.imshow(image.reshape(n,n),cmap="magma",vmin=0,vmax=20,origin="lower")
                            train=stage[freq]["selected_train_residual"]
                            if train is not None:
                                ax.text(.5,-.024,f"Train {train:.2f}",ha="center",va="top",
                                        transform=ax.transAxes,fontsize=7)
                        else:
                            ax.set_facecolor("#efefef")
                            ax.text(.5,.5,"No paid audit",ha="center",va="center",transform=ax.transAxes,fontsize=8)
                        ax.set(xticks=[],yticks=[])
                        if col==0:
                            method=receipt["method"]
                            ax.set_ylabel(NAMES.get(method,method.replace("_"," ")),fontsize=8)
                        if row==0:
                            ax.set_title(f"{freq}λ")
            fig.colorbar(color,ax=axs[:,-1],shrink=.7,label=r"Real contrast $\chi$")
            fig.suptitle(f"{description} · {cid} · {side}² · {schedule}",fontsize=11)
            save(fig,f"{tag}_material_handoff_{sequence+1}")


def main():
    operator()
    mechanism()
    full_spectrum()
    convergence()
    forest()
    large_panels()
    if (HERE/"scoring/austria/summary.json").is_file():
        panel("austria",training_roster("austria"),"austria_same_scale",20.)
        macro()
        material_time()
    candidates={"part1":(("va1_hold_005__full10","va1_hold_011__full10","va1_hold_018__full10"),"part1_same_scale"),
                "historical":(("r13_fresh_0007","r14_indep_0000","s2d_010__pw180_10x20"),"history_same_scale"),
                "fresnel":(("fresnel_2005_FoamTwinDielTM_6GHz__interleaved",
                            "fresnel_2005_FoamTwinDielTM_8GHz__interleaved",
                            "fresnel_2005_FoamDielExtTM_8GHz__interleaved"),"fresnel_same_scale")}
    for queue,(ids,key) in candidates.items():
        roster=training_roster(queue)
        use=[x for x in ids if x in roster]
        panel(queue,use if len(use)>=2 else roster[:3],key,20.)
    if (HERE/"scoring/fresnel/summary.json").is_file():
        roster=training_roster("fresnel")
        panel("fresnel",tuple(x for x in roster if x.startswith("fresnel_2001")), "fresnel_2001_paid",20.)
        for scheme in ("interleaved","continuous","original"):
            chosen=tuple(x for x in roster if (x.startswith("Foam") if scheme=="original" else
                         x.startswith("fresnel_2005") and x.endswith("__"+scheme)))
            panel("fresnel",chosen,f"fresnel_2005_{scheme}_paid",20.)


if __name__=="__main__":
    main()
