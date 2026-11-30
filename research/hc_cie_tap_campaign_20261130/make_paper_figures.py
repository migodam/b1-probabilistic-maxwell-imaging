"""Publication figures from sealed material arrays and scored rows."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from campaign_inputs import (AUSTRIA_IDS,FRESNEL_2005_IDS,FRESNEL_2001_IDS,
                             FRESNEL_2005_BALANCED_IDS,HERE,R13_IDS,R14_IDS,load_truth)

OLD = HERE.parent/"hc_cie_vl_benchmark_20261129"
ARM_NAMES = {
    "bp":"BP","nie":"NIE","hard_cie":"Hard CIE","soft_cie":"Soft CIE","vl_03":"VL .3",
    "vl_10":"VL 1","adaptive_open":"AVL, open","fixed_guard":"VL 1 + guard",
    "avl_cie":"Initial AVL","avl_repaired":"AVL-CIE","avl_repaired_warm":"AVL-CIE",
    "d2_cont":"D2 continuous","bp_unet":"BP + U-Net",
    "soft_postunet":"Soft + U-Net","avl_cie_net":"AVL-CIE-Net",
}
ARM_COLORS = {"soft_cie":"#455972","vl_03":"#30908a","vl_10":"#cc7357",
              "adaptive_open":"#aa73b2","fixed_guard":"#c53155",
              "avl_cie":"#778ebf","avl_repaired":"#274e9e","avl_repaired_warm":"#274e9e",
              "hard_cie":"#7a7a70","nie":"#b39441",
              "avl_cie_net":"#2f7d42","bp_unet":"#975e2a","soft_postunet":"#824c92"}
AUSTRIA_LABELS = ("400 MHz, half, εᵣ 3.5","400 MHz, full, εᵣ 4",
                  "400 MHz, 8 Tx, εᵣ 4","400 MHz, full, εᵣ 5.5",
                  "400 MHz, full, εᵣ 7","600 MHz, full, εᵣ 3.5")
FRESNEL_LABELS = ("Twin 8 GHz, 13 Tx","Twin 8 GHz, 6 Tx","Int 6 GHz","Int 8 GHz","Ext 6 GHz","Ext 8 GHz")


def rows(path):
    with path.open(newline="",encoding="utf-8") as file:
        return list(csv.DictReader(file))


def number(row,key):
    if row is None or row.get(key) in (None,"","nan"):
        return np.nan
    return float(row[key])


def paper_style():
    plt.rcParams.update({
        "font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"axes.labelsize":9,
        "axes.spines.top":False,"axes.spines.right":False,"grid.alpha":.22,"grid.linewidth":.8,
        "figure.dpi":140,"savefig.dpi":330,"pdf.fonttype":42,"axes.unicode_minus":True,
    })


def save(fig,out,name):
    fig.savefig(out/(name+".png"),bbox_inches="tight",facecolor="#ffffff")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight",facecolor="#ffffff")
    plt.close(fig)


class Images:
    def __init__(self,results, directories):
        self.results={(r["obs_key"],r["arm"],r["backend"]):r for r in results if "backend" in r}
        self.legacy={(r["obs_key"],r["arm"]):r for r in rows(OLD/"all_results.csv")}
        self.dirs=directories

    def get(self,key,arm,origin,variant="material"):
        if origin == "ref":
            path = OLD/"runs"/f"{key}__{arm}.npz"
            row = self.legacy.get((key,arm))
        else:
            stem = f"{key}__{arm}__{origin}.npz"
            path = next((d/stem for d in self.dirs if (d/stem).is_file()),None)
            row = self.results.get((key,arm,origin))
        if path is None or not path.is_file() or row is None:
            return None,None
        with np.load(path,allow_pickle=False) as p:
            field="material_raw" if variant=="material" and row.get("score_selection")=="raw_network" else variant
            if field not in p:
                return None,None
            material=p[field]
        if variant!="material":
            prefix={"material_raw":"raw_","material_final":"terminal_",
                    "material_physics_only":"short_"}[variant]
            displayed=row.copy()
            for measure in ("rel_l2","iou","held_source_res","held_receiver_res"):
                key_prefix="candidate_" if variant=="material_final" and measure.startswith("held_") else prefix
                displayed[measure]=row.get(key_prefix+measure)
            row=displayed
        side=int(row["side"])
        return material.reshape(side,side),row


def material_panel(images,keys,labels,columns,out,name,cap,truth=False,generated=None,
                   column_keys=None,column_titles=None):
    observations=column_keys if column_keys is not None else [[key]*len(columns) for key in keys]
    entries=[[images.get(key,*column) for key,column in zip(row,columns,strict=True)] for row in observations]
    if not any(x[0] is not None for entry in entries for x in entry):
        return
    cols=len(columns)+int(truth)
    fig,axs=plt.subplots(len(keys),cols,figsize=(2.04*cols,1.78*len(keys)),
                         layout="constrained",squeeze=False)
    image=None
    for i,(k,label) in enumerate(zip(keys,labels)):
        if truth:
            if generated is None:
                true=load_truth(k)
            else:
                with np.load(generated/"truth"/(k+".npz"),allow_pickle=False) as data:
                    true=data["material"]
            side=int(len(true)**.5)
            entries[i].insert(0,(true.reshape(side,side),None))
        for j,(material,row) in enumerate(entries[i]):
            ax=axs[i,j]
            ax.set(xticks=[],yticks=[])
            if j==0:
                ax.set_ylabel(label,labelpad=8,fontsize=8)
            if i==0:
                if truth and j==0:
                    title="Reference χ"
                elif column_titles is not None:
                    title=column_titles[j-int(truth)]
                else:
                    arm,origin,*variant=columns[j-int(truth)]
                    variant_title={"material_raw":"Raw network","material_final":"Lossless correction",
                                   "material_physics_only":"Short physics"}
                    title=variant_title[variant[0]] if variant else ARM_NAMES.get(arm,arm)
                    title+=(" (archive)" if origin=="ref" else "")
                ax.set_title(title,fontweight="bold")
            if material is None:
                ax.text(.5,.5,"No sealed output",transform=ax.transAxes,ha="center",va="center",color="#888")
                ax.set_aspect("equal")
                continue
            image=ax.imshow(material,cmap="viridis",vmin=0,vmax=cap,origin="lower",interpolation="nearest")
            if row is not None:
                metric=number(row,"rel_l2")
                if np.isfinite(metric):
                    label_score=f"L2 {metric:.3f}   IoU {number(row,'iou'):.2f}"
                else:
                    source=number(row,"held_source_res" if row.get("held_source_res") else "heldout_res")
                    receiver=number(row,"held_receiver_res")
                    label_score=f"Held source {source:.3f}"
                    if np.isfinite(receiver):
                        label_score+=f"   Rx {receiver:.3f}"
                ax.set_xlabel(label_score,fontsize=8)
    if image is not None:
        color=fig.colorbar(image,ax=axs.ravel().tolist(),shrink=.95,pad=.02,extend="max" if cap<20 else "neither")
        color.set_label("Dielectric contrast χ")
    save(fig,out,name)


def physical_gate(archive, results, backend, out,method):
    select={(r["obs_key"],r["arm"]):r for r in results if r.get("backend")==backend}
    old={(r["obs_key"],r["arm"]):r for r in archive}
    if not all((k,"avl_cie") in select for k in (*R13_IDS,*R14_IDS)):
        return
    keys=R13_IDS+R14_IDS
    arms=tuple(dict.fromkeys(("soft_cie","vl_03","vl_10","avl_cie",method)))
    if not all((k,method) in select for k in keys):
        return
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    gx=np.arange(len(arms))
    hq,runaway=[],[]
    for a in arms:
        table=select if a in {"avl_cie",method} else old
        z=[table[k,a] for k in keys]
        quality=(np.array([number(r,"rel_l2") for r in z])<=.5)&(np.array([number(r,"iou") for r in z])>=.7)
        hq.append(quality.sum())
        runaway.append(sum(number(r,"rel_l2")>1.5 for r in z))
    ax=axes[0]
    ax.bar(gx-.19,hq,.37,color="#366ba4",label="Material L2 ≤ .5 and IoU ≥ .7")
    ax.bar(gx+.19,runaway,.37,color="#c56c4e",label="Material L2 > 1.5")
    for j,(q,f) in enumerate(zip(hq,runaway)):
        ax.text(j-.19,q+.3,str(q),ha="center",fontsize=8)
        ax.text(j+.19,f+.3,str(f),ha="center",fontsize=8)
    ax.set_xticks(gx,[ARM_NAMES[a] for a in arms])
    ax.set_ylabel("Independent materials (n = 72)")
    ax.set_ylim(0,max(hq+runaway)+8)
    ax.legend(fontsize=7,loc="upper left",frameon=False)
    oldloss=np.array([number(old[k,"vl_10"],"rel_l2") for k in keys])
    newloss=np.array([number(select[k,method],"rel_l2") for k in keys])
    ax=axes[1]
    maxx=max(1.7,max(oldloss),max(newloss))*1.03
    ax.plot([0,maxx],[0,maxx],ls=":",lw=1,color="#5f6c7b")
    ax.axvline(1.5,color="#c56c4e",alpha=.5,lw=1)
    ax.axhline(1.5,color="#c56c4e",alpha=.5,lw=1)
    ax.scatter(oldloss,newloss,s=23,color="#34558a",alpha=.8)
    ax.set(xlabel="Archived VL 1 relative material L2",ylabel=ARM_NAMES[method]+" relative material L2",
           xlim=(0,maxx),ylim=(0,maxx))
    save(fig,out,"r13_r14_basin_risk")


def absorption_law(gate,out):
    gamma=float(gate.get("gamma",10.))
    k=np.linspace(4,53,400)
    depth=np.minimum(1,(17/k)**gamma)
    fig,axs=plt.subplots(1,2,figsize=(8,2.9),layout="constrained")
    for i,(y,lab) in enumerate(((depth,"Initial optical depth α₀L"),(np.exp(-depth),"One-ROI amplitude factor"))):
        ax=axs[i]
        ax.plot(k,y,lw=2.3,color="#294978")
        ax.axvline(17,c="#5b7759",lw=1,ls=":")
        for size in (6.03,16.75,25.13,33.53,37.7,50.27):
            yy=min(1,(17/size)**gamma)
            ax.scatter(size,yy if i==0 else np.exp(-yy),c="#c16d48",s=17,zorder=4)
        ax.set(xlabel="Electrical size k₀L (rad)",ylabel=lab,ylim=(-.035,1.04))
        ax.grid(axis="y")
    save(fig,out,"electric_size_law")


def sweep_tables(all_rows,out,method):
    roster=[r for r in all_rows if r["arm"] in ARM_COLORS and
            (r.get("evidence_origin")!="archive" or r["arm"]!="avl_cie")]
    noise=[r for r in roster if r["suite"]=="noise_sweep" and np.isfinite(number(r,"rel_l2"))
           and not (r["case_id"]=="r13_fresh_0044" and r.get("evidence_origin")=="archive")]
    if noise:
        names=tuple(dict.fromkeys(r["case_id"] for r in noise))
        fig,axes=plt.subplots(2,2,figsize=(8.2,6.0),layout="constrained")
        for name,ax in zip(names,axes.ravel()):
            group=defaultdict(list)
            for r in noise:
                if r["case_id"]==name:
                    group[r["arm"],r.get("evidence_origin","archive")].append(r)
            for (arm,provenance),items in group.items():
                if arm not in {"soft_cie","vl_03","vl_10",method,"avl_cie_net"}:
                    continue
                items=sorted(items,key=lambda r:number(r,"noise_override"))
                ax.plot([100*number(r,"noise_override") for r in items],
                        [number(r,"rel_l2") for r in items],marker="o",ms=3,
                        color=ARM_COLORS[arm],ls="--" if provenance=="archive" else "-",
                        label=ARM_NAMES[arm]+(" (archive)" if provenance=="archive" else ""))
            ax.set_title(name.replace("austria_","Austria ").replace("_400MHz","").replace("_"," "))
            ax.set(xlabel="Relative complex noise (%)",ylabel="Relative material L2")
            ax.grid(axis="y")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[0,0].legend(frameon=False,fontsize=7)
        save(fig,out,"noise_response")
    topo=("pw360","pw180","pw120","ls_arc","ls_line_opposite","ls_line_same")
    labels=("360° PW","180° PW","120° PW","Line / arc","Opposite lines","Same-side lines")
    objectives={"001","002","003","004","007","010"}
    selected=[r for r in roster if r.get("obs_key","").startswith("s2d_") and
              r["obs_key"].split("__")[0].split("_")[-1] in objectives]
    if selected:
        fig,ax=plt.subplots(figsize=(7.4,3.3),layout="constrained")
        for arm in ("soft_cie","vl_03","vl_10",method,"bp_unet","soft_postunet","avl_cie_net"):
            for origin in ("archive","new"):
                med=[]
                for t in topo:
                    group=[number(r,"iou") for r in selected if r["arm"]==arm
                           and r.get("evidence_origin", "archive")==origin
                           and r["obs_key"].split("__")[-1]==t+"_10x20"]
                    med.append(float(np.median(group)) if len(group)==6 else np.nan)
                if np.isfinite(med).any():
                    ax.plot(range(len(topo)),med,marker="o",ms=4,color=ARM_COLORS[arm],
                            ls="--" if origin=="archive" else "-",
                            label=ARM_NAMES[arm]+(" (archive)" if origin=="archive" else ""))
        ax.set_xticks(range(len(topo)),labels)
        ax.set(ylabel="Median IoU (six matched materials)",ylim=(0,1))
        ax.legend(ncol=3,frameon=False,fontsize=8)
        ax.grid(axis="y")
        save(fig,out,"six_topologies")


def pareto(timing,out):
    if not timing:
        return
    pairs=[row for row in timing if all(key in row for key in ("cpu_wall_s","gpu_wall_s","side"))]
    if not pairs:
        return
    fig,ax=plt.subplots(figsize=(6.9,4.3),layout="constrained")
    conditions=defaultdict(list)
    for row in pairs:
        conditions[(row["obs_key"],row["per_stage"])].append(row)
    for index,group in enumerate(conditions.values()):
        row=group[0]
        speeds=[r["cpu_wall_s"]/r["gpu_wall_s"] for r in group]
        times=[r["gpu_wall_s"] for r in group]
        speed,elapsed=float(np.median(speeds)),float(np.median(times))
        color="#287f91" if row["side"]<=32 else "#b65b43"
        ax.scatter(times,speeds,s=22,c=color,alpha=.4,zorder=4)
        ax.scatter(elapsed,speed,s=43,c=color,marker="D" if row["per_stage"]<100 else "o",zorder=5)
        ax.annotate(f"{row['side']}² · {row.get('label','')}",
                    (elapsed,speed),xytext=(7,(-1)**index*10),textcoords="offset points",fontsize=8)
    ax.set(xscale="log",yscale="log",xlabel="CUDA end-to-end wall time (s)",ylabel="CPU / CUDA wall-time ratio")
    ax.axhline(10,ls="--",color="#a44641",label="10× target")
    ax.axhline(1,ls=":",color="#525d72",label="Parity")
    ax.grid(alpha=.2,which="both")
    ax.legend(frameon=False)
    save(fig,out,"speed_pareto")


def balanced_figure(results,out,method):
    keys=FRESNEL_2001_IDS+FRESNEL_2005_BALANCED_IDS
    rows={(r["obs_key"],r["arm"]):r for r in results if r.get("evidence_origin")=="new"}
    by_pair=[(key,key.replace("__continuous","__interleaved"))
             for key in keys if key.endswith("__continuous") and (key,method) in rows]
    if len(by_pair)!=8 or not all((inter,method) in rows for _,inter in by_pair):
        return
    fig,axes=plt.subplots(1,2,figsize=(9,3.9),layout="constrained")
    markers=np.arange(len(by_pair))
    for axis,metric in zip(axes,("held_source_res","held_receiver_res")):
        for j,(continuous,interleaved) in enumerate(by_pair):
            x1=number(rows[continuous,method],metric)
            x2=number(rows[interleaved,method],metric)
            axis.plot([x1,x2],[j,j],c="#8792a3",lw=1,solid_capstyle="round")
            axis.scatter(x1,j,s=25,c="#c67558",marker="s",zorder=5,label="Continuous" if j==0 else None)
            axis.scatter(x2,j,s=25,c="#2d648a",zorder=5,label="Interleaved" if j==0 else None)
        labels=[p[0].removesuffix("__continuous").split("_",2)[-1].replace("FoamDiel","").replace("TM","").replace("_"," ")
                for p in by_pair]
        axis.set_yticks(markers,labels if axis is axes[0] else [""]*len(labels))
        axis.invert_yaxis()
        axis.set_xlabel("Hidden-source relative error" if axis is axes[0] else "Hidden-receiver relative error")
        axis.grid(axis="x")
    axes[-1].legend(frameon=False,fontsize=8)
    save(fig,out,"fresnel_balanced_split")


def balanced_materials(images,out,backend,method):
    keys=tuple(k for k in FRESNEL_2005_BALANCED_IDS if k.endswith("__continuous"))
    if not all((k,method,backend) in images.results for k in keys):
        return
    pairs=[(k,k.replace("__continuous","__interleaved")) for k in keys]
    labels=[k.split("__")[0].removeprefix("fresnel_2005_").replace("Foam","").replace("TM","").replace("_"," ")
            for k in keys]
    columns=((method,backend),(method,backend),("avl_cie_net",backend),("avl_cie_net",backend))
    material_panel(images,keys,labels,columns,out,"fresnel_balanced_materials",8,
                   column_keys=[pair+pair for pair in pairs],
                   column_titles=("AVL · continuous","AVL · interleaved","Net · continuous","Net · interleaved"))


def pressure_figures(images,backend,out,path,method,network):
    if not path or not (path/"manifest.json").is_file():
        return
    case_set=set(json.loads((path/"manifest.json").read_text())["ids"])
    keys=tuple(k for j in (0,3,6,7) for n,s in ((0,64),(3,128))
               if (k:=f"tap_pressure_{j:04d}__{n:02d}_{s}") in case_set and
               (k,method,backend) in images.results)
    if not keys:
        return
    labels=[f"{k.split('__')[0][-2:]} · " + ("6λ full / 64²" if k.endswith("_64") else "8λ half / 128²")
            for k in keys]
    material_panel(images,keys,labels,tuple((arm,backend) for arm in ("nie","hard_cie","soft_cie",method,"bp_unet"))+network,
                   out,"pressure_6_to_8_lambda",20,truth=True,generated=path)


def training_curves(weight_report,out):
    if not weight_report.is_file():
        return
    histories=json.loads(weight_report.read_text(encoding="utf-8"))["history"]
    labels={"bp_unet/post":"BP + U-Net","soft_postunet/post":"Soft-CIE + Post U-Net",
            "avl_cie_net/first":"AVL-CIE-Net · Block 1","avl_cie_net/second":"AVL-CIE-Net · Block 2"}
    fig,axes=plt.subplots(2,2,figsize=(8.2,5.7),layout="constrained",sharey=True)
    for axis,key in zip(axes.ravel(),labels):
        curve=histories[key]["history"]
        best=min(curve,key=lambda row:row["validation"])
        axis.plot([r["epoch"] for r in curve],[r["train"] for r in curve],lw=1.5,
                  color="#8493a5",label="Training")
        axis.plot([r["epoch"] for r in curve],[r["validation"] for r in curve],lw=1.5,
                  color="#265585",label="Independent validation")
        axis.scatter(best["epoch"],best["validation"],s=29,color="#bf6545",label="Frozen epoch",zorder=5)
        axis.set(title=labels[key],xlabel="Epoch",ylabel="Weighted material loss")
        axis.grid(axis="y")
    axes[0,0].legend(frameon=False,fontsize=7)
    save(fig,out,"network_training_curves")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,default=HERE/"all_results.csv")
    parser.add_argument("--predictions",type=Path,action="append",default=[])
    parser.add_argument("--out",type=Path,default=HERE/"figures")
    parser.add_argument("--backend",default="cuda_graph")
    parser.add_argument("--gate",type=Path,default=HERE/"results/repair06_stage1_gate.json")
    parser.add_argument("--timing",type=Path,default=HERE/"results/timing_pairs.json")
    parser.add_argument("--pressure",type=Path,default=HERE/"results/pressure_final")
    parser.add_argument("--weights",type=Path,default=HERE/"weights/WEIGHTS_FROZEN.json")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    paper_style()
    result=rows(args.csv)
    archive=rows(OLD/"all_results.csv")
    imgs=Images(result,tuple(args.predictions))
    new=args.backend
    gate=json.loads(args.gate.read_text()) if args.gate.is_file() else {}
    method=gate.get("method","avl_cie")
    network=(("avl_cie_net",new),) if any(r["arm"]=="avl_cie_net" for r in result) else ()
    timing=json.loads(args.timing.read_text()) if args.timing.is_file() else []
    absorption_law(gate,args.out)
    physical_gate(archive,result,new,args.out,method)
    material_panel(imgs,AUSTRIA_IDS,AUSTRIA_LABELS,(("soft_cie","ref"),("vl_10","ref"),(method,new))+network,
                   args.out,"austria_six",6,truth=True)
    keys=tuple(f"r13_fresh_{i:04d}" for i in (7,16,27,29,37,44))
    material_panel(imgs,keys,[k[-4:] for k in keys],(("soft_cie","ref"),("vl_10","ref"),(method,new))+network,
                   args.out,"r13_high_contrast",20,truth=True)
    material_panel(imgs,FRESNEL_2005_IDS,FRESNEL_LABELS,
                   (("hard_cie","ref"),("soft_cie","ref"),(method,new))+network,args.out,"fresnel_2005_blind",8)
    if network:
        stages=(("avl_cie_net",new,"material_physics_only"),("avl_cie_net",new,"material_raw"),
                ("avl_cie_net",new,"material_final"),("avl_cie_net",new),(method,new))
        material_panel(imgs,FRESNEL_2005_IDS,FRESNEL_LABELS,stages,args.out,"fresnel_network_stages",8)
    keys = tuple(k for k in FRESNEL_2001_IDS if (k,method,new) in imgs.results)
    if keys:
        material_panel(imgs,keys,[k.split("_2GHz__")[0].removeprefix("fresnel_2001_")+" "+k.split("__")[-1] for k in keys],
                       (("hard_cie",new),("soft_cie",new),(method,new))+network,args.out,"fresnel_2001_blind",8)
    topology=("pw360","pw180","pw120","ls_arc","ls_line_opposite","ls_line_same")
    subject=tuple(f"s2d_010__{t}_10x20" for t in topology)
    if all((key,method,new) in imgs.results for key in subject):
        material_panel(imgs,subject,("360° PW","180° PW","120° PW","Line / arc","Opposite lines","Same-side lines"),
                       (("soft_cie",new),(method,new))+network,args.out,"six_topologies_materials",20,truth=True)
    pressure_figures(imgs,new,args.out,args.pressure,method,network)
    balanced_figure(result,args.out,method)
    balanced_materials(imgs,args.out,new,method)
    sweep_tables(result,args.out,method)
    pareto(timing,args.out)
    training_curves(args.weights,args.out)


if __name__=="__main__":
    main()
