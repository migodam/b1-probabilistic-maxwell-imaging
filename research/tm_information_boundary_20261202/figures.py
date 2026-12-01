"""Plot sealed TM phase diagrams, tracks and common-scale material panels."""
from __future__ import annotations

import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from baseline_methods import ARMS
from experiment_io import APERTURES, HERE, NOISES, SIZES, SPECIMENS, obs_id, prefix, truth_from_id


COLORS={"ink":"#122632","muted":"#526777","navy":"#254d80","teal":"#16806b","amber":"#eac171",
        "brick":"#ae5238","paper":"#f6f4ed","blue":"#4c85bc","purple":"#865aaf"}
SHAPES=dict(zip(SPECIMENS,("Closed shell","Strong / weak pair","Nested rings","Irregular composite"),strict=True))
LABELS=dict(zip(ARMS,("BP","SOM","CSI","Hard-CIE","Soft-CIE","DBIM"),strict=True))
ORDER=("incomplete","no_recovery_in_budget","local_gate_from_prior_only",
       "gap_with_grid_mismatch","initialization_gap","blind_recovered")
OUTCOMES=("Incomplete","Neither recovers","Material prior retained",
          "Start gap; mesh floor > noise","Start gap; mesh floor ≤ noise","Air recovers")
PALETTE=("#ecefed","#ddd9ce","#b2adf0","#f3ca7e","#e48054","#2c9b80")
GRID=[(a,n) for a in APERTURES for n in NOISES]


def rows(path):
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig,out,name):
    fig.savefig(out/f"{name}.png",dpi=190,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def format_grid(ax):
    ax.set_xticks(range(9),[str(n) for _,n in GRID],fontsize=8)
    ax.set_yticks(range(4),[f"{d:g}λ" for d in SIZES],fontsize=9)
    for x in (2.5,5.5):
        ax.axvline(x,color="white",lw=2.5)
    for yi in (.5,1.5,2.5):
        ax.axhline(yi,color="white",lw=.7)
    for j,a in enumerate(APERTURES):
        ax.text(j*3+1,-.72,f"{a}°",ha="center",va="bottom",fontsize=9,color=COLORS["muted"])


def phase_chart(results, out):
    data={r["obs_id"]:r for r in rows(results/"phase_map.csv")}
    finite={}
    for r in rows(results/"finite_witnesses.csv"):
        if r["variant"] in {"fill_cavity","stronger_weak"} and float(r["region_rms_delta"])>.40:
            if r["fixed_radius_balls_intersect"]=="True":
                actual=r["alternate_fits_actual_fixed_radius"]=="True"
                finite[r["obs_id"]]=finite.get(r["obs_id"],False) or actual
    saved_pair=results.parent/"astra_stored_pair.json"
    if saved_pair.is_file() and (results.parent/"astra_stored_lu.json").is_file():
        record=json.loads(saved_pair.read_text())
        if record["weak_region_rms_gap"] > .40:
            finite[record["obs_id"]]=True
    fig,axes=plt.subplots(2,2,figsize=(12,7.6))
    for s,ax in zip(SPECIMENS,axes.ravel(),strict=True):
        image=np.zeros((4,9))
        for y,d in enumerate(SIZES):
            for x,(a,n) in enumerate(GRID):
                ident=obs_id(s,d,a,n)
                r=data.get(ident,{})
                image[y,x]=ORDER.index(r.get("paired_state","incomplete"))
        ax.imshow(image,vmin=-.5,vmax=len(ORDER)-.5,cmap=ListedColormap(PALETTE),aspect="auto")
        for y,d in enumerate(SIZES):
            for x,(a,n) in enumerate(GRID):
                ident=obs_id(s,d,a,n)
                r=data.get(ident,{})
                text="/".join(r[k] for k in ("strong_rank","weak_rank","cavity_rank") if r.get(k))
                if text:
                    ax.text(x,y,text,ha="center",va="center",fontsize=7.3,color=COLORS["ink"])
                if ident in finite:
                    ax.scatter(x+.32,y-.28,marker="D" if finite[ident] else "o",
                               s=18,facecolors=COLORS["ink"] if finite[ident] else "none",
                               edgecolors=COLORS["ink"],linewidths=.8)
        format_grid(ax)
        ax.set_title(SHAPES[s],loc="left",pad=22,fontweight="bold")
    outcomes={r["paired_state"] for r in data.values()}
    handles=[Patch(facecolor=c,label=t) for status,c,t in zip(ORDER,PALETTE,OUTCOMES,strict=True)
             if status in outcomes]
    handles.extend([Line2D([],[],marker="o",mfc="none",mec=COLORS["ink"],lw=0,label="Shared possible reading"),
                    Line2D([],[],marker="D",mfc=COLORS["ink"],mec=COLORS["ink"],lw=0,label="Alternate fits sealed reading")])
    fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False,fontsize=8,bbox_to_anchor=(.5,.015))
    fig.suptitle("Information and initialization across 144 matched observations",y=.985,fontsize=17,fontweight="bold")
    fig.text(.5,.92,"Cells show conditional ranks for strong / weak / cavity (existing regions). Horizontal ticks are noise percentages.",
             fontsize=9,ha="center",color=COLORS["muted"])
    fig.subplots_adjust(top=.81,bottom=.20,hspace=.61,wspace=.25)
    save(fig,out,"phase_map")


def landscapes(results,out):
    folder=results/"phase"
    fig,axes=plt.subplots(4,3,figsize=(12.8,10),sharex=True,sharey="row")
    for i,s in enumerate(SPECIMENS):
        for j,a in enumerate(APERTURES):
            ax=axes[i,j]
            for d,color in zip(SIZES,(COLORS["teal"],COLORS["blue"],COLORS["brick"],COLORS["purple"]),strict=True):
                path=folder/f"{prefix(s,d)}__n48.npz"
                if not path.is_file():
                    continue
                with np.load(path) as v:
                    alpha=v["alpha"]
                    key=f"a{a}_fine_clean"
                    merit,grad,_=v[key]
                ax.plot(alpha,merit,color=color,lw=1.4,label=f"{d:g}λ")
                ix=np.flatnonzero((grad[:-1]<0)&(grad[1:]>0))+1
                ax.plot(alpha[ix],merit[ix],"o",color=color,ms=2.7)
            ax.axvline(1,color="#b5bdbb",lw=.7)
            if i==0:
                ax.set_title(f"{a}°",fontweight="bold",fontsize=11)
            if j==0:
                ax.set_ylabel(SHAPES[s],fontsize=9)
            if i==3:
                ax.set_xlabel("Contrast multiplier α",fontsize=9)
            ax.grid(axis="y",alpha=.16)
    handles, labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc="upper center",bbox_to_anchor=(.5,.942),frameon=False)
    fig.suptitle("Full-wave objective along the true contrast direction",y=.987,fontsize=16,fontweight="bold")
    fig.subplots_adjust(top=.88,wspace=.20,hspace=.25)
    save(fig,out,"phase_landscapes")


def baselines(results,out):
    record=rows(results/"endpoint_scores.csv") or rows(results/"endpoint_scores_train.csv")
    if not record:
        return
    fig,axes=plt.subplots(2,3,figsize=(13,6.75))
    for arm,ax in zip(ARMS,axes.ravel(),strict=True):
        grid=np.zeros((4,9)); total=np.zeros((4,9))
        for r in record:
            if r["role"]!="main" or r["arm"]!=arm or r["endpoint"]!="selected":
                continue
            y=SIZES.index(float(r["size"])); x=GRID.index((int(r["aperture"]),int(r["noise_pct"])))
            total[y,x]+=1
            grid[y,x]+=r["pass_joint"]=="True"
        ax.imshow(grid,cmap="YlGn",vmin=0,vmax=4,aspect="auto")
        for y,x in np.ndindex(grid.shape):
            ax.text(x,y,f"{int(grid[y,x])}/{int(total[y,x])}",ha="center",va="center",fontsize=7.4)
        format_grid(ax)
        ax.set_title(LABELS[arm],loc="left",pad=20,fontweight="bold")
    fig.suptitle("Air-started recovery by baseline and acquisition",y=.98,fontsize=16,fontweight="bold")
    fig.text(.5,.91,"Passes by material and full-wave data gate out of the four specimens, with the recorded denominator.",
             ha="center",color=COLORS["muted"],fontsize=9)
    fig.subplots_adjust(top=.81,bottom=.11,wspace=.29,hspace=.66)
    save(fig,out,"baseline_collapse")


def materials(results,out,study):
    designs=[("tm01",2.5,360,10),("tm01",6,90,25),("tm02",4,360,10),("tm03",6,180,25),("tm04",4,90,25)]
    names=("Truth",*map(LABELS.get,ARMS),"Oracle")
    fig,axes=plt.subplots(len(designs),len(names),figsize=(14,9.2))
    im=None
    for i,(s,d,a,n) in enumerate(designs):
        identifier=obs_id(s,d,a,n)
        nominal=32 if d<4 else 48
        controls=[None]+[study/"baseline_results/main"/identifier/f"{arm}.npz" for arm in ARMS]
        controls.append(study/"oracle_results"/identifier/"oracle.npz")
        for j,source in enumerate(controls):
            ax=axes[i,j]
            m=None
            if source is None:
                m=truth_from_id(identifier,nominal).m
            elif source.is_file():
                with np.load(source) as v:
                    val=v["selected_m"]
                side=round(np.sqrt(val.size))
                m=val.reshape(side,side)
            if m is not None:
                im=ax.imshow(m,cmap="inferno",norm=Normalize(0,3),origin="lower",interpolation="nearest")
            else:
                ax.text(.5,.5,"pending",ha="center",va="center",transform=ax.transAxes,fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
            if i==0: ax.set_title(names[j],fontsize=9)
            if j==0:
                ax.set_ylabel(f"{s}\n{d:g}λ · {a}° · {n}%",rotation=0,labelpad=34,va="center",fontsize=8)
    if im:
        fig.colorbar(im,ax=axes.ravel().tolist(),orientation="horizontal",fraction=.035,pad=.055,label="Real contrast m")
    fig.suptitle("Sealed material fields at one shared contrast scale",fontsize=16,fontweight="bold",y=.97)
    fig.subplots_adjust(left=.12,right=.985,top=.88,wspace=.09,hspace=.15)
    save(fig,out,"material_panels")


def relay(results,out):
    records=rows(results/"relay_stages.csv")+rows(results/"relay_direct/relay_stages.csv")
    rec=[r for r in records if float(r["size"]) in (4,6) and
         (r["prefix_jump"]=="True" or r["direct"]=="True")]
    phase={r["obs_id"]:r for r in rows(results/"phase_map.csv")}
    unique={}
    for row in rec:
        if phase.get(row["obs_id"],{}).get("all_baselines_failed")=="True":
            unique.setdefault((row["obs_id"],row["route"]),row)
    rec=list(unique.values())
    if not rec:
        return
    rows_id=sorted({r["obs_id"] for r in rec},key=lambda x:(x.split("__")[0],x.split("__")[1],x.split("__")[2:][::-1]))
    pos={s:i for i,s in enumerate(rows_id)}
    fig,ax=plt.subplots(figsize=(9,max(3.6,.22*len(rows_id)+2.0)))
    for success,c,marker in ((False,COLORS["brick"],"x"),(True,COLORS["teal"],"o")):
        ch=[r for r in rec if (r["pass_joint"]=="True")==success]
        ax.scatter([float(r["last_ratio"]) for r in ch],[pos[r["obs_id"]]+(.11 if r["direct"]=="True" else -.11) for r in ch],
                   c=c,marker=marker,s=25,label="Recovered" if success else "Failed")
    def short(s):
        sp,size,ap,nois=s.split("__")
        return f"{sp}  {size[1:].replace('p','.')}λ  {ap[1:]}°  {int(nois[1:])}%"
    ax.set_yticks(range(len(rows_id)),[short(s) for s in rows_id],fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log",base=2)
    ax.set_xlabel("Last frequency ratio  f(target) / f(previous)")
    ax.text(.01,-.17,"Lower half of each row: independently blind low-frequency start",
            transform=ax.transAxes,fontsize=8,color=COLORS["muted"])
    ax.grid(alpha=.18)
    ax.legend(frameon=False,loc="best")
    ax.set_title("Measured jumps from actual low-frequency reconstructions",loc="left",fontweight="bold",fontsize=13)
    save(fig,out,"relay_jumps")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=type(HERE),default=HERE/"results")
    p.add_argument("--study",type=type(HERE),default=HERE)
    p.add_argument("--out",type=type(HERE),default=HERE/"figures")
    o=p.parse_args(); o.out.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "text.color":COLORS["ink"],"axes.labelcolor":COLORS["ink"]})
    phase_chart(o.results,o.out)
    landscapes(o.results,o.out)
    baselines(o.results,o.out)
    materials(o.results,o.out,o.study)
    relay(o.results,o.out)


if __name__=="__main__":
    main()
