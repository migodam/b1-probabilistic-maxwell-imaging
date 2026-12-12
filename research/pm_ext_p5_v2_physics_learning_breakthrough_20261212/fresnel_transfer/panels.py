"""Figures from sealed, scored arrays. No access to the measurement vault."""
import argparse,csv,importlib.util
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize,AsinhNorm,LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("prior_panels",HERE.parent/"fresnel/figures.py")
art=importlib.util.module_from_spec(spec)
spec.loader.exec_module(art)
INK,GRAY,GREEN,GOLD=art.INK,art.GRAY,art.GREEN,art.GOLD
PALETTE={"N":"#765196","C":"#335A84","D":"#07776A","B":"#B94E22"}
ORDER=("C","D","N","B")
LABEL={"C":"C   Physics","D":"D   Local fit","N":"N   Image INR","B":"B   PP + image"}
NAMES=("TwoCubes","CubeSpheres")


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def panel(out):
    summary=[q for q in read(out/"summary.csv") if q["selection"]=="primary"]
    frequencies=[r for r in read(out/"waves.csv") if r["selection"]=="primary" and r["group"]=="out_tp"]
    dur=read(out/"costs.csv")
    g={r["target"]:r for r in read(out/"gates.csv")}
    endpoints=[100*float(q["relative_l2"]) for q in frequencies]+[100*float(r["T4"]) for r in g.values()]
    xmin,xmax=np.floor((min(endpoints)-1.6)/5)*5,np.ceil((max(endpoints)+1.6)/5)*5
    max_s=max(216.,max(float(r["primary_s"]) for r in dur)+2.)
    fig=plt.figure(figsize=(13.2,7.05))
    fig.text(.045,.944,"INSTITUT FRESNEL   /   EXPOSED COHORT   /   CPU REPLAY",color=GREEN,fontsize=10,weight="bold")
    fig.text(.045,.881,"Do all four methods deliver three cross-polarized predictions in 210 s?",fontsize=19,weight="bold")
    fig.text(.045,.834,"6,561 held-out complex values per object     ·     7.50, 7.75, 8.00 GHz     ·     Identical 198 s fit cutoff",color=GRAY,fontsize=10.8)
    colors=["#B6CEDD","#406789","#DFA660","#0E8F78"]
    for i,target in enumerate(NAMES):
        bottom=.528-.347*i
        height=.222
        ax=fig.add_axes([.195,bottom,.298,height])
        bx=fig.add_axes([.565,bottom,.337,height])
        fig.text(.045,bottom+height+.023,target,fontsize=12.5,weight="bold")
        fig.text(.195,bottom+height+.023,"Relative complex error",fontsize=10.4,color=GRAY,weight="bold")
        fig.text(.565,bottom+height+.023,"Elapsed time   /   seconds",fontsize=10.4,color=GRAY,weight="bold")
        ax.set(xlim=(xmin,xmax),ylim=(-.5,3.5),yticks=[])
        ax.set_xticks(np.arange(xmin,xmax+.01,10 if xmax-xmin>35 else 5))
        bx.set(xlim=(0,max_s),ylim=(-.5,3.5),yticks=[],xticks=[0,60,120,180,210])
        ax.xaxis.set_major_formatter(lambda x,_:f"{x:g}%")
        for q in (ax,bx):
            q.tick_params(labelsize=8.8)
            q.grid(axis="x",color="#DCE4EA",lw=.7)
        ax.axvline(100*float(g[target]["T4"]),ls="--",color="#66776B",lw=1.2,zorder=1)
        for k,a in enumerate(ORDER):
            y=3-k
            ytxt=bottom+height*(y+.5)/4
            t=next(r for r in summary if r["arm"]==a and r["target"]==target)
            row=next(r for r in dur if r["arm"]==a and r["target"]==target)
            initial=float(row["coarse_s"])
            guide=sum(float(row[k]) for k in ("neural_s","fixed_s","filter_s"))
            ready=float(row["ready_s"])
            tot=float(row["primary_s"])
            portions=[initial,ready-initial-guide,guide,tot-ready]
            left=0.
            for w,col in zip(portions,colors):
                bx.barh(y,w,height=.51,left=left,color=col,edgecolor="none")
                left+=w
            last=float(row["last_accepted_s"])
            bx.plot([last]*2,[y-.31,y+.31],color=INK,lw=1.3,zorder=4)
            abbr=LABEL[a]
            valid=row["eligible"]=="True"
            fig.text(.045,ytxt,abbr,color=PALETTE[a],va="center",fontsize=10,weight="bold")
            fig.text(.919,ytxt,f"{tot:.2f}"+("" if valid else " *"),color=INK if valid else "#AD3625",
                     weight="bold",fontsize=10,ha="left",va="center")
            fig.text(.507,ytxt,f"{100*float(t['out_tp']):.3f}%",fontsize=9.2,weight="bold",
                     va="center",color=PALETTE[a])
            three=[100*float(r["relative_l2"]) for r in frequencies
                   if r["arm"]==a and r["target"]==target and r["frequency_MHz"]!="pooled"]
            ax.plot([min(three),max(three)],[y,y],color=PALETTE[a],alpha=.65,lw=2.,zorder=2)
            ax.scatter(three,[y]*3,s=24,color="white",edgecolors=PALETTE[a],lw=1.0,zorder=3)
            ax.scatter([100*float(t["out_tp"])],[y],s=63,marker="D",color=PALETTE[a],
                       edgecolors="white",lw=.6,zorder=4)
        bx.axvline(198,color="#7B8790",lw=1,ls="--")
        bx.axvline(210,color="#AD3625",lw=1.2)
    handles=[Line2D([],[],color=INK,marker="o",markerfacecolor="white",ls="",label="One frequency"),
             Line2D([],[],color=INK,marker="D",ls="",label="Pooled"),
             Line2D([],[],color="#66776B",ls="--",label="T4 pooled")]
    handles+=[Patch(facecolor=c,label=name) for c,name in zip(colors,
             ["Low frequency","24³ physical work","Guide + filter","TP readout"])]
    fig.legend(handles=handles,ncol=7,frameon=False,loc="lower center",bbox_to_anchor=(.5,.064),
               fontsize=9.2,handlelength=1.35,columnspacing=1.52)
    fig.text(.5,.037,"Time bars group costs by purpose. Black marks show the final accepted state. The red line is the 210 s deadline.",
             color=GRAY,ha="center",fontsize=9.)
    art.save(fig,out,"strict")


def slices(out,name,maps,top):
    arms=["reference",*ORDER]
    arrays=[maps[name+"_"+k] for k in arms]
    rec={r["arm"]:r for r in read(out/"summary.csv")
         if r["target"]==name and r["selection"]=="primary"}
    idx=maps[name+"_idx"]
    mm=maps[name+"_mm"]
    mesh=[art.triangles(x) for x in arrays]
    bounds=np.concatenate(mesh).reshape(-1,3)
    center=.5*(bounds.max(axis=0)+bounds.min(axis=0))
    half=max(46.,np.linalg.norm(bounds-center,axis=1).max()*1.14)
    fig=plt.figure(figsize=(12.,13.5))
    fig.text(.04,.959,"INSTITUT FRESNEL   /   EXPOSED COHORT   /   FIXED CLOCK",color=GREEN,weight="bold",fontsize=10)
    fig.text(.04,.913,name,fontsize=21,weight="bold")
    fig.text(.958,.927,"24³      ·      160 mm cube      ·      Bars = 20 mm",color=GRAY,fontsize=10.5,ha="right")
    fig.text(.958,.897,"TP includes three held frequencies, 7.50–8.00 GHz",color=GRAY,fontsize=10.4,ha="right")
    cols=[.298,.490,.682,.874]
    for j,(x,txt) in enumerate(zip(cols,["XY   /   z","XZ   /   y","YZ   /   x","3D   /   χ"])):
        label=f"{mm[2-j]:g} mm" if j<3 else "0.50"
        fig.text(x,.857,txt+" = "+label,ha="center",weight="bold",fontsize=10.3)
    for j,k in enumerate(arms):
        y=.692-.1575*j
        if not j:
            title="Nominal"
            labels=["Volume fractions","Published geometry","Reference only"]
            hue=INK
        else:
            row=rec[k]
            title=LABEL[k]
            labels=[f"Rel-L₂   {float(row['contrast_rel_l2']):.3f}",f"IoU        {float(row['iou']):.3f}",
                    f"TP         {100*float(row['out_tp']):.3f}%",f"Total     {float(row['clock_s']):.2f} s"]
            hue=PALETTE[k]
        fig.text(.04,y+.120,title,fontsize=12.8,weight="bold",color=hue)
        for r,label in enumerate(labels):
            fig.text(.04,y+.090-r*.020,label,fontsize=9.7,weight="bold" if r==2 and j else "normal",
                     color=hue if r==2 and j else GRAY)
        for x,axis in zip(cols,[2,1,0,None]):
            ax=fig.add_axes([x-.086,y,.172,.153])
            if axis is None:
                art.iso(ax,mesh[j],center,half)
            else:
                z=np.take(arrays[j],int(idx[axis]),axis=axis).T
                ax.imshow(z,interpolation="nearest",origin="lower",cmap=art.CMAP,vmin=0,vmax=top,
                          extent=(-80,80,-80,80))
                ax.set(xticks=[],yticks=[])
                ax.plot([45,65],[-67,-67],lw=1.4,color="white")
    cb=fig.colorbar(ScalarMappable(norm=Normalize(0,top),cmap=art.CMAP),
                    cax=fig.add_axes([.213,.035,.39,.011]),orientation="horizontal")
    cb.ax.tick_params(labelsize=8)
    fig.text(.042,.037,"Contrast    χ = εᵣ − 1",color=GRAY,fontsize=9.7)
    fig.text(.96,.037,"Shared linear scale   ·   Matched surface views",ha="right",fontsize=9.,color=GRAY)
    art.save(fig,out,name)


def directions(out):
    rows=[r for r in read(out/"blocks.csv") if r["selection"]=="primary" and r["candidate"]=="B" and r["axis"]=="tx"]
    amp=max(.1,np.ceil(max(100*abs(float(r["contribution"])) for r in rows)*10)/10)
    cmap=LinearSegmentedColormap.from_list("benefit",["#973A2A","#E28555","#F8F3EC","#40B59D","#083C5F"])
    norm=AsinhNorm(linear_width=.025,vmin=-amp,vmax=amp)
    fig=plt.figure(figsize=(14.6,9.1))
    fig.text(.065,.949,"INSTITUT FRESNEL    /    81 INCIDENT DIRECTIONS",color=GREEN,weight="bold",fontsize=10)
    fig.text(.065,.895,"Where does the neural guide help?",weight="bold",fontsize=20)
    fig.text(.065,.853,"Positive favors B     ·     All receivers and all three frequencies     ·     Shared asinh scale",color=GRAY,fontsize=10.2)
    for i,name in enumerate(NAMES):
        for j,left in enumerate(["C","N","D"]):
            use=[r for r in rows if r["target"]==name and r["reference"]==left]
            assert len(use)==81
            v=np.zeros((9,9))
            for row in use:
                v[(int(row["polar"])-30)//15,int(row["block"])//40]=float(row["contribution"])*100
            x=.08+.305*j
            y=.488-.368*i
            ax=fig.add_axes([x,y,.177,.287])
            ax.imshow(v,interpolation="nearest",origin="lower",cmap=cmap,norm=norm)
            ax.set(xticks=np.arange(0,9,2),xticklabels=np.arange(0,360,80),
                   yticks=np.arange(0,9,2),yticklabels=np.arange(30,151,30))
            ax.tick_params(labelsize=8)
            ax.set_ylabel("Polar (°)",fontsize=9)
            if i==1:ax.set_xlabel("Azimuth (°)",fontsize=9)
            fig.text(x,y+.305,name+"    /    "+left+" − B",weight="bold",fontsize=10.7)
            fig.text(x+.189,y+.155,f"{(v>0).sum()} / 81",fontsize=10.7,weight="bold",color=GREEN)
            fig.text(x+.189,y+.132,"improve",color=GRAY,fontsize=9)
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.136,.043,.48,.012]),orientation="horizontal")
    ticks=np.unique(np.array([-amp,-.10,0.,.10,amp]))
    cb.set_ticks(ticks)
    cb.ax.xaxis.set_major_formatter(lambda v,_:f"{v:g}")
    cb.ax.tick_params(labelsize=8)
    fig.text(.95,.044,"Contribution to Δ normalized error² (pp)",ha="right",fontsize=9,color=GRAY)
    art.save(fig,out,"directions")


def progress(out):
    """Offline endpoint arithmetic. Never rerank candidates or recalculate waves."""
    z={(r["target"],r["arm"],r["selection"]):r for r in read(out/"summary.csv")}
    def val(name,arm,which,key):
        return 100*float(z[name,arm,which][key])
    endpoint=[]
    for n in NAMES:
        for a in ["C","N","D"]:
            def gain(which):return val(n,a,which,"out_tp")-val(n,"B",which,"out_tp")
            def change(arm):return val(n,arm,"primary","out_tp")-val(n,arm,"common","out_tp")
            assert abs(gain("primary")-gain("common")-change(a)+change("B"))<1.e-9
            row=dict(target=n,reference=a,candidate="B",gain_pp=gain("primary"),
                     matched_gain_pp=gain("common"),reference_change_pp=change(a),
                     candidate_change_pp=change("B"),difference_in_changes_pp=change(a)-change("B"))
            for q in ("tp_modulus2","tp_phase2"):
                row[q+"_reduction"]=.01*(val(n,a,"primary",q)-val(n,"B","primary",q))
            endpoint.append(row)
    with (out/"effects.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=endpoint[0],lineterminator="\n")
        w.writeheader()
        w.writerows(endpoint)
    fig=plt.figure(figsize=(11.9,6.65))
    fig.text(.05,.937,"INSTITUT FRESNEL   /   EXPOSED COHORT   /   ENDPOINT DIAGNOSTIC",fontsize=10,color=GREEN,weight="bold")
    fig.text(.05,.871,"How much does the stopping point matter?",fontsize=19,weight="bold")
    fig.text(.05,.822,"From the last iteration reached by all arms to the last accepted state per arm. Changes in percentage points.",fontsize=10.1,color=GRAY)
    for i,n in enumerate(NAMES):
        y0=.523-.345*i
        height=.21
        keys=["fit_pp","out_tp"]
        fig.text(.05,y0+height+.018,n,fontsize=11.8,weight="bold")
        for j,key in enumerate(keys):
            x0=.205+.397*j
            wd=.286
            ax=fig.add_axes([x0,y0,wd,height])
            vals=[val(n,a,m,key) for a in ORDER for m in ("primary","common")]
            lo,hi=min(vals),max(vals)
            margin=max((hi-lo)*.08,.06)
            ax.set(xlim=(lo-margin,hi+margin),ylim=(-.5,3.5),yticks=[])
            ax.tick_params(labelsize=9)
            ax.locator_params(axis="x",nbins=5)
            ax.xaxis.set_major_formatter(lambda x,_:f"{x:g}%")
            ax.grid(axis="x",color="#DCE4EA",lw=.7)
            title="Fitted co-polarized PP" if j==0 else "Held cross-polarized TP"
            fig.text(x0,y0+height+.018,title,fontsize=10,color=GRAY,weight="bold")
            for k,a in enumerate(ORDER):
                yt=y0+(3.5-k)*height/4
                y=3-k
                first,last=(val(n,a,m,key) for m in ("common","primary"))
                left,right=(int(z[n,a,m]["step"])-1 for m in ("common","primary"))
                if not j:
                    count=(f"{left} → {right}" if left!=right else f"{left} = {right}")
                    fig.text(.05,yt,f"{a}      {count}",va="center",color=PALETTE[a],fontsize=10.2,weight="bold")
                delta=last-first
                fig.text(x0+wd+.018,yt,f"{delta:+.3f}" if delta else "0.000",va="center",fontsize=9.4,
                         weight="bold",color=GRAY if not delta else GREEN if delta<0 else GOLD)
                ax.plot([first,last],[y,y],color=PALETTE[a],lw=1.8,zorder=2)
                ax.scatter([first],[y],s=74,facecolors="white",edgecolors=PALETTE[a],lw=1.5,zorder=3)
                ax.scatter([last],[y],s=29,c=PALETTE[a],edgecolors="none",zorder=4)
    handles=[Line2D([],[],color=INK,marker="o",markerfacecolor="white",ls="",label="Common update count"),
             Line2D([],[],color=INK,marker="o",ls="",label="Primary endpoint")]
    fig.legend(handles=handles,ncol=2,frameon=False,bbox_to_anchor=(.282,.039),loc="lower center",fontsize=9.4)
    fig.text(.54,.057,"Negative change lowers the error. Axis limits vary by panel.",color=GRAY,fontsize=9.2)
    art.save(fig,out,"progress")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    out=p.parse_args().out
    panel(out)
    with np.load(out/"maps.npz") as m:
        vmax=max(2.,.5*np.ceil(2*max(m[t+"_"+a].max() for a in ORDER for t in NAMES)))
        for name in NAMES:slices(out,name,m,vmax)
    directions(out)
    progress(out)
