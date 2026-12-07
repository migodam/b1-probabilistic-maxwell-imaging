"""Scientific plot of the frozen bulk, cut, and shared-trace interventions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def load(folder,n):
    return json.loads((folder/n).read_text())


def render(folder,output):
    phase=load(folder,"native_phase24.json")["phases"]
    discr=load(folder,"native_factors24.json")["rows"]
    cut1=load(folder,"cut_factors24_q1.json")["rows"]
    cut4=load(folder,"cut_factors24_q4.json")["rows"]
    attribution=load(folder,"attribution_trace24.json")
    colors=("#195477","#b15532")
    neutrals=("#fbfbfa","#252727","#b7b9b7")
    labels=(r"$8.6+0.26i$",r"$12+0.26i$")
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":neutrals[1],"axes.edgecolor":"#696969"})
    fig=plt.figure(figsize=(13.0,4.15),facecolor=neutrals[0],layout="constrained")
    ax1,ax2,ax3=fig.subplots(1,3,gridspec_kw={"width_ratios":[1,1.55,1.37]})
    orders=(0,2,4)
    for i,real in enumerate((8.6,12.)):
        y=[max(abs(d["phase_error_rad"]) for d in phase if d["epsilon"][0]==real and d["order"]==n)
           for n in orders]
        ax1.semilogy(orders,y,marker="o",lw=2,ms=5,color=colors[i],label=labels[i])
        ax1.text(4.12,y[-1]*1.03,f"{y[-1]:.1e}",color=colors[i],fontsize=8,va="center")
    ax1.set(xlim=(-.15,5.15),xticks=orders,xticklabels=["Native","Order 2","Order 4"],
            title="A  Uniform material",ylabel="Largest tested phase error per cell / rad")
    ax1.grid(axis="y",alpha=.25,which="both")
    ax1.legend(loc="upper right",frameon=False)

    path=("Old moment","Native O2 + near","Pulse q=1","Cut q=4","Shared tangential trace")
    x=np.arange(len(path))
    with np.load(folder/"trace_gate_d24_waves.npz",allow_pickle=False) as trace:
        for i,tag in enumerate(("e086","e120")):
            prefix=("8p6","12p0")[i]
            mask=np.triu(np.ones((8,8),bool))&(np.arange(8)[None]>=6)
            sigma=np.sqrt(np.mean(abs(trace[f"{prefix}_n24_l5"][mask]-trace[f"{prefix}_truth"][mask])**2))/.0002
            pick=lambda arms,name: next(r["held_sigma"] for r in arms if r["name"]==name)
            y=(pick(discr,tag+"_near0_native0"),pick(discr,tag+"_near1_native2"),
               pick(cut1,tag+"_first_scalar"),pick(cut4,tag+"_first_scalar"),sigma)
            ax2.semilogy(x+.025*(2*i-1),y,ls="none",marker="o" if i==0 else "s",ms=6,color=colors[i])
            ax2.text(x[-2]-.05,y[-2]*np.exp(.48*(1-2*i)),f"{y[-2]:.2f}",color=colors[i],fontsize=8,ha="center")
    ax2.set(xticks=x,xticklabels=path,title="B  Fixed 24³ spheres",ylabel="Clean held-out raw wave RMS / σ",ylim=(3.3e-7,150))
    ax2.tick_params(axis="x",labelrotation=25)
    ax2.axhline(2,color="#aa4845",ls="--",lw=1)
    ax2.text(-.13,2.45,"2σ gate",color="#963b38",fontsize=8)
    ax2.grid(axis="y",alpha=.25)

    shades=("#297e90","#aa4845","#aab6af")
    names=("dispersion","near","remaining_trace_route_difference")
    cats=("Dispersion","Mother-cell near","Whole trace route")
    idx=0
    for i,case in enumerate(("e086","e120")):
        for order in (2,4):
            item=next(d for d in attribution if d["epsilon"]==case and d["order"]==order)
            data=item["energy_shapley_percent"]
            left=0.
            for j,(name,cl) in enumerate(zip(names,shades)):
                value=data[name]
                xp=left if value>=0 else 0
                ax3.barh(idx,value,left=xp,color=cl,height=.61,label=cats[j] if idx==0 else None)
                if value>=0:
                    if value>10:
                        ax3.text(left+value/2,idx,f"{value:.1f}",ha="center",va="center",color="white" if j==0 else "#253029",fontsize=8)
                    left+=value
            idx+=1
    ax3.axvline(0,color="#474747",lw=.7)
    ax3.set(xlim=(-9,104),yticks=np.arange(4),yticklabels=["8.6 O2","8.6 O4","12 O2","12 O4"],
            title="C  Intervention-dependent attribution",xlabel="Baseline squared residual / %")
    ax3.invert_yaxis()
    ax3.legend(loc="lower center",bbox_to_anchor=(.51,-.375),frameon=False,fontsize=8,ncol=2)
    fig.savefig(output,dpi=190,facecolor=fig.get_facecolor())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,default=HERE/"bulk_evidence")
    parser.add_argument("--out",type=Path,default=HERE/"bulk_figure.png")
    args=parser.parse_args()
    render(args.evidence,args.out)
