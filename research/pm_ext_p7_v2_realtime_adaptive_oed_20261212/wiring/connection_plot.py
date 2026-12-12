"""Connection geometry and posterior trace ranks. Reads public data only."""
import csv
import json
import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parents[1]/"port_maxwell_highres_3d_benchmark_20261211"))
os.environ.setdefault("MPLCONFIGDIR",str(HERE.parents[2]/".artifacts"/HERE.parent.name/"wiring"/"mpl"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from physics import _port_modes, SIDE
INK="#162e43"
MUTED="#4a6173"
EDGE="#a1b3c2"
PARENT="#186798"
PICK="#b5471c"


def plan(ax,active,color,head):
    sites,modes=_port_modes(False)
    xy=sites[::2,:2]
    offset=modes[::2,:2]*.126
    ax.set_xlim(-1.31,1.31)
    ax.set_ylim(-1.31,1.31)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-SIDE/2,-SIDE/2),SIDE,SIDE,ec="#c1d1dc",fc="#f2f6f8",lw=.8))
    ax.text(0,.17,"Active modes",ha="center",va="center",size=9,color=MUTED)
    ax.text(0,-.005,"   ".join(str(a) for a in active),ha="center",va="center",
            size=10.2,weight="bold",color=color)
    even=sum(a%2==0 for a in active)
    ax.text(0,-.20,f"{even} even / {4-even} odd",ha="center",va="center",size=8.7,color=MUTED)
    for i,(c,d) in enumerate(zip(xy,offset)):
        for j,loc in enumerate((c-d,c+d)):
            u=2*i+j
            on=u in active
            edge=color if on else EDGE
            fill=color if on else "white"
            ax.scatter(*loc,s=137,marker="o" if j==0 else "s",facecolor=fill,edgecolor=edge,
                       linewidth=.86,zorder=3)
            ax.text(*loc,str(u),ha="center",va="center",size=7.5,
                    color="white" if on else MUTED,zorder=4,weight="bold" if on else "normal")
        ax.scatter(*c,marker=".",s=6,color=EDGE,linewidth=0,zorder=2)
    ax.set_title(head,color=INK,weight="bold",size=10.5,pad=4)


def ranks(ax,rows,snr):
    series=[r for r in rows if int(r["snr"])==snr]
    value=np.array([float(r["trace"]) for r in series])
    assert len(series)==1820 and np.all(np.diff(value)>=0)
    original,=[i for i,r in enumerate(series) if r["parent"]=="1"]
    ranks=np.arange(1,1821)
    margin=.11*np.ptp(value)
    ax.set_xlim(-50,1871)
    ax.set_ylim(value.min()-margin,value.max()+margin)
    ax.spines[["right","top"]].set_visible(False)
    ax.plot(ranks,value,color="#617890",lw=1.7,zorder=2)
    ax.grid(axis="y",color="#dce3e9",lw=.65)
    ax.tick_params(length=2.5,pad=2.8,labelsize=8.6)
    ax.set_xlabel("Connection rank",size=9.3)
    ax.set_ylabel("Network covariance trace",size=9.3)
    ax.set_xticks([1,600,1200,1820])
    for i,color,lab,off in [(original,PARENT,"Original",(-8,13)),(0,PICK,"Selected",(6,-1))]:
        ax.scatter(ranks[i],value[i],s=27,color=color,zorder=3)
        label=f"{lab}   #{i+1}"
        ax.annotate(label,(ranks[i],value[i]),xytext=off,textcoords="offset points",
                    ha="right" if i else "left",va="center",color=color,size=8.7,weight="bold")
    ax.set_title(f"{snr} dB",size=10.5,pad=9,weight="bold")
    ax.text(.033,.89,f"{100*(1-value[0]/value[original]):.1f}% lower",size=11,weight="bold",
            color=PICK,transform=ax.transAxes)


def main():
    with (HERE/"connections.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    cfg=json.loads((HERE/"design.json").read_text())
    assert cfg["active"]["70"]==cfg["active"]["80"]
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":MUTED,
                         "axes.titlecolor":INK,"xtick.color":MUTED,"ytick.color":MUTED,
                         "axes.edgecolor":EDGE,"pdf.fonttype":42})
    fig=plt.figure(figsize=(11.9,4.35))
    fig.text(.022,.918,"Which four ports should drive the array?",size=15,weight="bold")
    fig.text(.022,.846,"Empty-field A-optimal design    /    All 1,820 connections    /    Four frequencies"
             "    /    24 fixed switch codes    /    48 s per scan",size=9.3,color=MUTED)
    for x,active,color,title in ((.012,cfg["parent"],PARENT,"Original connection"),
                                 (.245,cfg["active"]["70"],PICK,"Selected connection")):
        plan(fig.add_axes((x,.216,.23,.53)),active,color,title)
    for x,snr in ((.527,70),(.786,80)):
        ranks(fig.add_axes((x,.256,.193,.47)),rows,snr)
    fig.text(.022,.106,"Array shown from above. Each site has two polarization modes, drawn side by side."
             " Circles mark azimuthal modes and squares the orthogonal modes.",size=8.65,color=MUTED)
    fig.text(.022,.052,"Filled symbols are active. Ranks minimize the sum of posterior covariance traces"
             " for the unloaded 16-port networks before any target is measured.",size=8.65,color=MUTED)
    for ext in ("png","pdf"):
        fig.savefig(HERE/("selection."+ext),dpi=225,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
