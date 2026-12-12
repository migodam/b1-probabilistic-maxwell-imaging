"""Plot paired clean-wave discretization shifts, normalized three ways."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
HERE=Path(__file__).resolve().parent
rows=list(csv.DictReader((HERE/"grid_effect.csv").open()))
names={
    "four_cubes":"Four cubes", "eccentric_core_shell":"Eccentric shell",
    "hollow_cube":"Hollow cube", "two_cubes":"Two cubes",
    "crossed_bars":"Crossed bars", "graded_shell":"Graded shell",
    "eccentric_core_shell_high":"Eccentric shell, 6 / 9",
    "hollow_cube_high":"Hollow cube, 9"}
plt.rcParams.update({"font.size":9.0,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":"#b3bcc4",
                     "text.color":"#132941","axes.labelcolor":"#132941","pdf.fonttype":42})
fig,axes=plt.subplots(1,3,figsize=(10.6,4.3),sharey=True)
fig.subplots_adjust(left=.18,right=.979,bottom=.13,top=.78,wspace=.16)
views=[("coded","#275890","o","Training codes"),("h1","#118278","s","H1   New probes"),
       ("h2","#c45123","^","H2   New frequency")]
y=np.arange(len(rows))
for ax,(label,suffix,scale) in zip(axes,[("A   Raw waves (%)","_raw_rel",100),
                                      ("B   Background removed (%)","_contrast_rel",100),
                                      ("C   Shift / noise RMS","_rms_noise_units",1)]):
    ax.set_title(label,loc="left",fontsize=10.3,fontweight="bold",pad=9)
    ax.set_ylim(len(rows)-.5,-.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x",linewidth=.6,color="#e1e7ea")
    if len(rows)>6:
        ax.axhspan(5.5,len(rows)-.5,color="#f0f4f8",zorder=-1)
    for i in y[1:]:
        ax.axhline(i-.5,color="#e2e7ed",linewidth=.5,zorder=0)
    peak=0
    for i,(view,col,marker,title) in enumerate(views):
        values=[scale*float(r[view+suffix]) for r in rows]
        peak=max(peak,max(values))
        ax.scatter(values,y+(i-1)*.20,s=25,marker=marker,c=col,linewidths=0,zorder=3)
    ax.set_xlim(0,peak*1.09)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="both",length=0,pad=5,colors="#425668")
    ax.set_yticks(y,labels=[names[r["name"]] for r in rows])
axes[-1].axvline(1,color="#8795a4",lw=1,ls="--",zorder=1)
handles=[Line2D([],[],linestyle="none",marker=m,color=c,markersize=5.5,label=t)
         for _,c,m,t in views]
fig.legend(handles=handles,loc="upper right",frameon=False,ncols=3,bbox_to_anchor=(.983,.98),
           columnspacing=1.45,handletextpad=.25)
fig.text(.035,.929,"Grid sensitivity   24³ vs 32³",fontsize=13.5,fontweight="bold")
fig.text(.035,.022,"Clean responses on paired grids. Relative errors use the 32³ response. Shading marks high-contrast variants.",
         color="#526476",fontsize=8.8)
for ext in ("pdf","png"):
    fig.savefig(HERE/("grid_effect."+ext),dpi=230,facecolor="white")
