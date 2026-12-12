"""Render grid and two-body diagnostics from audited data, without solving fields."""
from collect import HERE, OUTPUT, NAMES, FREQUENCIES, folder
from physics import SIDE
from pathlib import Path
import argparse
import csv
import os
import numpy as np
os.environ.setdefault("MPLCONFIGDIR",str(OUTPUT/"mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import MaxNLocator

INK="#152c41"
SUB="#425b70"
LIGHT="#dde6eb"
TEAL="#007c79"
BLUE="#2868ac"
GOLD="#ba521e"
plt.rcParams.update({"font.size":8.6,"text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":"#a5b5bf",
    "xtick.color":SUB,"ytick.color":SUB,"axes.spines.top":False,"axes.spines.right":False,
    "pdf.fonttype":42,"ps.fonttype":42,"axes.titlesize":9.6,"axes.titleweight":"bold",
    "axes.linewidth":.7,"xtick.major.size":3,"ytick.major.size":3,"xtick.major.width":.6,
    "ytick.major.width":.6,"mathtext.fontset":"stix","legend.frameon":False})

def save(fig,dest,name):
    dest.mkdir(exist_ok=True,parents=True)
    for ext in ("pdf","png"):
        fig.savefig(dest/(name+"."+ext),dpi=270,facecolor="white",metadata={"Creator":"Inv_SLAM"})
    plt.close(fig)

def mesh(rows,dest):
    by_name={r["name"]:r for r in rows}
    assert set(by_name)==set(NAMES)
    colors=LinearSegmentedColormap.from_list("temperature",["#eff5f6","#a7d8d3","#36928a","#174568"])
    fig,axes=plt.subplots(1,3,figsize=(7.65,3.87))
    fig.subplots_adjust(left=.207,bottom=.117,right=.991,top=.816,wspace=.127)
    metrics=(("A   Total wave (%)","raw_rel",100),("B   Scattered wave (%)","contrast_rel",100),
             ("C   Shift / noise RMS","rms_noise_units",1))
    keys=("coded","h1","h2")
    names=("Core–shell","Hollow cube","Sphere pair")
    for i,(ax,(title,suffix,scale)) in enumerate(zip(axes,metrics)):
        data=scale*np.array([[float(by_name[name][f"{key}_{suffix}"]) for key in keys] for name in NAMES])
        limit=10*np.ceil(np.max(data)/10)
        ax.set_title(title,loc="left",pad=7)
        for k,s in enumerate(("Fit","H1","H2")):
            ax.text(k,-.54,s,ha="center",va="bottom",color=SUB,fontsize=8.8)
        for j,row in enumerate(data):
            y=j+(j//3)*.22
            if not i:
                ax.text(-.79,y,str((6,9,12)[j%3]),ha="right",va="center",fontsize=8.7)
                if j%3==1:
                    ax.text(-1.4,y,names[j//3],ha="right",va="center",fontsize=9)
            for k,val in enumerate(row):
                color=colors(val/limit)
                ax.add_patch(Rectangle((k-.49,y-.48),.98,.96,facecolor=color,edgecolor="none"))
                textcolor="white" if val/limit>.61 else INK
                ax.text(k,y,f"{val:.1f}",color=textcolor,ha="center",va="center",fontsize=8.4)
        if not i:
            ax.text(-.81,-.54,r"$\epsilon'_r$",ha="right",va="bottom",fontsize=11,color=SUB)
            ax.text(-1.4,-.54,"Geometry",ha="right",va="bottom",color=SUB,fontsize=8.8)
        ax.set(xlim=(-.5,2.5),ylim=(8.96,-1.14))
        ax.axis("off")
    fig.text(.018,.931,"Reference-grid sensitivity",fontsize=12,fontweight="bold")
    fig.text(.982,.935,"24³ compared with 32³",ha="right",color=SUB,fontsize=9.4)
    fig.text(.02,.042,"Each panel uses its own scale. H1 uses two held-out probes. H2 uses 4.6 GHz.",fontsize=8.4,color=SUB)
    save(fig,dest,"grid_effect")

def interaction(rows,source,dest):
    fig,axes=plt.subplots(2,2,figsize=(7.65,5.65),gridspec_kw={"height_ratios":[.92,1.05]})
    fig.subplots_adjust(left=.083,right=.977,top=.84,bottom=.111,hspace=.61,wspace=.246)
    ax=axes[0,0]
    ax.set_title("A   Sphere pair along the line of centers",loc="left",pad=9)
    ax.set_aspect("equal")
    ax.set(xlim=(-.57,.45),ylim=(-.28,.28))
    for r,s,c,l in ((.246,-1,BLUE,"1"),(.188,1,TEAL,"2")):
        a=s*(r+.018)
        ax.add_patch(Circle((a,0),r,fc=c,alpha=.2,ec="none"))
        ax.add_patch(Circle((a,0),r,fc="none",ec=c,lw=1.2))
        ax.text(a,.038,l,ha="center",va="center",color=c,fontsize=12,fontweight="bold")
        ax.text(a,-.043,rf"$r={r:.3f}\lambda_0$",ha="center",va="center",color=INK,fontsize=10)
    ax.annotate(r"$g=0.036\lambda_0$",xy=(0,0),xytext=(.06,.223),ha="center",fontsize=10,
                arrowprops={"arrowstyle":"->","color":INK,"lw":.7,"shrinkB":2.})
    ax.axis("off")
    ax=axes[0,1]
    ax.set_title("B   The gap is narrower than one voxel",loc="left",pad=9)
    ax.set(xlim=(-.101,.101),ylim=(-.06,1.13))
    t=np.linspace(-.1,.1,4400)
    origin=np.array([-.006,.013,-.007])
    axis=np.array([1.,.17,.12])
    points=origin+t[:,None]*axis/np.linalg.norm(axis)
    ax.axvspan(-.018,.018,fc="#eef3f7",zorder=-3)
    ax.plot(t,(np.abs(t)>=.018).astype(float),color="#7b8b99",lw=1.3,ls=":",label="Analytic")
    for grid,col,ls in ((24,GOLD,"--"),(32,BLUE,"-")):
        with np.load(folder(source,grid)/"vault/gap_e09.npz") as data:
            density=data["x_fine"]/8
        idx=np.floor((points/SIDE+.5)*grid).astype(int)
        ax.plot(t,density[tuple(idx.T)],color=col,lw=1.3,ls=ls,label=f"{grid}³")
    ax.set(xlabel=r"Axial distance from gap midpoint, $s/\lambda_0$",ylabel="Volume fraction",
           yticks=[0,.5,1],xticks=[-.1,-.05,0,.05,.1])
    ax.legend(loc="lower right",fontsize=7.6,handlelength=1.65,borderaxespad=.05)
    eps=(6,9,12)
    colors=(BLUE,TEAL,GOLD)
    markers=("o","s","^")
    ratio={(r["direction"],int(r["n"]),int(r["name"][-2:]),float(r["f_GHz"])):float(r["ratio"]) for r in rows}
    assert len(ratio)==60
    lo=min(ratio.values())
    hi=max(ratio.values())
    for i,(ax,key,title) in enumerate(zip(axes[1],("sphere1_to_2","sphere2_to_1"),
              ("C   Field from sphere 1 in sphere 2","D   Field from sphere 2 in sphere 1"))):
        ax.set_title(title,loc="left",pad=10)
        for j,peak in enumerate(eps):
            for grid in (24,32):
                values=[ratio[key,grid,peak,f] for f in FREQUENCIES]
                ax.plot(FREQUENCIES,values,marker=markers[j],ms=4.3,mew=.9,color=colors[j],
                        lw=1.18 if grid==32 else .9,ls="-" if grid==32 else "--",
                        mfc=colors[j] if grid==32 else "white",zorder=3+int(grid==32))
        ax.set(xlim=(2.28,4.72),ylim=(max(0,lo-.052),hi+.05),xlabel="Frequency (GHz)",xticks=FREQUENCIES)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if not i: ax.set_ylabel("Field / incident field")
        ax.grid(axis="y",color=LIGHT,lw=.7)
    handles=[Line2D([],[],marker=m,color=c,ls="none",label=r"$\epsilon'_r="+str(e)+"$",ms=5.2)
             for e,c,m in zip(eps,colors,markers)]
    handles.extend([Line2D([],[],marker="o",color=SUB,ms=4.3,ls="--",mfc="white",label="24³"),
                    Line2D([],[],marker="o",color=SUB,ms=4.3,ls="-",label="32³")])
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.994,.975),ncols=5,fontsize=8.6,
               handletextpad=.34,columnspacing=.7,handlelength=1.9)
    fig.text(.025,.932,"Coupling across a narrow gap",fontsize=11.7,fontweight="bold")
    fig.text(.025,.024,"Each field ratio uses all 18 incident fields and weights the receiver volume by cell occupancy.",color=SUB,fontsize=8.1)
    save(fig,dest,"interaction")

def resolution(rows,dest):
    lookup={(r["view"],r["name"],int(r["grid"])):float(r["ratio"]) for r in rows}
    assert len(lookup)==54
    xmax=max(1.17,1.06*max(lookup.values()))
    fig,axes=plt.subplots(1,3,figsize=(7.65,4.12),sharex=True,sharey=True)
    fig.subplots_adjust(left=.215,right=.979,top=.774,bottom=.183,wspace=.13)
    y=np.arange(9)+(np.arange(9)//3)*.31
    for i,(key,title) in enumerate((("coded","A   Four fit frequencies"),("h1","B   Held-out probes"),
                                    ("h2","C   Held-out frequency"))):
        ax=axes[i]
        ax.set(xlim=(0,xmax),ylim=(y[-1]+.52,-.56))
        ax.axvspan(1,xmax,facecolor="#fcefe4",edgecolor="none",zorder=-5)
        ax.axvline(1,color="#aa4826",lw=.9,zorder=2.2,ls="--")
        ax.grid(axis="x",color=LIGHT,lw=.6,zorder=-4)
        for j in (2,5):
            ax.axhline(y[j]+.655,color="#b5c6cf",lw=.78,zorder=0)
        for j,name in enumerate(NAMES):
            u,v=lookup[key,name,24],lookup[key,name,32]
            ax.plot([u,v],[y[j]-.13,y[j]+.13],color="#94a5b5",lw=.85,zorder=1)
            ax.scatter(u,y[j]-.13,marker="o",s=23,fc=BLUE,ec="white",lw=.4,zorder=3)
            ax.scatter(v,y[j]+.13,marker="s",s=21,fc="white",ec=TEAL,lw=1.12,zorder=3)
        ax.set_title(title,loc="left",pad=7)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_yticks(y,labels=[str(e) for e in (6,9,12)*3])
        ax.set_xticks([0,.25,.5,.75,1.0],["0","0.25","0.5","0.75","1"])
    for j,title in enumerate(("Core–shell","Hollow cube","Sphere pair")):
        axes[0].text(-.205,y[3*j+1],title,ha="right",va="center",transform=axes[0].get_yaxis_transform())
    axes[0].text(-.113,-.91,r"$\epsilon'_r$",transform=axes[0].get_yaxis_transform(),fontsize=10.7,ha="center")
    handles=[Line2D([],[],color=BLUE,ls="none",marker="o",ms=5.1,label="24³ to 32³"),
             Line2D([],[],color=TEAL,ls="none",marker="s",ms=4.9,mfc="white",label="32³ to 24³")]
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.991,.987),ncols=2,fontsize=8.8,
               handletextpad=.24,columnspacing=1.2)
    fig.text(.022,.927,"Known-geometry test with three permittivities",fontsize=11.4,fontweight="bold")
    fig.text(.592,.071,"Distance to the true level / distance to the closest alternative",ha="center",fontsize=9.4)
    fig.text(.022,.014,"Noiseless waves and known switches. A ratio above 1 means another level fits better on the other grid.",
             fontsize=8.05,color=SUB)
    save(fig,dest,"resolution")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=OUTPUT)
    p.add_argument("--tables",type=Path,default=HERE)
    p.add_argument("--dest",type=Path,default=HERE)
    args=p.parse_args()
    with (args.tables/"grid_effect.csv").open() as f: mesh(list(csv.DictReader(f)),args.dest)
    with (args.tables/"interaction.csv").open() as f: interaction(list(csv.DictReader(f)),args.source,args.dest)
    with (args.tables/"resolution.csv").open() as f: resolution(list(csv.DictReader(f)),args.dest)
