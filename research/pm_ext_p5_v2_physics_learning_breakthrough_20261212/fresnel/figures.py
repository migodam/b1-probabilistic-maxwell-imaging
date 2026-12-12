"""Fresnel sections and matched isosurfaces from the scored 24^3 arrays."""
from pathlib import Path
from itertools import permutations
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, AsinhNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
INK, GRAY, GREEN, GOLD = "#122842", "#465E75", "#007466", "#BC531E"
COLORS = {"C": "#325B82", "B": "#B64D19", "gt": GREEN}
CMAP = LinearSegmentedColormap.from_list("indigo_amber", [
    (0., "#0C2038"), (.12, "#15415C"), (.25, "#116D77"), (.44, "#32A494"),
    (.60, "#A9DA9F"), (.76, "#F9D277"), (.90, "#F8814B"), (1., "#FFF3D8")])
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.titleweight":"bold",
                     "text.color":INK, "xtick.color":GRAY, "ytick.color":GRAY,"axes.labelcolor":GRAY,
                     "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False, "axes.axisbelow":True,
                     "xtick.major.size":0, "ytick.major.size":0, "figure.facecolor":"white"})


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig, folder, name):
    fig.savefig(folder/(name+".png"), dpi=260, facecolor="white")
    fig.savefig(folder/(name+".pdf"), dpi=320, facecolor="white")
    plt.close(fig)


def triangles(x, level=.5):
    """Marching tetrahedra on the cell-center lattice. Add an air layer outside the box."""
    a = np.pad(x,1)
    stride = 160/len(x)
    T = []
    for order in permutations(range(3)):
        shifts = np.vstack((np.zeros(3,int),np.cumsum(np.eye(3,dtype=int)[list(order)],axis=0)))
        vals = np.stack([a[tuple(slice(k,k+len(a)-1) for k in off)] for off in shifts], axis=-1)
        mask = (vals>=level)@np.array([1,2,4,8])
        for pattern in range(1,15):
            ids = np.argwhere(mask==pattern)
            if not len(ids):
                continue
            values = vals[tuple(ids.T)]
            high = [i for i in range(4) if pattern & (1<<i)]
            low = [i for i in range(4) if not pattern & (1<<i)]
            def cross(i,j):
                t = ((level-values[:,i])/(values[:,j]-values[:,i]))[:,None]
                return ids+shifts[i]+t*(shifts[j]-shifts[i])
            if len(high)==1 or len(low)==1:
                if len(high)>1: high,low = low,high
                T.append(np.stack([cross(high[0],j) for j in low],axis=1))
            else:
                i,j=high
                k,l=low
                u,v,w,b=cross(i,k),cross(i,l),cross(j,l),cross(j,k)
                T.extend((np.stack([u,v,w],axis=1),np.stack([w,b,u],axis=1)))
    if not T:
        return np.empty((0,3,3))
    return (np.concatenate(T)-.5)*stride-80.


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)


def iso(ax, tri, center, half):
    look = unit(np.array([1.25,-1.65,.94]))
    right = unit(np.cross([0.,0.,1.],look))
    up = np.cross(look,right)
    R = np.stack([right,up,look],axis=1)
    ax.set(xlim=(-half,half),ylim=(-half,half),aspect="equal",xticks=[],yticks=[])
    ax.set_facecolor("#EFF5F7")
    if len(tri):
        v = (tri-center)@R
        a,b = v[:,1]-v[:,0],v[:,2]-v[:,0]
        n = unit(np.cross(a,b))
        n *= np.where(n[:,2]>=0,1,-1)[:,None]
        order = np.argsort(v[:,:,2].mean(axis=1))
        depth = v[:,:,2].mean(axis=1)
        sun = unit(np.array([-.55,.81,.67]))
        lambert = np.maximum(n@sun,0)
        spec = np.maximum(n@unit(sun+[0.,0.,1.]),0)**18
        light = np.clip(.30+.44*lambert+.12*n[:,2]+.11*depth/half,.08,.93)
        dark = np.array([.015,.085,.18])
        hue = np.array([.11,.78,.72])
        shade = dark[None,:]+(hue-dark)[None,:]*light[:,None]+.29*spec[:,None]
        shade = np.clip(shade,0,1)
        pc = PolyCollection(v[order,:,:2],facecolors=shade[order],edgecolors=shade[order],
                            linewidths=.16, antialiaseds=True, rasterized=True)
        ax.add_collection(pc)
    for axis,name in enumerate("xyz"):
        tip = np.array([-.74,-.72])+R[axis,:2]*.19
        ax.plot(np.array([-.74,tip[0]])*half,np.array([-.72,tip[1]])*half,color=GRAY,linewidth=.8)
        pos=(np.array([-.74,-.72])+R[axis,:2]*.26)*half
        ax.text(*pos,name,fontsize=7,ha="center",va="center",color=GRAY)
    ax.plot([half*.85-20,half*.85],[-.82*half]*2,color=GRAY,lw=1.4)
    ax.text(half*.85-10,-.77*half,"20 mm",fontsize=7,ha="center",va="bottom",color=GRAY)


def anatomy(folder, target, maps, main_scores, vmax):
    names = ["gt","C","B"]
    data = [maps[target+"_"+k] for k in names]
    mm = maps[target+"_mm"]
    idx = maps[target+"_idx"]
    mesh = [triangles(x) for x in data]
    bounds = np.concatenate(mesh).reshape(-1,3)
    center = .5*(bounds.max(axis=0)+bounds.min(axis=0))
    half = max(46., np.linalg.norm(bounds-center,axis=1).max()*1.14)
    fig = plt.figure(figsize=(12.0,8.65))
    fig.text(.042,.963,"INSTITUT FRESNEL     /     3D MEASUREMENTS",weight="bold",color=GREEN,fontsize=10)
    fig.text(.042,.916,target,weight="bold",fontsize=23)
    fig.text(.958,.925,"24³        160 mm cube        210 s per arm",ha="right",fontsize=11,color=GRAY)
    fig.text(.958,.886,"Measured PP for fitting    ·    Unseen TP at 7.50–8.00 GHz",ha="right",fontsize=10,color=GRAY)
    cols = [.300,.490,.680,.870]
    for xc,k in zip(cols,("XY    /    z","XZ    /    y","YZ    /    x","3D    /    χ")):
        n = cols.index(xc)
        val = f"{mm[[2,1,0][n]]:g} mm" if n<3 else "0.50"
        fig.text(xc,.832,k+" = "+val,ha="center",weight="bold",fontsize=10.8,color=INK)
    for j,k in enumerate(names):
        bottom = .568-.248*j
        mid = bottom+.123
        fig.text(.042,mid+.058,("Nominal","C   Physics","B   INR")[j],weight="bold",color=COLORS[k],fontsize=13)
        if k=="gt":
            labels = ("Volume fractions","Published geometry","Material reference")
        else:
            row = next(r for r in main_scores if r["target"]==target and r["arm"]==k)
            labels = (f"Rel-L₂     {float(row['contrast_rel_l2']):.3f}",f"IoU         {float(row['iou']):.3f}",
                      f"TP          {100*float(row['out_tp']):.2f}%")
        for i,lab in enumerate(labels):
            fig.text(.042,mid+.013-i*.031,lab,fontsize=9.4,color=GRAY if i<2 or k=="gt" else INK,
                     weight="normal" if i<2 or k=="gt" else "bold")
        for column,axis in enumerate([2,1,0,None]):
            ax = fig.add_axes([cols[column]-.087,bottom,.174,.240])
            if axis is None:
                iso(ax,mesh[j],center,half)
            else:
                arr = np.take(data[j],int(idx[axis]),axis=axis).T
                ax.imshow(arr,origin="lower",cmap=CMAP,vmin=0,vmax=vmax,
                          interpolation="nearest",extent=(-80,80,-80,80))
                ax.set(xticks=[],yticks=[])
                ax.plot([45,65],[-67,-67],color="#E6F3F4",lw=1.5)
    cb=fig.colorbar(ScalarMappable(norm=Normalize(0,vmax),cmap=CMAP),
                    cax=fig.add_axes([.217,.041,.347,.012]),orientation="horizontal")
    cb.ax.tick_params(labelsize=8)
    fig.text(.042,.042,"Contrast    χ = εᵣ − 1",color=GRAY,fontsize=10)
    fig.text(.96,.037,"Identical color limits    ·    Linear isosurfaces    ·    Bars = 20 mm",
             fontsize=8.7,color=GRAY,ha="right")
    save(fig,folder,target)


def waves(folder, main_scores):
    frequencies=[7500,7750,8000]
    raw = [r for r in load(folder/"waves.csv") if r["selection"]=="primary" and r["group"]=="out_tp"]
    hist = {r["target"]: 100*float(r["historical_24"]) for r in load(folder/"historical.csv")}
    fig=plt.figure(figsize=(11.2,5.1))
    fig.text(.052,.918,"INSTITUT FRESNEL   /   BLIND CROSS-POLARIZATION",fontsize=10,weight="bold",color=GREEN)
    fig.text(.052,.825,"Extrapolation beyond the fitted frequencies",fontsize=19,weight="bold")
    fig.text(.052,.758,"6,561 measured channels per object    ·    Relative complex error    ·    Lower is better",fontsize=10.5,color=GRAY)
    maxerr = max(100*float(r["relative_l2"]) for r in raw)
    minerr = min(100*float(r["relative_l2"]) for r in raw)
    ylim = (np.floor((min(50,minerr)-4)/5)*5,np.ceil((max(58,maxerr)+5)/5)*5)
    for i,name in enumerate(hist):
        ax=fig.add_axes([.082+i*.483,.229,.395,.423])
        ax.set_title(name,loc="left",pad=9,fontsize=13)
        ax.set(xlim=(-.23,3.47),ylim=ylim,xticks=np.arange(4),xticklabels=["7.50","7.75","8.00","Pooled"])
        ax.axvspan(2.48,3.5,color="#F2F6F8",zorder=0)
        ax.yaxis.set_major_formatter(lambda y,_:f"{y:g}%")
        ax.grid(True,axis="y",color="#DADFE5",lw=.8)
        ax.set_xlabel("Frequency (GHz)",labelpad=7)
        for k,a in enumerate(["C","B"]):
            vals=[100*float(next(r["relative_l2"] for r in raw if r["target"]==name and r["arm"]==a and r["frequency_MHz"]==str(f))) for f in frequencies]
            pooled=100*float(next(r["out_tp"] for r in main_scores if r["target"]==name and r["arm"]==a))
            ax.plot(np.arange(3),vals,color=COLORS[a],marker=("o","D")[k],lw=2,ms=6)
            x=2.77+k*.41
            ax.plot([x],[pooled],marker=("o","D")[k],ms=7,color=COLORS[a])
            other=100*float(next(r["out_tp"] for r in main_scores if r["target"]==name and r["arm"]!=a))
            off=12 if pooled>other or (pooled==other and a=="C") else -13
            ax.annotate(f"{pooled:.2f}",(x,pooled),xytext=(0,off),textcoords="offset points",
                        ha="center",va="center",weight="bold",fontsize=8.6,color=COLORS[a])
        ax.plot([2.52,3.43],[hist[name]]*2,ls="--",lw=1.1,color=GREEN,zorder=1)
    handles=[Line2D([],[],color=COLORS[a],marker=m,lw=2,label=l) for a,m,l in
             [("C","o","C   Matched physics"),("B","D","B   Coordinate field")]]
    handles.append(Line2D([],[],color=GREEN,lw=1.3,ls="--",label="Historical T4 continuation, pooled only"))
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.025),ncol=3,frameon=False,fontsize=10)
    save(fig,folder,"waves")


def detail(folder,maps,vmax):
    """Full-depth material projections, plus a view of all distinct transmitter directions."""
    rec = [r for r in load(folder/"direction_blocks.csv")
           if r["selection"]=="primary" and r["axis"]=="tx"]
    target_names = ["TwoCubes","CubeSpheres"]
    fig=plt.figure(figsize=(12.4,8.45))
    fig.text(.04,.954,"INSTITUT FRESNEL    /    OFFLINE DIAGNOSTICS",fontsize=10,weight="bold",color=GREEN)
    fig.text(.04,.906,"Peak contrast and cross-polarization error by source",fontsize=19,weight="bold")
    fig.text(.04,.866,"Central 80 × 80 mm    ·    Maximum over all z    ·    Bars = 20 mm",fontsize=10.5,color=GRAY)
    fig.text(.955,.866,"All TP channels at 7.50–8.00 GHz",fontsize=10.5,color=GRAY,ha="right")
    cmap=LinearSegmentedColormap.from_list("gain",[(0.,"#A72A30"),(.28,"#EB9254"),(.5,"#F6F3EE"),
                                                   (.72,"#3AB8A2"),(1.,"#073958")])
    top=max(1.,float(np.ceil(max(abs(float(row["contribution"])*100) for row in rec))))
    norm=AsinhNorm(linear_width=.03,vmin=-top,vmax=top)
    mat_norm=AsinhNorm(linear_width=.6,vmin=0,vmax=vmax)
    for i,label in enumerate(target_names):
        bottom = .516-i*.377
        width = .192
        height = width*12.4/8.45
        for j,k in enumerate(["gt","C","B"]):
            x=.04+.21*j
            ax=fig.add_axes([x,bottom,width,height])
            val=maps[label+"_"+k][6:18,6:18,:].max(axis=2)
            ax.imshow(val.T,origin="lower",extent=(-40,40,-40,40),interpolation="nearest",
                      norm=mat_norm,cmap=CMAP)
            ax.set(xticks=[],yticks=[])
            ax.plot([14,34],[-34,-34],lw=1.5,color="#E6F3F4")
            left=["Nominal","C   Physics","B   INR"][j]
            fig.text(x,bottom+height+.012,left,weight="bold",fontsize=10.6,color=COLORS[k])
            fig.text(x+width,bottom+height+.012,f"max  {val.max():.2f}",ha="right",fontsize=9.5,color=GRAY)
        rows=[r for r in rec if r["target"]==label]
        az=sorted({int(r["block"]) for r in rows})
        polar=sorted({int(r["tx_polar_deg"]) for r in rows})
        gain=np.full((len(polar),len(az)),np.nan)
        for r in rows:
            gain[polar.index(int(r["tx_polar_deg"])),az.index(int(r["block"]))]=100*float(r["contribution"])
        assert gain.size==len(rows)==81 and np.isfinite(gain).all()
        ax=fig.add_axes([.75,bottom,width,height])
        ax.imshow(gain,origin="lower",norm=norm,cmap=cmap,interpolation="nearest")
        ax.set(xticks=np.arange(len(az))[::2],yticks=np.arange(len(polar))[::2],
               xticklabels=az[::2],yticklabels=polar[::2])
        ax.tick_params(labelsize=8.2)
        ax.set_ylabel("Polar (°)",fontsize=9.4)
        ax.set_xlabel("Azimuth (°)",fontsize=9.4,labelpad=2)
        fig.text(.75,bottom+height+.012,f"{(gain>0).sum()} / 81 directions improve",weight="bold",fontsize=10.3)
        fig.text(.026,bottom+height/2,label,rotation=90,va="center",ha="center",
                 fontsize=10.5,weight="bold",color=INK)
    for x,width,scale,palette,caption,ticks in [
        (.04,.50,mat_norm,CMAP,"Peak χ   ·   Shared asinh scale", [0.,.5,1.,2.,3.,vmax]),
        (.62,.322,norm,cmap,"Change in squared error (pp)   ·   Positive favors B", [-top,-.1,0.,.1,top])]:
        cb=fig.colorbar(ScalarMappable(norm=scale,cmap=palette),
                        cax=fig.add_axes([x,.051,width,.013]),orientation="horizontal")
        cb.set_ticks(sorted(set(v for v in ticks if v<=scale.vmax)))
        cb.ax.xaxis.set_major_formatter(lambda y,_:f"{y:g}")
        cb.ax.tick_params(which='minor',length=0)
        cb.ax.tick_params(labelsize=8.5)
        fig.text(x,.074,caption,fontsize=9.6,color=GRAY)
    save(fig,folder,"detail")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--report",type=Path,default=HERE)
    args=parser.parse_args()
    main_scores=[r for r in load(args.report/"summary.csv") if r["selection"]=="primary"]
    with np.load(args.report/"maps.npz") as maps:
        vmax=max(2.,.5*np.ceil(2*max(float(row["max_chi"]) for row in main_scores)))
        for label in ("TwoCubes","CubeSpheres"):
            anatomy(args.report,label,maps,main_scores,vmax)
        detail(args.report,maps,vmax)
    waves(args.report,main_scores)


if __name__=="__main__":
    main()
