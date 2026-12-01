"""Plot the paired electrical-size, contrast, SNR and aperture measurements."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

from part1_io import HERE

ARM_NAMES = {"vl_hard_cie":"VL–Hard − Hard", "vl_soft_cie":"VL–Soft − Soft"}
GROUP_NAMES = {"primary":"Fresh 20", "austria":"Austria", "history":"History 96", "fresnel":"Fresnel"}
VIEWS = (("full",.10,"Full\n20 dB"),("full",.20,"Full\n14 dB"),("half",.10,"180°\n20 dB"))
COLORS = {"full10":"#11677d","full20":"#8d4774","half10":"#b45c1e"}


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def save(fig, root, name):
    fig.savefig(root/f"{name}.png", dpi=230, bbox_inches="tight", facecolor="white")
    fig.savefig(root/f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def sign_count(values, epsilon=1e-8):
    return sum(v < -epsilon for v in values), sum(v > epsilon for v in values)


def electrical_grid(rows, group, bins):
    values = np.full((len(group),len(bins)),np.nan)
    annotations = np.empty(values.shape,dtype=object)
    for iy,z in enumerate(group):
        for ix, select in enumerate(bins):
            pooled=[r for r in rows if abs(float(r["wavelengths"])-z)<1e-6 and select(r)]
            if not pooled:
                annotations[iy,ix] = ""
                continue
            delta=[float(r["delta_full_L2"]) for r in pooled]
            values[iy,ix] = np.median(delta)
            wins,losses=sign_count(delta)
            annotations[iy,ix] = f"{values[iy,ix]:+.3f}\n{wins}W/{losses}L"
    return values,annotations


def heatmap(axis, data, text, cmap, norm, column_names, row_names):
    image=axis.imshow(data, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    axis.set_xticks(range(len(column_names)),column_names)
    axis.set_yticks(range(len(row_names)),row_names)
    axis.tick_params(axis="both",length=0)
    for i,j in np.ndindex(data.shape):
        if np.isfinite(data[i,j]):
            rc = cmap(norm(data[i,j]))
            intensity=.2126*rc[0]+.7152*rc[1]+.0722*rc[2]
            axis.text(j,i,text[i,j], ha="center", va="center", fontsize=9.5,
                      color="#131c28" if intensity>.51 else "white")
    for s in axis.spines.values():
        s.set_visible(False)
    axis.set_xticks(np.arange(-.5,data.shape[1],1),minor=True)
    axis.set_yticks(np.arange(-.5,data.shape[0],1),minor=True)
    axis.grid(which="minor",color="white",linewidth=2)
    axis.tick_params(which="minor",bottom=False,left=False)
    return image


def phase_fig(rows, out):
    modes=[2.,2.7,3.5,4.]
    names=[f"{x:.1f}" for x in modes]
    contrasts=[(3.,3.5),(3.5,4.3),(4.3,5.1),(5.1,6.),(6.,6.5)]
    aperture_grid=[lambda r, a=a,n=noise: r["aperture"]==a and float(r["noise"])==n
                   for a,noise,_ in VIEWS]
    contrast_grid=[lambda r,a=a,b=b: a<=float(r["contrast"])<=b for a,b in contrasts]
    size=float(max(.025,max(abs(float(r["delta_full_L2"])) for r in rows)))
    norm=TwoSlopeNorm(vmin=-size,vcenter=0,vmax=size)
    cmap=plt.get_cmap("RdBu_r")
    fig,ax=plt.subplots(2,2,figsize=(12,7.2),gridspec_kw={"width_ratios":[1.47,1]},
                        layout="constrained")
    for j, method in enumerate(ARM_NAMES):
        select=[r for r in rows if r["method"]==method]
        dat,labels=electrical_grid(select,modes,contrast_grid)
        image=heatmap(ax[j,0],dat,labels,cmap,norm,[f"{a:.1f}–{b:.1f}" for a,b in contrasts],names)
        ax[j,0].set(ylabel="Window width $L/\\lambda_0$",
                    xlabel="Fine-grid peak contrast $\\chi_{\\max}$")
        ax[j,0].set_title(f"{ARM_NAMES[method]}  ·  contrast", loc="left",fontweight="bold")
        dat,labels=electrical_grid(select,modes,aperture_grid)
        heatmap(ax[j,1],dat,labels,cmap,norm,[label for _,_,label in VIEWS],names)
        ax[j,1].set_title(f"{ARM_NAMES[method]}  ·  aperture and SNR",loc="left",fontweight="bold")
        ax[j,1].set(xlabel="Paired acquisition condition")
    cb=fig.colorbar(image,ax=ax,shrink=.88,pad=.025)
    cb.set_label("Median paired full-image relative $L^2$ difference")
    fig.suptitle("Virtual absorption across the frozen electrical-size window",fontsize=16,fontweight="bold")
    save(fig,out,"electrical_phase")


def basin_fig(rows, out):
    physical=[2.,2.7,3.5,4.]
    fig,ax=plt.subplots(2,2,figsize=(11.5,7.9),layout="constrained")
    for j, method in enumerate(ARM_NAMES):
        select=[r for r in rows if r["method"]==method]
        shape=(len(physical),len(VIEWS))
        quality=np.zeros(shape)
        label=np.empty(shape,dtype=object)
        for row,z in enumerate(physical):
            for col,(aperture,level,_) in enumerate(VIEWS):
                sample=[x for x in select if abs(float(x["wavelengths"])-z)<1e-6
                        and x["aperture"]==aperture and float(x["noise"])==level]
                before=np.array([x["lossless_quality"]=="True" for x in sample])
                after=np.array([x["virtual_quality"]=="True" for x in sample])
                gained=int(np.count_nonzero(after & ~before))
                lost=int(np.count_nonzero(before & ~after))
                quality[row,col]=gained-lost
                label[row,col]=f"+{gained} / −{lost}\n{len(sample)} objects"
        last=heatmap(ax[j,0],quality,label,plt.get_cmap("PuOr"),TwoSlopeNorm(vmin=-5,vcenter=0,vmax=5),
                     [txt for _,_,txt in VIEWS],[f"{z:.1f}" for z in physical])
        ax[j,0].set_title(ARM_NAMES[method]+"  ·  quality threshold",loc="left",fontweight="bold")
        ax[j,0].set(ylabel="Window width $L/\\lambda_0$")
        for role,(aperture,level,label) in zip(COLORS,VIEWS):
            subset=[x for x in select if x["aperture"]==aperture and float(x["noise"])==level]
            ax[j,1].scatter([float(x["delta_full_L2"]) for x in subset],
                            [float(x["delta_unseen_field"]) for x in subset],
                            label=label.replace("\n"," "),alpha=.78,s=26,edgecolor="none",color=COLORS[role])
        ax[j,1].axvline(0,color="#929da7",lw=1)
        ax[j,1].axhline(0,color="#929da7",lw=1)
        ax[j,1].grid(axis="y",linewidth=.6,alpha=.24)
        ax[j,1].set(xlabel="Paired full-image relative $L^2$ difference",
                     ylabel="Paired unseen field relative $L^2$ difference")
        ax[j,1].set_title(ARM_NAMES[method]+"  ·  material and unseen ports",loc="left",fontweight="bold")
    h,l=ax[0,1].get_legend_handles_labels()
    fig.legend(h,l,loc="outside upper right",ncol=3,frameon=False)
    fig.suptitle("Which trajectories reach a high-quality reconstruction?",x=.01,ha="left",
                 fontsize=15,fontweight="bold")
    save(fig,out,"recovery_basins")


def uncertainty(results, out):
    select=[r for r in results if r["group"] in GROUP_NAMES
            and r["mode"] in ("full","prefix_four")
            and r["contrast_id"] in ("dose_hard","dose_soft","visibility_lossless")
            and ((r["group"]=="fresnel" and r["metric"]=="held_source_primary")
                or (r["group"]!="fresnel" and r["metric"]=="rel_l2"))]
    fig,ax=plt.subplots(1,2,figsize=(12,4.3),sharex=False,layout="constrained")
    method_names={"dose_hard":"VL–Hard − Hard","dose_soft":"VL–Soft − Soft",
                  "visibility_lossless":"Soft − Hard"}
    colors=["#11677d","#904c81","#a46431"]
    for target,mode,title in zip(ax,("full","prefix_four"),("900 updates","Equal wall clock")):
        target.axvline(0,color="#a7aeb0",lw=1.2)
        for ix,(group,gn) in enumerate(GROUP_NAMES.items()):
            for j,(contrast,color) in enumerate(zip(method_names,colors)):
                row=next(r for r in select if r["group"]==group and r["mode"]==mode
                         and r["contrast_id"]==contrast)
                y=ix+(j-1)*.19
                value=float(row["mean_delta"])
                if row["mean_CI_low"]:
                    lo,hi=float(row["mean_CI_low"]),float(row["mean_CI_high"])
                    target.hlines(y,lo,hi,color=color,lw=1.9,alpha=.85)
                target.plot(value,y,"o",color=color,ms=5.)
        target.set_yticks(range(4),list(GROUP_NAMES.values()))
        target.invert_yaxis()
        target.grid(axis="y",color="#e9edef",lw=.7)
        target.set_title(title,loc="left",fontweight="bold")
        target.set_xlabel("Paired mean change  (negative favors first arm)")
    fig.legend([Line2D([],[],color=c,marker="o",lw=1.3) for c in colors],
               list(method_names.values()),loc="outside upper right",ncols=3,frameon=False)
    fig.suptitle("Factorial estimates by independent material or specimen",x=.01,ha="left",
                 fontsize=15,fontweight="bold")
    save(fig,out,"factorial_intervals")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=HERE/"results")
    p.add_argument("--out",type=Path,default=HERE/"figures")
    args=p.parse_args()
    plt.rcParams.update({"font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,
        "axes.labelcolor":"#172333","text.color":"#172333","pdf.fonttype":42,
        "font.family":"DejaVu Sans"})
    args.out.mkdir(parents=True,exist_ok=True)
    points=csv_rows(args.results/"PHASE_POINTS.csv")
    phase_fig(points,args.out)
    basin_fig(points,args.out)
    uncertainty(csv_rows(args.results/"PAIR_STATISTICS.csv"),args.out)


if __name__=="__main__":
    main()
