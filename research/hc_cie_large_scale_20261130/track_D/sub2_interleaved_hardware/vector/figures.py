"""Matched D2 spatial, Ewald, polarized Born and three-dimensional imaging figures."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from d2_vector import CONFIG,K,LAYOUTS,ROOT,SURFACES,WIDTH,cases,np,perf_counter,process_time,write_json

COLORS={"contiguous":"#526b8d","helical":"#087863"}
LABELS={"contiguous":"Contiguous","helical":"Helical"}
SURFACE_LABEL={"hemisphere":"Hemisphere","cylinder":"Cylinder"}
TARGETS=CONFIG["objects"]


def coverage(out):
    geo=json.loads((ROOT/"geometry"/"summary.json").read_text())
    fig=plt.figure(figsize=(16,8.5),layout="constrained")
    for i,surface in enumerate(SURFACES):
        for j,layout in enumerate(LAYOUTS):
            pack=np.load(ROOT/"geometry"/f"{surface}_{layout}.npz")
            # Port role panels and paired Ewald panels use fixed axes on both surfaces.
            pos=fig.add_subplot(2,4,4*i+1+j,projection="3d")
            image=fig.add_subplot(2,4,4*i+3+j,projection="3d")
            pos.scatter(*pack["tx"].T,c="#c35b34",marker="^",s=29,label="Tx, 2 polarizations")
            pos.scatter(*pack["rx"].T,c="#3b7ca4",s=28,label="Rx, 2 polarizations")
            pos.set(xlim=(-.97,.97),ylim=(-.97,.97),zlim=(0,.95),
                    xticks=[-.8,0,.8],yticks=[-.8,0,.8],zticks=[0,.4,.8],
                    xlabel="x / λ",ylabel="y / λ",zlabel="z / λ",
                    title=f"{SURFACE_LABEL[surface]} · {LABELS[layout]} ports")
            pos.set_box_aspect((1,1,.91),zoom=.81)
            pos.tick_params(labelsize=8,pad=-1)
            pos.view_init(elev=26,azim=28)
            if i+j==0:
                pos.legend(loc="upper left",fontsize=8,frameon=False)
            q=pack["q"]/K
            bins=pack["q_bins"]*pack["q_step"]/K
            image.scatter(*q.T,c=COLORS[layout],s=11,alpha=.55,label="Physical edge")
            image.scatter(*bins.T,facecolors="none",edgecolors="#3c4249",marker="s",
                          s=31,linewidths=.8,alpha=.8,label="Occupied cell center")
            image.set(xlim=(-2.,2.),ylim=(-2.,2.),zlim=(0,2.05),
                      xticks=[-2,0,2],yticks=[-1,0,1],zticks=[0,1,2],
                      xlabel="$q_x/k$",ylabel="$q_y/k$",zlabel="$q_z/k$",
                      title=f"{len(bins)}/{geo['global_ewald_boxes']} cells · {LABELS[layout]}")
            image.set_box_aspect((1,1,.92),zoom=.81)
            image.tick_params(labelsize=8,pad=-1)
            image.view_init(elev=26,azim=-55)
            if i+j==0:
                image.legend(loc="upper left",fontsize=8,frameon=False)
    fig.suptitle("Fixed physical port pools and the resulting Ewald coverage",fontsize=17)
    fig.savefig(out/"ewald_3d_coverage.png",dpi=185)
    plt.close(fig)


def born(out):
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.6),layout="constrained")
    for i,surface in enumerate(SURFACES):
        for layout in LAYOUTS:
            with np.load(ROOT/"geometry"/f"{surface}_{layout}.npz") as pack:
                restricted=pack["born_task_min_modes"]
                full=pack["born_full_spectrum"]
            axes[i,0].semilogy(np.arange(1,28),restricted,"o-",markersize=2.7,
                               label=LABELS[layout],color=COLORS[layout])
            axes[i,1].semilogy(np.arange(1,101),full[:100],
                               label=LABELS[layout],color=COLORS[layout])
        for ax in axes[i]:
            ax.grid(alpha=.25)
            ax.set_ylabel(f"{SURFACE_LABEL[surface]}\nWhitened singular value")
        axes[i,0].set_title("Frozen 27-mode material task")
        axes[i,1].set_title("Full-volume modes 1–100")
    for ax in axes[-1]:
        ax.set_xlabel("Real material singular-mode index")
    axes[0,0].legend(loc="best",frameon=False)
    fig.suptitle("Finite-distance vector Born sensitivity in actual port units",fontsize=16)
    fig.savefig(out/"born_3d_spectra.png",dpi=180)
    plt.close(fig)


def materials(out,index,surface):
    mats={}
    for layout in LAYOUTS:
        with np.load(ROOT/"evaluation"/f"{surface}_{layout}_{index:02d}.npz") as z:
            mats[layout]=z["chi"].reshape((12,)*3)
            truth=z["true_chi"].reshape((12,)*3)
    mats["truth"]=truth
    threshold=.5*truth.max()
    fig=plt.figure(figsize=(11.2,8.7),layout="constrained")
    gr=fig.add_gridspec(3,4,width_ratios=(1,1,1,1.24))
    cmap=plt.get_cmap("viridis")
    norm=Normalize(0,4)
    spatial_axes=[]
    half=WIDTH/2
    centers=(np.arange(12)-5.5)*WIDTH/12
    corners=np.meshgrid(*[np.linspace(-half,half,13)]*3,indexing="ij")
    labels={"truth":"24³ truth averaged to 12³",**LABELS}
    for row,layout in enumerate(("truth",*LAYOUTS)):
        field=mats[layout]
        for col,cut in enumerate(("YZ","XZ","XY")):
            ax=fig.add_subplot(gr[row,col])
            spatial_axes.append(ax)
            plane=np.take(field,6,axis=col).T
            im=ax.imshow(plane,origin="lower",interpolation="nearest",
                         extent=(-half,half,-half,half),cmap=cmap,norm=norm)
            if plane.min() < threshold < plane.max():
                ax.contour(centers,centers,plane,levels=[threshold],colors="white",
                           linewidths=.65,alpha=.77)
            if row==0:
                ax.set_title(cut)
            if row==2:
                ax.set_xlabel(f"{cut[0]} / λ")
                ax.set_xticks([-.2,0,.2])
            else:
                ax.set_xticks([])
            if col==0:
                ax.set_ylabel(labels[layout],labelpad=12)
                ax.set_yticks([-.2,0,.2])
            else:
                ax.set_yticks([])
        volume=fig.add_subplot(gr[row,3],projection="3d")
        support=field>=threshold
        if support.any():
            volume.voxels(*corners,support,facecolors=cmap(norm(field)),linewidth=.17,
                          edgecolor="#26354b",shade=False)
        volume.view_init(elev=27,azim=-58)
        volume.set(xlim=(-half,half),ylim=(-half,half),zlim=(-half,half),
                   xticks=[],yticks=[],zticks=[])
        volume.set_box_aspect((1,1,1))
        if row==0:
            volume.set_title(f"Volume  χ ≥ {threshold:.2f}")
    fig.colorbar(im,ax=spatial_axes,shrink=.5,pad=.024,label="Real contrast χ")
    fig.suptitle(f"SRAP vector {index:02d}  ·  {SURFACE_LABEL[surface]}",fontsize=16)
    fig.savefig(out/f"{surface}_{index:02d}_material.png",dpi=175)
    plt.close(fig)


def measured_pairs(out):
    with (ROOT/"evaluation"/"objects.csv").open() as f:
        by={(r["surface"],r["layout"],int(r["object"])):r for r in csv.DictReader(f)}
    fig,axs=plt.subplots(2,3,figsize=(14.8,7.3),layout="constrained")
    metrics=("l2","heldout_rel","half_iou")
    mlabels=("Material relative L²","Unseen Tx and Rx field error","Half-peak volume IoU")
    for i,surface in enumerate(SURFACES):
        for j,(metric,label) in enumerate(zip(metrics,mlabels)):
            ax=axs[i,j]
            for index,pos in zip(TARGETS,range(len(TARGETS))):
                c,h=(float(by[surface,a,index][metric]) for a in LAYOUTS)
                ax.plot((pos-.11,pos+.11),(c,h),color="#a1aab2",alpha=.62,
                        linewidth=.85,zorder=1)
                for d,v in enumerate((c,h)):
                    layout=LAYOUTS[d]
                    plot_pos=pos+(-.11 if d==0 else .11)
                    ax.scatter(plot_pos,v,color=COLORS[layout],s=23,
                               marker=("o","^")[d],label=LABELS[layout] if pos==0 else None)
            ax.set(ylabel=label,title=SURFACE_LABEL[surface],
                   xticks=range(len(TARGETS)),xticklabels=[f"{k:02d}" for k in TARGETS])
            if i==1:
                ax.set_xlabel("Parent material")
            ax.grid(axis="y",alpha=.23)
    axs[0,2].legend(loc="best",frameon=False,fontsize=8)
    fig.suptitle("Paired material and independent-port evidence at matched work",fontsize=16)
    fig.savefig(out/"paired_3d_results.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-only",action="store_true")
    geom_only=parser.parse_args().geometry_only
    begin,cpu=perf_counter(),process_time()
    out=ROOT/"figures"
    out.mkdir(exist_ok=True)
    coverage(out)
    born(out)
    if not geom_only:
        measured_pairs(out)
        pairs=tuple(dict.fromkeys((index,surface) for index,surface,_,_ in cases()))
        for index,surface in pairs:
            materials(out,index,surface)
            print("D2 vector figure",surface,index,flush=True)
    phase="geometry_figures_cost" if geom_only else "score_figures_cost"
    write_json(out/f"{phase}.json",dict(wall_s=perf_counter()-begin,cpu_s=process_time()-cpu))
