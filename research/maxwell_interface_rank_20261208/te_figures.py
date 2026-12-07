"""Common-scale material reconstruction and blind wave checks for the TE cohort."""

import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from te_invert import ARMS
from te_setup import HERE, IDS, RESULT

TITLES=("Old / repeat", "Shared / repeat", "Old / OED", "Shared / OED",
        "DBIM-TV / OED", "DBIM-TV / base")
PANELS=("hold_port", "hold_freq")


def main():
    cohort=json.loads((RESULT/"results.json").read_text())
    keys=["truth",*ARMS]
    images=[]
    for ident in IDS:
        with np.load(RESULT/(ident+".npz"),allow_pickle=False) as fields:
            images.append([fields[key+"_map"] for key in keys])
    vmax=max(float(x.max()) for row in images for x in row)
    fig,axis=plt.subplots(4,7,figsize=(12.0,7.6),layout="constrained")
    for i,ident in enumerate(IDS):
        for j,image in enumerate(images[i]):
            ax=axis[i,j]
            im=ax.imshow(image,origin="lower",extent=[-1,1,-1,1],
                         cmap="magma",vmin=0,vmax=vmax,interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            if i==0:
                ax.set_title(("Truth",*TITLES)[j],fontsize=10)
            if j==0:
                ax.set_ylabel(ident.split("_")[-2].upper(),fontsize=11)
    fig.colorbar(im,ax=axis.ravel(),location="right",shrink=.54,label="Relative permittivity contrast")
    fig.savefig(HERE/"te_blind_materials.png",dpi=150)
    plt.close(fig)
    fig,axis=plt.subplots(2,2,figsize=(13,5.7),layout="constrained")
    stats=(("raw_sigma","Prediction by its own propagation model"),
           ("external_rescore_raw_sigma","Same material independently re-solved by FVM"))
    for i,view in enumerate(PANELS):
        for j,(key,text) in enumerate(stats):
            points=np.array([[float(next(r[key] for r in item["rows"] if (r["arm"],r["view"])==(arm,view)))
                              for arm in ARMS] for item in cohort["objects"]])
            hot=axis[i,j]
            pic=hot.imshow(np.log10(points.clip(.3,100)),vmin=-.3,vmax=1.85,aspect="auto",cmap="viridis")
            for k,l in np.ndindex(points.shape):
                z=points[k,l]
                hot.text(l,k,f"{z:.2f}"+(" ✓" if z<=cohort["gate"] else ""),ha="center",va="center",
                         color="black" if z>22 else "white",fontsize=10)
            hot.set_xticks(np.arange(6),[s.replace(" / ","\n") for s in TITLES])
            hot.set_yticks(np.arange(4),[f"T{i+1:02d}" for i in range(4)])
            hot.set_title(("Unseen angles","Unseen third frequency")[i]+" · "+text,fontsize=10)
            hot.tick_params(length=0)
    bar=fig.colorbar(pic,ax=axis.ravel(),location="right")
    bar.set_ticks(np.log10([.5,1,3,10,30,60]),labels=["0.5","1","3","10","30","60"])
    bar.set_label("Raw complex RMSE / noise σ")
    fig.savefig(HERE/"te_blind_waves.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
