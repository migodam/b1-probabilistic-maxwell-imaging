"""Same-scale detail view of the two original Fresnel 2+4 GHz controls."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
CASES=("FoamTwinDielTM","FoamDielIntTM")
ARMS=(("dbim_tv","DBIM+TV"),("soft_cie","Soft CIE"),("hard_cie","Hard CIE"),
      ("cayley_cie","Cayley-CIE"),("cayley_rrr","Cayley-RRR"))


def main():
    fig, axes=plt.subplots(2,5,figsize=(13,5.5),layout="constrained",sharex=True,sharey=True)
    for case,row in zip(CASES,axes,strict=True):
        folder=HERE/"runs"/f"fresnel_2005_{case}__joint_2_4GHz_r01"
        for ax,(arm,title) in zip(row,ARMS,strict=True):
            with np.load(folder/f"{arm}.npz",allow_pickle=False) as data:
                image=data["selected_m"].reshape(32,32)
            raster=ax.imshow(image,origin="lower",extent=(-10,10,-10,10),
                             vmin=0,vmax=4,cmap="viridis",interpolation="nearest")
            ax.set_title(title,fontsize=10)
            ax.set_xticks([-10,0,10])
            ax.set_yticks([-10,0,10])
        row[0].set_ylabel(f"{case.removesuffix('TM')}  y (cm)")
    for ax in axes[-1]:
        ax.set_xlabel("x (cm)")
    fig.colorbar(raster,ax=axes.ravel().tolist(),extend="max",shrink=.65,label="Real contrast χ")
    fig.suptitle("Fresnel 2005  |  shared 2 and 4 GHz material",fontsize=13)
    fig.savefig(HERE/"scoring"/"figures"/"FRESNEL_2005_SHARED_DETAIL.png",dpi=180)
    plt.close(fig)

if __name__=="__main__":
    main()
