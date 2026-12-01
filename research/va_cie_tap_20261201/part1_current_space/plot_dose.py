"""Show what the frozen dose changes in the independent development Green operators."""
from __future__ import annotations

from time import perf_counter, process_time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from part1_io import HERE, read_json, write_json
from campaign_inputs import load_case, _kernel
from dose import dose, support_window

COLOR="#126c81"
ALTERNATE="#ab6632"


def operator_effect(case, depth):
    h,w=case.shape
    iy,ix=np.meshgrid(np.arange(1-h,h),np.arange(1-w,w),indexing="ij")
    weights=(h-abs(iy))*(w-abs(ix))
    real=case._kernel0
    virtual=_kernel(case.centers,case.shape,case.radius,case.k0+1j*depth/case.roi_L)
    grid=case.centers.reshape(case.shape+(2,))
    d=np.linalg.norm(iy[...,None]*(grid[1,0]-grid[0,0])+
                     ix[...,None]*(grid[0,1]-grid[0,0]),axis=-1)
    far=d >= case.roi_L/2.
    take=(iy%real.shape[0],ix%real.shape[1])
    squared=lambda g: np.abs(g[take])**2*weights
    bare=squared(real)
    attenuated=squared(virtual)
    return dict(relative_self_term_change=float(abs(virtual[0,0]-real[0,0])/abs(real[0,0])),
                far_lag_Frobenius_ratio=float(np.sqrt(attenuated[far].sum()/bare[far].sum())),
                all_lag_Frobenius_ratio=float(np.sqrt(attenuated.sum()/bare.sum())),
                far_distance_roi_fraction=.5)


def main():
    b,c=perf_counter(),process_time()
    archive=HERE/"inputs/development"
    report=[]
    for key in read_json(archive/"manifest.json")["ids"]:
        case=load_case(key,bundle=archive)
        info=dose(case)
        report.append(dict(id=key,**info,**operator_effect(case,info["alpha0_L"])))
    out=HERE/"results"
    out.mkdir(exist_ok=True)
    write_json(out/"DEVELOPMENT_KERNEL_DIAGNOSTIC.json",dict(rows=report,wall_s=perf_counter()-b,
               cpu_s=process_time()-c,cap_uses_only_public_inputs=True))
    x=np.linspace(.50,6.1,350)
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for rho,style,label in ((0,"--","Unloaded envelope"),(.6,"-","$\\rho=0.6$"),(1.4,":","$\\rho=1.4$")):
        ax[0].plot(x,support_window(x)/np.sqrt(1+rho**2),style,lw=1.65,label=label,color=COLOR)
    q=[d["wavelengths"] for d in report]
    ax[0].scatter(q,[d["alpha0_L"] for d in report],s=34,color=ALTERNATE,label="Independent development",zorder=3)
    ax[0].set(xlabel="Imaging window $L/\\lambda_0$",ylabel="Initial optical depth $\\alpha_0 L$",
              ylim=(0,1.04))
    ax[0].fill_between([2.,4.],0,1.1,color="#eaf5f8",alpha=.42,zorder=-1)
    ax[0].legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.18),ncols=2)
    ax[0].set_title("Frozen scalar dose",loc="left",fontweight="bold")
    damp=[1-r["far_lag_Frobenius_ratio"] for r in report]
    cell=[r["relative_self_term_change"] for r in report]
    ax[1].plot(q,damp,"o-",color=COLOR,label="Far-lag attenuation")
    ax[1].plot(q,cell,"o-",color=ALTERNATE,label="Self-term change")
    ax[1].axhline(0,color="#8797a4",lw=.8)
    ax[1].set(xlabel="Imaging window $L/\\lambda_0$",ylabel="Relative change",ylim=(-.02,.60))
    ax[1].legend(frameon=False,loc="upper right")
    ax[1].set_title("What the Green kernel changes",loc="left",fontweight="bold")
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.2)
    folder=HERE/"figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/"dose_window.png",dpi=240)
    fig.savefig(folder/"dose_window.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
