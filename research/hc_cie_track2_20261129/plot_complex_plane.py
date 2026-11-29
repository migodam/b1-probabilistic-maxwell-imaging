"""Plot both candidate beta arcs and the actual fixed-medium eigenvalue clouds."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
COLORS = {"F1":"#52667c","D1_upper":"#be8046","D1_lower":"#b83350","D2":"#16877d"}
LABELS={"F1":"Real β","D1_upper":"Positive Im β","D1_lower":"Negative Im β","D2":"Virtual loss"}


def main():
    fig, axes = plt.subplots(1,3,figsize=(11.8,4.),layout="constrained")
    A, B, C = axes
    ticks=np.linspace(0,1,201)
    a=6*(.5/6)**ticks
    b=2.75*np.sin(np.pi*ticks)**2
    for arm, imag in (("F1",np.zeros_like(a)),("D1_upper",b),("D1_lower",-b)):
        A.plot(a,imag,color=COLORS[arm],label=LABELS[arm],linewidth=2.)
    A.scatter([6,.5],[0,0],s=23,color="#172033")
    A.annotate("start",(6,0),xytext=(-18,12),textcoords="offset points")
    A.annotate("end",(.5,0),xytext=(-7,-18),textcoords="offset points")
    A.set(xlabel="Re β",ylabel="Im β",title="Austria path · shared real part")
    for ax, archive, key, title in (
        (B,"astra_spectral_modes.npz","la180_austria_rot0_eps3p5","Austria 180°"),
        (C,"archive_ring_spectral_modes.npz",None,"TOP double rings"),
    ):
        with np.load(HERE/"results"/archive,allow_pickle=False) as z:
            for arm in COLORS:
                modes=z[f"{key}__{arm}__05" if key else f"{arm}_05"]
                ax.scatter(modes.real,modes.imag,s=10,alpha=.42,edgecolors="none",label=LABELS[arm],
                           color=COLORS[arm])
        theta=np.linspace(0,2*np.pi,256)
        ax.plot(np.cos(theta),np.sin(theta),":",c="#697688",linewidth=1.)
        ax.scatter([1],[0],marker="+",s=60,c="#172033")
        ax.set(xlabel="Re eigenvalue",ylabel="Im eigenvalue",title=title+" · t=0.5")
        ax.set_aspect("equal",adjustable="datalim")
    for ax in axes:
        ax.grid(alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(*B.get_legend_handles_labels(),loc="outside lower center",ncols=4,frameon=False)
    fig.savefig(HERE/"figures/complex_plane_spectra.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
