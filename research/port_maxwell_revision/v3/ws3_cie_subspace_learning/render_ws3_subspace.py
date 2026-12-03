"""Plot the sampled shifted operator and offline current representation errors."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
BLUE, GOLD, TEAL, SLATE = "#0B5CAD", "#BD7521", "#0F8575", "#475569"
STYLE = {
    "font.family":"DejaVu Sans","mathtext.fontset":"stix","font.size":8.,
    "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#172236",
    "axes.edgecolor":"#94A3B8","xtick.color":SLATE,"ytick.color":SLATE,"grid.color":"#CBD5E1",
    "grid.linestyle":"--","grid.alpha":.58,"grid.linewidth":.56,"pdf.fonttype":42,
}


def shaded(ax, x, values, color, marker, label):
    values = np.asarray(values)
    bottom, median, top = np.quantile(values,(.25,.50,.75),axis=0)
    ax.fill_between(x,bottom,top,color=color,alpha=.15,lw=0)
    return ax.plot(x,median,color=color,linewidth=1.55,marker=marker,markersize=3.2,label=label)[0]


def main():
    a = json.loads((HERE/"ws3_beta_and_uniform_annulus.json").read_text())
    p = json.loads((HERE/"ws3_subspace_projections.json").read_text())
    w = a["counterexample"]
    x = np.log10(1.+np.array([r["beta"] for r in a["rows"][0]["beta"]]))
    tau = np.array([r["abs_eigenvalue"] for r in w["beta"]])
    spec = np.array([[entry["rho"] for entry in r["beta"]] for r in a["rows"]])
    norm = np.array([[entry["norm2"] for entry in r["beta"]] for r in a["rows"]])
    sizes = [s for s in p["L_grid"] if s<=784]

    with plt.rc_context(STYLE):
        fig, (ax, bx) = plt.subplots(1,2,figsize=(7.16,2.87))
        fig.subplots_adjust(left=.088,right=.98,bottom=.245,top=.87,wspace=.30)
        for z in (ax,bx):
            z.grid(axis="y",zorder=0)
            z.tick_params(length=2.3,pad=2)
            z.set_axisbelow(True)
        ax.set_title("(a)   Shifted interaction operator",loc="left",fontweight="bold",fontsize=9.)
        ax.set_yscale("log")
        ax.set_ylim(.55,36.)
        ax.set_xlim(-.08,x[-1]+.13)
        ax.yaxis.set_major_locator(FixedLocator((.6,1.,2.,4.,8.,16.,32.)))
        ax.yaxis.set_major_formatter(FixedFormatter((".6","1","2","4","8","16","32")))
        b_ticks = [0,1.5,6,25,100,1000]
        ax.set_xticks(np.log10(1.+np.asarray(b_ticks)),[str(v) for v in b_ticks])
        ax.set_xlabel(r"Shift $\beta$")
        ax.set_ylabel("Eigenvalue modulus or norm")
        ax.axhline(1.,color="#64748B",ls="--",lw=.75)
        ax.plot(x,np.max(norm,axis=0),lw=1.25,color=SLATE,ls=":",label=r"Maximum $\|F_\beta\|_2$")
        ax.plot(x,np.max(spec,axis=0),lw=1.6,color=BLUE,label=r"Maximum $\rho(F_\beta)$")
        ax.plot(x,tau,lw=1.4,color=GOLD,ls="--",label="Uniform annulus mode")
        ax.legend(loc="upper right",fontsize=7.5,frameon=False)

        bx.set_title("(b)   Best current approximation",loc="left",fontweight="bold",fontsize=9.)
        bx.set_xticks([64, 144, 256, 400, 576, 784])
        bx.set_xlim(45,810)
        bx.set_ylim(0,.83)
        bx.yaxis.set_major_formatter(PercentFormatter(1.,decimals=0))
        bx.set_xlabel("Number of auxiliary basis functions")
        bx.set_ylabel("Relative interior-current error")
        for key,color,marker,label in (("tsom",BLUE,"o","Projected singular vectors"),
                                       ("fft_tsom",TEAL,"^","Projected Fourier basis")):
            values = [[r["min_current_rel_error"] for r in c[key] if r["L"] in sizes] for c in p["cases"]]
            shaded(bx,sizes,values,color,marker,label)
        bx.legend(loc="upper right",fontsize=7.5,frameon=False)
        fig.text(.088,.063,"16 frequency and material evaluations",size=7.5,color=SLATE)
        fig.text(.586,.063,"Eight 350 MHz materials, median and middle 50%",size=7.5,color=SLATE)
        fig.savefig(HERE/"ws3_cie_subspace.pdf")
        fig.savefig(HERE/"ws3_cie_subspace.png",dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
