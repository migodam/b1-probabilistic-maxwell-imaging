"""Render the four pathology figures and same-scale reconstruction plates."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from design import NAMES
from observe import B_LEVELS, C, ENDPOINT_FLAT, delta_key
from summarize import image_path


LABELS = dict(zip(NAMES, ("Separated", "Closed shell", "Open cavity", "3.5λ multibody"), strict=True))
PALETTE = ("#176C83", "#B44932", "#7D519D", "#287653")
AQUA, BRICK, GOLD, INK = "#176C83", "#B44932", "#BF7C1C", "#193040"


def set_style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "axes.titleweight": "bold", "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.edgecolor": "#9CB0BD",
        "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "#F7FAFC",
        "figure.facecolor": "white", "grid.color": "#D9E4EA", "grid.linewidth": .7,
        "legend.frameon": False,
    })


def load(path):
    return json.loads(path.read_text())


def heading(fig, title, subtitle):
    fig.suptitle(title, x=.067, y=.993, ha="left", fontsize=20, fontweight="bold", color=INK)
    fig.text(.068, .938, subtitle, ha="left", fontsize=10.5, color="#3D586B")


def save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def loss(result, path):
    fig, ax = plt.subplots(2,4,figsize=(13.6, 7.4))
    fig.subplots_adjust(top=.85, bottom=.15, left=.068, right=.94, wspace=.34, hspace=.42)
    heading(fig, "Conductive loss can flatten basins and cut weak-target sensitivity",
            "Conductive loss at fixed input energy and noise  /  known-shape two-parameter slice")
    norm = Normalize(vmin=0, vmax=.90)
    for j, name in enumerate(NAMES):
        rows = result[name]["loss"]["curve"]
        sigma = [x["sigma"] for x in rows]
        hi = [x["high_true_share"] for x in rows]
        band = [x["band_true_share"] for x in rows]
        s = [x["retained_weak_3g"] for x in rows]
        ax[0,j].set_title(LABELS[name])
        ax[0,j].set_xscale("symlog", linthresh=.021)
        ax[0,j].plot(sigma, hi, "o-", color=AQUA, label="3 GHz", markersize=3.8)
        ax[0,j].plot(sigma, band, "s--", color=INK, label="All six", markersize=3.4)
        ax[0,j].set_xticks([0,.03,.15,.60], ["0",".03",".15",".60"])
        ax[0,j].set_ylim(-.02,1.05)
        ax[0,j].set_xlabel("Strong conductivity (S/m)")
        ax[0,j].grid(axis="y")
        ax2 = ax[0,j].twinx()
        ax2.plot(sigma, [x["weak_conditional_rms_over_noise"] for x in rows], "^-", color=BRICK,
                 markersize=3.6, label="Weak sensitivity / noise")
        ax2.axhline(1, color=BRICK, ls=":", linewidth=.7)
        ax2.set_yscale("log")
        ax2.set_ylim(.16,65)
        ax2.tick_params(axis="y", labelcolor=BRICK, labelsize=8)
        if j == len(NAMES)-1:
            ax2.set_ylabel("Weak sensitivity / noise", color=BRICK)
        ax[1,j].axvline(.5, lw=.7, color="#A1B5C2", linestyle="--")
        ax[1,j].axhline(hi[0]+.15, lw=.7, color="#A1B5C2", linestyle="--")
        ax[1,j].plot(s, hi, '-', color="#8399A9", lw=1, zorder=1)
        scatter = ax[1,j].scatter(s, hi, c=sigma, cmap="viridis", norm=norm, s=42, edgecolors="white", linewidths=.7,zorder=3)
        for i in (0, 4, 7):
            if i == 4 and np.hypot(s[i]-s[0],hi[i]-hi[0]) < .12:
                continue
            ax[1,j].annotate(f"{sigma[i]:.2f}", (s[i],hi[i]), xytext=(4,-9 if hi[i]>.90 else 4),
                             textcoords="offset points", fontsize=8)
        ax[1,j].set_xlim(0, max(1.19,max(s)*1.16))
        ax[1,j].set_ylim(-.02, 1.06)
        ax[1,j].set_xlabel("Weak sensitivity / lossless")
        ax[1,j].grid(alpha=.55)
    ax[0,0].legend(loc="lower right", fontsize=8)
    ax[0,0].set_ylabel("Fraction in truth basin")
    ax[1,0].set_ylabel("3 GHz truth-basin fraction")
    cbar_ax = fig.add_axes([.693,.056,.247,.017])
    cbar = fig.colorbar(scatter, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Conductivity (S/m)", labelpad=2, fontsize=8)
    save(fig, path)


def jacobian(output, path):
    reports = {name:load(output / "spectra" / f"{name}.json") for name in NAMES}
    spatial = load(output / "spectra" / "cavity_spatial_probe.json")
    fig = plt.figure(figsize=(14.4,8.2))
    grid = fig.add_gridspec(2,6,left=.073,right=.966,top=.855,bottom=.13,wspace=.88,hspace=.49)
    heading(fig, "The Debye gain depends on which materials can change",
            "Each free–shared pair uses the same ports and energy  /  real–imaginary Jacobians whitened by fixed noise")
    for j, name in enumerate(("closed_shell","open_cavity","closed_shell")):
        ax = fig.add_subplot(grid[0,2*j:2*j+2])
        spec = reports[name]["image_primary_C"] if j < 2 else reports[name]["cases"]["equal_tau_split_sigma"]["standard"]["spectra"]["both_regions"]
        for key, color, label in (("independent_across_band",INK,"Independent blocks"),
                                  ("shared_same_chi_norm",AQUA,"Shared Debye, same χ norm")):
            value = spec[key]["singular_values"]
            ax.semilogy(1+np.arange(len(value)),value,color=color,lw=1.5,label=label)
        if j == 2:
            for k, spec_f in enumerate(spec["single_frequency"]):
                val = spec_f["singular_values"]
                ax.semilogy(1+np.arange(len(val)),val,color="#A1ACB5",lw=.85,alpha=.65,
                            label="Single frequencies" if k == 0 else None)
        ax.axhline(1, color="#BBA283", lw=.8, ls=":")
        ax.grid(axis="y")
        ax.set_title(f"{LABELS[name]} · {'image coefficients' if j < 2 else 'two known regions'}")
        ax.set_xlabel("Singular-value index")
        if j == 0:
            ax.set_ylabel("Noise-whitened singular value")
        if j == 2:
            ax.legend(fontsize=7.8, loc="lower left")
    left = fig.add_subplot(grid[1,:2])
    right = fig.add_subplot(grid[1,2:4])
    corners = ("equal_tau_equal_sigma", "equal_tau_split_sigma", "split_tau_equal_sigma", "split_tau_split_sigma")
    labels = ("equal τ, equal σ", "equal τ, split σ", "split τ, equal σ", "split τ, split σ")
    x = np.arange(len(NAMES))
    for j, (case, label, color) in enumerate(zip(corners,labels,PALETTE,strict=True)):
        free, shared = [], []
        for name in NAMES:
            t = reports[name]["cases"][case]["standard"]["targets"]["delta_eps"]
            free.append(t["free_strong"]["white_norm"])
            shared.append(t["shared_strong"]["white_norm"])
        offset = .19*(j-1.5)
        left.bar(x+offset,shared,.17,color=color,label=label)
        right.bar(x+offset,100*(np.divide(shared,free)-1),.17,color=color,label=label)
    left.set_yscale("log")
    left.set_ylim(78,3500)
    left.set_ylabel("Conditional white Euclidean norm")
    right.set_ylabel("Increase in conditional white norm (%)")
    left.set_title("Weak Δε after shared strong-region fit")
    right.set_title("Gain when the strong region is uniform")
    left.legend(fontsize=7.2,ncol=2,loc="upper left")
    for ax in (left,right):
        ax.set_xticks(x, [LABELS[n] for n in NAMES], fontsize=8, rotation=8)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    locality = fig.add_subplot(grid[1,4:])
    for j, (key, label, color) in enumerate((
        ("free_strong_pixels", "Independent strong pixels", INK),
        ("shared_strong_pixels", "Shared strong pixels", AQUA),
        ("shared_nonweak_pixels", "Shared nonweak centers", BRICK),
    )):
        vals = [spatial["cavities"][n][key]["white_norm"] for n in ("closed_shell","open_cavity")]
        locality.bar(np.arange(2)+.23*(j-1),vals,.20,color=color,label=label)
    locality.set_yscale("log")
    locality.set_ylim(.8,1000)
    locality.set_xticks(np.arange(2),("Closed shell","Open cavity"),fontsize=8)
    locality.set_title("Gain with spatial nuisance")
    locality.set_ylabel("Conditional white Euclidean norm")
    locality.legend(fontsize=7.15,loc="upper left")
    locality.yaxis.grid(True)
    locality.set_axisbelow(True)
    save(fig,path)


def material_panel(ax, out, name, case, arm, vmax=7, imag=False, title=""):
    use = "hop" if arm=="truth" else arm
    with np.load(image_path(out,name,case,"primary",use).with_suffix(".npz")) as data:
        xs, ys = data["positions"].T
        val = data["truth"][-1] if arm=="truth" else data["q"][-1]
    vx,vy = np.unique(xs),np.unique(ys)
    h = vx[1]-vx[0]
    extent = 100*np.array([vx[0]-h/2,vx[-1]+h/2,vy[0]-h/2,vy[-1]+h/2])
    panel = ax.imshow((val.imag if imag else val.real).reshape(len(vy),len(vx)), origin="lower", extent=extent,
                      vmin=0,vmax=vmax,cmap="magma",interpolation="nearest",aspect="equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title,fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    return panel


def dispersion(result, out, path):
    fig = plt.figure(figsize=(13.6,8.2))
    grid = fig.add_gridspec(3,4, height_ratios=[1.10,1.1,1.1], left=.075,right=.955,top=.852,bottom=.11,
                           hspace=.64,wspace=.35)
    heading(fig,"Nondispersive hopping changes shape and broadband fit",
            "Real material and held-source predictions  /  dotted lines use the fixed rim gate or fitted frequency prefix")
    names = ("Exterior false rim", "Strong-body IoU", "Largest centroid shift (mm)", "Held sources · relative L²")
    for j, label in enumerate(names):
        ax = fig.add_subplot(grid[0,j])
        for n,color in zip(NAMES,PALETTE,strict=True):
            rows = result[n]["D"]
            x = [r["band_drop"] for r in rows]
            if j<3:
                key = ("rim_fraction", "strong_iou", "centroid_max_mm")[j]
                primary = [r["material"][key] for r in rows]
                secondary = [r["fixed_peak"][key] for r in rows]
            else:
                primary = [r["ports"]["held_source_clean"] for r in rows]
                secondary = [r["prefix_ports"]["held_source_clean"] for r in rows]
            ax.plot(x,primary,"o-",color=color,ms=3,lw=1.3,label=LABELS[n])
            if j in (0,3):
                ax.plot(x,secondary,':',color=color,lw=.9,alpha=.8)
        ax.set_title(label)
        ax.set_xlabel("Strong real ε drop, 0.5→3 GHz")
        ax.grid(axis="y")
        if j == 0:
            ax.axhline(.25,color="#A1B5C2",ls="--",lw=.65)
        if j == 2:
            ax.axhline(20,color="#A1B5C2",ls="--",lw=.65)
            ax.legend(handlelength=1.4,fontsize=7.3,ncol=2,loc="upper left")
    cases = ("B_mid",delta_key(6.),delta_key(6.),delta_key(6.))
    arms = ("hop","truth","hop","joint_debye")
    for row, name in enumerate(("closed_shell","open_cavity"),start=1):
        for j,(key,arm) in enumerate(zip(cases,arms,strict=True)):
            ax = fig.add_subplot(grid[row,j])
            legend = ("Δε=0 hopping","Δε=6 truth","Δε=6 hopping","Δε=6 shared Debye")[j]
            p = material_panel(ax,out,name,key,arm,title=legend if row==1 else "")
            if j==0:
                ax.set_ylabel(LABELS[name],labelpad=10)
    cbar_ax = fig.add_axes([.716,.058,.23,.015])
    bar = fig.colorbar(p,cax=cbar_ax,orientation="horizontal")
    bar.set_label("Re(εᵣ−1) at 3 GHz · same scale",fontsize=8)
    save(fig,path)


def virtual(result,out,path):
    fig, ax = plt.subplots(2,4,figsize=(13.6,7.1),gridspec_kw={"width_ratios":[1,1,1,1.05]})
    fig.subplots_adjust(top=.85,bottom=.16,left=.070,right=.962,wspace=.34,hspace=.40)
    heading(fig,"Virtual absorption and true loss have different objective landscapes",
            "Matched attenuation inside the strong material  /  training-field misfit on each operator’s own data")
    for i,name in enumerate(("closed_shell","open_cavity")):
        level, display = ("B_mid",".15") if i==0 else ("B_high",".60")
        panels = (("A","Lossless"),(level,f"Physical {display} S/m"),(f"virtual_{level}","Virtual, matched"))
        for j,(tag,title) in enumerate(panels):
            fpath = out/"basins"/f"{name}_{tag}"
            with np.load(fpath.with_suffix(".npz")) as vals:
                x,y,z = vals["strong_axis"],vals["weak_axis"],vals["obj"][-1]
            chosen = load(fpath.with_suffix(".json"))["high"]["minima"]
            levels = np.linspace(-4.5, .5, 26)
            pic = ax[i,j].contourf(x,y,np.log10(np.maximum(z.T,1e-8)),levels=levels,cmap="cividis",extend="both")
            distant = [r for r in chosen if not r["near_truth"]]
            ax[i,j].scatter([r["a"] for r in distant],[r["b"] for r in distant],c="#F37760",
                            marker="x",s=28,linewidths=.9,label="Far grid minimum")
            ax[i,j].scatter([1],[1],c="white",edgecolors=INK,s=35,linewidths=.7,marker="*",label="Truth")
            ax[i,j].set_title(title)
            ax[i,j].set_xlabel("Strong real multiplier")
            if j==0:
                ax[i,j].set_ylabel(f"{LABELS[name]}\nWeak real multiplier")
            if i==0 and j==0:
                ax[i,j].legend(loc="lower right",fontsize=6.5,frameon=True,
                               facecolor="white",edgecolor="none",framealpha=.87)
        bars=ax[i,3]
        bands=("Direct\nsame seed","Virtual →\noriginal","Direct\nsame work")
        ref = [result[name]["virtual"][k] for k in ("B_mid","B_high")]
        for k,c in enumerate((AQUA,GOLD)):
            tally = [ref[k]["homotopy_counts"][a] for a in ("original","virtual_to_original")]
            tally.append(ref[k]["equal_actual_work_original"]["counts"])
            bars.bar(np.arange(3)+.19*(2*k-1),tally,
                     .33,color=c,label=(".15 S/m match",".60 S/m match")[k])
        bars.set_xticks(np.arange(3),bands,fontsize=7.6)
        bars.set_ylim(0,26)
        bars.set_ylabel("Hits / 25 starts")
        bars.set_title("Scored on α=0 data")
        bars.yaxis.grid(True)
        bars.set_axisbelow(True)
        if i==0:
            bars.legend(fontsize=7.7)
    cbar_ax=fig.add_axes([.072,.066,.55,.019])
    bar=fig.colorbar(pic,cax=cbar_ax,orientation="horizontal")
    bar.set_label("log₁₀ of training MSE / common reference field power",fontsize=9)
    save(fig,path)


def gallery(out,path,key,imag=False):
    fig, axes = plt.subplots(4,4,figsize=(12.2,8.6))
    fig.subplots_adjust(top=.855,bottom=.09,left=.08,right=.966,hspace=.14,wspace=.09)
    columns = [(key,"truth","Truth"),(key,"ind","Independent DBIM"),
               (key,"hop","Frequency hopping"),(key,"joint_debye","Shared Debye DBIM")]
    if key==delta_key(6.):
        columns = [(key,"truth","Truth"),(key,"hop","Dispersive data · hopping"),
                   (ENDPOINT_FLAT,"hop","Nondispersive data · hopping"),(key,"joint_debye","Shared Debye DBIM")]
    title = "Matched final-frequency fields at Δε=6" if key==delta_key(6.) else (
        f"{key} at 3 GHz · {'imaginary' if imag else 'real'} material contrast")
    heading(fig,title,"Same color scale across all specimens and methods  /  fitted image coefficients on wave nodes")
    for i,name in enumerate(NAMES):
        for j,(case,arm,label) in enumerate(columns):
            ax = axes[i,j]
            pic = material_panel(ax,out,name,case,arm,vmax=8 if imag else 7,imag=imag,title=label if i==0 else "")
            if j==0:
                ax.set_ylabel(LABELS[name])
    cbar_ax = fig.add_axes([.652,.048,.314,.015])
    bar=fig.colorbar(pic,cax=cbar_ax,orientation="horizontal")
    bar.set_label(("Im" if imag else "Re")+"(εᵣ−1)",fontsize=8.5)
    save(fig,path)


def run(out):
    set_style()
    folder=out/"figures"
    folder.mkdir(exist_ok=True)
    subjects = load(out/"summary.json")["by_specimen"]
    loss(subjects,folder/"01-loss-phase.png")
    jacobian(out,folder/"02-jacobian.png")
    dispersion(subjects,out,folder/"03-dispersion-mismatch.png")
    virtual(subjects,out,folder/"04-true-vs-virtual.png")
    for key in ("A",*B_LEVELS,C):
        gallery(out,folder/f"images-{key}.png",key)
    gallery(out,folder/"images-C-imag.png",C,imag=True)
    gallery(out,folder/"images-D-endpoint.png",delta_key(6.))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
