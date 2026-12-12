"""Plot A from the seals. Analytical grids are used for diagnostics only."""
import csv
from a_run import HERE, EVIDENCE, WORK, F, IDS, vf, np, parent
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from dense_audit import truth

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
INK, BLUE, GOLD, RED, TEAL, GRAY = "#192c42","#3778ae","#c88410","#ab4b38","#007d72","#53657a"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.3,"axes.titlesize":9.4,
    "axes.titleweight":"bold","axes.titlelocation":"left","axes.titlepad":8,
    "axes.labelcolor":INK, "axes.edgecolor":"#93a1b2", "axes.linewidth":.65,
    "axes.spines.right":False, "axes.spines.top":False, "xtick.color":GRAY,
    "ytick.color":GRAY,"xtick.labelsize":7.7,"ytick.labelsize":7.7,
    "axes.titlecolor":INK,"text.color":INK,"legend.frameon":False,
    "legend.fontsize":7.5,"legend.handlelength":1.9,"legend.handletextpad":.42,
    "legend.columnspacing":1.15, "pdf.fonttype":42, "ps.fonttype":42, "mathtext.fontset":"dejavusans"})


def save(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(FIG/f"a_{name}.{ext}",dpi=360, facecolor="white", bbox_inches="tight",pad_inches=.08)
    plt.close(fig)


def model(obs,f,phase="extended"):
    with np.load(WORK/phase/(obs+".npz")) as z:
        order = int(z["selected"])
        return vf.matrices(vf.basis(1j*f, z[f"poles_{order}"])@z[f"coeff_{order}"],int(z["n"]))


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dde5ec",linewidth=.5)


def transmission(ax,obs,bounds,i,j,primary):
    grid(ax)
    f = np.linspace(*bounds, 1201)
    band = (F/1e9>=bounds[0]) & (F/1e9<=bounds[1])
    q = F[band]/1e9
    y = lambda u: 20*np.log10(abs(parent.y_to_s(u)[:,i-1,j-1]))
    ref = y(truth(obs,f*1e9)[0])
    full = y(model(obs,f))
    ax.plot(f,ref,color=INK,lw=2.2,label="Circuit",zorder=1)
    with np.load(WORK/"scores"/(obs+".npz")) as z:
        ax.plot(q,y(z["third_arm_local_gls_q"][band]),"o",mfc="white",mec=BLUE,mew=.7,ms=3.1,
                label="Local GLS",zorder=3)
        ax.plot(q,y(z["third_arm_band_gls_q"][band]),"^-",color=RED,ms=2.7,lw=1,
                label="Band GLS",zorder=2)
    if primary:
        ax.plot(f,y(model(obs,f,"seal")),color=GOLD,lw=1.3,ls="-.",label="VF, cap 8")
    ax.plot(f,full,ls=(0,(4,2)),color=TEAL,lw=1.25,label="VF, adaptive",zorder=5)
    ax.set(xlim=bounds, xlabel="Frequency (GHz)",ylabel=fr"$|S_{{{i}{j}}}|$ (dB)")


def resonances():
    fig,axs=plt.subplots(2,2,figsize=(7.6,5.35))
    fig.subplots_adjust(wspace=.31,hspace=.63,top=.88)
    a,b,c,d=axs.ravel()
    a.set_title("(a)  Two-port absorption notch")
    b.set_title("(b)  Four-port upper passband")
    transmission(a,IDS[3],(2.32,2.78),1,2,False)
    transmission(b,IDS[10],(3.15,3.95),3,4,True)
    h,l=b.get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",bbox_to_anchor=(.52,1.01),ncol=len(h))
    a.text(.04,.12,"2.548 GHz\n$Q$ = 53.4", transform=a.transAxes, fontsize=7.6, color=TEAL)
    c.set_title("(c)  Fitted poles in the sampled band")
    grid(c)
    rows=list(csv.DictReader((EVIDENCE/"a_poles.csv").open()))
    for tag, label, color, marker in [("notch","Trap",TEAL,"o"),("pass","Passband",BLUE,"s"),
                  ("unequal","Unequal",RED,"D"),("dut","RLC",GRAY,"^")]:
        g=[x for x in rows if tag in x["obs"] and x["rule"]=="adaptive" and .5 <= float(x["imag_ghz"]) <= 4]
        c.scatter([float(x["imag_ghz"]) for x in g],[float(x["halfwidth_mhz"]) for x in g],
            s=25,edgecolors="white",linewidths=.5,c=color,label=label,marker=marker,zorder=4)
    c.axhline(12.5, ls=(0,(3,3)),color=GRAY, lw=.8)
    c.text(.514,14.3,"Half a step",fontsize=6.9,color=GRAY)
    c.set(yscale="log",xlim=(.45,4.08),ylim=(2,9500),
          xlabel="Pole frequency (GHz)",ylabel="Pole damping (MHz)")
    c.set_yticks([5,20,100,500,2000],labels=["5","20","100","500","2000"])
    c.legend(loc="upper center",bbox_to_anchor=(.5,-.28),ncol=4,fontsize=7.0,handlelength=.9,columnspacing=.9)
    grid(d)
    d.set_title("(d)  Spurious pole on an unequal load")
    obs=IDS[-1]
    f=np.linspace(1.65,1.775,2001)
    u,bg=truth(obs,f*1e9)
    e=100*np.linalg.norm(model(obs,f)-u,axis=(1,2))/np.linalg.norm(u-bg,axis=(1,2))
    d.plot(f,e,color=TEAL,lw=1.55,label="Continuous model")
    with np.load(WORK/"scores"/(obs+".npz")) as z:
        g=(F/1e9>=f[0])&(F/1e9<=f[-1])
        d.plot(F[g]/1e9,z["third_arm_adaptive_pr_q_error_pct"][g],"o",ms=4.1,mfc="white",mec=INK,label="25 MHz grid")
    d.set(xlim=(1.647,1.778),ylim=(0,3.75),xticks=F[g]/1e9,
          xlabel="Frequency (GHz)",ylabel="Bare admittance error (%)")
    d.text(.57,.83,"4 ports\n$Q$ = 239",transform=d.transAxes,fontsize=7.6,color=RED,va="top")
    d.legend(loc="upper center",bbox_to_anchor=(.5,-.28),ncol=2,fontsize=7.0,handlelength=1.6)
    save(fig,"resonances")


def comparison():
    rows=list(csv.DictReader((EVIDENCE/"a_objects.csv").open()))
    fig,axes=plt.subplots(2,1,figsize=(7.6,4.93),sharex=True,
                          gridspec_kw={"height_ratios":[1.24,1]})
    fig.subplots_adjust(hspace=.34,top=.89)
    arms=[("band_gls","Band GLS",RED,"^"),("local_gls","Local GLS",BLUE,"o"),
          ("vf_pr","VF, cap 8",GOLD,"s"),("adaptive_pr","VF, adaptive",TEAL,"D")]
    for idx,(ax, metric, title) in enumerate(zip(axes,["q_delta_worst_pct","x_held_worst_pct"],
        ["(a)  Maximum bare admittance error across 141 frequencies",
         "(b)  Maximum held-out complex wave error across X1–X3 and frequency"])):
        ax.set_title(title)
        grid(ax)
        ax.axvspan(5.5,11.55,color="#f3f7f9",zorder=-4)
        ax.axvline(5.5,color="#91a6b8",lw=.7)
        for j,(method,label,color,marker) in enumerate(arms):
            y={r["obs"]:float(r[metric]) for r in rows if r["method_id"]==method}
            ax.plot(np.arange(len(IDS))+(j-1.5)*.16,[y[o] for o in IDS],lw=0,
                    marker=marker,ms=4.8,color=color,markeredgewidth=.42,mec="white",label=label)
        ax.set(yscale="log",xlim=(-.54,11.54), ylabel="Worst error (%)")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
    axes[0].axhline(5,color=GRAY,ls="--",lw=.9)
    axes[0].text(5.33,6.65,"5% limit",va="bottom",ha="right",fontsize=7.8,color=GRAY)
    axes[0].set(ylim=(.14,490),yticks=[.2,.5,1,5,20,100,300])
    axes[1].set(ylim=(.072,7),yticks=[.1,.2,.5,1,2,5])
    axes[0].text(.015,.84,"2 ports",transform=axes[0].transAxes,color=GRAY,fontweight="bold")
    axes[0].text(.515,.84,"4 ports",transform=axes[0].transAxes,color=GRAY,fontweight="bold")
    axes[1].set_xticks(np.arange(12),["RLC 1","RLC 2","RLC 3","Notch","Pass","Unequal"]*2)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper center",bbox_to_anchor=(.52,1.02),ncol=4)
    save(fig,"comparison")


if __name__=="__main__":
    resonances()
    comparison()
