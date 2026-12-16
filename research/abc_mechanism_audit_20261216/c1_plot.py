"""Vector figure for the conditional error rates. Read only the released tables."""
from c1_run import DATA,OUT,table,LOSSES,np

def draw():
    import os, tempfile
    with tempfile.TemporaryDirectory() as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        _render()
def _render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator
    from matplotlib.patches import Rectangle
    figdir=OUT/"figures"
    figdir.mkdir(exist_ok=True,parents=True)
    navy="#163F6B"
    teal="#0D7A67"
    vermilion="#C44536"
    grey="#536676"
    light="#DDE6ED"
    text="#162F46"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
        "pdf.fonttype":42,"svg.fonttype":"none","axes.spines.top":False,
        "axes.spines.right":False,"axes.edgecolor":"#A4B7C5",
        "axes.labelcolor":text,"xtick.color":grey,"ytick.color":grey,"text.color":text,
        "axes.linewidth":.65,"xtick.major.width":.6,"ytick.major.width":.6,
        "xtick.major.size":3,"ytick.major.size":3})
    tab=table(DATA/"C_acceptance.csv")
    rows={(int(r["loss_dB"]),r["part"],int(r["bias_bp"])):r for r in tab}
    vals=sorted({int(r["bias_bp"]) for r in tab})
    x=np.arange(len(vals))
    labels=[f"{v/100:g}".replace("-","−") for v in vals]
    fig=plt.figure(figsize=(11.25,7.1),facecolor="white")
    gs=fig.add_gridspec(3,3,left=.097,right=.985,top=.813,bottom=.15,hspace=.28,wspace=.235)
    fig.text(.032,.956,"Nominal four-state release and differential error",fontsize=16.2,
             weight="bold",color=navy,va="center")
    fig.text(.032,.906,"12 paired fixtures per condition   /   81 frequencies per fixture   /   constant offset across each sweep",
             fontsize=9.6,color=grey,va="center")
    handles=[Line2D([],[],lw=1.75,marker="o",ms=4.,color=navy,label="Capacitance"),
             Line2D([],[],lw=1.5,marker="D",ms=3.9,color=teal,ls="--",label="Inductance",mfc="white")]
    fig.legend(handles=handles,bbox_to_anchor=(.985,.953),loc="center right",
               ncol=2,frameon=False,borderaxespad=0,columnspacing=1.6)
    fig.add_artist(Line2D([.032,.985],[.874,.874],lw=.8,color=light,transform=fig.transFigure))
    fields=("issue_pct","issued_over1_pct","issued_over5_pct")
    ylabels=("Four-state release\n(% of all bins)","Error above 1%\n(% of released bins)",
             "Error above 5%\n(% of released bins)")
    for col,l in enumerate(LOSSES):
        base=rows[l,"exact",0]
        for row,field in enumerate(fields):
            if col==2 and row>0:
                continue
            ax=fig.add_subplot(gs[row,col])
            ax.set_axisbelow(True)
            ax.grid(axis="y",color=light,lw=.65)
            ax.axvline(5,color="#C8D7E2",lw=.85,zorder=0)
            if col==0:
                ax.set_ylabel(ylabels[row],labelpad=7,fontsize=9.4,weight="normal")
            if row==0:
                ax.set_title(f"{l} dB",color=navy,fontsize=11.8,weight="bold",loc="left",pad=7)
                ax.set_title(f"At zero offset   {base['issued']}/972",color=grey,fontsize=8.4,loc="right",pad=7)
            for part,h in zip(("C","L"),handles):
                y=[float(rows[l,part if v else "exact",v][field]) for v in vals]
                ax.plot(x,y,color=h.get_color(),ls=h.get_linestyle(),marker=h.get_marker(),
                        lw=h.get_linewidth(),ms=h.get_markersize(),markerfacecolor=h.get_markerfacecolor(),
                        markeredgewidth=1.,zorder=2)
            if row==0:
                ax.set_ylim(-5,101)
                ax.set_yticks([0,25,50,75,100])
            elif row==1:
                ax.set_ylim(-2,102)
                ax.set_yticks([0,25,50,75,100])
            else:
                ax.set_ylim(-.55,16.5)
                ax.set_yticks([0,4,8,12,16])
            ax.xaxis.set_major_locator(FixedLocator(x))
            ax.set_xlim(-.29,10.29)
            ax.set_xticklabels(labels if row==2 or col==2 else [""]*len(x),fontsize=7.3,rotation=48,ha="right")
            ax.tick_params(axis="y",labelsize=8)
            if row==2 or col==2:
                ax.set_xlabel("Component offset (%)",labelpad=3)
            if row==0:
                yy=54 if col==0 else 62 if col==1 else 40
                lo,hi=(f"{min(z):.1f}–{max(z):.1f}%" if max(z) else "0%" for z in
                       ([float(rows[l,q if v else "exact",v][field]) for v in vals] for q in ("C","L")))
                note=f"C   {lo}\nL    {hi}" if col!=2 else "Every bin needs the label"
                ax.text(5,yy,note,fontsize=8.6,color=grey,ha="center",va="center",linespacing=1.45)
            if row==2 and col==1:
                ax.annotate("1 of 269  at  +0.5% C",xy=(7,100/269),xytext=(4.9,10.7),ha="center",
                    fontsize=8.5,color=vermilion,arrowprops=dict(arrowstyle="->",lw=.9,color=vermilion))
    ax=fig.add_subplot(gs[1:,2])
    ax.axis("off")
    ax.add_patch(Rectangle((.03,.12),.95,.70,facecolor="#F3F7FA",edgecolor="none",transform=ax.transAxes))
    for y,s,c,fs,b in ((.71,"No conditional rate",navy,11.4,True),
                       (.595,"The four-state rule releases\nno bins at any tested offset.",grey,9.2,False),
                       (.41,"Even with exact components,\n751 of 972 bins still exceed\n5% error after the extra read.",text,9.2,False),
                       (.205,"These bins use five standards.",grey,8.6,False)):
        ax.text(.094,y,s,color=c,fontsize=fs,weight="bold" if b else "normal",
                ha="left",va="center",linespacing=1.45,transform=ax.transAxes)
    fig.text(.032,.035,"Offsets are discrete paired settings. Error is relative to the true admittance difference. The two cutoffs illustrate sensitivity.",
             fontsize=8.75,color=grey)
    fig.savefig(figdir/"C_tradeoff.pdf")
    fig.savefig(figdir/"C_tradeoff.svg")
    plt.close(fig)

if __name__=="__main__":
    draw()
