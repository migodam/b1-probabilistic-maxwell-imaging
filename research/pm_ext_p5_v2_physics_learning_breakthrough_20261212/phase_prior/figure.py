"""Plot the precomputed material diagnostics only."""
import argparse,csv,json
from pathlib import Path
if __package__:
    from .diagnose import Clock,np,HERE,KINDS,MODES
else:
    from diagnose import Clock,np,HERE,KINDS,MODES


def run(folder):
    clk=Clock()
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap, AsinhNorm
    from matplotlib.lines import Line2D
    clk.pace()
    with (folder/"directions.csv").open() as f:
        records=list(csv.DictReader(f))
    numbers=[f"{i:04d}" for i in range(10)]+["tube","wedge","parity"]
    data={(q["index"],q["mode"],q["method"]):q for q in records}
    def series(mode,k,field):
        return np.array([float(data[i,mode,k][field]) for i in numbers])
    ink="#142F48"
    muted="#4D6477"
    green="#027666"
    red="#B45120"
    labels=["Clean","Repeated means","Fine noise","Lifted seed","Noisy seed"]
    fig=Figure(figsize=(11.7,7.4),facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.052,.938,"MATERIALS ONLY     /     TEN DEVELOPMENT OBJECTS     +     THREE ANALYTIC CASES",color=green,weight="bold",size=9.7)
    fig.text(.052,.871,"When does one overlapping update help?",color=ink,weight="bold",size=20)
    fig.text(.052,.827,"The input and all methods share each perturbation. A complete update is always applied, with no step selection.",color=muted,size=10)
    fig.text(.05,.757,"A    Average relative error on ten objects",color=ink,weight="bold",size=11.5)
    fig.text(.568,.757,"B    Learned overlap on each object",color=ink,weight="bold",size=11.5)
    ax=fig.add_axes([.183,.39,.327,.322])
    bx=fig.add_axes([.567,.39,.378,.322])
    for q in (ax,bx):
        for line in q.spines.values():line.set_visible(False)
        q.tick_params(length=0,labelsize=8.5,colors=muted)
        q.set_ylim(4.5,-.5)
    ax.set_xlim(-.01,.36)
    ax.set_xticks([0,.1,.2,.3])
    ax.set_yticks([])
    ax.grid(axis="x",color="#DDE6E9",lw=.9)
    groups=["input",*KINDS]
    names=["Input","Single","Linear overlap","Learned overlap"]
    colors=[muted,"#C08A2C","#4A76A4",green]
    symbols=["x","s","^","D"]
    for j,(k,label) in enumerate(zip(MODES,labels)):
        x=[series(k,"learned","l2_before")[:10].mean()]+[series(k,m,"l2_after")[:10].mean() for m in KINDS]
        ax.plot([min(x),max(x)],[j]*2,color="#CAD4DA",lw=1,zorder=1)
        for g,v in enumerate(x):
            dy=-.08 if g==0 else .08 if g==1 else 0
            ax.scatter([v],[j+dy],marker=symbols[g],s=41,color=colors[g],lw=1.3,zorder=2)
        fig.text(.05,.39+.322*(4.5-j)/5,label,va="center",color=ink,size=10)
    delta=np.stack([series(k,"learned","gain") for k in MODES])
    cmap=LinearSegmentedColormap.from_list("error_drop",["#832C1D","#E1A486","#F6F6F2","#72BFAD","#024A60"])
    bound=.8
    im=bx.imshow(delta,aspect="auto",cmap=cmap,interpolation="nearest",
                 norm=AsinhNorm(linear_width=.01,vmin=-bound,vmax=bound))
    bx.set_yticks([])
    bx.set_xticks(range(13),[str(i) for i in range(10)]+["T","W","P"])
    bx.axvline(9.5,color="white",lw=3)
    for j,row in enumerate(delta):
        for i,value in enumerate(row):
            bx.text(i,j,"+" if value>1.e-11 else "−" if value< -1.e-11 else "·",
                    fontsize=11,ha="center",va="center",weight="bold",
                    color="#FFFFFF" if abs(value)>.11 else ink)
    handles=[Line2D([],[],marker=s,ls="",color=c,ms=6,label=title) for s,c,title in zip(symbols,colors,names)]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.047,.283),ncol=4,frameon=False,
               fontsize=8.9,labelcolor=muted,handlelength=1,columnspacing=1.65)
    cb=fig.colorbar(im,cax=fig.add_axes([.57,.299,.37,.012]),orientation="horizontal")
    ticks=[-.8,-.1,-.01,0,.01,.1,.8]
    cb.set_ticks(ticks)
    cb.ax.set_xticklabels([str(i) for i in ticks])
    cb.ax.tick_params(labelsize=8,length=0,colors=muted)
    cb.outline.set_visible(False)
    fig.text(.567,.325,"Reduction in relative error     ·     Positive is better",size=9.2,color=muted)
    fig.text(.05,.211,"C    A descent direction can still overshoot",color=ink,weight="bold",size=11.5)
    seq=["seed","seed_noise","fine_noise"]
    for j,k in enumerate(seq):
        first=series(k,"learned","work")[:10]>0
        second=series(k,"learned","gain")[:10]>1.e-11
        x=.05+.285*j
        fig.text(x,.16,labels[MODES.index(k)],weight="bold",color=ink,size=9.7)
        for n,(a,b) in enumerate(zip(first,second)):
            fig.add_artist(Line2D([x+n*.017],[.117],transform=fig.transFigure,marker="s",ms=9,
                                  color=green if b else red if a else muted,ls=""))
        fig.text(x+.177,.117,f"{int(second.sum())}/10",va="center",color=ink,size=10,weight="bold")
    fig.text(.05,.046,"Teal = full step helps     ·     Orange = descent, full step hurts     ·     T = tube     W = wedge     P = parity pattern",size=9.6,color=muted)
    clk.pace()
    fig.savefig(folder/"conditional.png",dpi=230,facecolor="white")
    clk.pace()
    fig.savefig(folder/"conditional.pdf",dpi=250,facecolor="white")
    clock=clk.report()
    (folder/"figure_clock.json").write_text(json.dumps(clock,indent=2)+"\n")
    print(clock)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    run(parser.parse_args().out)
