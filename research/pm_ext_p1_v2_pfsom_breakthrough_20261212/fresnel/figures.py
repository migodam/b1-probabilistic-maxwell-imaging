"""Same-scale orthogonal slices, voxel-surface renderings, and paired endpoint trajectories.
The orthographic painter follows the P1 group C convention and camera.
"""
from score import HERE,OUT,TARGETS,CASES,EV,FRAMES,arms,cached_fractions,read_npz,check_seals,np
import csv, os
os.environ.setdefault("MPLCONFIGDIR",str(OUT/"mpl"))
from fresnel_geometry_score import _inside
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.collections import PolyCollection
from matplotlib.ticker import FixedLocator

FIGS = HERE/"figures"
INK = "#253f60"
SUB = "#496179"
BLUE = "#007c78"
GOLD = "#AC5A23"
LABELS={"dbim":"DBIM–LM","profile":"Profile","edge":"Edge","root":"Root","avg":"Mean",
        "flip":"Flip","split":"Split","isotropic":"Isotropic"}


def display(tag):
    return LABELS.get(tag,tag.capitalize())


def table(key):
    with (EV/(key+".csv")).open() as fh:
        return list(csv.DictReader(fh))


def attrs(k):
    return [(INK,"o"),(BLUE,"s"),("#bb611e","^"),("#7959a9","D")][k%4]

CM = LinearSegmentedColormap.from_list("dielectric",["#f2f6f8","#c8e0e6","#83c6cb","#3b9ead",
                                                      "#117687","#125273","#162940"])
NORM = Normalize(1,4,clip=True)
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.edgecolor":"#ccd8dd",
                     "axes.labelcolor":SUB,"xtick.color":SUB,"ytick.color":SUB,
                     "pdf.fonttype":42,"svg.fonttype":"none","axes.linewidth":.55})


def shape(ax,grid):
    filled = grid>=.5
    corners = np.array([[0,0],[1,0],[1,1],[0,1]],float)
    obs = np.array([1.,-1.,.9])
    proj = np.array([[.84,.84,0],[-.43,.43,.95]])
    xyz = np.where(filled)
    points = np.column_stack(xyz)
    faces = []
    for cell in points:
        for axis in range(3):
            normal = np.sign(obs[axis])
            nb = cell.copy()
            nb[axis]+=int(normal)
            if np.all((nb>=0)&(nb<24)) and filled[tuple(nb)]:
                continue
            v = np.repeat(cell[None,:],4,axis=0).astype(float)
            v[:,axis] += float(normal>0)
            v[:,np.arange(3)!=axis] += corners
            projected = (v-12)@proj.T
            color = np.array(CM(NORM(1+grid[tuple(cell)])))[:3]
            color = color*(.91,.75,1.)[axis]
            faces.append((float(v.mean(0)@obs),projected,color))
    # Fixed box outline, the same physical 160 mm cube for every panel.
    for xyz in np.ndindex(2,2,2):
        xyz = np.array(xyz)*24-12
        for a in np.flatnonzero(xyz<0):
            v = np.stack([xyz,xyz.copy()])
            v[1,a]=12
            tx = v@proj.T
            ax.plot(*tx.T,color="#dce5eb",lw=.55,ls="-",zorder=0)
    if faces:
        faces.sort(key=lambda x:x[0])
        ax.add_collection(PolyCollection([v for _,v,c in faces],facecolors=[c for _,v,c in faces],
                                          linewidth=.12,edgecolors="#42617b",zorder=3))
    else:
        ax.text(.5,.5,"No cells at threshold",ha="center",va="center",transform=ax.transAxes,color=SUB,
                fontsize=7,bbox=dict(boxstyle="round,pad=.25",facecolor="white",edgecolor="none",alpha=.85))
    ax.set(xlim=(-23,23),ylim=(-23,23),aspect="equal")
    ax.set_axis_off()


def save(fig,name):
    for ext in ("svg","pdf","png"):
        fig.savefig(FIGS/f"{name}.{ext}",dpi=180,facecolor="white",bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


def slices(case):
    label = TARGETS[case]
    reference = (FRAMES[label]["epsilon"]-1)*cached_fractions(label,24,160,"figure")
    folder = OUT/"main"/case
    current = read_npz(folder/"initial.npz")["material"][0]
    data = [("Nominal","Cell average",reference),
            ("Shared start","12³ → 24³",current)]
    for a in arms():
        grid = read_npz(folder/a/"training.npz")["material"][0]
        data.append((display(a),"24³ fit",grid))
    rows=len(data)
    fig = plt.figure(figsize=(11.8,2.24*rows+.9),layout=None)
    fig.text(.018,.973,"INSTITUT FRESNEL     /     3D EXPERIMENT",fontsize=9,weight="bold",color=BLUE)
    fig.text(.018,.939,label,fontsize=21,weight="bold")
    fig.text(.018,.916,"Field of view    160 mm     •     24³ cells     •     Dashed lines trace the nominal geometry",fontsize=10,color=SUB)
    cax = fig.add_axes([.673,.944,.297,.012])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=NORM,cmap=CM),cax=cax,orientation="horizontal",ticks=np.arange(1,4.1,.5))
    cb.outline.set_linewidth(.4)
    cb.solids.set_rasterized(False)
    cb.ax.tick_params(labelsize=8,length=2)
    cax.text(0,1.55,"Real relative permittivity",color=SUB,fontsize=9,transform=cax.transAxes)
    gs = fig.add_gridspec(rows,4,left=.16,right=.98,top=.868,bottom=.045,wspace=.12,hspace=.12)
    coords = FRAMES[label]["slices_mm"]
    h = 160/24
    edges = np.linspace(-80,80,25)
    grid = np.linspace(-80,80,241)
    for r,(title,details,values) in enumerate(data):
        for a in range(4):
            ax = fig.add_subplot(gs[r,a])
            if a==3:
                shape(ax,values)
                if r==0:
                    ax.set_title("Volume   ·   χ ≥ 0.50",fontsize=10,weight="bold",pad=8)
                continue
            constants = np.array(coords)
            use = int(np.floor((constants[a]+80)/h+1e-10))
            matrix = np.take(values,use,axis=a)
            ax.pcolormesh(edges,edges,(1+matrix).T,cmap=CM,norm=NORM,edgecolors="none",
                          shading="flat",antialiased=False)
            pos = [grid[None,:],grid[:,None]]
            pos.insert(a,constants[a])
            contour = _inside(label,*pos,"figure")
            ax.contour(grid,grid,contour.astype(float),levels=[.5],colors=["#b4542d"],linewidths=.9,linestyles=["--"])
            ax.set(xlim=(-80,80),ylim=(-80,80),aspect="equal")
            ax.xaxis.set_major_locator(FixedLocator([-60,0,60]))
            ax.yaxis.set_major_locator(FixedLocator([-60,0,60]))
            ax.tick_params(length=2,labelsize=7,labelbottom=r==rows-1,labelleft=a==0,pad=2)
            dims = [q for j,q in enumerate("xyz") if j!=a]
            if r==rows-1:
                ax.set_xlabel(f"{dims[0]} (mm)",size=8,labelpad=1)
            if r==0:
                ax.set_title(f"{''.join(dims)}    /    {'xyz'[a]} = {coords[a]:g} mm",fontsize=10,weight="bold",pad=8)
            if a==0:
                rowbox = ax.get_position()
                fig.text(.02,(rowbox.y0+rowbox.y1)/2+.014,title,weight="bold",fontsize=11,color=INK)
                fig.text(.02,(rowbox.y0+rowbox.y1)/2-.003,details,fontsize=8,color=SUB)
                fig.text(.02,(rowbox.y0+rowbox.y1)/2-.019,f"Peak χ  {np.max(values):.4f}",fontsize=8,color=SUB)
        if r>0:
            fig.add_artist(plt.Line2D([.018,.98],[rowbox.y1+.009]*2,transform=fig.transFigure,color="#e7eef1",lw=.5))
    fig.text(.02,.006,"No individual voxel labels are available for the two physical specimens. The nominal panes and contours use published dimensions.",size=8,color=SUB)
    save(fig,label.lower())


def style(ax):
    ax.tick_params(axis="both",length=2,pad=4,labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(color="#dce6ed",lw=.55)
    ax.spines[["top","right"]].set_visible(False)


def trajectory():
    h=table("trajectory")
    fig,axes=plt.subplots(2,2,figsize=(11.2,7.2))
    fig.subplots_adjust(left=.1,right=.965,top=.81,bottom=.11,wspace=.15,hspace=.39)
    fig.text(.035,.94,"Material error along the fitted path",fontsize=17,weight="bold")
    fig.text(.035,.889,"Top    13-frequency fit and nominal contrast error        •        Bottom    4 GHz fit and its 42 weak directions",
             fontsize=10,color=SUB)
    for j,target in enumerate([TARGETS[c] for c in CASES]):
        for i,a in enumerate(arms()):
            col,mark=attrs(i)
            for k,(protocol,xx,yy) in enumerate((("main","time_s","contrast_rel_l2"),
                                                ("angles","train","weak_abs"))):
                points=[r for r in h if r["target"]==target and r["protocol"]==protocol and r["paid"]=="True"
                        and r["method"]==a]
                if not points:
                    continue
                ax=axes[k,j]
                x=np.array([float(r[xx]) for r in points])*(100 if k else 1)
                y=np.array([float(r[yy]) for r in points])*(1 if k else 100)
                kw=dict(color=col,marker=mark,mec=col,mew=1.2,mfc="white",ms=7.1-3*i,lw=2.4-i)
                ax.plot(x,y,**kw,label=display(a))
                ax.plot(x[-1],y[-1],**(kw|dict(mfc=col)))
        axes[0,j].set_title(target,weight="bold",fontsize=12,loc="left",pad=9)
        axes[0,j].set_xlabel("Charged time (s)",fontsize=9)
        axes[0,j].set_xlim(0,215)
        axes[0,j].set_ylim(35,73)
        axes[0,j].set_xticks([0,45,90,135,180,210])
        axes[1,j].set_xlabel("Relative training error (%)",fontsize=9)
        axes[1,j].ticklabel_format(axis="y",useOffset=False,style="plain")
        for ax in axes[:,j]:
            style(ax)
    axes[1,0].set_xscale("log")
    axes[1,0].set_xticks([10,15,20,30,50,75,100],["10","15","20","30","50","75","100"])
    axes[1,0].invert_xaxis()
    axes[1,1].invert_xaxis()
    axes[0,0].set_ylabel("Nominal contrast error (%)",fontsize=10)
    axes[1,0].set_ylabel("Weak error / nominal energy",fontsize=10)
    axes[0,1].legend(loc="lower right",bbox_to_anchor=(1.03,1.22),frameon=False,ncol=3,
                     fontsize=10,handlelength=1.3,columnspacing=1.3)
    fig.text(.035,.018,"Lower axes are scaled per specimen. The 13-frequency block proxy contains no weak modes. Filled markers indicate final estimates.",
             fontsize=8,color=SUB)
    save(fig,"trajectory")


def held():
    angles=table("angles")
    main=table("main")
    groups=("receiver","source","both","cross_only_24","out_pp_24","out_tp_24","out_tp_48")
    names=("Rx only","Tx only","Rx and Tx","Same-band TP","Out-of-band PP","Out-of-band TP","Out-of-band TP 48³")
    fig,axes=plt.subplots(1,2,figsize=(11.75,5.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.181,right=.968,bottom=.165,top=.782,wspace=.13)
    fig.text(.04,.922,"Predicting unseen complex fields",fontsize=17,weight="bold")
    fig.text(.04,.855,"First three rows use a separate angular split at 4 GHz. Other rows use the 13-frequency fit.",
             fontsize=9.5,color=SUB)
    for j,case in enumerate(CASES):
        label=TARGETS[case]
        ax=axes[j]
        ax.axhspan(3.5,6.5,color="#f3f8f9",zorder=-5)
        for i,a in enumerate(arms()):
            col,m=attrs(i)
            def read(tbl):
                return next(r for r in tbl if r["target"]==label and r["method"]==a)
            data = read(main)|read(angles)
            offset=(len(arms())/2-i-.5)*.23
            y=np.arange(len(groups))[::-1]+offset
            x=[float(data[k])*100 for k in groups]
            ax.hlines(y,0,x,color=col,alpha=.65,lw=1.1)
            ax.plot(x,y,marker=m,color=col,ms=5,ls="",label=display(a))
        ax.set_title(label,fontsize=12,weight="bold",loc="left",pad=9)
        ax.set_xlim(left=0)
        ax.set_ylim(-.6,6.6)
        ax.set_xlabel("Relative complex-field error (%)",size=9)
        ax.set_yticks(np.arange(7)[::-1],names)
        style(ax)
        ax.grid(False,axis="y")
    axes[1].legend(loc="lower right",bbox_to_anchor=(1.03,1.17),frameon=False,ncol=3,
                   fontsize=10,handlelength=1.,columnspacing=1.)
    fig.text(.04,.024,"The fine-grid readout subdivides each frozen voxel into eight subcells. TP denotes cross-polarization.",fontsize=8.5,color=SUB)
    save(fig,"held_fields")


def gates():
    from gate_audit import spectral_cap
    limits=spectral_cap()
    fig,axs=plt.subplots(2,2,figsize=(11.5,6.6),sharey="row",sharex=True)
    fig.subplots_adjust(left=.103,right=.976,bottom=.146,top=.79,wspace=.12,hspace=.14)
    fig.text(.035,.932,"The projected data nearly saturate the precision bound",fontsize=16,weight="bold")
    fig.text(.035,.876,"The lower panels measure the remaining gap to the limit for infinitely informative low-frequency data.",fontsize=9.4,color=SUB)
    percentile=np.linspace(0,1,161)
    for j,case in enumerate(CASES):
        profile=read_npz(OUT/"main"/case/"root/profile.npz")
        scale=float(profile["eta2"])
        for names,indices,col in (("Amplitude",[0],INK),("Neighbor difference",[1,2,3],BLUE)):
            data=np.concatenate([profile[f"gate_{k}"].ravel() for k in indices])
            bound=[]
            for k in indices:
                _,v,b=limits[k]
                bound.append((b/(scale*v*(v-b))).ravel())
            rem=1.e6*(1-data/np.concatenate(bound))
            for ax,vals in ((axs[0,j],data),(axs[1,j],rem)):
                ax.plot(100*percentile,np.quantile(vals,percentile),color=col,lw=2.,label=names)
        axs[0,j].set_title(TARGETS[case],loc="left",weight="bold",fontsize=11,pad=8)
        axs[1,j].set_xlabel("Within-group percentile",fontsize=9)
        axs[0,j].set_yscale("log")
        for ax in axs[:,j]:
            ax.set(xlim=(0,100),xticks=[0,25,50,75,100])
            style(ax)
    axs[0,0].set_ylabel("Precision gain",fontsize=9)
    axs[1,0].set_ylabel("Remaining gap (ppm)",fontsize=9)
    axs[0,1].legend(loc="lower right",bbox_to_anchor=(1.03,1.045),ncol=2,frameon=False,
                  fontsize=8.5,columnspacing=1.3)
    fig.text(.035,.024,"Each curve ranks either 13,824 voxel amplitudes or 39,744 adjacent pairs. The complement of the 216 projected modes retains the initial prior.",fontsize=8.5,color=SUB)
    save(fig,"precision_limit")


if __name__=="__main__":
    check_seals()
    FIGS.mkdir(exist_ok=True)
    for case in CASES:
        slices(case)
    held()
    trajectory()
    gates()
