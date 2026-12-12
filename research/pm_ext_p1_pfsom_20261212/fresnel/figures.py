"""Same-scale orthogonal material slices and true voxel-surface vector plots."""
from contract import np, OUT, OLD, VIEW, TARGETS, HERE
import os
os.environ.setdefault("MPLCONFIGDIR",str(OUT/"mpl"))
from score import EVIDENCE, check_seals, LABELS, FRAMES, cached_fractions, read_npz
import csv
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
    label = LABELS[case]
    origin = OLD/"colab_t4/fresnel_verified_sealed"/VIEW/case/"dbim_continuation"
    reference = (FRAMES[label]["epsilon"]-1)*cached_fractions(label,24,160,"figure")
    data = [("Nominal","Cell average",reference),
            ("DBIM–LM","T4 continuation",read_npz(origin/"material.npz")["material"][0])]
    for arm,display in [("dbim","DBIM–LM"),("som","SOM"),("tsom","FFT-TSOM")]:
        current = read_npz(OUT/"main"/case/arm/"training.npz")["material"][0]
        data.append((display,"CPU",current))
    fig = plt.figure(figsize=(11.8,12.1),layout=None)
    fig.text(.018,.973,"INSTITUT FRESNEL     /     3D EXPERIMENT",fontsize=9,weight="bold",color=BLUE)
    fig.text(.018,.939,label,fontsize=21,weight="bold")
    fig.text(.018,.916,"Shared 160 mm field of view   •   24³ real-permittivity maps   •   Dashed lines trace the nominal geometry",fontsize=10,color=SUB)
    cax = fig.add_axes([.673,.944,.297,.012])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=NORM,cmap=CM),cax=cax,orientation="horizontal",ticks=np.arange(1,4.1,.5))
    cb.outline.set_linewidth(.4)
    cb.solids.set_rasterized(False)
    cb.ax.tick_params(labelsize=8,length=2)
    cax.text(0,1.55,"Real relative permittivity",color=SUB,fontsize=9,transform=cax.transAxes)
    gs = fig.add_gridspec(5,4,left=.16,right=.98,top=.868,bottom=.045,wspace=.12,hspace=.12)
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
            ax.tick_params(length=2,labelsize=7,labelbottom=r==4,labelleft=a==0,pad=2)
            dims = [q for j,q in enumerate("xyz") if j!=a]
            if r==4:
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


def bands():
    rows = list(csv.DictReader((EVIDENCE/"waves.csv").open()))
    fig,axes = plt.subplots(1,2,figsize=(11.2,4),sharey=True)
    fig.subplots_adjust(top=.78,bottom=.19,left=.08,right=.978,wspace=.15)
    fig.text(.055,.935,"Out-of-band cross-polarized field",weight="bold",fontsize=16)
    fig.text(.055,.863,"Relative complex-field error   /   100% is the zero-scatter prediction",fontsize=9,color=SUB)
    for ax,target in zip(axes,("TwoCubes","CubeSpheres")):
        for i,(arm,display,col) in enumerate((("dbim","DBIM–LM",INK),("som","SOM","#6b5bad"),("tsom","FFT-TSOM","#598ac5"))):
            for n in [24,48]:
                part = sorted([r for r in rows if r["target"]==target and r["method"]==arm and r["grid"]==str(n)
                               and r["group"]=="out_tp" and r["frequency_MHz"]!="pooled"],key=lambda r:int(r["frequency_MHz"]))
                val = np.array([float(r["relative_l2"])*100 for r in part])
                freq = np.array([int(r["frequency_MHz"])/1e3 for r in part])
                ax.plot(freq,val,color=col,marker=("o","s","^")[i],
                        markersize=5.3 if n==24 else 4.2,markerfacecolor=col if n==24 else "white",
                        linestyle="-" if n==24 else "--",label=display if n==24 else None)
        ax.set_title(target,fontsize=11,weight="bold",loc="left",pad=7)
        ax.set_axisbelow(True)
        ax.axhline(100,color="#647380",linewidth=.7,ls=":",zorder=0)
        ax.set(xlim=(7.45,8.05),xticks=[7.5,7.75,8])
        ax.set_xlabel("Frequency (GHz)",fontsize=9)
        ax.grid(axis="y",color="#dce6ed",lw=.6)
        ax.tick_params(labelsize=8,length=2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Relative error (%)",fontsize=9)
    axes[1].legend(loc="lower left",ncol=3,fontsize=8,frameon=False,bbox_to_anchor=(-.12,1.16))
    fig.text(.578,.862,"Filled markers   24³              Open markers   48³",fontsize=9,color=SUB)
    save(fig,"held_fields")


def current_gap():
    rows = list(csv.DictReader((EVIDENCE/"auxiliary_gap.csv").open()))
    fig,ax = plt.subplots(figsize=(11,4.55))
    fig.subplots_adjust(left=.222,right=.964,bottom=.19,top=.72)
    fig.text(.03,.91,"Re-solving Maxwell changes the predicted field",weight="bold",size=16)
    fig.text(.03,.833,"Training PP     /     Equal weight for each of 1,053 illumination–frequency pairs per object",size=9,color=SUB)
    fig.text(.03,.755,"Open triangle   Upper bound for the auxiliary current      •      Filled dot   Forward solution from the fitted material",size=9,color=SUB)
    tags = []
    for k,row in enumerate(rows):
        low = 100*float(row["aux_data_rms_upper"])
        high = 100*float(row["physics_data_rms"])
        y = 3-k
        color = "#6b5bad" if row["method"]=="som" else "#598ac5"
        tags.append(row["target"]+"    "+("SOM" if row["method"]=="som" else "FFT-TSOM"))
        ax.hlines(y,low,high,color=color,alpha=.68,lw=1.75)
        ax.scatter(low,y,s=78,facecolors="white",edgecolors=color,linewidth=1.8,marker="<",zorder=3)
        ax.scatter(high,y,s=54,color=color,zorder=3)
        ax.text(low+2,y+.16,f"≤ {low:.2f}%",fontsize=9,color=color,ha="left")
        ax.text(high-2,y+.16,f"{high:.2f}%",fontsize=9,color=color,ha="right",weight="bold")
        ax.text((low+high)/2,y,f"Gap ≥ {high-low:.1f} pp",fontsize=8.6,color=INK,ha="center",
                va="center",bbox=dict(facecolor="white",edgecolor="none",pad=3))
    ax.set_yticks([3,2,1,0],tags)
    ax.set(ylim=(-.52,3.55),xlim=(-1,107),xticks=np.arange(0,101,20))
    ax.grid(axis="x",lw=.7,color="#e1e7eb")
    ax.spines[["top","left","right"]].set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=9)
    ax.set_xlabel("Source-normalized RMS error (%)",fontsize=9,labelpad=8)
    save(fig,"auxiliary_gap")


if __name__=="__main__":
    check_seals()
    FIGS.mkdir(exist_ok=True)
    for target in TARGETS:
        slices(target)
    bands()
    current_gap()
