"""Validation-only decomposition, matched slices and measured-wave comparison."""
import argparse,csv,json
from time import perf_counter,process_time,sleep
from pathlib import Path
from train_cell import HERE,J,np,nn,data,imperfect,writecsv

INK="#132F47"
BLUE="#395A85"
GREEN="#017962"
GOLD="#B55224"
GRAY="#4C6476"
FAINT="#E1EAF0"


def rows(p):
    with p.open() as f:return list(csv.DictReader(f))


def decompose(folder):
    cases={(int(r["index"]),r["mode"]):r for r in rows(folder/"validation.csv")}
    result=[]
    for i,name,x,y in data("val"):
        for mode in ("exact","perturbed","strong"):
            q=x if mode=="exact" else imperfect(x,i,mode=="strong")
            r=cases[i,mode]
            # Recover the two orthogonal contributions without rerunning the model.
            floor=np.sqrt(8)*np.linalg.norm(q-x)/np.linalg.norm(y)
            row=dict(index=i,family=name,mode=mode,bound=floor)
            for method in ("repeat","slope","network"):
                total=float(r[method+"_l2"])
                assert total**2>=floor**2-1.e-12
                row[method+"_detail"]=np.sqrt(max(0.,total**2-floor**2))
                row[method+"_floor_fraction"]=(floor/total)**2
            result.append(row)
    writecsv(folder/"energy.csv",result)
    for mode in ("exact","perturbed","strong"):
        print(mode,{k:np.mean([v[k] for v in result if v["mode"]==mode])
                    for k in ("bound","slope_detail","network_detail","network_floor_fraction")})


def aggregate(folder):
    full=rows(folder/"waves.csv")
    modes=list(dict.fromkeys(r["comparison"] for r in full))
    summary=[]
    for mode in modes:
        r=[item for item in full if item["comparison"]==mode]
        assert len(r)==5
        summary.append(dict(comparison=mode,count=len(r),
                            **{k:np.mean([float(item[k]) for item in r])
                               for k in ("fit_sigma","h1_sigma","h2_sigma")}))
    writecsv(folder/"wave_means.csv",summary)


def costs(work,folder):
    with (work/"waves"/"batch.json").open() as f:
        record=json.load(f)
    rows_by_method=rows(folder/"wave_costs.csv")
    record["by_method"]={}
    for method in ("slope","network","truth"):
        q=[r for r in rows_by_method if r["method"]==method]
        record["by_method"][method]={
            k:sum(float(r[k]) for r in q)
            for k in ("prep_s","elapsed_s","tones_s","wait_s","cpu_s","fallback","setup_s")}
        record["by_method"][method]["max_res"]=max(float(r["max_res"]) for r in q)
    first=work/"cpu_probe"/"0000_slope.npz"
    if first.exists():
        with np.load(first) as f:
            record["separate_cpu_probe"]={k:f[k].item() for k in
                                          ("elapsed_s","cpu_s","readout_err","readout_s")}
    (folder/"wave_clock.json").write_text(json.dumps(record,indent=2)+"\n")


def figure(source,folder):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap,Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    cmap=LinearSegmentedColormap.from_list("cell",["#0C2038","#125775","#168B88","#76CAA0","#F6DA73","#FC8E4D","#FFFAE3"])
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"text.color":INK,
                         "axes.labelcolor":GRAY,"xtick.color":GRAY,"ytick.color":GRAY,"pdf.fonttype":42,
                         "axes.spines.bottom":False,"axes.spines.left":False,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "xtick.major.size":0,"ytick.major.size":0})
    scores={(int(r["index"]),r["comparison"]):r for r in rows(folder/"waves.csv")}
    val={int(r["index"]):r for r in rows(folder/"validation.csv") if r["mode"]=="exact"}
    fig=plt.figure(figsize=(11.8,10.5))
    fig.text(.042,.965,"SUBCELL RECOVERY    /    INDEPENDENT DEVELOPMENT MATERIALS",color=GREEN,weight="bold",fontsize=10)
    fig.text(.042,.921,"What changes when the 12³ averages are known?",weight="bold",fontsize=20)
    fig.text(.042,.892,"One object per family    ·    Same nominal switches    ·    24³ Maxwell solution    ·    Lower wave error is better",color=GRAY,fontsize=10.7)
    positions=[.183,.326,.469]
    for p,title,col in zip(positions,["Reference","Slope 0.219","Network"],[INK,BLUE,GOLD]):
        fig.text(p+.063,.85,title,ha="center",weight="bold",fontsize=11,color=col)
    fig.text(.782,.85,"Held channels  /  RMS in σ",ha="center",fontsize=11,weight="bold")
    sections=[]
    for i,name in enumerate(["Polytope","Shell","Eccentric","Columns","Graded"]):
        bottom=.68-i*.149
        data={}
        for m in ("truth","slope","network"):
            with np.load(source/"waves"/f"{i:04d}_{m}.npz") as p:data[m]=p["material"]
        loc=int((data["truth"]**2).sum((0,1)).argmax())
        sections.append(dict(index=i,family=name,z_index=loc))
        fig.text(.042,bottom+.106,name,fontsize=12,weight="bold")
        item=scores[i,"network_vs_observed"]
        fig.text(.042,bottom+.078,f"{i:04d}   /   {item['snr']} dB",color=GRAY,fontsize=9.5)
        fig.text(.042,bottom+.052,f"XY   ·   z[{loc}]",color=GRAY,fontsize=9.5)
        fig.text(.042,bottom+.024,"Rel-L₂",color=GRAY,fontsize=9.5)
        fig.text(.101,bottom+.024,f"{float(val[i]['slope_l2']):.3f}",color=BLUE,fontsize=8.6)
        fig.text(.140,bottom+.024,f"{float(val[i]['network_l2']):.3f}",color=GOLD,fontsize=8.6)
        for j,key in enumerate(["truth","slope","network"]):
            ax=fig.add_axes([positions[j],bottom,.126,.1416])
            ax.imshow(data[key][:,:,loc].T,origin="lower",vmin=0,vmax=5.5,cmap=cmap,
                      interpolation="nearest")
            ax.set(xticks=[],yticks=[])
        ax=fig.add_axes([.666,bottom+.017,.282,.108])
        ax.set_xscale("log")
        ax.set_xlim(.85,29)
        ax.set_ylim(-.6,1.6)
        ax.set_yticks([0,1],["H2","H1"])
        ax.set_xticks([1,2,5,10,20],["1","2","5","10","20"] if i==4 else [""]*5)
        ax.set_xticks([],minor=True)
        ax.grid(True,axis="x",lw=.85,color=FAINT)
        for k,label in enumerate(["h2_sigma","h1_sigma"]):
            a=float(scores[i,"slope_vs_observed"][label])
            b=float(item[label])
            ax.plot([a,b],[k,k],color="#B7CDD5",lw=2,zorder=2)
            ax.plot([a],[k],"o",color=BLUE,ms=6,zorder=3)
            ax.plot([b],[k],"D",color=GOLD,ms=5,zorder=4)
            for z,offset,col in [(a,12,BLUE),(b,-12,GOLD)]:
                ax.annotate(f"{z:.2f}",(z,k),xytext=(0,offset),textcoords="offset points",
                            ha="center",va="center",weight="bold",fontsize=8.4,color=col)
    cb=fig.colorbar(ScalarMappable(norm=Normalize(0,5.5),cmap=cmap),
                    cax=fig.add_axes([.183,.043,.412,.011]),orientation="horizontal")
    cb.set_ticks([0,1,2,3,4,5.5])
    fig.text(.042,.043,"Contrast   χ",color=GRAY,fontsize=10)
    fig.text(.95,.036,"H1   hidden ports       H2   4.60 GHz",color=GRAY,fontsize=9.4,ha="right")
    writecsv(folder/"planes.csv",sections)
    for ext in ("png","pdf"):
        fig.savefig(folder/("conditional."+ext),dpi=240)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=J/"cell")
    p.add_argument("--report",type=Path,default=HERE)
    a=p.parse_args()
    decompose(a.report)
    aggregate(a.report)
    costs(a.work,a.report)
    figure(a.work,a.report)


if __name__=="__main__":main()
