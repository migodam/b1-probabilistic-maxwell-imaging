"""Plot only sealed, scored public scalar tables. No access to experimental inputs."""
import argparse
import csv
import os
from pathlib import Path
import tempfile

for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
INK, SUB, LINE = "#122D44", "#486278", "#D3DFE8"
WIN, LOSS = "#006F62", "#A4431A"
TEAL_BG, CORAL_BG = "#DAF1EA", "#FDE8DD"
ARM = {"N":"#765196","C":"#325E85","B":"#B04B1B","D":"#007667"}
NAMES=["TwoCubes","CubeSpheres"]
REPS=["forward","reverse"]


def table(root,key):
    with (root/(key+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def setup(root):
    global plt,Line2D,Rectangle,FontProperties,CJK
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.font_manager import FontProperties
    font=Path("/System/Library/Fonts/STHeiti Medium.ttc")
    CJK=(FontProperties(fname=str(font)) if font.is_file() else
         FontProperties(family=["Noto Sans CJK SC","Source Han Sans SC","Microsoft YaHei","SimHei"]))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
        "axes.spines.bottom":False,"axes.spines.left":False,"axes.spines.right":False,
        "figure.facecolor":"white","text.color":INK,"axes.labelcolor":SUB,
        "xtick.major.size":0,"ytick.major.size":0,"xtick.color":SUB,"ytick.color":SUB})


def matrix(root):
    primary=table(root,"primary_compare")
    slots=table(root,"fixed_time")
    steps=table(root,"fixed_steps")
    def pos(r):return (r["target"],r["instance"])
    p={pos(r):r for r in primary}
    s={pos(r):r for r in steps if r["common_within"]=="True"}
    j={pos(r):r for r in steps if r["common_across"]=="True"}
    d={(pos(r),int(r["cutoff_s"])):r for r in slots}
    fig=plt.figure(figsize=(13.8,9.95))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1380),ylim=(995,0))
    ax.axis("off")

    def text(x,y,msg,size=11,color=INK,bold=False,ha="left",cn=False):
        face={"fontproperties":CJK} if cn else {"weight":"bold" if bold else "normal"}
        ax.text(x,y,msg,fontsize=size,color=color,va="center",ha=ha,**face)

    def rect(x,y,width,height,color):
        ax.add_patch(Rectangle((x,y),width,height,fc=color,ec="none"))

    text(36,28,"INSTITUT FRESNEL    /    7.50  ·  7.75  ·  8.00 GHz    /    TP",10.5,WIN,True)
    text(1342,28,"2 OBJECTS     /     2 CPU INSTANCES     /     16 RUNS",10,SUB,True,"right")
    text(35,69,"同一时钟与同一受理序号下，加入复波损失后能否胜出？",21,cn=True)
    text(36,108,"每格为对照误差减去神经场 B 的误差，单位为百分点。绿色表示 B 更准，橙色表示对照更准。",11.8,SUB,cn=True)
    rect(36,130,1308,1.3,INK)
    for x,msg in ((45,"实物"),(213,"实例"),(299,"对照")):
        text(x,177,msg,11,SUB,cn=True)
    cols=[(371,132,"210 秒","主结果"),(518,125,"同机同步","四臂"),(650,125,"跨机同步","八臂")]
    for i,n in enumerate((120,150,180,198)):
        cols.append((792+i*138,132,f"{n} 秒","当时材料"))
    for i,(x,w,title,sub) in enumerate(cols):
        text(x+w/2,160,title,11.5,INK,ha="center",cn=True)
        text(x+w/2,186,sub,10,SUB,ha="center",cn=True)
    rect(36,207,1308,1,LINE)
    for it,t in enumerate(NAMES):
        for iy,rep in enumerate(REPS):
            k=t,rep
            for ir,ref in enumerate(["C","N","D"]):
                y=239+it*303+iy*148+ir*47
                text(44,y,t,10.6,INK,True)
                text(215,y,"正序" if rep=="forward" else "逆序",11,SUB,cn=True)
                text(315,y,ref,12,ARM[ref],True,"center")
                bundle=[p[k],s[k],j[k]]+[d[k,n] for n in (120,150,180,198)]
                for col,((x,w,_,_),r) in enumerate(zip(cols,bundle)):
                    v=r[ref+"_minus_B_pp"]
                    refdep=any(r[a+"_source"]=="same_state_repeat" for a in ("B",ref))
                    bad=col==0 and r["all_eligible"]!="True"
                    if not v:
                        color,bg,txt=SUB,"#EFF3F6","—"
                    else:
                        z=float(v)
                        if abs(z)<.0005:
                            txt=f"{z:+.5f}" if z else "0.000"
                        else:
                            txt=f"{z:+.3f}"
                        txt+=("*" if refdep else "")+("!" if bad else "")
                        color,bg=((WIN,TEAL_BG) if z>0 else (LOSS,CORAL_BG) if z<0 else (SUB,"#EFF3F6"))
                        if col==0:
                            color,bg="white",color
                    rect(x,y-20,w,40,bg)
                    text(x+w/2,y,txt,11.8,color,True,"center")
            if iy==0:rect(36,y+26,1308,1,LINE)
        if it==0:rect(36,y+30,1308,1.4,INK)
    rect(36,819,1308,1.3,INK)
    text(36,856,"主结果要求在 210 秒内写出三频复波。两列同步取共同受理序号，四个时刻取已受理的最新材料，均单独诊断。",11,SUB,cn=True)
    text(36,899,"两台独占 CPU 运行相反的八臂顺序。横线表示无完整对照，感叹号表示有臂未通过主资格。",11,SUB,cn=True)
    text(36,942,"C 为纯物理，N 为原体积分数网络，D 为局部常数。198 秒为统一拟合截止，材料与主结果相同。",11,SUB,cn=True)
    fig.savefig(root/"clock_matrix.png",dpi=158)
    plt.close(fig)


def trajectories(root):
    data=table(root,"state_scores")
    spans=table(root,"intervals")
    fig=plt.figure(figsize=(13.5,9.4))
    def cap(x,y,s,size=11,color=SUB):
        fig.text(x,y,s,fontproperties=CJK,color=color,fontsize=size,va="center")
    fig.text(.043,.960,"INSTITUT FRESNEL    /    ACCEPTED 24³ STATES     /     TP",weight="bold",color=WIN)
    cap(.042,.912,"同一时刻已受理的材料，对未见复波的预测误差",20,INK)
    cap(.043,.863,"按材料完成受理的时刻画阶梯。每个端点单独读出 7.50–8.00 GHz 复波。空白区表示该状态没有可用预测。",11.3)
    for it,t in enumerate(NAMES):
        scores=[100*float(r["diagnostic_tp"]) for r in data if r["target"]==t and r["diagnostic_tp"]]
        lo,hi=min(scores),max(scores)
        width=hi-lo
        for col,rep in enumerate(REPS):
            left=.069+col*.493
            bottom=.579-it*.365
            h,w=.203,.407
            ax=fig.add_axes([left,bottom,w,h])
            focus=[r for r in data if r["instance"]==rep and r["target"]==t]
            start=min([float(r["accepted_s"]) for r in data if r["target"]==t])
            lower=min(40,int(start/10)*10-1)
            ticks=[60,90,120,150,180,198]
            ax.set(xlim=(lower,200),ylim=(lo-.12*width,hi+.10*width),xticks=ticks)
            ax.tick_params(labelsize=9.2)
            ax.yaxis.set_major_formatter(lambda x,_:f"{x:.1f}%")
            ax.grid(axis="y",lw=.7,color="#DEE7ED")
            for tm in (120,150,180,198):
                ax.axvline(tm,color=LINE,lw=.9,zorder=0,linestyle="--")
            fig.text(left,bottom+h+.023,t,fontsize=12.2,weight="bold")
            cap(left+.132,bottom+h+.028,"正序独占 CPU" if rep=="forward" else "逆序独占 CPU",11)
            for a in ("C","D","N","B"):
                rows=[r for r in focus if r["arm"]==a]
                x=[float(r["accepted_s"]) for r in rows]+[198.]
                prev=None
                for k,r in enumerate(rows):
                    if not r["diagnostic_tp"]:
                        prev=None
                        continue
                    y=100*float(r["diagnostic_tp"])
                    x0,x1=x[k:k+2]
                    imported=r["source"]=="same_state_repeat"
                    if prev is not None:
                        ax.plot([x0,x0],[prev,y],color=ARM[a],alpha=.8,lw=1.)
                    ax.plot([x0,x1],[y,y],lw=1.8,color=ARM[a],ls="--" if imported else "-")
                    ax.scatter([x0],[y],s=24,edgecolors=ARM[a],linewidths=1.1,
                               facecolors="white" if imported else ARM[a],zorder=3)
                    prev=y
            band=fig.add_axes([left,bottom-.042,w,.011])
            band.set(xlim=ax.get_xlim(),ylim=(0,1));band.axis("off")
            for q in spans:
                if (q["target"],q["instance"])!=(t,rep):continue
                bg=(WIN if q["B_beats_all"]=="True" else "#DEAF92") if q["complete"]=="True" else "#E0E7EB"
                band.axvspan(float(q["start_s"]),float(q["end_s"]),color=bg,lw=0)
    for j,(a,s) in enumerate([("C","纯物理 C"),("D","局部常数 D"),("N","图像 N"),("B","复波 B")]):
        x=.061+j*.127
        fig.add_artist(Line2D([x,x+.026],[.116,.116],lw=2.4,color=ARM[a],transform=fig.transFigure))
        cap(x+.032,.116,s,10.9,ARM[a])
    cap(.577,.116,"水平轴从臂起算，单位为秒。纵轴为三频相对误差，越低越好。",10.7)
    cap(.044,.074,"下方色条显示此时四臂的排序。深绿表示 B 同时胜过三臂，浅橙表示未同时胜出，灰色表示材料或读出不全。",10.8)
    cap(.044,.039,"两轮都读出了每个受理状态的复波。横坐标为材料受理时刻，额外诊断的读出时间单列。",10.8)
    fig.savefig(root/"clock_steps.png",dpi=158)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    root=p.parse_args().out
    with tempfile.TemporaryDirectory(dir=root) as cache:
        os.environ["MPLCONFIGDIR"]=cache
        setup(root)
        matrix(root)
        trajectories(root)
