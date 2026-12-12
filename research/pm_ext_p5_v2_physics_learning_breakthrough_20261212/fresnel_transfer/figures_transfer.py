"""Plot frozen scores and estimates. No access to experimental measurements."""
import argparse
import importlib.util
import os
import tempfile
from pathlib import Path
import figures_clock as art

HERE=Path(__file__).resolve().parent


def draw(root):
    ink,sub,line=art.INK,art.SUB,art.LINE
    key=lambda r:(r["target"],r["instance"])
    terminal={key(q):q for q in art.table(root,"primary_compare")}
    matched={key(q):q for q in art.table(root,"joint_scores") if q["mode"]=="across"}
    fig=art.plt.figure(figsize=(13.8,8.8),facecolor="white")
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1380),ylim=(880,0))
    ax.axis("off")

    def text(x,y,s,sz=11,color=ink,weight=False,align="left",cn=False):
        opt=dict(fontproperties=art.CJK) if cn else dict(weight="bold" if weight else "normal")
        ax.text(x,y,s,fontsize=sz,color=color,ha=align,va="center",**opt)

    def rect(x,y,w,h,color):
        ax.add_patch(art.Rectangle((x,y),w,h,fc=color,ec="none"))

    def header(y,items):
        rect(36,y-18,1306,36,"#E8F0F5")
        for x,title in items:
            text(x,y,title,10.5,sub,align="center",cn=True)

    def badge(x,y,num,unit=""):
        color=art.WIN if num>0 else art.LOSS if num<0 else sub
        bg=art.TEAL_BG if num>0 else art.CORAL_BG if num<0 else "#EFF4F7"
        rect(x-63,y-17,126,34,bg)
        text(x,y,f"{num:+.3f}"+unit,11.5,color,True,"center")

    def lead(y,k):
        text(42,y,k[0],11,ink,True)
        text(218,y,"正序" if k[1]=="forward" else "逆序",11.5,sub,align="center",cn=True)
        rect(36,y+25,1306,.8,line)

    text(36,28,"INSTITUT FRESNEL   /   COHERENT PP LOSS   /   7.50 – 8.00 GHz",10.5,art.WIN,True)
    text(1342,28,"2 OBJECTS    /    2 CPU INSTANCES    /    16 RUNS",10,sub,True,"right")
    text(34,72,"加入同极化波损失，交叉极化预测会更准吗？",23,cn=True)
    text(36,111,"严格 210 秒 · 三频相对误差越低越好。最右列取全部门槛中的最低误差减去 B 误差，单位为百分点。",11.6,sub,cn=True)
    header(159,[(103,"实物"),(218,"顺序"),(353,"序号 C / D / N / B"),(499,"纯物理 C"),(617,"局部 D"),
                (734,"原网络 N"),(852,"波损失 B"),(977,"历史 T4"),(1102,"历史最优"),(1258,"最小优势")])
    for i,k in enumerate(terminal):
        y=207+i*53
        lead(y,k)
        q=terminal[k]
        text(353,y," / ".join(q[a+"_step"] for a in "CDNB"),11,sub,False,"center")
        for x,v,active in [(499,q["C_own_tp"],False),(617,q["D_own_tp"],False),(734,q["N_own_tp"],False),
                           (852,q["B_own_tp"],True),(977,q["historical_T4"],False),(1102,q["historical_strict_best"],False)]:
            text(x,y,f"{100*float(v):.3f}%",11.5,ink,active,"center")
        if q["all_eligible"]=="True":
            badge(1258,y,min(float(q[a+"_minus_B_pp"]) for a in ("C","N","D","T4","nominal","best")))
        else:
            text(1249,y,"有臂未合格",11,art.LOSS,align="center",cn=True)
    text(36,447,"对齐同一受理序号，新增的波损失能否胜过原网络？",17,cn=True)
    text(36,483,"同一实物取两台机器共八条轨迹的最大公共序号。三列优势分别取 C、D、N 误差减去 B 的误差，单位为百分点。",11.3,sub,cn=True)
    header(525,[(103,"实物"),(218,"顺序"),(321,"序号"),(450,"纯物理 C"),(573,"局部 D"),
                (695,"原网络 N"),(818,"波损失 B"),(959,"C 减 B"),(1102,"D 减 B"),(1258,"N 减 B")])
    for i,k in enumerate(terminal):
        y=570+i*53
        q=matched[k]
        lead(y,k)
        text(321,y,q["B_step"],11.5,sub,False,"center")
        for x,a in [(450,"C"),(573,"D"),(695,"N"),(818,"B")]:
            text(x,y,f'{100*float(q[a+"_own_tp"]):.3f}%',11.4,ink,a=="B","center")
        for x,a in [(959,"C"),(1102,"D"),(1258,"N")]:
            badge(x,y,float(q[a+"_minus_B_tp_pp"]))
    text(36,798,"历史最优取此前八次严格复演的主预测。异机 T4 仅作精度参考。正、逆两台 CPU 使用同样两件已曝光实物。",11.2,sub,cn=True)
    text(36,837,"B 与 N 保持相同神经场、初始化和 64 步拟合，B 加入 13 频同极化 PP 的线性化波损失。D 以局部常数代替网络。",11.2,sub,cn=True)
    fig.savefig(root/"transfer.png",dpi=154)
    art.plt.close(fig)


def decomposition(root):
    rows=art.table(root,"fraction_scores")
    end=art.table(root,"joint_scores")
    lookup={(r["target"],r["instance"],r["arm"],r["step"]):r for r in rows}
    fig=art.plt.figure(figsize=(13.8,11.6))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1380),ylim=(1160,0));ax.axis("off")
    def text(x,y,s,sz=11,color=art.INK,bold=False,ha="left",cn=False):
        opt=dict(fontproperties=art.CJK) if cn else dict(weight="bold" if bold else "normal")
        ax.text(x,y,s,fontsize=sz,color=color,ha=ha,va="center",**opt)
    def rect(x,y,w,h,color):ax.add_patch(art.Rectangle((x,y),w,h,fc=color,ec="none"))
    columns=["interior_fraction2","interface_fraction2","air_fraction2","over2","cross2"]
    colors=["#27517B","#00A28A","#85BED4","#D66935","#EAB158"]
    text(36,29,"INSTITUT FRESNEL    /    RELATIVE ERROR ENERGY",10.5,art.WIN,True)
    text(1340,29,"24³   /   160 mm   /   HELD TP",10,art.SUB,True,"right")
    text(34,72,"材料误差来自体积分数，还是超过内部幅度的部分？",22,cn=True)
    text(36,112,"每条分成五类，合计为该行的材料相对误差平方。条长归一为 100%，右侧单列相对误差与三频 TP 误差。",11.5,art.SUB,cn=True)
    for j,(x,label) in enumerate([(36,"内部占据"),(210,"界面占据"),(384,"空气误填"),(558,"幅度超出"),(731,"交互项")]):
        rect(x,139,19,15,colors[j])
        text(x+30,147,label,11,cn=True)
    for x,title in [(236,"共同受理序号"),(804,"210 秒主端点")]:
        text(x+261,194,title,14,art.INK,ha="center",cn=True)
        for offset,col in [(32,"序号"),(203,"各项占比"),(414,"材料误差"),(509,"复波误差")]:
            text(x+offset,229,col,10.5,art.SUB,ha="center",cn=True)
    rect(36,252,1308,1,art.INK)
    for block,(label,rep) in enumerate((t,r) for t in art.NAMES for r in art.REPS):
        y0=287+block*193
        text(38,y0+26,label,11.2,art.INK,True)
        text(38,y0+59,"正序" if rep=="forward" else "逆序",11.4,art.SUB,cn=True)
        for index,a in enumerate("CDNB"):
            y=y0+index*42
            text(204,y,a,12.2,art.ARM[a],True,"center")
            for xx,mode in [(236,"across"),(804,"primary")]:
                step,=[r[a+"_step"] for r in end if (r["target"],r["instance"],r["mode"])==(label,rep,mode)]
                q=lookup[label,rep,a,step]
                text(xx+32,y,step,10.8,art.SUB,False,"center")
                left=xx+59
                width=291
                total=sum(float(q[k]) for k in columns)
                for cname,color in zip(columns,colors):
                    w=width*float(q[cname])/max(1.e-30,total)
                    rect(left,y-10,w,20,color)
                    if w>42:
                        text(left+w/2,y,f'{100*w/width:.0f}%',8.5,"white" if color in colors[:2] else art.INK,True,"center")
                    left+=w
                text(xx+414,y,f'{float(q["chi_rel"]):.3f}',10.8,art.INK,a=="B","center")
                text(xx+509,y,f'{100*float(q["own_tp"]):.3f}%',10.8,art.INK,a=="B","center")
        rect(36,y0+162,1308,1,art.LINE)
    text(36,1076,"体积分数取材料对比度除以名义实体对比度，再限于 0 至 1。空气、界面、内部按图纸体素占比划分。",11,art.SUB,cn=True)
    text(36,1119,"超出部分与体积分数误差的交互项非负。分块只解释材料误差，不能据此判定交叉极化预测的优劣。",11,art.SUB,cn=True)
    fig.savefig(root/"decomposition.png",dpi=154)
    art.plt.close(fig)


def network(root):
    data=art.table(root,"same_network")
    fig=art.plt.figure(figsize=(13.8,8.8),facecolor="white")
    def label(x,y,s,size=11,c=art.SUB):
        fig.text(x,y,s,color=c,fontsize=size,fontproperties=art.CJK,va="center")
    fig.text(.041,.957,"INSTITUT FRESNEL    /    SAME INR    /    EQUAL ACCEPTED STEP    /    N MINUS B",weight="bold",color=art.WIN)
    label(.04,.903,"同一受理序号，增加复波损失改变了哪些误差？",22,art.INK)
    label(.041,.846,"纵轴为同机 N 减 B 的误差，单位为百分点。零线上方表示 B 更准。横轴为细网受理序号，种子是第一个状态。",11.5)
    common=art.table(root,"fixed_steps")
    for i,name in enumerate(art.NAMES):
        target=[q for q in data if q["target"]==name]
        keys=["own_tp","fit_pp","fraction_rel"]
        colors=[art.ARM["B"],art.ARM["C"],art.WIN]
        def gain(q,key):return float(q["N_minus_B_"+key+"_pp"])
        vals=[gain(q,k) for q in target for k in keys]+[0.]
        v=max(.01,max(vals)-min(vals))
        xmax=max(int(q["step"]) for q in target)
        for j,tag in enumerate(art.REPS):
            left=.078+.481*j
            low=.523-.346*i
            w,h=.388,.22
            ax=fig.add_axes([left,low,w,h])
            rows=[q for q in target if q["instance"]==tag]
            end,=[q for q in common if (q["target"],q["instance"],q["common_across"])==(name,tag,"True")]
            fig.text(left,low+h+.028,name,fontsize=11.5,weight="bold")
            label(left+.127,low+h+.032,"正序" if tag=="forward" else "逆序",11.2)
            label(left+.228,low+h+.032,"八臂共同序号  "+end["step"],10.8)
            ax.set(xlim=(.72,xmax+.28),ylim=(min(vals)-.14*v,max(vals)+.14*v))
            ax.set_xticks(range(1,xmax+1))
            ax.grid(axis="y",lw=.75,color=art.LINE)
            ax.axhline(0.,lw=1.2,color=art.SUB)
            z=int(end["step"])
            ax.axvspan(z-.13,z+.13,color="#E9F0F4")
            for f,key in enumerate(keys):
                ax.plot([int(q["step"]) for q in rows],[gain(q,key) for q in rows],color=colors[f],
                    ls=["-","--",":"][f],lw=2.1,marker=["o","s","^"][f],ms=5.2,zorder=4-f)
    for j,text in enumerate(["带外 TP 盲测","带内 PP 拟合","占据率诊断"]):
        x=.058+.216*j
        fig.add_artist(art.Line2D([x,x+.032],[.095,.095],lw=2.5,color=colors[j],ls=["-","--",":"][j],transform=fig.transFigure))
        label(x+.04,.095,text,10.8,colors[j])
    label(.042,.048,"灰带取同一实物两台 CPU 上全部四臂共同达到的最大序号。仅在神经场 B 和 N 各自都已受理的序号间画线。",10.9)
    fig.savefig(root/"same_network.png",dpi=154)
    art.plt.close(fig)


def inner(root):
    import numpy as np
    data=art.table(root,"metric_steps")
    end=art.table(root,"metric")
    fig=art.plt.figure(figsize=(13.8,9.05),facecolor="white")
    def label(x,y,s,size=11,c=art.SUB):
        fig.text(x,y,s,color=c,fontsize=size,fontproperties=art.CJK,va="center")
    fig.text(.041,.957,"INSTITUT FRESNEL    /    INR FITS    /    64 STEPS    /    IN-BAND PP ONLY",weight="bold",color=art.WIN)
    label(.04,.903,"内层拟合降低了多少线性化同极化误差？",22,art.INK)
    label(.041,.846,"每次拟合以自身初始损失为 1。纵轴为对数刻度，线和阴影为所有提议的中位数及四分位区间。最右列是质量投影后。",11.5)
    keys=["image","pp","total"]
    colors=[art.ARM["N"],art.ARM["B"],art.WIN]
    for i,name in enumerate(art.NAMES):
        for j,tag in enumerate(art.REPS):
            left=.077+.477*j
            low=.523-.346*i
            w,h=.395,.22
            ax=fig.add_axes([left,low,w,h])
            group=[q for q in end if (q["target"],q["instance"])==(name,tag)]
            fig.text(left,low+h+.028,name,fontsize=11.5,weight="bold")
            label(left+.125,low+h+.032,"正序" if tag=="forward" else "逆序",11.2)
            label(left+.23,low+h+.032,f"{len(group)} 次提议",10.8)
            ax.set(yscale="log",xlim=(-1,77))
            ax.set_xticks([0,16,32,48,64,74],["0","16","32","48","64","M"])
            ax.grid(axis="y",lw=.75,color=art.LINE)
            ax.axvline(69.,lw=.9,color=art.LINE)
            for f,key in enumerate(keys):
                curves=[]
                for q in group:
                    trace=[float(r[key]) for r in data if all(r[k]==q[k] for k in
                           ("instance","target","direction","attempt"))]
                    assert len(trace)==65
                    trace.append(float(q["mass_"+key]))
                    if trace[0]>0:curves.append(np.maximum(1.e-12,np.asarray(trace)/trace[0]))
                if not curves:continue
                a,b,c=np.quantile(curves,[.25,.5,.75],axis=0)
                ax.fill_between(range(65),a[:65],c[:65],color=colors[f],alpha=.10)
                ax.plot(range(65),b[:65],color=colors[f],lw=2.,ls=["--","-",":"][f])
                ax.plot([64,74],b[64:],lw=1.0,ls=":",color=colors[f])
                ax.scatter([74],[b[-1]],color=colors[f],s=32,marker=["s","o","^"][f])
    for j,text in enumerate(["格点损失","同极化波损失","两项之和"]):
        x=.057+.23*j
        fig.add_artist(art.Line2D([x,x+.032],[.095,.095],lw=2.5,color=colors[j],ls=["--","-",":"][j],transform=fig.transFigure))
        label(x+.04,.095,text,10.8,colors[j])
    label(.042,.048,"横轴为 Adam 更新次数，M 为随后在候选支撑内做质量投影。两项均比较与当前候选的差，均未使用实测 TP。",10.9)
    fig.savefig(root/"metric.png",dpi=154)
    art.plt.close(fig)


def inherited(root):
    import numpy as np
    import panels
    top=2.
    for tag in art.REPS:
        with np.load(root/tag/"maps.npz",allow_pickle=False) as m:
            top=max(top,.5*np.ceil(2*max(m[t+"_"+a].max() for a in ("reference",*panels.ORDER) for t in panels.NAMES)))
    for tag in art.REPS:
        out=root/tag
        panels.panel(out)
        with np.load(out/"maps.npz",allow_pickle=False) as m:
            for name in panels.NAMES:panels.slices(out,name,m,top)
        panels.directions(out)
        panels.progress(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE)
    root=p.parse_args().out
    with tempfile.TemporaryDirectory(dir=root) as cache:
        os.environ["MPLCONFIGDIR"]=cache
        art.setup(root)
        art.matrix(root)
        art.trajectories(root)
        draw(root)
        decomposition(root)
        network(root)
        inner(root)
        inherited(root)
