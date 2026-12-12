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

    text(36,28,"INSTITUT FRESNEL   /   CELL VOLUME FRACTIONS   /   7.50 – 8.00 GHz",10.5,art.WIN,True)
    text(1342,28,"2 OBJECTS    /    2 CPU INSTANCES    /    12 RUNS",10,sub,True,"right")
    text(34,72,"按体积分数拟合的神经场能否改善实测复波？",23,cn=True)
    text(36,111,"严格 210 秒 · 三频相对误差越低越好。最右列取全部门槛中的最低误差减去 B 误差，单位为百分点。",11.6,sub,cn=True)
    header(159,[(103,"实物"),(218,"顺序"),(341,"序号 C / B / D"),(484,"纯物理 C"),(610,"本轮 B"),
                (739,"局部常数 D"),(875,"历史 T4"),(1029,"历史最优"),(1249,"最小优势")])
    for i,k in enumerate(terminal):
        y=207+i*53
        lead(y,k)
        q=terminal[k]
        text(341,y," / ".join(q[a+"_step"] for a in "CBD"),11,sub,False,"center")
        for x,v,active in [(484,q["C_own_tp"],False),(610,q["B_own_tp"],True),(739,q["D_own_tp"],False),
                           (875,q["historical_T4"],False),(1029,q["historical_strict_best"],False)]:
            text(x,y,f"{100*float(v):.3f}%",11.5,ink,active,"center")
        if q["all_eligible"]=="True":
            badge(1249,y,min(float(q[a+"_minus_B_pp"]) for a in ("C","D","T4","nominal","best")))
        else:
            text(1249,y,"有臂未合格",11,art.LOSS,align="center",cn=True)
    text(36,447,"同一物理进度下，几何与复波能否同时更准？",17,cn=True)
    text(36,483,"每件取六条轨迹的最大公共受理序号。体积分数相对误差越低越好，两项优势均取 C、D 中较低的误差减 B，单位为百分点。",11.3,sub,cn=True)
    header(525,[(103,"实物"),(218,"顺序"),(320,"序号"),(460,"占据误差 C"),(603,"占据误差 B"),(745,"占据误差 D"),
                 (899,"占据优势"),(1051,"复波优势"),(1249,"两项均胜")])
    for i,k in enumerate(terminal):
        y=570+i*53
        q=matched[k]
        lead(y,k)
        text(320,y,q["B_step"],11.5,sub,False,"center")
        for x,a in [(460,"C"),(603,"B"),(745,"D")]:
            text(x,y,f'{100*float(q[a+"_fraction_rel"]):.3f}%',11.5,ink,a=="B","center")
        badge(899,y,100*min(float(q[a+"_minus_B_fraction"]) for a in "CD"))
        badge(1051,y,min(float(q[a+"_minus_B_tp_pp"]) for a in "CD"))
        yes=q["wins_both"]=="True"
        text(1249,y,"通过" if yes else "未通过",12,art.WIN if yes else art.LOSS,align="center",cn=True)
    text(36,798,"历史最优取此前四次严格复演的 C、B、D 主预测。历史 T4 仅作精度参考。正、逆两次使用同样两件已曝光实物。",11.2,sub,cn=True)
    text(36,837,"C 是原纯物理。B、D 用相同幅度估计和守恒投影，B 学习连续结点场，D 按相同积分核拟合局部常数。",11.2,sub,cn=True)
    fig.savefig(root/"trajectory.png",dpi=154)
    art.plt.close(fig)


def decomposition(root):
    rows=art.table(root,"fraction_scores")
    end=art.table(root,"joint_scores")
    lookup={(r["target"],r["instance"],r["arm"],r["step"]):r for r in rows}
    fig=art.plt.figure(figsize=(13.8,9.7))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1380),ylim=(970,0));ax.axis("off")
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
        y0=287+block*149
        text(38,y0+26,label,11.2,art.INK,True)
        text(38,y0+59,"正序" if rep=="forward" else "逆序",11.4,art.SUB,cn=True)
        for index,a in enumerate("CBD"):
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
        rect(36,y0+117,1308,1,art.LINE)
    text(36,889,"体积分数取材料对比度除以名义实体对比度，再限于 0 至 1。空气、界面、内部按图纸体素占比划分。",11,art.SUB,cn=True)
    text(36,929,"超出部分与体积分数误差的交互项非负。分块只解释材料误差，不能据此判定交叉极化预测的优劣。",11,art.SUB,cn=True)
    fig.savefig(root/"decomposition.png",dpi=154)
    art.plt.close(fig)


def amplitudes(root):
    data=art.table(root,"amplitude")
    fig=art.plt.figure(figsize=(13.8,8.7),facecolor="white")
    def label(x,y,s,sz=11,c=art.SUB):
        fig.text(x,y,s,fontsize=sz,color=c,fontproperties=art.CJK,va="center")
    fig.text(.042,.953,"INSTITUT FRESNEL    /    OFFLINE MATERIAL REFERENCE    /    ALL PRIOR CALLS",
             fontsize=10,weight="bold",color=art.WIN)
    label(.041,.898,"界面二阶矩校正怎样改变幅度估计？",21,art.INK)
    label(.042,.841,"纵轴为估计幅度相对标称实体对比度的偏差。每个竖段连接同一提议的原始矩估计与加上界面项后的估计。",11.5)
    def delta(r,k):return 100*(float(r[k])/float(r["a0"])-1)
    for i,t in enumerate(art.NAMES):
        rows=[r for r in data if r["target"]==t]
        lo=min([0.]+[delta(r,"uncorrected") for r in rows])
        hi=max([0.]+[delta(r,"estimated_A") for r in rows])
        pad=max((hi-lo)*.13,2.)
        for j,tag in enumerate(art.REPS):
            left=.077+.48*j
            low=.522-.355*i
            w,h=.397,.226
            ax=fig.add_axes([left,low,w,h])
            q=[r for r in rows if r["instance"]==tag]
            n=len(q)
            ax.set(xlim=(-.63,n-.37),ylim=(lo-pad,hi+pad))
            ax.grid(axis="y",lw=.7,color="#D8E4EC")
            ax.axhline(0.,color=art.SUB,ls="--",lw=1)
            ax.yaxis.set_major_formatter(lambda val,_:f"{val:.0f}%")
            ax.tick_params(labelsize=9)
            fig.text(left,low+h+.026,t,weight="bold",fontsize=12)
            label(left+.123,low+h+.031,"正序" if j==0 else "逆序",11.5)
            if rows:
                fig.text(left+.27,low+h+.027,f'χ₀ = {float(rows[0]["a0"]):.2f}',color=art.SUB,fontsize=10.5)
            tick=[]
            for x,r in enumerate(q):
                c=art.ARM[r["arm"]]
                lower=delta(r,"uncorrected")
                upper=delta(r,"estimated_A")
                ax.plot([x,x],[lower,upper],color=c,lw=1.5)
                ax.scatter([x],[lower],s=29,facecolors="white",edgecolors=c,zorder=3,lw=1.2)
                marker="o" if r["accepted"]=="True" else "x"
                ax.scatter([x],[upper],s=33,color=c,zorder=4,marker=marker)
                tick.append(r["arm"]+str(sum(t["arm"]==r["arm"] for t in q[:x+1])))
                if x and q[x-1]["arm"]!=r["arm"]:
                    ax.axvline(x-.5,color=art.LINE,lw=1.0)
            ax.set_xticks(range(n),tick,rotation=40 if n>14 else 0)
    label(.042,.085,"横轴按每条臂实际运行先验的先后编号。橙色为神经场 B，绿色为局部常数 D。空心圆为校正前，实心圆为校正后且通过审核，叉号为未受理。",10.9)
    label(.042,.044,"零线来自公开图纸的名义材料，仅用于事后核查。图中幅度估计先于切线过滤，最终接纳的材料仍有独立的峰值和总量。",10.9)
    fig.savefig(root/"amplitude.png",dpi=154)
    art.plt.close(fig)


def inherited(root):
    """Use the original slice/volume, endpoint and direction report templates."""
    import numpy as np
    src=HERE.parent/"fresnel_strict"/"figures.py"
    spec=importlib.util.spec_from_file_location("strict_panels",src)
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    top=2.
    for tag in art.REPS:
        with np.load(root/tag/"maps.npz",allow_pickle=False) as m:
            top=max(top,.5*np.ceil(2*max(m[t+"_"+a].max() for a in ("reference",*old.ORDER) for t in old.NAMES)))
    for tag in art.REPS:
        out=root/tag
        old.panel(out)
        with np.load(out/"maps.npz",allow_pickle=False) as m:
            for name in old.NAMES:old.slices(out,name,m,top)
        old.directions(out)
        old.progress(out)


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
        amplitudes(root)
        inherited(root)
