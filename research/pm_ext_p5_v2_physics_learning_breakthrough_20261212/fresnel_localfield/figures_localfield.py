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
    prior={key(q):q for q in art.table(root,"historical_B")}
    matched={key(q):q for q in art.table(root,"historical_B_steps") if q["matched_at_limit"]=="True"}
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

    text(36,28,"INSTITUT FRESNEL   /   STATIC LOCAL FIELD   /   7.50 – 8.00 GHz",10.5,art.WIN,True)
    text(1342,28,"2 OBJECTS    /    2 CPU INSTANCES    /    12 RUNS",10,sub,True,"right")
    text(34,72,"有效极化率先验与交叉极化复波",23,cn=True)
    text(36,111,"严格 210 秒 · 三频相对误差越低越好。最右列取 C、D、历史 T4 中的最低误差，再减去 B 误差，单位为百分点。",11.6,sub,cn=True)
    header(159,[(103,"实物"),(218,"顺序"),(341,"序号 C / B / D"),(484,"纯物理 C"),(610,"本轮 B"),
                (739,"局部平滑 D"),(875,"历史 T4"),(1029,"旧坐标 B"),(1249,"对三项的最小优势")])
    for i,k in enumerate(terminal):
        y=207+i*53
        lead(y,k)
        q=terminal[k]
        text(341,y," / ".join(q[a+"_step"] for a in "CBD"),11,sub,False,"center")
        for x,v,active in [(484,q["C_own_tp"],False),(610,q["B_own_tp"],True),(739,q["D_own_tp"],False),
                           (875,q["historical_T4"],False),(1029,prior[k]["old_tp"],False)]:
            text(x,y,f"{100*float(v):.3f}%",11.5,ink,active,"center")
        if q["all_eligible"]=="True":
            badge(1249,y,min(float(q[a+"_minus_B_pp"]) for a in ("C","D","T4")))
        else:
            text(1249,y,"有臂未合格",11,art.LOSS,align="center",cn=True)
    text(36,447,"同序号比较 · 旧坐标与有效极化率",17,cn=True)
    text(36,483,"每件、每个顺序各取两批 B 的最大公共受理序号。两处差值都取旧值减新值。峰值降低不保证真实复波更准。",11.4,sub,cn=True)
    header(525,[(103,"实物"),(218,"顺序"),(330,"序号"),(449,"旧峰值"),(569,"新峰值"),(708,"峰值降低量"),
                 (870,"旧 TP"),(1023,"新 TP"),(1249,"TP 改善（百分点）")])
    for i,k in enumerate(terminal):
        y=570+i*53
        q=matched[k]
        lead(y,k)
        text(330,y,q["old_step"],11.5,sub,False,"center")
        for x,f in [(449,"old_peak"),(569,"new_peak")]:
            text(x,y,f"{float(q[f]):.3f}",11.5,ink,False,"center")
        badge(708,y,float(q["peak_reduction"]))
        for x,f in [(870,"old_tp"),(1023,"new_tp")]:
            text(x,y,f"{100*float(q[f]):.3f}%" if q[f] else "—",11.5,ink,False,"center")
        if q["old_minus_new_pp"]:
            badge(1249,y,float(q["old_minus_new_pp"]))
    text(36,797,"旧坐标 B 直接拟合介质对比度。新 B 与 D 先变换到有效极化率，返回对比度后才进入相同的物理切线过滤。",11.2,sub,cn=True)
    text(36,836,"峰值为最大介质对比度。旧 B 是已曝光的同顺序历史参照，历史 T4 仅比误差。实物总数为两件。",11.2,sub,cn=True)
    fig.savefig(root/"localfield.png",dpi=154)
    art.plt.close(fig)


def closeup(root):
    """Enlarge the final second of the fit timeline for readability."""
    def records(name):
        return [r for r in art.table(root,name) if r["target"]=="CubeSpheres" and r["instance"]=="reverse"]
    duration,=[q for q in records("duration") if q["scope"]=="own_wave_only"]
    scored=records("state_scores")
    trace={a:[q for q in scored if q["arm"]==a] for a in "CBD"}
    intervals=[q for q in records("intervals") if float(q["end_s"])>197]
    end=intervals[-1]
    if len(intervals)!=2 or any(len(trace[a])<2 for a in "CBD"):
        return
    t=float(end["start_s"])
    if float(trace["C"][-1]["accepted_s"])!=t or end["B_beats_both"]!="True":
        return
    fig=art.plt.figure(figsize=(13.8,6.8))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1380),ylim=(680,0))
    ax.axis("off")
    def txt(x,y,msg,size=11,color=art.INK,align="left",cn=False,bold=False):
        font=dict(fontproperties=art.CJK) if cn else dict(weight="bold" if bold else "normal")
        ax.text(x,y,msg,color=color,ha=align,va="center",fontsize=size,**font)
    def rec(x,y,w,h,bg):
        ax.add_patch(art.Rectangle((x,y),w,h,fc=bg,ec="none"))
    def line(x0,x1,y,color=art.LINE,lw=.8):
        ax.plot([x0,x1],[y,y],color=color,lw=lw)
    x0,x1=154,1014
    event=x0+(t-197)*(x1-x0)
    txt(34,29,"CUBESPHERES    /    REVERSE ORDER    /    7.50 – 8.00 GHz",10.8,art.WIN,bold=True)
    txt(1342,29,"DIAGNOSTIC    /    LAST SECOND OF MATERIAL ACCEPTANCE",10,art.SUB,"right",bold=True)
    txt(33,76,"最后一次材料受理怎样改变排名",22,cn=True)
    txt(34,116,"横轴放大拟合截止前的最后一秒，纵轴为三频 TP 误差，越低越好。竖线表示纯物理 C 新通过的材料。",11,art.SUB,cn=True)
    rows={a:trace[a][-1] for a in "CBD"}
    prev=trace["C"][-2]
    def score(q):return 100*float(q["own_tp"])
    y=lambda v:385-(v-47.75)*291
    rec(x0,153,event-x0,242,"#F2F5F8")
    rec(event,153,x1-event,242,art.TEAL_BG)
    for v in (47.8,48,48.2,48.4):
        txt(x0-10,y(v),f"{v:.1f}%",10.5,art.SUB,"right")
        line(x0,x1,y(v))
    for i in range(6):
        x=x0+i*(x1-x0)/5
        txt(x,419,f"{197+.2*i:.1f} s",10.5,art.SUB,"center")
    for name,link,c,xl,xr,pos in [("B",rows["B"],art.ARM["B"],x0,x1,x0+15),
                                    ("C",prev,art.ARM["C"],x0,event,x0+15),
                                    ("C",rows["C"],art.ARM["C"],event,x1,event+11)]:
        v=score(link)
        line(xl,xr,y(v),c,2.7)
        txt(pos,y(v)-17,f"{name}   {v:.3f}%",11,c,bold=True)
    ax.plot([event,event],[y(score(prev)),y(score(rows["C"]))],color=art.ARM["C"],lw=2.7)
    ax.plot([event,event],[153,395],color=art.ARM["C"],lw=1.1,ls="--")
    txt(event-8,174,f"{t:.4f} s",11.3,art.ARM["C"],"right",bold=True)
    txt((event+x1)/2,369,f"{198-t:.4f} s",12,art.WIN,"center",bold=True)
    txt(1061,166,"B 同时领先 C、D",13,cn=True)
    txt(1060,211,f'{float(duration["B_beats_both_s"]):.4f} s',22,art.WIN,bold=True)
    txt(1061,258,"三臂材料齐备的总时长",11,art.SUB,cn=True)
    txt(1060,293,f'{float(duration["available_s"]):.3f} s',16,art.INK,bold=True)
    txt(1061,350,"领先时长占比",11,art.SUB,cn=True)
    txt(1060,383,f'{100*float(duration["B_beats_both_fraction"]):.3f}%',16,art.WIN,bold=True)
    line(36,1344,451,art.INK,1.1)
    for x,label in ((44,"方法"),(276,"受理序号"),(485,"末次受理"),(695,"主波落盘"),(926,"三频 TP 误差"),(1190,"主时钟资格")):
        txt(x,477,label,10.8,art.SUB,"left" if x==44 else "center",True)
    for i,(a,label) in enumerate((("C","纯物理 C"),("B","神经场 B"),("D","局部平滑 D"))):
        yp=511+36*i
        r=rows[a]
        txt(44,yp,label,11.4,art.ARM[a],cn=True)
        for x,msg in ((276,r["step"]),(485,f'{float(r["accepted_s"]):.3f} s'),
                        (695,f'{float(r["primary_s"]):.3f} s'),(926,f'{score(r):.3f}%')):
            txt(x,yp,msg,11.2,art.ARM[a],"center",bold=True)
        txt(1190,yp,"合格" if r["own_primary_eligible"]=="True" else "未通过",11,art.INK,"center",True)
    line(36,1344,613)
    txt(36,643,"D 的误差高于纵轴上限，数值见表。这里用额外读出衡量已受理材料，完整主预测的截止时刻仍为 210 秒。",11,art.SUB,cn=True)
    fig.savefig(root/"cutoff.png",dpi=154)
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
        closeup(root)
        inherited(root)
