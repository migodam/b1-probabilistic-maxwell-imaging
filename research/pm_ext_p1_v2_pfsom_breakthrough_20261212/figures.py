"""Plot only archived results. The two panels use different denominators."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap,LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator
import os
D=Path(__file__).resolve().parent
E=D/'cavity/evidence'
A=D.parents[1]/'.artifacts'/D.name/'cavity'
OUT=D/'figures'
OUT.mkdir(exist_ok=True)
inks=['#17334d','#056e69','#c35030','#617385','#dae4ea','#f0f6f5']
navy,teal,red,muted,line,white=inks
fonts=[os.getenv('CHINESE_FONT',''),'/System/Library/Fonts/STHeiti Medium.ttc',
       '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','C:/Windows/Fonts/msyh.ttc']
path=next((f for f in fonts if Path(f).is_file()),None)
if path:
    fm.fontManager.addfont(path)
    cn=fm.FontProperties(fname=path).get_name()
else: cn='Noto Sans CJK SC'
plt.rcParams.update({'font.family':['DejaVu Sans',cn],'font.size':10,'text.color':navy,
    'axes.edgecolor':line,'axes.labelcolor':muted,'ytick.color':muted,'xtick.color':muted,
    'pdf.fonttype':42,'svg.fonttype':'path','xtick.major.size':0,'ytick.major.size':0,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'axes.unicode_minus':False})
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def headline(fig,lab,title,sub):
    fig.text(.04,.945,lab,color=teal,size=10,weight='bold')
    fig.text(.04,.878,title,size=22)
    fig.text(.04,.824,sub,color=muted,size=11)
def export(fig,stem):
    for fmt in ('svg','pdf'):fig.savefig(OUT/(stem+'.'+fmt),facecolor='white')
    if os.environ.get('P1_PREVIEW'):fig.savefig(Path(os.environ['P1_PREVIEW'])/(stem+'.png'),dpi=100)
    plt.close(fig)
def contrast():
    fig=plt.figure(figsize=(13.2,7.6))
    headline(fig,'01    /    P1-v2     •     3.00 GHz      /      6 × 2',
             '改变求解器和改变材料惩罚，分别带来了什么？',
             '每个点是六件材料的中位数。竖线为同机 DBIM，向左更好。色带标出用于外推的方案。')
    methods=['dbim','exact','trf-root','root','root-air','root-med','root-perm','root-diag']
    labs=['原生 DBIM','仅换活动集求解器','原生 TRF 加界面惩罚','活动集加界面惩罚','去除寄生反射构造权重','组内中位数权重','组内打乱权重','禁止其他体素补偿']
    data=read(E/'L4/summary.csv')
    n=len(labs);y=np.arange(n)[::-1]
    for h,(key,group) in enumerate([('closed_modal','闭腔'),('near','开腔')]):
        fig.text(.046,.732-.355*h,group,color=teal,fontsize=12)
        for j,(k,t,mul) in enumerate([('error_weak_over_truth','弱方向平方误差',1),('rel_l2','全图 Rel-L2',1),
                                         ('h1_clean_norm','隐藏接收 H1  (%)',100),('h2_clean_norm','带外频率 H2  (%)',100)]):
            left=.205+j*.197
            a=fig.add_axes([left,.447-.355*h,.176,.29])
            vals=np.array([float(next(q[k] for q in data if q['method']==m and q['geometry']==key))*mul for m in methods])
            v0=vals[0];low=min(vals);high=max(vals);span=high-low
            a.set(xlim=(low-.09*span,high+.51*span),ylim=(-.48,n-.48),xticks=[],yticks=y)
            a.axhspan(y[3]-.48,y[3]+.48,color='#def2ec',lw=0)
            a.axvline(v0,ls=(0,(2,2)),color=muted,lw=1)
            for i,(v,r) in enumerate(zip(vals,y)):
                c=navy if i==0 else (red if v>v0 else teal)
                a.plot([v0,v],[r,r],color=c,lw=1.6,alpha=.5)
                a.scatter([v],[r],s=48 if i==3 else 22,color=c,zorder=3,ec='white',lw=.6)
                a.text(high+.49*span,r,f'{v:.4f}' if mul==1 else f'{v:.2f}',size=9,ha='right',va='center',color=c,weight='bold' if i==3 else 'normal')
            a.set_yticklabels(labs if j==0 else ['']*n,fontsize=9.7)
            if not j:
                for lab in a.get_yticklabels():lab.set_color(navy)
                a.get_yticklabels()[3].set_color(teal)
            if h==0:a.set_title(t,loc='left',fontsize=11.5,pad=12,color=navy)
        fig.add_artist(plt.Line2D([.04,.958],[.414-.35*h]*2,transform=fig.transFigure,color=line,lw=1))
    fig.text(.04,.025,'L4 归因复验    /    不同列、夹具各有独立横轴。弱量以整件真材能量归一。组内中位数的结果限制了逐位置机理解释。',color=muted,size=9.2)
    export(fig,'attribution')
def witness():
    z=np.load(A/'witness/closed_modal_coded_weak.npz')
    x,y=z['x'],z['y']
    rows=read(E/'witness.csv')
    w=next(v for v in rows if v['direction']=='coded_weak' and v['geometry']=='closed_modal')
    fig=plt.figure(figsize=(13.2,6.3))
    headline(fig,'02    /    FINITE CONTRAST      •      12 PORTS     /     20 CODES',
             '弱方向上的两件材料，可以共享同一份带噪训练波',
             '从均匀材料构造连续扰动。左侧为三个过峰值体素的切面，右侧为同一材料对的整条上三角差波范数。')
    diff=(y-x).reshape(6,6,6)
    peak=np.unravel_index(abs(diff).argmax(),diff.shape)
    b=abs(diff).max()
    cm=LinearSegmentedColormap.from_list('div',[navy,'#ebf3f6','#fff8f3',red])
    for j,t in enumerate(['x','y','z']):
        a=fig.add_axes([.038+.176*j,.312,.155,.365])
        V=np.take(diff,peak[j],axis=j).T
        m=a.pcolormesh(np.arange(7),np.arange(7),V,vmin=-b,vmax=b,cmap=cm,edgecolors='white',lw=1.2)
        a.set(xticks=[],yticks=[],aspect='equal')
        a.set_title(f'{t} = {peak[j]+1} / 6',loc='left',fontsize=11,pad=10)
    cax=fig.add_axes([.047,.244,.486,.025])
    cbar=fig.colorbar(m,cax=cax,orientation='horizontal',ticks=[-b,0,b],format='%.2f')
    cbar.outline.set_visible(False)
    fig.text(.047,.139,'材料差  Δχ      /      相同色标，基准 χ = 0.45',size=10,color=muted)
    a=fig.add_axes([.635,.289,.318,.36])
    yy=[float(w[k]) for k in ['linear_gap_sigma','coded_gap_sigma','outband_gap_sigma']]
    a.set(yscale='log',ylim=(.05,110),xlim=(-.5,2.5),xticks=[0,1,2],xticklabels=['训练一阶','训练全波','新频全波'],yticks=[.1,1,10,100],yticklabels=['0.1','1','10','100'])
    a.grid(axis='y',color=line,lw=.8);a.set_axisbelow(True)
    a.axhline(2,ls='--',color=muted,lw=1)
    a.text(-.44,2.9,'半径 1 的双球相交上限',color=muted,size=8.8)
    a.set_title('整向量差波 / 训练每实轴热噪声',loc='left',fontsize=11,pad=12)
    for i,(v,c) in enumerate(zip(yy,[navy,teal,red])):
        a.plot([i,i],[.05,v],color=c,lw=3.5)
        a.scatter([i],[v],s=68,color=c,ec='white',lw=1,zorder=4)
        a.text(i+.082,v,f'{v:.3f}',va='center',color=c,fontsize=10,weight='bold')
    fig.text(.635,.142,'同一 20 码，3.00 → 3.36 GHz',size=10,color=muted)
    fig.text(.04,.045,'受控反例    /    使用自建材料和名义计算模型。新频灵敏度参与构造该方向，故与独立 H2 盲测分列。',size=9.2,color=muted)
    export(fig,'two_point')


def ternary():
    from scipy.special import ndtr
    fig=plt.figure(figsize=(13.2,7.1))
    headline(fig,'03    /    IDENTIFIABILITY     •     3.00 GHz      /      8 SWITCHES',
             '三态开关多分出 16 个方向，热噪声下能认出几个？',
             '两种夹具都从均匀材料开始。左侧比较新增方向的奇异值，右侧用开腔的一对材料穷举 6,561 个三态码。')
    spectra=read(E/'third_state_spectrum.csv')
    for h,(key,label) in enumerate([('closed_modal','闭腔'),('near','开腔')]):
        ax=fig.add_axes([.096+.225*h,.246,.189,.44])
        data=[r for r in spectra if r['design']=='13-37' and r['geometry']==key]
        ax.set(yscale='log',ylim=(1.e-8,2.4),xlim=(.5,16.5),xticks=[1,4,8,12,16],xlabel='新增部分的奇异值序号')
        ax.set_yticks([1,1e-2,1e-4,1e-6,1e-8])
        ax.grid(axis='y',color=line,lw=.65)
        ax.axhline(1,color=red,lw=1,ls=(0,(3,2)))
        for k,c in [('raw',navy),('conditioned',teal)]:
            vals=[float(r[k]) for r in data]
            ax.plot(np.arange(1,len(vals)+1),vals,lw=1.8,c=c,marker='o',ms=3.5)
        ax.set_title(label+'     0 / 16',loc='left',color=navy,pad=10,fontsize=12.2)
        if h==0:ax.set_ylabel('最大线性差波 / 每实轴热噪声',labelpad=4)
        else:ax.set_yticklabels([])
    fig.text(.096,.121,'保持原二态不变',color=navy,size=10.5)
    fig.text(.218,.121,'允许重新补偿',color=teal,size=10.5)
    fig.text(.338,.121,'虚线为 1σ 门',color=red,size=10.5)
    row=next(r for r in read(E/'optimal_code.csv') if r['geometry']=='near')
    n=np.geomspace(1,4.e6,600)
    ax=fig.add_axes([.585,.246,.363,.44])
    ax.set(xscale='log',xlim=(1,4.e6),ylim=(.465,1.025),yticks=[.5,.6,.7,.8,.9,1],xlabel='同驻留时间的读出次数（对数轴）')
    ax.set_yticklabels(['50%','60%','70%','80%','90%','100%'])
    ax.grid(axis='y',lw=.6,color=line)
    ax.set_title('知道两件候选时，最优判别的正确率',loc='left',pad=10,fontsize=12.2)
    ax.axhline(.95,color=red,ls=(0,(3,2)),lw=1)
    worst=float(row['max_one_sigma'])
    original=float(row['original_sigma'])
    ax.plot(n,ndtr(worst*np.sqrt(n)/2),lw=2.4,c=teal)
    reps=20*np.arange(1,200001)
    sel=np.unique(np.round(np.geomspace(1,200000,620)).astype(int))-1
    ax.plot(reps[sel],ndtr(original*np.sqrt(reps[sel]/20)/2),lw=1.7,c=navy)
    x95=int(row['exposures95'])
    ax.vlines([20,x95],[.5,.5],[.60,.95],lw=1,ls=(0,(3,2)),colors=[teal,red])
    ax.scatter([20,x95],[float(row['best_accuracy']),.95],c=[teal,red],s=34,zorder=5,ec='white',lw=.7)
    ax.text(20,.614,'20 次\n50.54%',color=teal,size=10.5,ha='center')
    ax.text(x95*.8,.97,'95% 至少需 '+format(x95,',')+' 次',color=red,size=10.5,ha='right')
    fig.text(.585,.121,'重复最优单码（含自适应上限）',size=10.5,color=teal)
    fig.text(.807,.121,'原 20 码整轮重复',size=10.5,color=navy)
    fig.text(.04,.044,'左图用完整二态材料基，第一、三档。右图为独立同方差热噪声下的等先验二选一，材料间距约为均匀锚范数的 1.54%。',size=9.6,color=muted)
    export(fig,'third_state')

def attribution_bound():
    fig=plt.figure(figsize=(13.2,6.5))
    headline(fig,'04    /    3.00 GHz     •     CLOSED CAVITY     /     §5.4 REVISITED',
             '82.3% 的弱误差中，第三档独有的方向能解释多少？',
             '左图把每件历史误差平方分成三份，右图用相同材料比较本轮 L3 的实际结果与仅能改变 16 维时的理论下界。')
    data=read(E/'weak_blocks.csv')
    def col(arm,key):
        return np.array([float(r[key]) for r in data if r['arm']==arm and r['geometry']=='closed_modal'])
    y=np.arange(6,0,-1)
    h=col('historical','weak_over_error')
    v=col('historical','V_over_weak')
    pale='#dce5ea';accent='#cc5838'
    ax=fig.add_axes([.072,.236,.36,.454])
    ax.set(xlim=(0,1),ylim=(.42,6.54),xticks=[0,.25,.5,.75,1],yticks=y)
    ax.set_xticklabels(['0','25%','50%','75%','100%'])
    ax.set_yticklabels([f'{i:02}' for i in range(1,7)])
    ax.set_title('母文保存的重建误差',loc='left',pad=11,fontsize=12.3)
    for z,offset,c in [(h*v,0,accent),(h*(1-v),h*v,navy),(1-h,h,pale)]:
        ax.barh(y,z,left=offset,color=c,height=.64)
    for i,frac in enumerate(h):
        ax.text(frac-.016,y[i],f'弱误差合计  {frac:.1%}',ha='right',va='center',color='white',size=9.2)
    for x,c,t in [(.071,accent,'新增 16 维'),(.189,navy,'其余弱误差'),(.306,pale,'强方向和核')]:
        fig.add_artist(Rectangle((x,.141),.013,.021,transform=fig.transFigure,color=c,lw=0))
        fig.text(x+.019,.142,t,fontsize=9.6,color=navy)
    ax=fig.add_axes([.513,.236,.44,.454])
    ax.set(xlim=(0,.31),ylim=(.42,6.54),xticks=np.arange(0,.31,.05),yticks=y)
    ax.set_yticklabels([f'{i:02}' for i in range(1,7)])
    ax.set_title('弱方向平方误差 W   ·   越靠左越低',loc='left',pad=11,fontsize=12.3)
    ax.grid(axis='x',color=line,lw=.7)
    before=col('L3_dbim','W')
    limit=col('L3_dbim','oracle_min')
    after=col('L3_root','W')
    for i,cy in enumerate(y):
        if after[i]<limit[i]:ax.axhspan(cy-.423,cy+.423,color='#ebf7f3',zorder=-2,lw=0)
        ax.plot([before[i],limit[i]],[cy,cy],c='#b5c4cd',lw=4,solid_capstyle='round')
        ax.plot([before[i],after[i]],[cy,cy-.144],c=teal,lw=1.2,alpha=.8)
    ax.scatter(before,y,marker='o',s=44,c=navy,zorder=4,ec='white',lw=.7)
    ax.scatter(limit,y,marker='|',s=200,c=accent,zorder=5,lw=2.3)
    ax.scatter(after,y-.144,marker='D',s=40,c=teal,zorder=5,ec='white',lw=.7)
    for x,c,t in [(.512,navy,'●   DBIM'),(.607,accent,'│   仅改 16 维可达下界'),(.818,teal,'◆   实际 root')]:
        fig.text(x,.142,t,fontsize=10,color=c)
    fig.text(.04,.047,'浅绿色行中，实际结果比只修正 16 维的最优解更低。下界允许使用真值和任意系数，只作事后解释。其余方法均从训练波独立求解。',size=9.6,color=muted)
    export(fig,'oracle')
if __name__=='__main__':contrast();witness();ternary();attribution_bound()
