"""Diagnostics computed from the closed endpoint records. Display only."""
from figures import *
from matplotlib.ticker import FuncFormatter
def panels():
    x=np.arange(4)
    titles=['均值','三轴斜率','轴对混合','三轴混合']
    fig=plt.figure(figsize=(13.3,7.35))
    top(fig,'05   /   SUBCELL    •    paired','端口能分辨的方向，是否也从网络中受益',
        '左图取训练材料的分阶平均分辨率。右图逐件比较 A 与只看块均值分辨率的 X，以固定真值能量归一。')
    a=fig.add_axes([.098,.207,.314,.465])
    clean(a);a.grid(axis='y',color=RULE);a.set_axisbelow(True);a.set_yscale('log')
    a.set_xticks(x,titles,fontproperties=zh)
    for d,k,col in [(-.12,70,OC),(.12,80,PU)]:
        tr=select(records('trajectories'),snr=k)
        y=np.array([[float(r[f'ell{q}']) for q in x] for r in tr])
        q=np.quantile(y,[.05,.5,.95],axis=0)
        a.errorbar(x+d,q[1],np.array([q[1]-q[0],q[2]-q[1]]),color=col,fmt='o-',ms=7,capsize=5,
                   label=str(k)+' dB',lw=1.4)
    a.set_ylabel(r'$\ell$  /  per direction',color=GRAY)
    a.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(.22,.91),fontsize=9)
    zhtext(fig,.095,.729,'先验白化坐标中的可辨性',13)
    zhtext(fig,.526,.729,'材料误差能量变化    /    A 相对 X',13)
    items=records('degrees')
    for j,phase in enumerate(['learned','end_material']):
        ax=fig.add_axes([.544+.225*j,.207,.182,.465])
        clean(ax);ax.axvline(0,color=GRAY,lw=.9)
        ax.set_ylim(7.7,-.7)
        ax.set_yticks(np.arange(8),[name if i%2==0 else '' for name in (titles if j==0 else ['']*4) for i in range(2)],fontproperties=zh)
        for k in x:
            if k%2==0:ax.axhspan(2*k-.5,2*k+1.5,color=PAPER,zorder=-3)
            for h,g,col in [(0,'old',OC),(1,'moment',SEA)]:
                vv=[]
                for n,_ in GROUPS[g]:
                    rows=select(items,group=g,target=n,stage=phase)
                    m=lambda arm:mean(select(rows,arm=arm),'E'+str(k))
                    vv.append(1.e3*(m('A')-m('X')))
                y0=2*k+h
                ax.hlines(y0,min(vv),max(vv),colors=col,lw=1,alpha=.7)
                ax.scatter(vv,y0+np.linspace(-.17,.17,6),s=16,color=col,alpha=.53,zorder=2)
                ax.scatter(np.mean(vv),y0,s=58,marker='D',color=col,edgecolor='white',linewidth=.9,zorder=3)
        ax.set_xscale('symlog',linthresh=.05);ax.set_xlim(-10,10)
        ax.set_xticks([-10,-1,-.1,0,.1,1,10],['−10','−1','−.1','0','.1','1','10'])
        ax.tick_params(axis='x',labelsize=8)
        ax.text(.5,1.03,['网络建议','全波终点'][j],ha='center',transform=ax.transAxes,fontproperties=zh)
    zhtext(fig,.094,.105,'100 件 / 档。圆点为中位数，误差棒为第 5 至 95 百分位。',9.7,GRAY)
    zhtext(fig,.507,.105,'蓝为原组，绿为独立六件。两档先配对平均，菱形为组均值。',9.7,GRAY)
    zhtext(fig,.507,.061,'横轴单位为千分之一，近零为线性，外部为对数。负值表示 A 误差更低。',9.7,GRAY)
    save(fig,'modes')
def alarms():
    fig=plt.figure(figsize=(12.9,7.25))
    top(fig,'06   /   4.60 GHz    •    risk','在看到盲波之前，诊断量能提前发现几个失败',
        '每一点是一件材料的一个测量条件。纵轴用封存后测得的带外误差，横轴只需物理预测。两根虚线均为 12σ。')
    rows=records('alert_cases')
    for i,(key,ttl) in enumerate([('rho_raw','直接传播两张建议的差'),('rho','先衰减带内已约束的方向')]):
        ax=fig.add_axes([.102+.456*i,.235,.368,.435])
        clean(ax);ax.set_yscale('log');ax.set_xscale('log')
        vals=np.array([float(q[k]) for q in rows for k in ['rho','rho_raw','h2']])
        lo=min(1.,max(1.e-5,.63*vals[vals>0].min()));hi=max(35.,vals.max()*1.43)
        ax.set_xlim(lo,hi);ax.set_ylim(.6,hi)
        ax.axvspan(lo,12,ymin=np.log(12/.6)/np.log(hi/.6),ymax=1.,color='#fce7e3',zorder=-4)
        ax.axhline(12,color=GRAY,lw=.9,ls=(0,(4,3)));ax.axvline(12,color=GRAY,lw=.9,ls=(0,(4,3)))
        ax.grid(True,which='major',color=RULE,lw=.6);ax.set_axisbelow(True)
        for group,col,marker in [('moment',SEA,'o'),('old',OC,'s'),('stress',RD,'^')]:
            for q in select(rows,group=group):
                ax.scatter(float(q[key]),float(q['h2']),marker=marker,s=43,edgecolor=col,facecolor=col if int(q['snr'])==70 else 'white',lw=1.4,zorder=3)
        ax.set_ylabel('H2  /  σ',labelpad=3,color=GRAY)
        ax.set_xlabel(('ρ raw' if i==0 else 'ρ')+'  /  σ',labelpad=2,color=GRAY)
        zhtext(fig,.098+.456*i,.732,ttl,13)
        fails=sum(int(q['fail_h2']) for q in rows)
        mis=sum(int(q['fail_h2']) for q in rows if float(q[key])<=12)
        wrong=sum(1-int(q['fail_h2']) for q in rows if float(q[key])>12)
        zhtext(fig,.464+.456*i,.733,f'漏报 {mis}/{fails}    误报 {wrong}/{len(rows)-fails}',10.1,RD,'right')
    zhtext(fig,.094,.087,'蓝方块为原组，绿圆为新组，红三角为 εᵣ=9。实心和空心对应 70、80 dB。粉色区内 H2 已超标，预报仍未触发。',10.3,GRAY)
    zhtext(fig,.094,.046,'条件总数只用于清点实际触发。两档来自同一个物体，不能当成两次独立试验。',10.3,GRAY)
    save(fig,'risk')
if __name__=='__main__':verify();panels();alarms()
