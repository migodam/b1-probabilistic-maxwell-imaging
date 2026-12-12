"""Two signs behind the weak-error reversals. No fit or prediction changes."""
from figures import read,D,headline,export,plt,np,muted,teal,navy,red,line

def plot():
    table=read(D/'highres/evidence/chords.csv')
    values={(r['case'],r['method'],r['budget']):float(r['ratio']) for r in table if r['space']=='weak'}
    names=['four_cubes','eccentric_core_shell','hollow_cube','two_cubes','crossed_bars','graded_shell']
    cases=[n+'_'+snr for snr in ['70','80'] for n in names]
    cases.extend(n+'_e0'+pk+'_70' for pk in ['6','9'] for n in ['shell','hollow','gap'])
    labels=['四立方体','偏心核壳','空心体','双立方体','交叉条','渐变壳']*2+['核壳','空心体','双球']*2
    fig=plt.figure(figsize=(13.5,9))
    headline(fig,'05    /    MATERIAL   •   12³      /      18  PAIRED CONDITIONS',
         '弱误差增大时，方向错了还是端点太远？',
         '从 DBIM 走向新解。横轴 η 是仅按弱误差平方求出的直线最优位置。0 对应 DBIM，1 对应新解。')
    for j,(budget,title) in enumerate([('full','原合同停止'),('extended','剩余时间续算至 300 秒或提前停止')]):
        left=.195+.39*j
        ax=fig.add_axes([left,.138,.367,.596])
        fig.text(left,.768,title,size=12,weight='bold')
        ax.set(xlim=(-.6,.69),ylim=(-.52,17.55))
        ax.set_yticks([])
        for a,b,c in [(-.6,0,'#fcf0ee'),(0,.5,'#f9f5e6'),(.5,.69,'#e1f3ef')]:
            ax.axvspan(a,b,color=c,lw=0)
        for v in [0,.5]:
            ax.axvline(v,lw=1.05,c=muted)
        for v in (11.5,5.5,2.5):
            ax.axhline(v,c='#b6c7cc',lw=.8)
        ax.set_xticks([-.5,-.25,0,.25,.5])
        ax.tick_params(axis='x',pad=6)
        for i,case in enumerate(cases):
            y=17-i
            a,b=[values[case,m,budget] for m in ('root','actroot')]
            assert -.6<a<.69 and -.6<b<.69
            if j==0:
                ax.text(-.63,y,labels[i],ha='right',va='center',size=9.5)
                if i in (0,6,12,15):
                    ax.text(-1.135,y,['70 dB','80 dB','峰值 6','峰值 9'][(0,6,12,15).index(i)],color=teal,weight='bold',va='center',size=10.3)
            ax.plot([a,b],[y+.115,y-.115],color='#94a4ac',lw=1.2)
            ax.scatter(a,y+.115,color=navy,edgecolor='white',linewidth=.65,s=31,zorder=3)
            ax.scatter(b,y-.115,color=teal,edgecolor='white',linewidth=.65,s=31,marker='D',zorder=4)
    for x,c,t in [(.044,navy,'●  根号罚 TRF'),(.19,teal,'◆  根号罚活动集'),(.392,red,'η ≤ 0   方向不利'),(.60,'#876820','0 < η < 0.5   端点过远'),(.825,teal,'η > 0.5   终点改善')]:
        fig.text(x,.061,t,color=c,size=10.4)
    fig.text(.044,.02,'使用投影参考和真锚奇异向量作离线诊断。每行是一个观测条件，同物体的噪声与峰值均为配对。图中直线连接两个结果，不是迭代轨迹。',size=9.3,color=muted)
    export(fig,'chords')
if __name__=='__main__':plot()
