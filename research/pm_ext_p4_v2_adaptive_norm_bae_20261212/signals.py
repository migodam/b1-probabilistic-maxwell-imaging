"""Receiver operating points and a new amplitude sweep under the frozen detector."""
from plots import *
def roc(score,label):
    a=np.argsort(-score,kind='stable');z=label[a];s=score[a]
    last=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    y=np.r_[0.,z.cumsum()[last]/z.sum()]
    x=np.r_[0.,(1-z).cumsum()[last]/(len(z)-z.sum())]
    return x,y
def plot():
    positions=read(HERE/'codes/positions.csv')
    p=[r for r in positions if int(r['i'])<30]
    s=np.array([float(r['score']) for r in p]);t=np.array([int(r['fault']) for r in p])
    x,y=roc(s,t)
    assert len(t)==720 and sum(t)==60
    v=read(RESULTS/'limits_summary.csv')
    fig,grid=plt.subplots(1,3,figsize=(13.45,5.15))
    fig.subplots_adjust(left=.061,right=.977,top=.72,bottom=.23,wspace=.29)
    fig.text(.035,.914,'Detecting bad measurements before imaging',weight='bold',size=18)
    fig.text(.035,.846,'Frozen decisions on the training channels    /    Counts are paired within 6 volumes and 12 loads',size=11,color=GREY)
    ax=grid[0];title(ax,'a    Wrong switch state','both')
    ax.plot(x,y,lw=2,c=BLUE);ax.plot(0,53/60,'o',c=RED,ms=7,zorder=5)
    ax.annotate('53 / 60 detected',(0,53/60),xytext=(.034,.67),textcoords='data',fontsize=10,color=RED,
                arrowprops={'arrowstyle':'-','color':RED,'lw':.9})
    ax.text(.05,.10,'0 false alarms in 660',transform=ax.transAxes,size=9.4,color=GREY)
    ax.set(xlim=(-.005,.205),ylim=(-.04,1.06),ylabel='True-positive rate',xlabel='False-positive rate')
    ax.set_xticks([0,.05,.10,.15,.20])
    ax=grid[1];title(ax,'b    Phase or offset','both')
    d=read(HERE/'freq/results/detection.csv')
    for j,kind in enumerate(['clean','phase','shift','mixed']):
        a=np.sort([float(r['fault_score']) for r in d if r['truth']==kind])
        color=(INK,RED,BLUE,TEAL)[j]
        ax.scatter(j+np.linspace(-.24,.24,len(a)),a,alpha=.82,c=color,lw=0,s=14)
    ax.set_yscale('log');ax.set_ylabel('Evidence / detection threshold')
    ax.set_xticks(range(4),['Clean','Jump','Shift','Both'])
    ax.axhline(1,ls='--',c=GREY,lw=1.2)
    ax=grid[2];title(ax,'c    Smaller phase jumps','both')
    x=np.array([float(r['angle']) for r in v[1:]])
    ax.plot(x,[int(r['detected'])/48 for r in v[1:]],'-o',ms=5,c=BLUE,label='Individual scans')
    ax.plot(x,[int(r['all_four'])/12 for r in v[1:]],'--s',ms=5,c=TEAL,label='All four per load')
    ax.set(xscale='log',ylim=(-.05,1.06),xlabel='One-bin jump (degrees)',ylabel='Fraction detected')
    ax.set_xticks([.01,.1,1,10],['0.01','0.1','1','10'])
    ax.legend(frameon=False,loc='lower right',fontsize=9)
    fig.text(.5,.048,'Panel a enlarges the low false-alarm region. Panel b uses the original stress conditions. Panel c is a post-study sensitivity check.',
             color=GREY,size=9.8,ha='center')
    save(fig,'identification')
    print('code AUC, pooled positions',np.trapezoid(y=np.r_[0.,roc(s,t)[1][1:]],x=roc(s,t)[0]))
if __name__=='__main__':plot()
