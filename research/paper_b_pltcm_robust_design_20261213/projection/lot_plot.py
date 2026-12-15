"""Gate diagnostics and matched supplementary slices."""
from plot import *
def extrafig():
    path=DATA/'lots'
    rows=list(csv.DictReader((path/'samples.csv').open()))
    stats=list(csv.DictReader((path/'summary.csv').open()))
    dec=list(csv.DictReader((path/'decisions.csv').open()))
    fig,axs=plt.subplots(1,3,figsize=(13.2,3.9))
    fig.subplots_adjust(wspace=.34,top=.76,bottom=.16,left=.056,right=.975)
    fig.text(.04,.91,'Can the unweighted training residual choose the estimator?',fontsize=15.8,weight='bold')
    fig.text(.04,.842,'S2 controls use eight paired objects. Each second acquisition uses a different random assembly. The right panel replays the earlier objects.',fontsize=9.1)
    a,b,c=axs
    for ax in axs:
        ax.grid(axis='y',alpha=.16)
        ax.set_axisbelow(True)
        ax.tick_params(length=2)
    labels=[f'{j+1:02d}' for j in range(8)]
    x=np.arange(8)
    def read(env,m,key):
        return get(rows,'S2',env,m,key)
    lo,hi=[read(e,'E','training') for e in ('ref8','lot8')]
    a.vlines(x,lo,hi,color='#bdbebd',lw=1)
    a.set_yscale('log')
    for y,col,label in ((lo,'#127d83','Nominal'),(hi,'#b45335','Perturbed')):
        a.plot(x,y,'o',c=col,ms=5,label=label)
    a.axhline(1.25,c='#152b42',lw=1,ls='--')
    a.text(7.4,1.27,'1.25',ha='right',va='bottom',fontsize=8)
    a.set_xticks(x,labels)
    a.set_xlim(-.5,7.5)
    ymax=max(max(hi),max(lo))*1.5
    ticks=[t for t in [1,2,3,5,10,20] if t<ymax]
    a.set_yticks(ticks,[str(t) for t in ticks]);a.minorticks_off()
    a.set_ylim(.72,ymax)
    a.set_title('A   |   Frozen trigger',loc='left',weight='bold',fontsize=10)
    a.set_xlabel('Object')
    a.set_ylabel('Unweighted RMS [σ]')
    a.legend(loc='upper left',ncol=2,fontsize=8)
    u,v=[read('lot8',m,'rel') for m in ('E','S')]
    g=read('lot8','G','rel')
    b.vlines(x,u,v,color='#bdbebd',lw=1)
    for y,col,label in ((u,colors['E'],'E'),(v,colors['S'],'S')):
        b.plot(x,y,'o',color=col,ms=5,label=label)
    b.scatter(x,g,s=70,facecolors='none',edgecolors='#c3683d',linewidths=1.15,label='Chosen')
    b.axhline(.45,c='#152b42',lw=1,ls='--')
    b.set_title('B   |   New assemblies',loc='left',weight='bold',fontsize=10)
    b.set_xticks(x,labels);b.set_ylim(0,1.24*max(max(u),max(v)))
    b.set_xlabel('Object and assembly')
    b.set_ylabel('Relative L2 error')
    b.legend(loc='upper left',ncol=3,fontsize=8)
    cond=[('S1','tol50'),('S2','tol50'),('S1','fine'),('S2','fine')]
    for offset,m,label in ((-.16,'E','Empty only'),(.16,'S','Soft weighting')):
        y=[get(stats,arm,e,m,'rel')[0] for arm,e in cond]
        c.bar(np.arange(4)+offset,y,.30,color=colors[m],label=label)
    c.set_xticks(np.arange(4),['S1\nHalf','S2\nHalf','S1\nFine','S2\nFine'])
    c.set_ylabel('Median relative L2 error')
    c.set_ylim(0,c.get_ylim()[1]*1.17)
    c.set_title('C   |   Half tolerance and fine mesh',loc='left',weight='bold',fontsize=10)
    c.legend(loc='upper left',ncol=2,fontsize=8)
    fig.savefig(path/'gate.svg')
    fig.savefig(SCR/'gate-preview.png',dpi=110)
    plt.close(fig)
if __name__=='__main__':
    extrafig()
    atlas('confirm')
    atlas('boundary')
