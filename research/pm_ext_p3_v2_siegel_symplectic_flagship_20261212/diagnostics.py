"""Losses of resonance fits and separate cut and spectral outcomes."""
from figures import *
def diagnostic():
    fig=plt.figure(figsize=(10.6,6.3))
    gs=fig.add_gridspec(2,2,hspace=.59,wspace=.34)
    z=load(O/'edge/npl.npz')
    f=1000*(z['f']-3.653);s=z['s11'];fit=z['lm_80_0']
    ax=fig.add_subplot(gs[0,0])
    ax.plot(f,abs(fit),color=teal,lw=1.8,label='One-pole fit')
    ax.scatter(f[1::2],abs(s[1::2]),color=navy,s=6,label='Held S11')
    ax.set(xlabel='Offset from 3.653 GHz (MHz)',ylabel='Reflection magnitude')
    ax.text(.08,.13,r'$Q_L=708.52$',transform=ax.transAxes,fontweight='bold')
    ax.legend(loc='lower right');grid(ax)
    title(ax,'a','NPL reflection cavity, calibrated sweep')
    ax=fig.add_subplot(gs[0,1])
    t=read(E/'npl.csv');grid(ax)
    for k,(m,n,c) in enumerate([('free','Free',navy),('cayley','Cayley',red),('lm','Disk LM',purple),
                               ('rtr','Disk RTR',gold),('both','Chord',teal)]):
        a=subset(t,arm=m,cap=80)
        ax.plot(col(a,'deg')+(k-2)*3,col(a,'n'),color=c,marker='o',ms=4,ls='-',lw=1.1,label=n)
    ax.set(xticks=[0,90,180,270],xlabel='Reference rotation (deg)',ylabel='Trial count')
    ax.set_ylim(4,33);ax.legend(loc='upper center',ncols=3,columnspacing=.9,handlelength=1.3)
    title(ax,'b','Same held error at all orientations')
    ax=fig.add_subplot(gs[1,0])
    d=read(E/'equal_nodes.csv')
    for k,arm in enumerate(['orig','cayley','chord','project']):
        u=subset(d,n=9,arm=arm)
        for a,b in enumerate(['cut','spec']):
            v=int(col(u,b).sum())
            ax.barh(k+(a-.5)*.345,v,.31,color=[teal,navy][a],label=(['Cuts','Spectral'][a] if k==0 else None))
            ax.text(v+.8,k+(a-.5)*.345,str(v),va='center',fontsize=8)
    ax.set_yticks(range(4),['LOCO Cayley','Fixed Cayley','Disk','Projection'])
    ax.set_xlim(0,71);ax.set_xlabel('Issued decisions  /  64')
    ax.legend(ncols=2,bbox_to_anchor=(.5,-.23),loc='upper center');ax.invert_yaxis();grid(ax,'x')
    title(ax,'c','Fixed time, 9 diagonal + 15 rerouted')
    ax=fig.add_subplot(gs[1,1])
    v=subset(d,n=9,arm='chord')
    a=col(v,'true_lam');b=col(v,'lm')
    ax.scatter(a*1000,b*1000,c=np.where(b>0,teal,red),s=16,alpha=.8)
    ax.plot([0,104],[0,104],color=muted,ls='--',lw=.8)
    ax.axhline(0,color=muted,linewidth=.8);ax.axvline(0,color=muted,linewidth=.8)
    ax.set(xlabel=r'True minimum eigenvalue  ($10^{-3}$)',ylabel=r'Online lower bound  ($10^{-3}$)')
    mm=1.e3*max(a)*1.06
    ax.set(xlim=(-.06*mm,mm),ylim=(-.06*mm,mm))
    ax.annotate('B04, 80 dB\n2.985 GHz',xy=(1e3*a.min(),b[a.argmin()]*1.e3),
            xytext=(.35*mm,.14*mm),arrowprops=dict(arrowstyle='->',color=red,lw=.9),color=red,fontsize=8)
    title(ax,'d','The one rejected disk certificate')
    export(fig,'witness')
if __name__=='__main__':diagnostic()
