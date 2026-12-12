from graphics import *

def render():
    t=now()
    a=np.load(DATA/'mirror.npz')
    rows=read('mirror.csv')
    fig,axs=plt.subplots(2,2,figsize=(8.7,5.35),layout='constrained')
    ax=axs[0,0]
    n=6
    plus=a['baseline_6_xplus'].reshape(n,n,n)
    minus=a['baseline_6_xminus'].reshape(n,n,n)
    image=ax.imshow((plus-minus)[:,2,:].T,origin='lower',extent=(-.12,.12,-.12,.12),cmap='RdBu_r',
                    vmin=-1.5,vmax=1.5,interpolation='nearest')
    ax.axhline(0,color='#243c4d',ls='--',lw=.7)
    ax.set_xticks([-.1,0,.1]);ax.set_yticks([-.1,0,.1])
    ax.set(xlabel='x / λ₀',ylabel='z / λ₀')
    ax.set_title('(a)  Reflected marker',loc='left',fontweight='bold')
    for side,tone in [(1,'#7e0e23'),(-1,'#1a4684')]:
        ax.add_patch(mpl.patches.Circle((.017,side*.048),np.sqrt(.055**2-.003**2),edgecolor=tone,
                                     lw=.9,fill=False))
    fig.colorbar(image,ax=ax,aspect=29,pad=.015,fraction=.033,label='Contrast difference')
    ax=axs[0,1]
    group=[r for r in rows if r['n']=='5' and r['arm'] in ('baseline','fin')]
    X=np.arange(len(group))
    for i,(key,name) in enumerate([('rank','Full'),('even','Even'),('odd','Odd')]):
        bar=ax.bar(X+.25*(i-1),[int(r[key]) for r in group],width=.235,label=name,color=COL[i])
        ax.bar_label(bar,padding=1.5,fontsize=7.5)
    ax.set_xticks(X,['Base A','Base H','Fin A','Fin H']);ax.set_ylim(0,76)
    axis(ax,'(b)  Empty background','Geometry and port group','Detectable directions')
    ax.grid(False,axis='x');ax.legend(frameon=False,ncol=3,loc='upper left')
    ax=axs[1,0]
    for arm,label,tone in [('baseline','Base',0),('fin','Fin',1)]:
        for key,style in [('A','-'),('H','--')]:
            u=a[f'{arm}_5_{key}_sv'][2,:50]
            ax.semilogy(np.arange(1,len(u)+1),u,style,color=COL[tone],label=f'{label} {key}',lw=1.4)
    ax.set_ylim(1e-13,1e6)
    ax.set_yticks([1e-12,1e-9,1e-6,.001,1,1000,1000000])
    ax.axhline(1,ls=':',lw=1.,color='#325469')
    axis(ax,'(c)  Odd material subspace','Singular-value index','Whitened singular value')
    ax.legend(frameon=False,ncol=2,loc='lower left',columnspacing=.8,fontsize=7)
    ax=axs[1,1]
    arm=['baseline','original','fin'];x=np.arange(3)
    for j,(k,color) in enumerate([('A',COL[0]),('H',COL[1])]):
        for n,face,marker in [('5','white','o'),('6',color,'s')]:
            y=[float(next(v['noise_units'] for v in rows if v['arm']==nm and v['n']==n and v['part']==k)) for nm in arm]
            ax.semilogy(x+(j-.5)*.23+(-.04 if n=='5' else .04),y,marker,mfc=face,mec=color,
                        mew=1.15,ms=5,label=f'{k}, {n}³')
    ax.axhline(1,ls=':',lw=1.,color='#325469')
    ax.set_ylim(1e-10,1e2);ax.set_xlim(-.42,2.45)
    ax.set_xticks(x,['Baseline','Retuned','Fin'])
    ax.set_yticks([1e-10,1e-8,1e-6,1e-4,.01,1,100])
    axis(ax,'(d)  Full-wave mirror separation','Hardware and tuning','RMS difference / complex noise')
    ax.legend(frameon=False,loc='upper left',ncol=2)
    saveplot(fig,'mirror')
    save('mirror_plot_cost.json',cost(t))

if __name__=='__main__':render()
