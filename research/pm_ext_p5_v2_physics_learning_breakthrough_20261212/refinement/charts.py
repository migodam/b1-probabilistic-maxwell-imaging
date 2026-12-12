"""Scientific figures, only after closing both panels. No learned rendering or filtering."""
from grade import verify,Z
from prefix import *
from panels import *
from readers import view_center
import argparse
F=here/'figures'
F.mkdir(exist_ok=True)
COLOR={'A':'#007a6c','L':'#85539b','P':'#c1732e','C':'#3a6290','PM':'#82919c','V2':'#886a4a'}
TITLE=dict(**LABEL,conf00='Curved high-contrast inclusion',conf01='Twisted four-lobe shell',
    conf02='Helical tube',conf03='Heterogeneous split ring',conf04='Graded bend',conf05='Perforated sheet')
def dump(fig,key):
    fig.savefig(F/(key+'.png'),dpi=183,facecolor='white')
    fig.savefig(F/(key+'.pdf'),dpi=210,facecolor='white')
    plt.close(fig)
def raw(k,n,s,g):
    if k=='PM':
        with np.load(SRC/'predictions'/f'{n}_{s}_pm_one_stage.npz') as f:return f['x'][1]
    with np.load(K/'results'/g/f'{n}_{s}_{k}.npz') as f:return f['n5_material']
def picture(n,s,rows):
    g='new' if n.startswith('conf') else 'old'
    with np.load((J/'confirmation' if g=='new' else SRC)/'vault'/f'{n}.npz') as truth:x=truth['x_fine']
    pt=view_center(n,x)
    core=n in ('eccentric_core_shell','conf00')
    hollow=n in ('hollow_cube','conf01')
    views=[('Truth','Reference',x,None)]
    for key,title in [('PM','PM full') if g=='old' else ('C','C   physical'),('P','P   slope'),('L','L   linear'),('A','A   learned')]:
        views.append((key,title,raw(key,n,s,g),rows[n,s,key]))
    fig,axes=plt.subplots(4,5,figsize=(13.2,11.9))
    fig.subplots_adjust(left=.075,bottom=.14,right=.968,top=.806,hspace=.034,wspace=.043)
    sub='Common section planes and contrast range. '
    sub+=('Cutaway at χ = 0.30 with the core at χ = 2.95.' if core else
          'The same octant is removed from each isosurface at χ = 0.30.' if hollow else
          'The surface at χ = 0.30 includes every island.')
    header(fig,'FINE STRUCTURE',TITLE[n],sub,('Independent   /   ' if g=='new' else 'Replay   /   ')+str(s)+' dB')
    for j,(a,title,arr,r) in enumerate(views):
        axes[0,j].set_title(title,color=COLOR.get(a,INK),pad=11,weight='bold',fontsize=12)
        for i,axdir in enumerate((2,1,0)):
            ax=axes[i,j]
            v=np.take(arr,int(pt[axdir]*len(arr)//24),axis=axdir).T
            ax.imshow(v,cmap=CM,vmin=0.,vmax=5.5,origin='lower',interpolation='nearest')
            if j==0:ax.set_ylabel(('XY','XZ','YZ')[i]+'\n'+'zyx'[i]+f' = {pt[axdir]}',fontsize=9,color=GRAY,rotation=0,ha='right',va='center',labelpad=8)
            ax.set(xticks=[],yticks=[])
        mesh(axes[3,j],arr,core,core or hollow)
        if j==0:axes[3,j].set_ylabel('3D',fontsize=10,rotation=0,labelpad=17,color=GRAY)
        mid=axes[3,j].get_position().x0+axes[3,j].get_position().width/2
        def labelat(y,text,color=GRAY):
            fig.text(mid,y,text,fontsize=9.2,color=color,ha='center')
        if r is not None:
            def t(k):return float(r[k])
            labelat(.118,'L2   %.3f     IoU   %.3f'%(t('rel_l2'),t('native_iou')),INK)
            labelat(.098,'H1   %.1fσ     H2   %.1fσ'%(t('h1_sigma'),t('h2_sigma')),GOLD if int(r['waves'])==0 else TEAL)
            if core:labelat(.078,'Core   %.2f     IoU   %.2f'%(t('core_mean'),t('core_iou')))
            elif hollow:labelat(.078,'Void filled   %.1f%%'%(t('void_fill')*100))
            else:labelat(.078,'Volume ratio   %.2f'%t('native_volume'))
        else:
            labelat(.104,'24³  /  fine reference')
            if core:labelat(.083,'Mean in core   %.2f'%x[x>3.9].mean())
    fig.colorbar(ScalarMappable(Normalize(0,5.5),CM),cax=fig.add_axes([.081,.04,.412,.012]),orientation='horizontal')
    fig.text(.525,.041,'χ = εᵣ − 1       /       L2 on block means, IoU of the material shown',fontsize=9.5,color=GRAY)
    dump(fig,n+'_'+str(s))
def polish(ax):
    for k in ['top','right','left']:ax.spines[k].set_visible(False)
    ax.spines['bottom'].set_color('#a0b0bc')
    ax.tick_params(colors=GRAY,length=0,labelsize=9,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe8ed',lw=.7)
def pairplot(rows):
    fig,axs=plt.subplots(2,3,figsize=(13.3,8.8))
    fig.subplots_adjust(left=.072,right=.975,top=.767,bottom=.119,wspace=.23,hspace=.38)
    header(fig,'PAIRED EFFECTS','Do better images predict the held waves?',
           'One line per material. The dark line is the six-material median. Horizontal guides mark the two blind-wave limits.',
           '80 dB   /   five fine trials')
    for i,g in enumerate(['old','new']):
        names=list(TARGETS) if g=='old' else [f'conf{k:02}' for k in range(6)]
        for j,(k,t,lim) in enumerate([('native_l2','Fine relative error',0),('h1_sigma','Hidden receivers   /   σ',9),('h2_sigma','4.60 GHz   /   σ',12)]):
            ax=axs[i,j];polish(ax)
            arms=['C','P','L','A']
            a=np.array([[float(rows[n,80,key][k]) for key in arms] for n in names])
            y=np.arange(len(arms))
            for h in a:ax.plot(y,h,'o-',lw=1.15,ms=3,color='#8fa9bd',alpha=.72)
            line=np.median(a,0)
            ax.plot(y,line,'o-',lw=2.5,color=TEAL,ms=6)
            for x,v in enumerate(line):
                ax.annotate(f'{v:.3f}' if j==0 else f'{v:.1f}',(x,v),xytext=(0,9),textcoords='offset points',color=TEAL,ha='center',fontsize=9.4,weight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.90,pad=1.2))
            if j:
                ax.set_yscale('log')
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ax.axhline(lim,color=GOLD,ls='--',lw=1)
                ax.set_ylim(min(a.min(),lim)*.73,max(a.max(),lim)*1.44)
            else:ax.set_ylim(0,a.max()*1.22)
            ax.set_xlim(-.35,3.35);ax.set_xticks(y,arms)
            for tick,arm in zip(ax.get_xticklabels(),arms):tick.set_color(COLOR[arm]);tick.set_weight('bold')
            ax.set_title(t,loc='left',fontsize=11,color=INK,pad=9)
            if j==0:ax.set_ylabel(['Replay','Confirmation'][i],fontsize=10,color=INK,weight='bold')
    fig.text(.072,.042,'C  physics only          P  original slope          L  no learned residual          A  full model         /         Wave axes use logarithmic scales.',fontsize=10,color=GRAY)
    dump(fig,'pairs')
def signal():
    rows=[r for r in getcsv(Z/'front.csv') if r['stage']=='n5']
    names=['four_cubes','eccentric_core_shell','hollow_cube','two_cubes','crossed_bars','graded_shell']
    fig,axs=plt.subplots(1,2,figsize=(12.9,6.3))
    fig.subplots_adjust(left=.087,right=.968,top=.762,bottom=.222,wspace=.26)
    header(fig,'FRONT END','Where does the cable error disappear?',
        'Each point comes from an independent inversion. Exact bitwise ties are counted below the plot.',
        '12 conditions   /   5 + 1 calibration')
    for j,s in enumerate(['70','80']):
        ax=axs[j];polish(ax)
        q={(r['target'],r['arm']):r for r in rows if r['snr']==s}
        x=np.arange(6)
        for a,k,lab,color,m in [('RAW','raw_rel','Raw input','#b35a26','o'),('CAL','cal_rel','Corrected input',TEAL,'D'),('CAL','margin','Rounding margin','#8d64a8','v')]:
            v=[float(q[n,a][k]) for n in names]
            if k=='cal_rel':v=[float(q[n,a]['max_abs']) for n in names];lab='Peak corrected error'
            ax.semilogy(x,v,marker=m,color=color,lw=1.7,label=lab,ms=5)
        hits=sum(int(q[n,'CAL']['all_bits']) for n in names)
        ax.set(xticks=x,xticklabels=['Four','Core','Hollow','Two','Bars','Shell'],ylim=(1e-17,8.))
        ax.set_title(f'{s} dB     /     {hits} of 6 bit-identical',loc='left',color=INK,weight='bold',fontsize=11,pad=13)
    axs[0].set_ylabel('Wave error or rounding distance',fontsize=9.6,color=GRAY)
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,frameon=False,loc='lower left',bbox_to_anchor=(.075,.065),fontsize=10)
    fig.text(.088,.041,'Raw input uses relative L2. The two lower traces report absolute error and distance in normalized port-wave units.',fontsize=9.3,color=GRAY)
    dump(fig,'front')
def main():
    verify()
    start,c=clock(),cpu()
    rows=getcsv(Z/'scores.csv')
    index={(r['target'],int(r['snr']),r['arm']):r for r in rows if r['stage']=='n5'}
    for r in getcsv(E/'scores.csv'):
        if (r['arm'],r['stage'])==('PM','full'):index[r['target'],int(r['snr']),'PM']=r
    pairplot(index);signal()
    for n in ['eccentric_core_shell','hollow_cube','conf00','conf01','conf05']:
        for s in ([70,80] if not n.startswith('conf') else [80]):
            paced(start,c,.27)
            picture(n,s,index)
            print(n,s,flush=True)
if __name__=='__main__':main()
