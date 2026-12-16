"""Render B1 directly from released CSV and NPZ data, with discrete threshold axes."""
from b_inputs import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
INK='#142f43'
TEAL='#007d73'
RED='#b14026'
NAVY='#30558e'
LITE='#e9f3f3'
SUB='#435d71'
def style():
    plt.rcParams.update({'font.size':9,'axes.titlesize':10.5,'axes.labelsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c7d1d9',
        'text.color':INK,'axes.labelcolor':INK,'xtick.color':SUB,'ytick.color':SUB,
        'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42,
        'svg.hashsalt':'abc-B-20261216','axes.titleweight':'bold',
        'ytick.major.size':0,'xtick.major.size':0,'xtick.labelsize':8.5,'ytick.labelsize':8.5})
def save(fig,name):
    for typ in ['svg','pdf']:
        meta={'Date':None} if typ=='svg' else {'CreationDate':None,'ModDate':None}
        fig.savefig(FIG/f'B_{name}.{typ}',metadata=meta)
    if '--preview' in sys.argv:fig.savefig(OUT/f'preview_{name}.png',dpi=130)
    plt.close(fig)

def gap():
    rows=csvrows(DATA/'B_threshold.csv')
    fig=plt.figure(figsize=(10.1,5.55))
    grid=fig.add_gridspec(2,2,height_ratios=[2.5,1.18],left=.118,right=.975,bottom=.176,top=.815,
                          hspace=.24,wspace=.15)
    fig.text(.032,.949,'Local rank after eliminating one shared assembly error vector',fontsize=13,weight='bold')
    labels=[('S2_rank','S2 achieved',INK,'-','o'),('S1_known_floor','S1 bound, known assembly',RED,'--','s'),
            ('S1_removed_floor','S1 bound, eliminated',NAVY,'--','^')]
    handles=[Line2D([0],[0],color=c,label=txt,marker=m,ls=ls,lw=1.8,ms=4.5) for _,txt,c,ls,m in labels]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.025,.928),ncol=3,frameon=False,fontsize=9.5,columnspacing=2.)
    ticks=['0.5','0.75','0.9','1','1.1','1.25','1.5','2']
    for j,(solver,group,title) in enumerate([('RWG','original','a   RWG  ·  original dwell table'),
                                             ('P7','shared','b   P7  ·  calibrated dwell, shared codes')]):
        rr=sorted([r for r in rows if r['solver']==solver and r['family']==group],key=lambda r:float(r['tau']))
        assert [float(r['tau']) for r in rr]==list(TAUS)
        ax=fig.add_subplot(grid[0,j]);xx=np.arange(len(rr))
        ax.axvspan(2.52,3.48,color='#ecf3f6',zorder=-1)
        ax.set_title(title,loc='left',pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dfe6e8',linewidth=.62)
        for key,txt,c,ls,m in labels:
            y=[int(r[key]) for r in rr]
            ax.plot(xx,y,color=c,drawstyle='steps-mid',marker=m,lw=1.8,ms=4.4,ls=ls,
                    mfc=c if ls=='-' else 'white',mew=1.35,zorder=3 if ls=='-' else 2)
            ax.text(3.12 if key!='S1_removed_floor' else 2.68,
                    y[3]+(1.65 if key!='S1_removed_floor' else -2.8),str(y[3]),color=c,fontsize=8.7,weight='bold')
        ax.set(xlim=(-.5,7.5),ylim=(38,80),xticks=[],yticks=range(40,81,10))
        if not j:ax.set_ylabel('Material directions')
        tb=fig.add_subplot(grid[1,j])
        tb.set(xlim=(-.5,7.5),ylim=(3.5,-.5),xticks=xx,xticklabels=ticks)
        names=['Known   fixed','Known   all','Elim.      fixed','Elim.      all']
        tb.set_yticks(range(4),labels=names if not j else ['']*4)
        for spine in tb.spines.values():spine.set_visible(False)
        for i,key in enumerate(['gap_known_fixed','gap_known','gap_removed_fixed','gap_removed']):
            for h,r in enumerate(rr):
                val=int(r[key])
                pct=min(max(val,0)/22,.75)
                color=(1.-pct)*np.array(to_rgb('#f4f9fa'))+pct*np.array(to_rgb('#3e968c'))
                if val<=0:color='#fce0d9'
                tb.add_patch(Rectangle((h-.485,i-.468),.97,.935,facecolor=color,edgecolor='none'))
                tb.text(h,i,format(val,'+d') if val else '0',ha='center',va='center',fontsize=8.7,
                        weight='bold' if val<=0 or i%2 else 'normal',color=RED if val<=0 else INK)
        tb.set_xlabel(r'Detection threshold $\tau$  (noise units)',labelpad=5)
    fig.text(.032,.060,'Each cell is S2 count minus the S1 integer bound.  Fixed uses the saved 1σ projectors.  All uses every archived cut.',fontsize=8.65)
    fig.text(.032,.025,'Eight discrete thresholds on one calibration sphere.  The steps connect samples only.  A nonpositive gap is inconclusive.',fontsize=8.65,color=SUB)
    save(fig,'gap')
def directions():
    a=csvrows(DATA/'B_subspace.csv')
    use=[next(r for r in a if r['family']==g and r['extension']=='0' and int(r['k'])>40)
         for g in ('original','plan','shared','limit4','history')]
    names=['Original','Pool','Shared','Limit 4','History']
    fig,axes=plt.subplots(1,2,figsize=(10.1,4.5),gridspec_kw=dict(width_ratios=[1.,1.15]))
    fig.subplots_adjust(left=.178,right=.964,bottom=.23,top=.759,wspace=.23)
    ax,bx=axes
    fig.text(.032,.93,'The weakest transferred direction depends on the schedule',fontsize=13,weight='bold')
    fig.text(.032,.874,'S2 after shared-error removal    /    k is the smaller 1σ rank    /    One sphere',color=SUB,fontsize=9.6)
    ax.set_title('a   Principal angles',loc='left',pad=11)
    bx.set_title('b   Minimum restricted response',loc='left',pad=11)
    ax.set(xlim=(0,86),xticks=np.arange(0,81,20),xlabel='Angle  (degrees)')
    bx.set(xlim=(.86,1.395),xticks=[.9,1,1.1,1.2,1.3],xlabel='Whitened singular value')
    ax.set_yticks(range(5),labels=[f"{name}    k = {r['k']}" for name,r in zip(names,use)])
    bx.set_yticks([])
    for panel in axes:
        panel.set_ylim(4.48,-.54)
        panel.axhspan(-.54,1.48,color='#f1f6f8',zorder=-2)
        panel.axhline(3.5,color='#d9e4e8',lw=.9)
        panel.set_axisbelow(True)
        panel.grid(axis='x',lw=.55,color='#d9e4e8')
        panel.spines['left'].set_visible(False)
    bx.axvline(1,color=SUB,ls='--',lw=1)
    for i,r in enumerate(use):
        m=float(r['median_deg']);h=float(r['max_deg'])
        ax.plot([m,h],[i,i],color='#9ab0b9',lw=1.7)
        ax.scatter(m,i,color=TEAL,s=33,zorder=3)
        ax.scatter(h,i,color=INK,s=24,marker='D',zorder=3)
        ax.text(h+2.3,i,f'{h:.1f}',va='center',fontsize=8.5,weight='bold')
        for key,off,c,mkr in [('RWG_to_P7',-.142,RED,'o'),('P7_to_RWG',.142,NAVY,'s')]:
            sig=float(r[key+'_sigma_min'])
            num=int(r[key+'_rank'])
            bx.scatter(sig,i+off,c=c,marker=mkr,s=28,zorder=3)
            bx.text(max(sig+.012,1.010) if i!=4 or off>0 else .911,i+off,f'{sig:.3f} ({num})',
                    va='center',fontsize=8.2,color=c)
    def marker(c,m,t):return Line2D([0],[0],color=c,ls='none',marker=m,label=t,ms=5)
    for panel,items in [(ax,[(TEAL,'o','Median'),(INK,'D','Maximum')]),(bx,[(RED,'o','RWG → P7'),(NAVY,'s','P7 → RWG')])]:
        panel.legend(handles=[marker(*z) for z in items],frameon=False,ncol=2,loc='upper center',
                     bbox_to_anchor=(.50,-.19),fontsize=8.6,handletextpad=.3,columnspacing=1.5)
    fig.text(.032,.031,'Shaded rows fix codes and dwell.  Shared and Limit 4 fix only codes.  Parentheses give the number of transferred modes at or above 1σ.',fontsize=8.35,color=SUB)
    save(fig,'subspace')
def main():
    style();gap();directions()
if __name__=='__main__':main()
