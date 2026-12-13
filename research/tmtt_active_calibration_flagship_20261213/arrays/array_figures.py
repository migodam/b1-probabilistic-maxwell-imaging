"""Native two-column PDF/SVG panels. Set ARRAY_PREVIEW=1 for local proof images."""
from array_paths import *
os.environ.setdefault('MPLCONFIGDIR',str(RUN/'mpl'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter,FuncFormatter

NAVY='#142f45';BLUE='#16689a';TEAL='#008173';RED='#bc521e';VIOLET='#73437d';GRAY='#647786'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.2,'axes.titlesize':8.2,
 'axes.titleweight':'bold','axes.titlecolor':NAVY,'axes.labelcolor':NAVY,'axes.spines.right':False,
 'axes.spines.top':False,'axes.linewidth':.6,'axes.edgecolor':'#8795a2',
 'xtick.color':NAVY,'ytick.color':NAVY,'xtick.major.size':2.6,'ytick.major.size':2.6,
 'xtick.minor.size':1.4,'ytick.minor.size':1.4,'xtick.major.width':.55,'ytick.major.width':.55,
 'lines.linewidth':1.18,'lines.markersize':4.4,'pdf.fonttype':42,'legend.frameon':False,
 'legend.handlelength':1.75,'legend.handletextpad':.45,'legend.columnspacing':1.3,'text.color':NAVY})
def legend(name,color,marker='o',style='-',fill=True):
    return Line2D([],[],label=name,color=color,marker=marker,linestyle=style,lw=1.1,
                  markerfacecolor=color if fill else 'white',markeredgewidth=.85)
def plot(ax,x,y,c,m,solid=True):
    ax.plot(x,y,color=c,marker=m,ls='-' if solid else '--',mfc=c if solid else 'white',
            markeredgewidth=.85,markersize=4.15 if solid else 4.5,clip_on=False,zorder=4)
def axis(ax,title,xlab,ylab,ticks,limits,cut=None,log=True):
    ax.set_title(title,loc='left',pad=6)
    ax.set_xlabel(xlab,labelpad=3)
    ax.set_ylabel(ylab,labelpad=2)
    ax.grid(axis='y',color='#dbe2e8',linewidth=.43,zorder=0)
    ax.set_axisbelow(True)
    if log:ax.set_yscale('log')
    ax.set_yticks(ticks);ax.set_ylim(limits)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    if cut is not None:ax.axhline(cut,color=GRAY,linewidth=.78,ls=(0,(2,2)),zorder=1)
def emit(fig,name):
    for ext in ('pdf','svg'):
        fig.savefig(HERE/f'{name}.{ext}',facecolor='white',pad_inches=.045,bbox_inches='tight')
    if os.environ.get('ARRAY_PREVIEW'):
        fig.savefig(RUN/(name+'.png'),dpi=200,pad_inches=.045,bbox_inches='tight')
    plt.close(fig)
def number(a,key):return np.array([float(r[key]) for r in a])
def select(a,**kw):return [r for r in a if all(str(r[k])==str(v) for k,v in kw.items())]


def bandwidth():
    cells=select(read(HERE/'nominal.csv'),method='bm')
    raw=select(read(HERE/'results.csv'),condition='nominal',n=64,frequency_ghz=6,k=2)
    fig,axs=plt.subplots(2,2,figsize=(7.1,4.85))
    fig.subplots_adjust(left=.082,right=.985,top=.90,bottom=.098,hspace=.78,wspace=.28)
    legs=[legend('4 mm',TEAL,'o'),legend('8 mm',BLUE,'s'),legend('12 mm',RED,'^'),
          legend('5+1',NAVY,'o','--',False),legend('6+1',NAVY)]
    fig.legend(handles=legs,loc='upper center',ncols=5,bbox_to_anchor=(.52,1.004))
    for j,(ax,n) in enumerate(zip(axs[0],(16,64))):
        axis(ax,f'({"ab"[j]})  {n} ports, BM + GN','Frequency (GHz)','ΔY error (%)',
             [1,3,10,30,100,300,1000,3000],(.98,8400),10)
        ax.set_xticks([4,5,6]);ax.set_xlim(3.87,6.13)
        for mm,c,m in [(4,TEAL,'o'),(8,BLUE,'s'),(12,RED,'^')]:
            for k in (1,2):
                rec=sorted(select(cells,n=n,length_mm=mm,k=k),key=lambda r:r['frequency_ghz'])
                plot(ax,number(rec,'frequency_ghz')+.05*(k-1.5),number(rec,'u_pct_med'),c,m,k==2)
    for j,(ax,key,title,label) in enumerate(zip(axs[1],('u_pct','held_pct'),
                  ('(c)  64 ports, 6 GHz, 6+1','(d)  64 ports, 6 GHz, 6+1'),
                  ('ΔY error (%)','Held-wave error (%)'))):
        ticks=([3,10,30,100,300,1000,3000,10000,30000] if not j else [.3,.5,1,2,3,5,10])
        axis(ax,title,'Total bridge length (mm)',label,ticks,(2.5,38000) if not j else (.26,10),10 if not j else 1)
        ax.set_xticks([4,8,12]);ax.set_xlim(2.7,13.3)
        methods=[('native',VIOLET,'D'),('bm',TEAL,'o')]
        if not j:methods.append(('known',GRAY,'s'))
        for z,(method,c,mark) in enumerate(methods):
            pts=[];xx=[]
            for mm in (4,8,12):
                v=number(select(raw,length_mm=mm,method='bm' if method=='known' else method),
                         'known_frame_pct' if method=='known' else key)
                mid=mm+.57*(z-(len(methods)-1)/2)
                ax.scatter(mid+np.linspace(-.18,.18,len(v)),v,s=6,color=c,alpha=.38,lw=0)
                xx.append(mid);pts.append(np.median(v))
            ax.plot(xx,pts,color=c,marker=mark,lw=1.0,markeredgecolor='white',markeredgewidth=.45,zorder=3)
    fig.legend(handles=[legend('Algebraic',VIOLET,'D'),legend('BM + GN',TEAL),legend('Known chart',GRAY,'s'),
                 Line2D([],[],marker='o',ms=3,lw=0,color=GRAY,alpha=.6,label='Single circuit')],
               loc='center',ncols=4,bbox_to_anchor=(.52,.48))
    emit(fig,'bridge_bandwidth')


def drift():
    cells=select(read(HERE/'crosstalk.csv'),method='bm',k=2)
    alias=select(read(HERE/'aliases.csv'),condition='moved',k=2)
    fig,axes=plt.subplots(1,3,figsize=(7.12,2.31))
    fig.subplots_adjust(left=.07,right=.984,top=.785,bottom=.187,wspace=.42)
    for j,ax in enumerate(axes):
        ax.set_xscale('log');ax.set_xticks([.1,1,10,100],['0.1','1','10','100']);ax.set_xlim(.075,127)
        ax.xaxis.set_minor_formatter(NullFormatter())
    axis(axes[0],'(a)  Recovered change','Added coupling (fF)','ΔY error (%)',[3,10,30,100,300,1000],(2,2650),10)
    axis(axes[1],'(b)  Independent load','Added coupling (fF)','Held-wave error (%)',[.1,.3,1,3,10,30],(.105,39),1)
    axis(axes[2],'(c)  Alternate DUT','Added coupling (fF)',r'$\lambda_{\min}(\mathrm{Herm}\,Y_{\mathrm{alt}})$',[0,.2,.4,.6,.8],(-.05,.88),0,False)
    for n,c,m in [(16,BLUE,'s'),(64,RED,'o')]:
        for mode in ('shared','moved'):
            a=sorted([r for r in select(cells,n=n,condition=mode) if float(r['ff'])>0],key=lambda r:float(r['ff']))
            for j,key in enumerate(('u_pct_med','held_pct_med')):
                plot(axes[j],number(a,'ff'),number(a,key),c,m,mode=='moved')
        v=select(alias,n=n)
        xx=sorted(set(number(v,'ff')))
        vals=[np.median([float(r['passivity_min']) for r in v if float(r['ff'])==z]) for z in xx]
        # Signed display preserves the sign over the broad range of negative values.
        if n==16:
            axes[2].set_yscale('symlog',linthresh=.5,linscale=.68)
            axes[2].set_ylim(-50,1.15);axes[2].set_yticks([-30,-3,-.5,0,.5,1])
            axes[2].yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
            axes[2].yaxis.set_minor_formatter(NullFormatter())
            axes[2].axhspan(-50,0,facecolor='#f6ebe6',linewidth=0,zorder=-1)
        plot(axes[2],xx,vals,c,m)
    fig.legend(handles=[legend('16 ports',BLUE,'s'),legend('64 ports',RED,'o'),
               legend('Shared',NAVY,'o','--',False),legend('Target only',NAVY,'o'),
               Line2D([],[],color=GRAY,ls=(0,(2,2)),lw=.8,label='Diagnostic limit')],
               ncols=5,loc='upper center',bbox_to_anchor=(.52,1.04))
    emit(fig,'drift_aliases')


def fault():
    cells=select(read(HERE/'faults.csv'),method='bm',k=2)
    fig,axes=plt.subplots(1,3,figsize=(7.12,2.34))
    fig.subplots_adjust(left=.07,right=.984,top=.8,bottom=.19,wspace=.42)
    for j,ax in enumerate(axes):
        ax.set_xticks(range(5));ax.set_xlim(-.15,4.15)
        if j<2:
            n=(16,64)[j]
            axis(ax,f'({"ab"[j]})  {n} ports, 6+1','Failed branches','ΔY error (%)',
                 [2,5,10,20,50,100],(1.9,180),10)
            for condition,c,m in [('single',RED,'s'),('double',TEAL,'o')]:
                for report in ('known','stale'):
                    a=sorted(select(cells,n=n,condition=condition,report=report),key=lambda r:int(r['faults']))
                    plot(ax,number(a,'faults')+.055*(1 if condition=='double' else -1),number(a,'u_pct_med'),
                         c,m,report=='known')
        else:
            axis(ax,'(c)  64 ports, single','Failed branches','Held-wave error (%)',[.3,.5,1,1.5,2],(.30,2.25),1)
            a=sorted(select(cells,n=64,condition='single',report='known'),key=lambda r:int(r['faults']))
            for key,col,mark in [('held_pct_med',BLUE,'D'),('cross_pct_med',VIOLET,'^')]:
                plot(ax,number(a,'faults'),number(a,key),col,mark)
            ax.text(2.22,.54,'Original',ha='center',color=BLUE)
            ax.text(2.94,1.76,'Cross-cut',ha='center',color=VIOLET)
    fig.legend(handles=[legend('Single',RED,'s'),legend('Duplicated',TEAL),
               legend('Recharacterized',NAVY),legend('Stale',NAVY,'o','--',False),
               Line2D([],[],color=GRAY,ls=(0,(2,2)),lw=.8,label='Diagnostic limit')],
               ncols=5,loc='upper center',bbox_to_anchor=(.52,1.032))
    emit(fig,'branch_failures')

if __name__=='__main__':bandwidth();drift();fault()
