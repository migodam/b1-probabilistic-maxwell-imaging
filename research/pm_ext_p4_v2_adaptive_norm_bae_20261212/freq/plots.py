"""All linework and symbols are SVG paths, including heat-map tiles."""
from settings import WORK, RESULTS, np, csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch
import sys
from settings import HERE
sys.path.insert(0,str(HERE))
from score import FAULTS
from pathlib import Path
OUT=RESULTS.parent
INK='#122c3c';SEA='#007f77';BLUE='#2865a1';RED='#bc414e';GRAY='#526876';PALE='#deeaee';AMBER='#c96b19'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
    'axes.titlesize':12,'axes.titleweight':'bold','text.color':INK,'axes.labelcolor':GRAY,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':PALE,'xtick.color':GRAY,
    'ytick.color':GRAY,'svg.fonttype':'path','svg.hashsalt':'p4v2-frequency-1212'})
METHODS=['thermal','GLS','Huber','Student','tCurve','fixedVF','alignGLS','alignCurve','adaptive']
LEGEND=['Thermal L2','Local GLS','Huber','Student t','t curvature','VF control','Corrected GLS','Corrected curvature','Adaptive VF']
LABELS=['Clean','1','2','3','4','Shift','Both']
DUTS=['2p 1','2p 2','2p 3','2p notch','2p band','2p unequal','4p 1','4p 2','4p 3','4p notch','4p band','4p unequal']
def read(name):
    with (RESULTS/name).open() as fp:return list(csv.DictReader(fp))
def save(fig,name):
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight',pad_inches=.16,metadata={'Date':None})
    fig.savefig(WORK/(name+'.png'),bbox_inches='tight',pad_inches=.16,dpi=135)
    plt.close(fig)
def number(x):
    if x<.1:return f'{x:.3f}'
    if x<10:return f'{x:.2f}'
    if x<100:return f'{x:.1f}'
    if x<10000:return f'{x:.0f}'
    return f'{x/1000:.1f}k'
def cell(ax,z,cmap,norm,labels,xlabels,fontsize=9,integer=False):
    cols=np.arange(z.shape[1]);rows=np.arange(z.shape[0])
    ax.pcolormesh(np.arange(len(cols)+1)-.5,np.arange(len(rows)+1)-.5,z,cmap=cmap,norm=norm,
                  edgecolors='white',linewidth=.65,rasterized=False)
    ax.set(xticks=cols,xticklabels=xlabels,yticks=rows,yticklabels=labels,ylim=(len(rows)-.5,-.5))
    ax.tick_params(length=0,pad=7)
    ax.spines[['left','bottom']].set_visible(False)
    for i,j in np.ndindex(z.shape):
        val=z[i,j]
        col='white' if np.dot([.21,.72,.07],cmap(norm(val))[:3])<.52 else INK
        ax.text(j,i,str(int(val)) if integer else number(val),ha='center',va='center',
                fontsize=fontsize,weight='bold' if i==len(rows)-1 or (integer and i==j) else 'regular',color=col)
def comparison():
    d={(r['condition'],r['method']):r for r in read('summary.csv')}
    fig,axs=plt.subplots(1,2,figsize=(13.6,5.7),sharey=True)
    fig.subplots_adjust(wspace=.10,top=.86,bottom=.20)
    cmap=LinearSegmentedColormap.from_list('cal-error',['#12666c','#93d2c9','#eff6ef','#ffe4aa','#ee9061','#bc414e','#77183e'])
    for ax,key,cap,lower,upper in [(axs[0],'q_peak_median','(a)  Bare admittance (%)',.18,500),
                                   (axs[1],'x_peak_median','(b)  Unused external loads (%)',.06,20)]:
        z=np.asarray([[float(d[s,m][key]) for s in ['gauss0',*FAULTS]] for m in METHODS])
        cell(ax,z,cmap,LogNorm(lower,upper,clip=True),LEGEND,LABELS)
        ax.set_title(cap,loc='left',pad=15)
        ax.axhline(5.5,lw=2.2,color=INK)
        ax.axhline(7.5,lw=1.3,color=INK)
        ax.text(2.5,9.76,'Number of phase jumps',ha='center',fontsize=9.2,color=GRAY)
        ax.plot([1,4],[9.24,9.24],color=GRAY,clip_on=False,lw=.9)
    save(fig,'comparison')
def mechanism():
    data=read('confusion.csv')
    curves=read('roc.csv')
    metrics=read('roc_summary.csv')
    classes=['clean','phase','shift','mixed','other']
    z=np.array([[int(r[c]) for c in classes] for r in data])
    fig,(a,b,c)=plt.subplots(1,3,figsize=(14,4.6),gridspec_kw={'width_ratios':[1.18,1,1.05]})
    fig.subplots_adjust(wspace=.36,top=.83,bottom=.24)
    cell(a,z,LinearSegmentedColormap.from_list('counts',['#f2f7fa','#75c1c4','#056469']),
         mpl.colors.Normalize(0,z.max()),['Clean','Jump','Shift','Both'],['Clean','Jump','Shift','Both','Other'],11,True)
    a.set_title('(a)  Sweeps by mechanism',loc='left',pad=15)
    a.set_xlabel('Inferred class',labelpad=9);a.set_ylabel('Injected class',labelpad=7)
    for row,label,color,style,w in zip(metrics,['Any fault','Shift','Jump','Jump bin'],[BLUE,SEA,AMBER,RED],['-','--','-.',':'],[4.5,3.5,2.7,2]):
        d=[r for r in curves if r['task']==row['task']]
        b.plot([float(r['fpr']) for r in d],[float(r['tpr']) for r in d],color=color,ls=style,lw=w,
               label=f"{label}  {float(row['auc']):.4f}")
    b.plot([0,1],[0,1],lw=1,color=GRAY,alpha=.6,ls='--')
    b.set(xlim=(-.025,1.03),ylim=(-.03,1.04),xlabel='False positive rate',ylabel='True positive rate')
    b.set_title('(b)  ROC and area',loc='left',pad=15)
    b.legend(fontsize=8.7,loc='lower right',frameon=False)
    b.grid(color=PALE,zorder=0)
    r=read('phase.csv')
    for j,sign in enumerate([-1,1]):
        g=[row for row in r if float(row['target'])*sign>0]
        x=np.array([float(row['ghz']) for row in g]);y=np.array([float(row['pred_deg'])-float(row['target']) for row in g])
        c.scatter(x,y,label='−15°' if sign<0 else '+15°',marker=['o','^'][j],color=[BLUE,AMBER][j],s=23,
                  lw=.45,edgecolors='white',alpha=.75,zorder=4)
    c.axhline(0,color=GRAY,lw=.8)
    c.grid(axis='y',color=PALE)
    c.set_title('(c)  Phase error at jumps',loc='left',pad=15)
    c.set(xlabel='C reading index in GHz',ylabel='Estimate minus injection (°)',xlim=(.45,4.05))
    c.legend(loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,ncol=2,fontsize=9)
    save(fig,'detection')
def paired():
    rows=read('paired.csv')
    d={(int(r['object']),r['condition'],r['method']):r for r in rows}
    rr={(int(r['object']),r['baseline']):r for r in read('thermal.csv')}
    fig,(a,b,c)=plt.subplots(1,3,figsize=(13.4,6.05),sharey=True)
    fig.subplots_adjust(top=.85,bottom=.21,wspace=.16)
    y=np.arange(12)
    for ax,k,name in [(a,'q_peak','(a)  Worst admittance error'),(b,'x_peak','(b)  Worst X error')]:
        for j,(m,label,col,marker) in enumerate([('GLS','Local GLS',RED,'s'),('adaptive','Adaptive VF',SEA,'o')]):
            vals=np.array([[float(d[i,cond,m][k]) for cond in FAULTS] for i in y])
            yy=y+(.12 if j==0 else -.12)
            ax.hlines(yy,vals.min(axis=1),vals.max(axis=1),lw=1.25,color=col,alpha=.8)
            ax.scatter(np.median(vals,axis=1),yy,color=col,s=27,label=label,marker=marker,zorder=5,edgecolors='white',lw=.4)
        ax.set_xscale('log');ax.set_xlabel('Error (%)')
        ax.set_title(name,loc='left',pad=13)
    a.set_yticks(y,DUTS)
    a.set_ylim(11.55,-.55)
    a.axvline(5,color=GRAY,lw=1,ls='--')
    for col,key,marker,offset,label in [(BLUE,'q_efficiency','D',-.12,'Admittance'),(AMBER,'x_efficiency','^',.12,'X waves')]:
        values=[float(rr[i,'GLS'][key]) for i in y]
        c.scatter(values,y+offset,color=col,s=32,label=label,edgecolors='white',marker=marker,zorder=4,lw=.45)
    c.set_xscale('log');c.axvline(.97,color=GRAY,lw=1,ls='--')
    c.set_title('(c)  Thermal efficiency',loc='left',pad=13)
    c.set_xlabel('GLS risk / adaptive risk')
    for ax in [a,b,c]:
        for j in range(0,12,2):ax.axhspan(j-.5,j+.5,color='#f3f7f9',zorder=-10)
        ax.grid(axis='x',color=PALE)
        ax.axhline(5.5,color=GRAY,lw=1)
        ax.tick_params(axis='y',length=0,pad=8)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    a.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(-.05,-.125),fontsize=9.5)
    c.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.125),fontsize=9.5)
    b.text(.5,-.181,'Range and median across six faults',transform=b.transAxes,ha='center',fontsize=9.5,color=GRAY)
    save(fig,'paired')
if __name__=='__main__':
    comparison();mechanism();paired()
