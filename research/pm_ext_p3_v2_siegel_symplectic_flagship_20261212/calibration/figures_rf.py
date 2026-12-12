"""PDF and SVG grids, curves, markers and labels are native vector objects."""
from common_rf import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter,NullFormatter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#8a98a5','pdf.fonttype':42,
    'axes.labelcolor':'#193044','xtick.color':'#314859','ytick.color':'#314859','axes.titleweight':'bold',
    'axes.titlecolor':'#193044','svg.hashsalt':'p3v2-calibration','axes.titlesize':9.5})
palette=['#7892a2','#d66236','#006b74','#724782','#ad8442']
def save(fig,name):
    for ext in ('pdf','svg'):
        fig.savefig(HERE/f'{name}.{ext}',bbox_inches='tight',pad_inches=.09)
    if os.environ.get('RF_PREVIEW'):
        fig.savefig(RUN/f'{name}.png',bbox_inches='tight',pad_inches=.09,dpi=155)
    plt.close(fig)

def read(name):
    with (HERE/name).open() as f:return list(csv.DictReader(f))

def signs(rows,extra):
    fig,(a,b)=plt.subplots(1,2,figsize=(9.4,3.0),gridspec_kw={'width_ratios':[1.12,1]})
    fig.subplots_adjust(wspace=.35,top=.84)
    names=['Ring','One cut','Split','Chords','Stale']
    cmap=LinearSegmentedColormap.from_list('navy',['#f2f5f8','#a6d3d1','#005965'])
    keys=['old_opt','r2_opt','r4_opt','bm_opt','bm_int_opt','dp_opt']
    labs=['Legacy rule','BM rank 2','BM rank 4','BM portfolio','BM + intervals','Exact DP']
    for i,g in enumerate(GRAPHS):
        for j,k in enumerate(keys):
            count=sum(int(r[k]) for r in (extra if k=='bm_int_opt' else rows) if r['graph']==g)
            a.add_patch(Rectangle((i-.485,j-.48),.97,.96,color=cmap(count/120.),linewidth=0))
            a.text(i,j,str(count),color='white' if count>=94 else '#17324a',ha='center',va='center',
                   fontweight='bold' if count==120 else 'normal')
    a.set_xticks(range(5),names)
    a.set_yticks(range(len(keys)),labs)
    a.set_ylim(len(keys)-.5,-.5);a.set_xlim(-.5,4.5);a.tick_params(length=0,pad=5)
    a.set_xlabel('Exact binary optima per 120 conditions',labelpad=6)
    a.spines['bottom'].set_visible(False);a.spines['left'].set_visible(False)
    a.set_title('(a)  Agreement with integer dynamic programming',loc='left',pad=10)
    b.set_title('(b)  BM portfolio before interval flips',loc='left',pad=10)
    b.grid(axis='y',color='#dbe3eb',linewidth=.6);b.set_axisbelow(True)
    A=[];B=[]
    for g in GRAPHS:
        u=[r for r in rows if r['graph']==g and int(r['bm_strict'])]
        ok=sum(int(r['bm_global']) for r in u)
        A.append(ok);B.append(len(u)-ok)
    x=np.arange(5)
    b.bar(x,A,width=.63,color=palette[2],label='Reference agreement')
    b.bar(x,B,width=.63,bottom=A,color=palette[1],label='Disagreement')
    for j,(k,l) in enumerate(zip(A,B)):
        if k:b.text(j,k/2,str(k),va='center',ha='center',color='white',fontweight='bold')
        if l:b.text(j,k+l/2,str(l),va='center',ha='center',color='white',fontweight='bold')
        if k+l==0:b.text(j,2,'0',color='#4e5963',ha='center')
    b.set_xticks(x,names);b.set_ylim(0,128);b.set_yticks([0,30,60,90,120])
    b.set_ylabel('Strict rank-one SDP certificates')
    b.legend(loc='upper center',bbox_to_anchor=(.51,-.10),frameon=False,fontsize=7.4,ncols=2,
             handlelength=1.25,columnspacing=.9,handletextpad=.6)
    save(fig,'binary_certificates')


def physical(rows):
    fig,(a,b,c)=plt.subplots(1,3,figsize=(10.8,3.05))
    fig.subplots_adjust(wspace=.44,top=.79,bottom=.2)
    freqs=['0.425','1','3','6'];x=np.arange(4)
    z=[r for r in rows if r['mult']=='1']
    for ax,key,title,yl in [(a,'bm_u_pct','(a)  Differential admittance','Relative error (%)'),
                           (b,'bm_held_pct','(b)  Original held load','Raw-wave error (%)')]:
        ax.grid(axis='y',color='#dbe3eb',linewidth=.55);ax.set_axisbelow(True)
        for j,g in enumerate(['ring','split','chord','stale']):
            y=[np.median([float(r[key]) for r in z if r['graph']==g and r['frequency_ghz']==f]) for f in freqs]
            ax.plot(x+.075*(j-1.5),y,color=[palette[0],palette[3],palette[2],palette[1]][j],
                  label=['Ring','Split','Split + chords','Stale model'][j],marker=['s','D','o','^'][j],
                  linewidth=1.35,markersize=5.25,markeredgewidth=.4,markeredgecolor='white')
        ax.set_yscale('log');ax.set_title(title,loc='left',pad=8);ax.set_ylabel(yl)
        ax.set_xticks(x,freqs);ax.set_xlabel('Frequency (GHz)');ax.set_xlim(-.3,3.3)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
        ax.yaxis.set_minor_formatter(NullFormatter())
    a.set_yticks([2,10,100,1000,5000]);a.set_ylim(1.35,8800)
    b.set_yticks([.5,1,2,5]);b.set_ylim(.33,6.9)
    c.set_title('(c)  Exact split ambiguity',loc='left',pad=8)
    c.grid(axis='y',color='#dbe3eb',linewidth=.55);c.set_axisbelow(True)
    for j,f in enumerate(freqs):
        vals=[float(r['ambiguity_cross_pct']) for r in z if r['graph']=='split' and r['frequency_ghz']==f]
        c.scatter(j+np.linspace(-.10,.10,len(vals)),vals,s=11,color=palette[2],alpha=.55,edgecolors='none')
        c.plot([j-.17,j+.17],[np.median(vals)]*2,color='#143448',lw=1.7)
    c.set_ylabel('Cross-load separation (%)');c.set_yscale('log');c.set_xlim(-.3,3.3)
    c.set_xticks(x,freqs);c.set_xlabel('Frequency (GHz)')
    c.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
    c.set_yticks([.01,.02,.1,.5,1,2,5]);c.set_ylim(.008,8.2)
    c.text(.04,.31,'Original load gives zero separation',transform=c.transAxes,fontsize=7.1,
           color='#4f6070',bbox=dict(facecolor='white',edgecolor='none',pad=1))
    fig.legend(*a.get_legend_handles_labels(),ncols=4,frameon=False,loc='upper left',
               bbox_to_anchor=(.116,1.005),handlelength=1.5,columnspacing=1.5)
    save(fig,'held_wave_and_gauge')


if __name__=='__main__':
    z=read('results.csv'); q=read('diagnostics.csv')
    signs(z,q);physical(z)
