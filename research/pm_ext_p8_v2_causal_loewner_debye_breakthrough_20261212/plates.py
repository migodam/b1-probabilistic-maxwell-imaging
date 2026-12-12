"""Shared typography and physical scales of the P8-v2 figures."""
from pathlib import Path
import csv,os,json
HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]/'.artifacts'/HERE.name
EV=HERE/'evidence'
OUT=HERE/'figures'
os.environ.setdefault('MPLCONFIGDIR',str(RUN/'mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize,LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.ticker import LogLocator, FuncFormatter, MaxNLocator, NullFormatter
import numpy as np
INK='#152F46'; SLATE='#516779'; RED='#B54930'; BLUE='#3266A1'
GOLD='#AF7720'; GRAY='#7D8793'; TEAL='#00796F'; VIOLET='#785398'
cm=LinearSegmentedColormap.from_list('paired-sign',[RED,'#f6ceb9','#fbfaf5','#a1dfd0',TEAL])
CASES=['d1','d2','d3','d4','u1','u2','u3','u4']
TITLES=['High-loss core','Air cavity','Two inclusions','Weak dispersion','Eccentric lesion','Heterogeneous pair','Cole–Cole lobes','Small inclusion']
METHODS=['const','ind','debye_L2','debye_JTV','multi_JTV']
LABELS=['Constant','Independent','13 ps · quadratic','13 ps · joint TV','Two poles · joint TV']
COLOR=[BLUE,GRAY,GOLD,VIOLET,TEAL]
GROUP=['coded','h1','h2','h12']
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#9daeb9','axes.linewidth':.65,
    'font.size':8.7,'axes.titlesize':9.4,'axes.titleweight':'bold','xtick.labelsize':8,
    'ytick.labelsize':8,'legend.fontsize':7.7,'legend.frameon':False,'axes.labelsize':8.5,
    'lines.linewidth':1.45,'pdf.fonttype':42,'savefig.facecolor':'white','mathtext.fontset':'dejavusans'})
def table(name):
    with (EV/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def save(fig,name):
    OUT.mkdir(exist_ok=True)
    for fmt in ('pdf','png'):
        fig.savefig(OUT/f'{name}.{fmt}',dpi=330,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
def title(a,t):
    a.set_title(t,loc='left',pad=9)
def clean(ax,axis='y'):
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    if axis:ax.grid(True,axis=axis,color='#dfE7EC',lw=.55)
def select(rows,**kw):
    return [q for q in rows if all(q[k]==str(x) for k,x in kw.items())]
def at(rows,key,**kw):
    r=select(rows,**kw)
    assert len(r)==1,(key,kw,len(r))
    return float(r[0][key])
def annotate(mat,ax,ratio=True,fmt='.2f',textsize=7.1,bound=2.):
    xx=np.clip(np.log2(np.maximum(mat,1e-9)) if ratio else mat,-bound,bound)
    pic=ax.imshow(xx,cmap=cm,vmin=-bound,vmax=bound,aspect='auto',interpolation='nearest')
    for (r,k),v in np.ndenumerate(mat):
        ax.text(k,r,format(v,'.4f' if ratio and 0.<abs(v-1)<.005 else fmt),ha='center',va='center',fontsize=textsize,
                color='white' if abs(xx[r,k])>.79*bound else INK)
    ax.tick_params(length=0,pad=5)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_xticks(np.arange(mat.shape[1]+1)-.5,minor=True)
    ax.set_yticks(np.arange(mat.shape[0]+1)-.5,minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',color='white',lw=.75)
    return pic

