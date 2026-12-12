from study import U,EV,W
import os
os.environ.setdefault('MPLCONFIGDIR',str(W/'mpl'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.colors import LinearSegmentedColormap,Normalize,TwoSlopeNorm
from matplotlib.lines import Line2D
from io_utils import read
FIG=U/'figures'
FIG.mkdir(parents=True,exist_ok=True)
INK='#152d3f';SLATE='#516473';LIGHT='#c2cfd6';GRID='#dfe6e9'
TEAL='#007c79';RED='#b44524';BLUE='#2457a0';GOLD='#b68420';PLUM='#80537a'
CM=LinearSegmentedColormap.from_list('error',['#006966','#92cfbf','#f8f8f3','#edb583','#a13116'])
NAME={'four_cubes':'Four cubes','two_cubes':'Two cubes','crossed_bars':'Crossed bars',
      'eccentric_core_shell':'Eccentric core–shell','hollow_cube':'Hollow cube','graded_shell':'Graded shell'}
NAME.update({f'sparse_{i:02d}':f'S{i:02d}  /  '+('single' if i<4 else 'double') for i in range(1,7)})
COLORS={'empty':INK,'serial':TEAL,'serial_native':TEAL,'pipe':BLUE,'network':PLUM,'random':SLATE}
plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','font.size':9.4,
  'axes.labelsize':9.4,'axes.titlesize':10.8,'axes.titleweight':'bold','axes.titlecolor':INK,
  'xtick.labelsize':8.4,'ytick.labelsize':8.4,'text.color':INK,'axes.labelcolor':INK,
  'xtick.color':SLATE,'ytick.color':SLATE,'axes.spines.top':False,'axes.spines.right':False,
  'axes.edgecolor':LIGHT,'axes.linewidth':.85,'pdf.fonttype':42,'svg.fonttype':'none',
  'xtick.major.size':3,'ytick.major.size':3,'legend.fontsize':8.2,'legend.frameon':False,
  'axes.grid':False,'figure.dpi':125,'figure.facecolor':'white','savefig.facecolor':'white'})
def axes_grid(ax,axis='y'):
    ax.set_axisbelow(True);ax.grid(which='major',axis=axis,c=GRID,lw=.65)
def title(ax,letter,msg):
    ax.set_title('('+letter+')  '+msg,loc='left',pad=9)
def emit(fig,stem,pdf=True,dpi=210):
    f=FIG/stem
    f.parent.mkdir(exist_ok=True,parents=True)
    for ext in (('png','pdf') if pdf else ('png',)):
        fig.savefig(f.with_suffix('.'+ext),dpi=dpi,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
def legend(arms,names):
    return [Line2D([],[],color=COLORS[b],lw=1.8,marker=m,markersize=4,label=s,markeredgewidth=.5,markeredgecolor='white') for b,m,s in zip(arms,['o','s','D','v','^'],names)]

