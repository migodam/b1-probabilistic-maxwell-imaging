"""Vector-only tiles for the seven losses, including all frozen primary stresses."""
from common import np, csv, HERE, RUN, KINDS, MODES, METHODS
import tempfile
import os
import shutil
from pathlib import Path
cache = tempfile.TemporaryDirectory(dir=RUN)
# Use a copy of existing font inventory when available. Never change the host cache.
source = Path(os.environ.get('MPLCONFIGDIR', Path.home()/'.matplotlib'))
for fontlist in source.glob('fontlist-*.json'):
    shutil.copyfile(fontlist, Path(cache.name)/fontlist.name)
os.environ['MPLCONFIGDIR'] = cache.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

DARK = '#142941'
GRAY = '#50657A'
BLUE = '#147C82'
ORANGE = '#B54220'
plt.rcParams.update({'font.size':10.8,'font.family':'DejaVu Sans','svg.fonttype':'path',
                     'axes.spines.top':False,'axes.spines.right':False,
                     'text.color':DARK,'axes.labelcolor':GRAY,'xtick.color':GRAY,
                     'ytick.color':DARK})
LABELS = ['L2','Huber','Student t','Lp 1.00','Lp 1.25','Lp 1.50','Code-block t']


def load(file):
    with (HERE/file).open() as f:
        return list(csv.DictReader(f))


def main():
    rows = load('summary.csv')
    table = {(r['mode'],r['kind'],int(r['k']),r['method']): r for r in rows}
    theo = {r['method']:float(r['gaussian_efficiency']) for r in load('efficiency.csv')}
    fig = plt.figure(figsize=(13.6,5.25),facecolor='white')
    fig.text(.022,.935,'One stuck contact doubled the median paired L2 error',
             fontsize=16.5,fontweight='bold')
    fig.text(.022,.879,'Six objects    /    24 training codes, 24 unseen codes    /    2.4–4.2 GHz    /    70 dB',
             fontsize=10.7,color=GRAY)
    col = LinearSegmentedColormap.from_list('ratios',[(0,'#29868A'),(.25,'#F1F5F7'),
                    (.5,'#FAD495'),(.75,'#D76A39'),(1.,'#7C2027')])
    def tile(v):
        return col(np.clip((np.log2(v)+1)/4,0.,1.))
    for i,kind in enumerate(KINDS):
        ax = fig.add_axes([.119+i*.293,.239,.266,.52])
        ax.set_title(['(a)  ±15° phase jump','(b)  Stuck contact'][i],
                     fontsize=12.3,fontweight='bold',loc='left',pad=11)
        ax.set_xlim(0,5)
        ax.set_ylim(7,0)
        for x,k in enumerate([0,*MODES['parent']]):
            for y,m in enumerate(METHODS):
                r = table['parent',kind if k else 'clean',k,m]
                value = float(r['new_clean_sigma'])
                ratio = float(r['ratio_to_own_clean'])
                color = tile(ratio)
                light = np.dot(color[:3],[.21,.72,.07])
                ax.add_patch(Rectangle((x,y),1,1,facecolor=color,edgecolor='white',linewidth=1.35))
                ax.text(x+.5,y+.5,f'{value:.2f}' if value < 100 else f'{value:.0f}',
                        ha='center',va='center',fontsize=10.5,
                        color='white' if light<.51 else DARK,
                        fontweight='bold' if ratio>=2 else 'normal')
        ax.set_yticks(np.arange(7)+.5, LABELS if not i else ['']*7)
        ax.set_xticks(np.arange(5)+.5,[0,1,2,4,8])
        ax.set_xlabel('Faulty codes out of 24',labelpad=5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    eff = fig.add_axes([.736,.239,.237,.52])
    eff.set_title('(c)  Gaussian efficiency',fontsize=12.3,fontweight='bold',loc='left',pad=11)
    emp = np.array([float(table['thermal','clean',0,m]['efficiency_vs_L2']) for m in METHODS])
    ref = np.array([theo[m] for m in METHODS])
    yy = np.arange(7)+.5
    eff.set_ylim(7,0)
    eff.set_yticks(yy,['']*7)
    eff.tick_params(length=0)
    eff.set_xlim(100*min(emp.min(),ref.min())-3,100*max(emp.max(),ref.max())+3)
    eff.set_xticks(np.arange(75,101,5))
    eff.grid(axis='x',color='#DFE8EC',linewidth=.7,zorder=0)
    eff.axvline(100,color=GRAY,linewidth=.8,linestyle='--')
    eff.hlines(yy,100*ref,100*emp,color='#9EAEB8',linewidth=2.4,zorder=2)
    eff.scatter(100*ref,yy,marker='o',s=48,edgecolors=BLUE,facecolors='white',
                linewidths=1.55,zorder=3,label='Local ideal')
    eff.scatter(100*emp,yy,marker='D',s=24,facecolors=ORANGE,edgecolors='none',
                zorder=4,label='Observed')
    eff.spines['left'].set_visible(False)
    eff.spines['bottom'].set_color('#D0DBE1')
    eff.set_xlabel('Efficiency relative to L2 (%)',labelpad=5)
    eff.legend(loc='lower center',bbox_to_anchor=(.5,-.42),ncol=2,fontsize=9.5,
               handletextpad=.15,columnspacing=1.0,frameon=False)
    fig.text(.022,.075,'Cells show median error on unseen codes (σ).',fontsize=9.8,color=DARK)
    fig.text(.022,.031,'Color shows the median paired ratio to zero faults.',fontsize=9.8,color=GRAY)
    key = fig.add_axes([.413,.069,.264,.022])
    key.set_xlim(-1,3)
    key.set_ylim(0,1)
    for lo in np.arange(-1,3,.025):
        key.add_patch(Rectangle((lo,0),.026,1,color=tile(2**lo),linewidth=0))
    key.set_xticks([-1,0,1,2,3],['≤0.5×','1×','2×','4×','≥8×'])
    key.set_yticks([])
    key.tick_params(length=0,labelsize=9)
    for s in key.spines.values():
        s.set_visible(False)
    fig.savefig(HERE/'code_stress.svg',metadata={'Date':None})
    fig.savefig(RUN/'code_stress_preview.png',dpi=118)
    plt.close(fig)


if __name__=='__main__':
    main()
