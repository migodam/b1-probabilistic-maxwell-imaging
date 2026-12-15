"""Two finite-difference identities on the fixed chamber designs."""
from pathlib import Path
import os,csv,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,NullFormatter
H=Path(__file__).resolve().parent
def read(tag):
    with (H/(tag+'.csv')).open() as f:return list(csv.DictReader(f))
def draw(dest):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.titlesize':9.7,
       'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.72,'text.color':'#132d43',
       'axes.labelcolor':'#132d43','axes.edgecolor':'#aabac5','xtick.color':'#365569','ytick.color':'#365569'})
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.1),gridspec_kw={'width_ratios':[1.22,1]})
    fig.subplots_adjust(left=.131,right=.986,top=.843,bottom=.248,wspace=.39)
    for ax in axes:
        ax.spines[['top','left','right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y',length=0,pad=4)
        ax.tick_params(axis='x',length=2.6)
        ax.grid(axis='x',color='#d9e0e6',lw=.58)
    blue='#16679b';red='#c45d25'
    ax=axes[0];ax.set_title('(a)  Dynamic correction, first port',loc='left',pad=11,weight='bold')
    ax.axvline(0,color='#445e70',lw=.78)
    yticks=np.arange(4)[::-1]
    for row,offset,color in zip(read('patch_trace'),(.17,-.17),(blue,red)):
        y=yticks+offset
        v=np.array([float(row[k+'_im']) for k in ('vector','charge','discrete','change')])
        ax.barh(y,v,height=.27,color=color,label=row['arm']+'   '+format(int(row['frequency_mhz'])/1000,'.2f')+' GHz')
        for val,yy in zip(v,y):
            ax.text(val+np.sign(val)*6,yy,format(val,'+.1f'),ha='left' if val>0 else 'right',va='center',fontsize=7.3)
    ax.set_xlim(-216,253);ax.set_xticks([-200,-100,0,100,200])
    ax.set_yticks(yticks,['Current\npotential','Charge\nretardation','Local FE\nsubtraction','Net change'])
    ax.set_ylim(-.55,3.59);ax.axhline(.5,color='#c5d1d9',lw=.63)
    ax.set_xlabel('Contribution to reactance (Ω)',labelpad=5)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2,bbox_to_anchor=(.28,.001),fontsize=7.8)
    ax=axes[1];ax.set_title('(b)  Feed and wall sensitivity',loc='left',pad=11,weight='bold')
    r=read('feed_wall');keys=('feed_relative','wall_relative','wall_real_relative','wall_imag_relative')
    for y,k in zip(yticks,keys):
        vals=np.array([float(q[k])*100 for q in r]);median=np.median(vals)
        for arm,offset,color in zip(('S1','S2'),(.123,-.123),(blue,red)):
            vv=vals[[q['arm']==arm for q in r]]
            yy=y+offset+.07*np.sin(2.39996*np.arange(len(vv)))
            ax.scatter(vv,yy,s=9,color=color,alpha=.60,edgecolors='none')
        ax.plot([median]*2,[y-.235,y+.235],color='#102e47',lw=1.7)
    ax.set_xscale('log');ax.set_xlim(.00006,200)
    ax.set_xticks([1.e-4,1.e-3,1.e-2,.1,1,10,100],['0.0001','0.001','0.01','0.1','1','10','100'])
    ax.tick_params(axis='x',labelsize=7.4)
    ax.xaxis.set_minor_locator(LogLocator(base=10,subs=(2.,5.)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(yticks,['Feed, Z','Wall, Z','Wall, Re Z','Wall, Im Z'])
    ax.set_ylim(-.55,3.59);ax.set_xlabel('Relative change (%)',labelpad=5)
    fig.text(.795,.048,'72 paired cases per row    |    pooled median',ha='center',fontsize=7.55,color='#365569')
    for ext in ('svg','pdf'):fig.savefig(dest/f'reaction.{ext}')
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=H);args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    draw(args.out)
