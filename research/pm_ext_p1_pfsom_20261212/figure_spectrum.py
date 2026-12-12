"""Vector overview of measured local geometry, normalized within each acquisition."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator,FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
HERE=Path(__file__).resolve().parent
plt.rcParams.update({'svg.fonttype':'path','pdf.fonttype':42,'font.family':'DejaVu Sans',
                   'axes.spines.top':False,'axes.spines.right':False,'font.size':9,
                   'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
                   'axes.edgecolor':'#b8c8cf','axes.labelcolor':'#405467',
                   'xtick.color':'#395067','ytick.color':'#395067','text.color':'#172f45'})
ink='#163454'
sub='#536879'
colors=['#047c78','#b6572d','#345d9c']
cfg=[('closed_modal',3.,'Closed cavity',20),('near',3.,'Open fixture',20),
     ('16-port',3.,'16-port array',24)]
def main():
    data=np.load(HERE/'evidence/geometry.npz')
    rows=list(csv.DictReader((HERE/'evidence/geometry.csv').open()))
    sel=[r for r in rows if int(r['codes'])>=20 and float(r['relative_threshold'])==.01]
    fig=plt.figure(figsize=(11.6,5.45),facecolor='white')
    fig.text(.06,.938,'Which parasitic directions survive active-port fitting?',weight='bold',fontsize=16,color=ink)
    fig.text(.06,.889,'Local current spectra  /  nominal loads at the common initial material  /  relative to the leading joint singular value',
             color=sub,fontsize=9.2)
    for k,(label,key) in enumerate([('Joint response','all'),('After fitting active coordinates','B')]):
        ax=fig.add_axes([.067+.31*k,.245,.254,.513])
        ax.set_title(('a    ' if not k else 'b    ')+label,loc='left',pad=13,fontsize=10.1,fontweight='bold',color=ink)
        for i,(geo,f,name,n) in enumerate(cfg):
            s=data[f'{geo}_{f:.1f}_{n}_{key}']
            s=s[s>1.e-10]
            ax.plot(1+np.arange(len(s)),s,color=colors[i],lw=2.,solid_capstyle='round',label=name)
        ax.set_yscale('log')
        ax.set_ylim(2.e-5,1.36)
        ax.set_xlim(0,140 if not k else 80)
        ax.set_xticks([1,35,70,105,140] if not k else [1,20,40,60,80])
        ax.set_xlabel('Singular direction',labelpad=6)
        ax.yaxis.set_major_locator(FixedLocator([1,1.e-1,1.e-2,1.e-3,1.e-4]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{100*x:g}%'))
        ax.axhspan(2.e-5,.01,color='#f3f6f8',zorder=-2)
        ax.axhline(.01,ls=(0,(3,3)),lw=1.25,color='#586e7d',zorder=0)
        ax.minorticks_off()
        ax.tick_params(length=2.8)
        ax.grid(axis='y',color='#dae3e7',alpha=.7,lw=.6)
        ax.set_axisbelow(True)
    ax=fig.add_axes([.686,.245,.286,.513])
    ax.set_title('c    Independent B directions',loc='left',pad=13,fontsize=10.1,fontweight='bold',color=ink)
    ax.set_xlim(0,1)
    ax.set_ylim(-.4,6.9)
    ax.axis('off')
    for k,(x,label) in enumerate(zip((.012,.575,.747,.91),('Fixture  /  GHz','3%','1%','0.1%'))):
        ax.text(x,6.32,label,ha='center' if k else 'left',fontsize=8.4,weight='bold',color=sub)
    ax.add_patch(Rectangle((.667,-.27),.164,6.26,fc='#e9f5f2',ec='none'))
    for i,d in enumerate(sel[4:]+sel[:4]):
        y=5.35-i
        g,f=d['geometry'],float(d['ghz'])
        idx=[c[0] for c in cfg].index(g)
        short=['Closed','Open','Array'][idx]
        ax.plot([.01,.975],[y+.54,y+.54],color='#d7e2e5',lw=.7)
        ax.plot(.032,y,'o',color=colors[idx],ms=5)
        ax.text(.08,y,f'{short}  /  {f:.1f}',va='center',ha='left',fontsize=9)
        for x,t in zip((.575,.747,.91),(.03,.01,.001)):
            row=next(r for r in rows if r['geometry']==g and float(r['ghz'])==f
                  and int(r['codes'])>=20 and float(r['relative_threshold'])==t)
            ax.text(x,y,row['incremental_B'],ha='center',va='center',fontsize=10,
                    weight='bold' if t==.01 else 'normal',color='#006d68' if t==.01 else ink)
    ax.plot([.01,.975],[-.21,-.21],color='#d7e2e5',lw=.7)
    handles=[Line2D([0],[0],lw=2,color=c,label=f'{name}  ·  {n} codes')
             for c,(_,_,name,n) in zip(colors,cfg)]
    fig.legend(handles=handles,ncol=3,loc='lower left',bbox_to_anchor=(.048,.058),fontsize=8.8,frameon=False)
    fig.text(.067,.035,'Spectra at 3.0 GHz. The dashed line is the 1% threshold used for the current update. Threshold counts are not thermal ranks.',
             fontsize=8.2,color=sub)
    for ext in ('svg','pdf'):
        fig.savefig(HERE/f'figures/code_spectra.{ext}',bbox_inches='tight',pad_inches=.18)
    fig.savefig(HERE.parents[1]/'.artifacts'/HERE.name/'spectrum_preview.png',dpi=112,bbox_inches='tight',pad_inches=.18)
if __name__=='__main__':
    main()
