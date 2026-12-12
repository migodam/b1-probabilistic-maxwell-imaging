"""Render from finite per-load scores. No refitting or model selection."""
from freq_paths import HERE, OUT, SUMMARY, METHODS
import csv
import os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

FOLDER = SUMMARY.parent if 'PM_FREQ_SUMMARY' in os.environ else HERE
INK, MUTED, GRID = '#122838','#415c70','#d7e2e8'
TEAL, BLUE, ORANGE, RED = '#008879','#2360a7','#cf661b','#b5404a'
LABEL = {'thermal':'Thermal L2','GLS':'GLS','Huber':'Huber','Student':'Student t','p1':'Lp 1.00',
         'p1.25':'Lp 1.25','p1.5':'Lp 1.50','Phase':'C phase','Register':'C shift'}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10.5,
                     'axes.labelcolor':MUTED,'text.color':INK,'axes.edgecolor':GRID,
                     'xtick.color':MUTED,'ytick.color':MUTED,'axes.titleweight':'bold',
                     'axes.titlesize':12,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':120,'svg.fonttype':'path','svg.hashsalt':'port-maxwell-p4-cf'})
def save(fig,name):
    FOLDER.mkdir(exist_ok=True,parents=True)
    fig.savefig(FOLDER/(name+'.svg'),metadata={'Date':None},bbox_inches='tight',pad_inches=.15)
    fig.savefig(OUT/(name+'.png'),dpi=145,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
def get(name):
    with (SUMMARY/name).open() as stream:
        return list(csv.DictReader(stream))
def data():
    return {(r['mode'],r['method'],r['condition'],int(r['i'])):r for r in get('paired.csv')}

def prior_panel():
    d = data()
    fig,(ax,bx) = plt.subplots(1,2,figsize=(12.6,4.85),gridspec_kw={'width_ratios':[1.18,1]})
    fig.subplots_adjust(wspace=.33,top=.81,bottom=.21)
    refs=[('local','GLS'),('band','GLS'),('band','Student'),('band','curvature_t')]
    labels=['Local GLS','GLS','Student t','GLS + t\ncurvature']
    z = np.array([[float(d[mode,m,'clean',i]['q_worst_pct']) for mode,m in refs] for i in range(6)])
    cmap = LinearSegmentedColormap.from_list('pass', ['#056b68','#6ebeb2','#e1f2ed','#fff1d5','#f2a057','#b53936','#781831'])
    im = ax.pcolormesh(np.arange(5)-.5,np.arange(7)-.5,z,cmap=cmap,norm=LogNorm(.1,800),rasterized=False)
    ax.set_ylim(5.5,-.5)
    for i in range(6):
        for j in range(4):
            c = z[i,j]
            txt = f'{c:.2f}' if c<10 else f'{c:.1f}'
            rgb = cmap(im.norm(c))[:3]
            color = 'white' if np.dot(rgb,[.21,.72,.07]) < .52 else INK
            ax.text(j,i,txt,ha='center',va='center',color=color,weight='bold' if c>5 else 'normal',fontsize=11.5)
    ax.set_yticks(np.arange(6),['2p notch','2p passband','2p unequal','4p notch','4p passband','4p unequal'])
    ax.set_xticks(np.arange(4),labels)
    ax.tick_params(length=0,pad=7)
    ax.axvline(.5,color='white',lw=4)
    ax.text(2,-.67,'Across-frequency fit',ha='center',va='bottom',color=MUTED,fontsize=10)
    ax.set_title('(a)  Worst error across 141 bins (%)',loc='left',pad=31)
    ax.set_xlabel('Bold values exceed the 5% limit.',labelpad=9)
    ax.spines[['left','bottom']].set_visible(False)
    with np.load(SUMMARY/'clean_curves.npz') as src:
        f = src['frequency_ghz']
        for (mode,m),name,color,ls in zip(refs,['Local GLS','GLS, smooth','t data, smooth','GLS, t curvature'],
                                           [BLUE,ORANGE,RED,TEAL],['-','-','--',':']):
            bx.semilogy(f,src['obj4_'+mode+'_'+m],label=name,color=color,ls=ls,lw=1.9)
    bx.axhline(5,color=MUTED,ls=(0,(2,2)),lw=1.1)
    bx.text(3.98,5.45,'5%',ha='right',va='bottom',color=MUTED,fontsize=9,
            bbox={'facecolor':'white','edgecolor':'none','pad':1.5})
    bx.set_title('(b)  Four-port dual passband',loc='left',pad=31)
    bx.set_xlim(.5,4.)
    bx.set_xlabel('Frequency (GHz)')
    bx.set_ylabel('Bare admittance error (%)')
    bx.grid(axis='y',color=GRID,alpha=.75)
    bx.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False,fontsize=9.5)
    save(fig,'resonance')

def corruption_panel():
    d = data()
    e = {r['method']:r for r in get('efficiency_summary.csv')}
    fig,(ax,bx,cx) = plt.subplots(1,3,figsize=(13.6,5.3),sharey=True,gridspec_kw={'width_ratios':[1.15,1.15,1.]})
    fig.subplots_adjust(wspace=.16,top=.84,bottom=.23)
    y = np.arange(len(METHODS))
    conditions = [('clean','Thermal only',TEAL,'o'),('jump2','Two phase faults',RED,'s'),('shift','One-bin shift',BLUE,'^')]
    for panel,field,title in [(ax,'q_worst_pct','(a)  Bare admittance'),(bx,'x_worst_pct','(b)  Held-out X waves')]:
        for k,(s,label,color,marker) in enumerate(conditions):
            values = np.array([[float(d['local',m,s,i][field]) for i in range(6)] for m in METHODS])
            panel.scatter(np.median(values,axis=1),y+.20*(k-1),color=color,label=label,s=36,
                          marker=marker,edgecolors='white',linewidths=.45,zorder=4)
        panel.set_xscale('log')
        panel.set_title(title,pad=13,loc='left')
        panel.set_xlabel('Median worst error (%)')
        panel.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
        panel.margins(x=.12)
    ax.axvline(5,color=MUTED,ls='--',lw=1)
    ax.set_yticks(y,[LABEL[m] for m in METHODS])
    ax.set_ylim(len(y)-.42,-.59)
    vals = np.array([float(e[m]['q_risk_ratio_gls']) for m in METHODS])
    cx.axvline(1,color=MUTED,ls='--',lw=1)
    cx.hlines(y,1,vals,lw=2,color=ORANGE)
    cx.scatter(vals,y,color=ORANGE,s=40,edgecolors='white',linewidths=.5,zorder=4)
    for yy,v in zip(y,vals):
        cx.annotate(f'{v:.3f}',(v,yy),xytext=(7,0),textcoords='offset points',va='center',fontsize=9.5)
    rx = max(np.ptp(vals),.1)
    cx.set_xlim(min(vals.min(),1)-rx*.12,max(vals.max(),1)+rx*.26)
    cx.set_xlabel('Relative mean squared error')
    cx.set_title('(c)  Thermal risk vs. GLS',pad=13,loc='left')
    for panel in [ax,bx,cx]:
        panel.grid(axis='x',color=GRID,alpha=.75)
        panel.set_axisbelow(True)
        panel.tick_params(axis='y',length=0,pad=7)
        for i in range(1,len(y),2):
            panel.axhspan(i-.5,i+.5,color='#f4f7f8',zorder=-10)
        for yy in [1.5,6.5]:
            panel.axhline(yy,color=GRID,lw=1)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.10,.005),frameon=False,ncol=3,
               handletextpad=.3,columnspacing=1.5,fontsize=10)
    fig.text(.965,.05,'Six loads  /  four thermal draws per load',ha='right',color=MUTED,fontsize=10)
    save(fig,'frequency_faults')

if __name__=='__main__':
    prior_panel()
    corruption_panel()
