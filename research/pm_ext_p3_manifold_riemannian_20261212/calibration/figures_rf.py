"""Vector figures from offline rows. All markers and labels remain vector paths."""
import os,csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE=Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.7,'axes.edgecolor':'#a1adba','pdf.fonttype':42,
    'axes.labelcolor':'#1f3348','xtick.color':'#35485c','ytick.color':'#35485c','axes.titleweight':'bold',
    'axes.titlecolor':'#1f3348','svg.hashsalt':'p3-calibration'})
colors=['#78879b','#d96b33','#006e85','#752f72']
series=['native_ring','eu_sdp','sp_sdp']
names=['Ring algebra','Additive GN + SDP','Symplectic GN + SDP']
freqs=['0.425','1.0','3.0','6.0']
clean=lambda x:f'{x:g}' if x<10000 else f'{int(x/1000)}k'
def save(fig,name):
    for ext in ('svg','pdf'):
        fig.savefig(HERE/(name+'.'+ext),bbox_inches='tight',pad_inches=.065)
    raw=HERE/(name+'.svg')
    raw.write_text('\n'.join(line.rstrip() for line in raw.read_text().splitlines())+'\n')
    if os.environ.get('RF_PREVIEW'):
        fig.savefig(Path(os.environ['RF_PREVIEW'])/(name+'.png'),bbox_inches='tight',pad_inches=.065,dpi=150)
    plt.close(fig)


def config(ax,title,ylabel):
    ax.set_title(title,loc='left',fontsize=9.1,pad=8)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y',linewidth=.55,color='#dce3eb')
    ax.set_axisbelow(True)


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def main(rows):
    rr=[r for r in rows if r['family']=='array64' and r['graph']=='ring' and r['noise_multiplier']=='1']
    fig,axes=plt.subplots(1,3,figsize=(10.3,3.0))
    fig.subplots_adjust(wspace=.44,bottom=.22,top=.81)
    for ax,key,label,title in zip(axes[:2],['held_pct','parameter_pct'],
            ['Held wave error (%)','Differential admittance error (%)'],
            ['(a)  External load','(b)  Recovered change']):
        config(ax,title,label);ax.set_yscale('log')
        for j,m in enumerate(series):
            x=np.arange(4)+(.19*(j-1))
            vals=[[float(r[key]) for r in rr if r['method']==m and r['frequency_ghz']==f] for f in freqs]
            assert np.shape(vals)==(4,15)
            for loc,v in zip(x,vals):
                ax.scatter(loc+np.linspace(-.06,.06,len(v)),v,s=5,color=colors[j],alpha=.38,linewidths=0)
            ax.plot(x,np.median(vals,axis=1),marker=('s','^','o')[j],color=colors[j],lw=1.1,
                    markersize=5,markeredgecolor='white',markeredgewidth=.6,label=names[j])
        ax.set_xticks(range(4),['0.425','1','3','6']);ax.set_xlabel('Frequency (GHz)')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:clean(x)))
    axes[0].set_yticks([.5,1,2,5,10,20,40]);axes[0].set_ylim(.33,46)
    axes[1].set_yticks([2,10,100,1000,10000]);axes[1].set_ylim(1.45,7.e4)
    ax=axes[2]
    config(ax,'(c)  Sign recovery','Arrays out of 15')
    for i,(key,label,c) in enumerate((('cert_unique','Unique SDP',colors[3]),
                                       ('correct_orientation','Reference orientation',colors[2]))):
        y=[sum(int(r[key]) for r in rr if r['method']=='sp_sdp' and r['frequency_ghz']==f) for f in freqs]
        x=np.arange(4)+(.17*(2*i-1))
        ax.bar(x,y,width=.31,color=c,label=label)
        for a,b in zip(x,y):ax.text(a,b+.38,str(b),ha='center',color=c,fontsize=7.5)
    ax.set_ylim(0,17.6);ax.set_yticks([0,5,10,15])
    ax.set_xticks(range(4),['0.425','1','3','6']);ax.set_xlabel('Frequency (GHz)')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper left',
               bbox_to_anchor=(.115,1.025),handlelength=1.7,columnspacing=1.4)
    fig.legend(*ax.get_legend_handles_labels(),ncol=2,frameon=False,loc='upper right',
               bbox_to_anchor=(.918,1.025),handlelength=1,columnspacing=1.2)
    save(fig,'array64')


def board(rows):
    fig,axes=plt.subplots(1,2,figsize=(8.4,2.95))
    fig.subplots_adjust(wspace=.31,bottom=.2,top=.79)
    for ax,mode,title in zip(axes,['off0','off02'],['(a)  One bridge stuck OFF','(b)  Two opposite bridges stuck OFF']):
        config(ax,title,'Worst held wave error (%)')
        for j,(fam,graph,label) in enumerate([('board4','board','Intact'),
                ('fault4',mode+'_known','Updated calibration loads'),
                ('fault4',mode+'_stale','Stale calibration loads')]):
            r=[r for r in rows if r['family']==fam and r['graph']==graph and r['method']=='sp_sdp'
                              and r['dut']=='1' and r['noise_multiplier']=='1']
            assert len(r)==141
            ax.plot([float(t['frequency_ghz']) for t in r],[float(t['held_pct']) for t in r],
                    color=(colors[0],colors[2],colors[1])[j],lw=1,label=label)
        ax.set_xlim(.5,4.);ax.set_xticks([.5,1,2,3,4]);ax.set_xlabel('Frequency (GHz)')
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:clean(x)))
    lo=min(a.get_ylim()[0] for a in axes);hi=max(a.get_ylim()[1] for a in axes)
    for a in axes:a.set_ylim(lo,hi)
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc='upper center',
               bbox_to_anchor=(.53,1.01),ncol=3,handlelength=1.7,columnspacing=1.65)
    save(fig,'switch_failures')


def budget(rows,long):
    rr=[r for r in rows if r['family']=='array64' and r['frequency_ghz']=='0.425' and
           r['graph']=='ring' and r['noise_multiplier']=='1']
    fig,axes=plt.subplots(1,2,figsize=(8.,2.7))
    fig.subplots_adjust(wspace=.32,bottom=.22,top=.8)
    for ax,key,label,title in zip(axes,['held_pct','parameter_pct'],
            ['Held wave error (%)','Differential admittance error (%)'],
            ['(a)  425 MHz external load','(b)  425 MHz differential target']):
        config(ax,title,label)
        for j,m in enumerate(series[1:],start=1):
            s=[next(float(t[key]) for t in rr if t['method']==m and t['dut']==str(i)) for i in range(15)]
            l=[next(float(t[key]) for t in long if t['method']==m and t['dut']==str(i)) for i in range(15)]
            x=np.arange(2)+.06*(2*j-3)
            ax.plot(x,[s,l],color=colors[j],lw=.5,alpha=.35)
            ax.plot(x,np.median([s,l],axis=1),color=colors[j],marker='o',lw=2,markersize=4,label=names[j])
        ax.set_xticks([0,1],['3 × 15','6 × 100']);ax.set_xlabel('GN steps × LSMR iteration cap')
        ax.set_xlim(-.26,1.26)
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc='upper center',
               bbox_to_anchor=(.53,1.03),ncol=2,handlelength=1.7,columnspacing=1.65)
    save(fig,'array_budget')


if __name__=='__main__':
    rows=read(HERE/'results.csv');main(rows);board(rows);budget(rows,read(HERE/'long_results.csv'))
