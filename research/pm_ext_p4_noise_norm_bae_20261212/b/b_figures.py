"""Vector plots of B. All cells are vector quadrilaterals, with no interpolated intensity."""
from b_replay import BASE,load_table
from pathlib import Path
import os
import numpy as np
os.environ.setdefault("MPLCONFIGDIR",str(BASE.parents[2]/'.artifacts'/BASE.parent.name/'b/mpl'))
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import matplotlib.colors as colors
from matplotlib.cm import ScalarMappable
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.titleweight':'bold',
   'svg.fonttype':'none','axes.edgecolor':'#b3bdc4','axes.linewidth':.6,'axes.labelcolor':'#182a39',
   'axes.spines.top':False,'axes.spines.right':False,'text.color':'#182a39','xtick.color':'#3d5262',
   'ytick.color':'#3d5262','xtick.major.size':3,'ytick.major.size':3,'axes.axisbelow':True})
rows=load_table('b_objects.csv')
BRICK='#b34a25'
BLUE='#105978'
GREEN='#00765a'
GRAY='#5d6d79'
DARK='#172b3c'
PAL={'v8':BRICK,'thermal':'#9c6a51','restart':'#995333','phase':'#4d658c','gamma':'#4261a1',
     'diag':GRAY,'eta':'#82715b','fgls':GREEN,'joint':BLUE}
arms=['v8','thermal','restart','diag','eta','phase','gamma','fgls','joint']
labels=['V8 scalar','Thermal only','Scalar restart','Diagonal','Calibration','Phase only','Switch','Both (FGLS)','Joint MAP']

def block(arm,case='switch_error_16'):
    b=[r for r in rows if r['case']==case and r['arm']==arm and r['budget']=='work45']
    return sorted(b,key=lambda r:r['object_id'])

def arr(arm,key,case='switch_error_16'):
    return np.array([float(r[key]) for r in block(arm,case)])

def save(fig,name):
    fig.savefig(BASE/(name+'.svg'),facecolor='white',bbox_inches='tight')
    if 'PM_B_PREVIEW' in os.environ:
        dst=Path(os.environ['PM_B_PREVIEW'])
        dst.mkdir(exist_ok=True,parents=True)
        fig.savefig(dst/(name+'.png'),dpi=145,bbox_inches='tight')
    plt.close(fig)

def make_summary():
    fig,axes=plt.subplots(1,3,figsize=(10.8,4.45),gridspec_kw=dict(width_ratios=[1.25,1,1]))
    fig.subplots_adjust(wspace=.24,left=.15,right=.985,top=.78,bottom=.18)
    fig.text(.015,.965,'B    /    75 dB closed cavity     ·     16× anchor averaging     ·     20 codes',weight='bold',size=13)
    fig.text(.015,.895,'Switch uncertainty ±2° and ±0.5%    |    Six materials    |    45 evaluations at most    |    Smaller is better',size=9)
    for idx,(ax,key,title,unit) in enumerate(zip(axes,('rel_l2','h1_noisy_sigma','h2_noisy_sigma'),
                ('(a)  Material, 6³','(b)  New station','(c)  New frequency'),
                ('Relative L2 error','Noisy RMS / σ','Noisy RMS / σ'))):
        ax.set_title(title,loc='left',pad=9)
        for j,arm in enumerate(arms):
            vs=arr(arm,key)
            lo,med,hi=np.percentile(vs,[25,50,75])
            color=PAL[arm]
            ax.scatter(vs,j+np.linspace(-.10,.10,len(vs)),color=color,s=10,alpha=.38,linewidths=0)
            ax.plot([lo,hi],[j,j],lw=2.3,color=color,solid_capstyle='round')
            ax.plot([med],[j],'o',ms=5,color=color,mec='white',mew=.55)
        ax.axvline(np.median(arr('v8',key,'paired_16')),ls=(0,(3,2)),lw=1,color=DARK)
        ax.set_yticks(range(len(arms)),labels if not idx else ['']*len(arms))
        ax.tick_params(axis='y',length=0,pad=6)
        ax.set_ylim(len(arms)-.45,-.55)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis='x',alpha=.55,color='#d9e0e5',linewidth=.7)
        ax.set_xlabel(unit)
        if idx==0:
            for tick in ax.get_yticklabels():
                if tick.get_text() in ('V8 scalar','Both (FGLS)'):
                    tick.set_weight('bold')
    fig.text(.015,.015,'Faint dots show individual objects. The filled marker and bar give the median and interquartile range. Dashed lines mark exact-switch V8.',size=8,color=GRAY)
    save(fig,'b_methods')

def make_slices():
    with np.load(BASE/'b_arrays.npz',allow_pickle=False) as a:
        truth,vol,key=a['truth'],a['x'],list(a['key'])
    fig,axes=plt.subplots(6,9,figsize=(9.5,6.95))
    fig.subplots_adjust(left=.065,right=.916,top=.86,bottom=.073,hspace=.075,wspace=.075)
    fig.text(.018,.962,'B    /    Central material sections, matched grid and color scale',weight='bold',size=13)
    fig.text(.018,.923,'Six synthetic objects    ·    6³ estimates    ·    ±2° and ±0.5% switch uncertainty    ·    45 evaluations at most',size=9)
    cmap=plt.get_cmap('magma')
    for j,h in enumerate(['Reference on 6³','V8 scalar','Both (FGLS)']):
        left=axes[0,3*j].get_position().x0
        right=axes[0,3*j+2].get_position().x1
        fig.text((left+right)/2,.88,h,ha='center',weight='bold',size=10)
    for i in range(6):
        stack = [truth[i]]+[vol[key.index(block(arm)[i]['key'])] for arm in ('v8','fgls')]
        for j,x in enumerate(stack):
            for k in range(3):
                ax=axes[i,3*j+k]
                ax.pcolormesh(np.take(x,3,axis=k).T,cmap=cmap,vmin=0,vmax=4,shading='flat',rasterized=False,
                              edgecolors='face',linewidth=.06)
                ax.set_aspect('equal')
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if i==5:
                    ax.set_xlabel(['x','y','z'][k],size=8)
                if not (j or k):
                    ax.set_ylabel(f'{i+1:02}',rotation=0,labelpad=13,va='center',size=10,weight='bold')
    box=fig.add_axes([.935,.21,.012,.5])
    bar=fig.colorbar(ScalarMappable(norm=colors.Normalize(0,4),cmap=cmap.resampled(64)),cax=box,ticks=range(5))
    bar.solids.set_rasterized(False)
    box.set_title('χ',pad=8)
    fig.text(.018,.009,'Slice normals are x, y and z. Each cut uses index 3, with indices starting at 0. Colors show continuous contrast.',size=8,color=GRAY)
    save(fig,'b_slices')

def make_risk():
    risk=load_table('b_predict.csv')
    realized=load_table('b_forecast_check.csv')
    phase=load_table('b_forecast_sweep.csv')
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.9))
    fig.subplots_adjust(left=.075,right=.99,top=.78,bottom=.23,wspace=.37)
    fig.text(.015,.949,'B    /    Forecasts from training waves and pure thermal noise cost',size=13,weight='bold')
    fig.text(.015,.89,'Pilot estimates fix all local tangents. Only open circles and the orange square use realized errors.',size=9)
    ax=axs[0]
    idx=np.arange(1,7)
    for key,label,color in [('gamma','Switch',BLUE),('eta','Calibration',BRICK)]:
        ax.plot(idx,[float(r['predicted_'+key+'_sigma']) for r in realized],'-o',ms=4,lw=1.5,color=color,label=label)
        ax.scatter(idx,[float(r[key+'_realized_sigma']) for r in realized],marker='o',s=22,facecolor='white',edgecolor=color,zorder=3)
    ax.set_ylabel('Instrument RMS / thermal σ')
    ax.set_title('(a)  Instrument wave',loc='left')
    ax.set_xlabel('Object')
    ax.set_xticks(idx)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False,fontsize=8,loc='best')
    ax=axs[1]
    px=sorted({float(r['phase_cap_deg']) for r in phase})
    curve=np.array([[float(r['quadrature_with_published_anchor']) for r in phase if float(r['phase_cap_deg'])==deg] for deg in px])
    q1,q3=np.percentile(curve,[25,75],axis=1)
    med=np.array([float(r['quadrature']) for r in load_table('b_forecast_curve.csv')])
    ax.fill_between(px,q1,q3,color=BLUE,alpha=.13)
    ax.plot(px,med,'-',color=BLUE,lw=1.5,label='Local forecast')
    ax.scatter([2],[np.median(arr('v8','rel_l2'))],s=28,color=BRICK,marker='s',label='Replayed V8')
    ax.set_ylabel('Relative L2 error, 6³')
    ax.set_xlabel('Phase cap (degrees)')
    ax.set_title('(b)  Quadrature with 0.407',loc='left')
    ax.legend(frameon=False,fontsize=8,loc='best')
    ax=axs[2]
    ratios=[float(r['unbiased_variance_ratio']) for r in risk]
    mc=[float(r['unbiased_mc_ratio']) for r in risk]
    ax.axhline(1,ls=(0,(3,2)),lw=.8,color=GRAY)
    ax.plot(idx,ratios,'-o',ms=4,lw=1.5,color=GREEN,label='Analytic')
    ax.scatter(idx,mc,s=21,color=BLUE,marker='+',lw=1.25,label='512 draws')
    ax.set_xticks(idx)
    ax.set_title('(c)  Pure Gaussian cost',loc='left')
    ax.set_ylabel('FGLS / scalar variance')
    ax.set_xlabel('Object')
    ax.legend(frameon=False,fontsize=8,loc='best')
    for ax in axs:
        ax.grid(axis='y',alpha=.55,color='#d9e0e5',linewidth=.7)
    fig.text(.015,.018,'The shaded region is the interquartile range. Panel (c) uses an unregularized linear fit on the same observable material subspace.',size=8,color=GRAY)
    save(fig,'b_risk')

if __name__=='__main__':
    make_summary()
    make_slices()
    make_risk()
