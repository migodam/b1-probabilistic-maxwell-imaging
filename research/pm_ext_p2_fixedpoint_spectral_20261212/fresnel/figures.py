"""Figures from sealed per-object arrays. No measured target waveforms are distributed."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.patches import Patch

HERE=Path(__file__).resolve().parent
OUT=HERE/'figures'; OUT.mkdir(exist_ok=True)
D=HERE/'evidence'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#77828a',
                     'axes.titleweight':'normal','pdf.fonttype':42,'axes.linewidth':.65,'xtick.major.width':.55,
                     'ytick.major.width':.55,'xtick.labelsize':9,'ytick.labelsize':9,'text.color':'#152936',
                     'axes.labelcolor':'#152936','xtick.color':'#283841','ytick.color':'#283841'})
LABEL={'ref':'Nominal','DBIM':'DBIM–LM','CIE-I':'FFT-CIE-I','PS-CIE-I':'PS-CIE-I','CIE':'CIE + LM',
       'PS-CIE':'PS-CIE + LM','DR':'Cayley + LM','Port-DR':'Port-DR + LM'}
ARMS=['DBIM','CIE-I','PS-CIE-I','CIE','PS-CIE','DR','Port-DR']
COL=dict(zip(ARMS,['#202a33','#96adce','#185393','#eca556','#a74804','#5cbbb0','#00665f']))
OBJ={'TwoCubes':('target-01',(12.5,-12.5,37.5),1.35),'CubeSpheres':('target-03',(0.,0.,15.9),1.6)}
def data(name):
    with (D/f'{name}.csv').open() as stream:return list(csv.DictReader(stream))
def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=235,bbox_inches='tight',pad_inches=.09)
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
def label(ax,letter,title):
    ax.set_title(f'({letter})  {title}',loc='left',pad=7)
def trace(ax,x,y,arm):
    ax.plot(x,y,color=COL[arm],ls='-' if arm not in ('CIE-I','CIE','DR') else '--',lw=1.8,
            marker='o' if arm not in ('CIE-I','CIE','DR') else 's',
            ms=3,mfc=COL[arm] if arm not in ('CIE-I','CIE','DR') else 'white',mew=.8)
def dynamics():
    timecourse=data('timecourse'); inner=data('inner')
    fig,ax=plt.subplots(2,3,figsize=(12.8,6.2))
    for row,target in enumerate(OBJ):
        lo=[r for r in timecourse if r['target']==target]
        for a in ARMS:
            history=[r for r in lo if r['arm']==a and r['kind']=='audit' and r['accepted']=='True']
            x=[0.]+[float(r['wall']) for r in history]+[210.]
            y=[1.]+[float(r['fit']) for r in history]
            ax[row,0].step(x,[*y,y[-1]],where='post',color=COL[a],lw=1.45,
                           ls='--' if a in ('CIE-I','CIE','DR') else '-',alpha=.94)
            ax[row,0].plot(x[-2],y[-1],marker='o',ms=3,color=COL[a])
        label(ax[row,0],'ad'[row],target+'   •   audited PP')
        ax[row,0].set(ylabel='Best relative field error',xlabel='Charged time (s)',xlim=(0,210),ylim=(0.,1.03),
                      xticks=[0,60,120,180,210])
        ax[row,0].yaxis.set_major_formatter(PercentFormatter(1))
        for a in ('CIE-I','PS-CIE-I'):
            hs=[r for r in lo if r['arm']==a and r['kind']=='auxiliary' and r['coefficient_rms'] and float(r['wall'])<=210]
            trace(ax[row,1],[int(r['step']) for r in hs],[float(r['coefficient_rms']) for r in hs],a)
        label(ax[row,1],'be'[row],'CIE-I stage progress')
        ax[row,1].set(xlabel='Coefficient update',ylabel='Source-wise RMS change',yscale='log')
        ax[row,1].axhline(1e-3,color='#6e7279',ls=':',lw=1.)
        ax[row,1].text(.96,.07,'stage gate',color='#555b62',ha='right',transform=ax[row,1].transAxes,fontsize=8)
        for a in ('CIE','PS-CIE','DR','Port-DR'):
            hs=[r for r in inner if r['arm']==a and r['target']==target and r['outer']=='2']
            curve=[np.median([float(r['original']) for r in hs if int(r['inner'])==k]) for k in range(1,9)]
            trace(ax[row,2],range(1,9),curve,a)
        label(ax[row,2],'cf'[row],'First nonzero material')
        ax[row,2].set(xlabel='Inner update',ylabel='Median VIE residual',yscale='log',xticks=range(1,9))
        for a in ax[row]:a.grid(axis='y',lw=.45,alpha=.3)
    handles=[Line2D([],[],color=COL[a],lw=1.9,ls='--' if a in ('CIE-I','CIE','DR') else '-',label=LABEL[a]) for a in ARMS]
    fig.legend(handles=handles,ncol=7,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.035),fontsize=9)
    fig.subplots_adjust(left=.063,right=.982,bottom=.117,top=.95,hspace=.55,wspace=.36)
    save(fig,'dynamics')
def scores():
    summary=data('summary')
    fig,axs=plt.subplots(2,3,figsize=(10.1,5.9))
    for i,t in enumerate(OBJ):
        for j,(m,title) in enumerate([('out_tp_rel','7.50–8.00 GHz TP error'),
                                    ('real_contrast_relative_l2','Nominal contrast error'),('iou_in_box','Volume IoU')]):
            a=axs[i,j]
            vals=[float(next(row[m] for row in summary if row['target']==t and row['arm']==arm)) for arm in ARMS]
            ys=np.arange(len(ARMS))
            a.barh(ys,vals,color=[COL[k] for k in ARMS],height=.69,zorder=2)
            for y,v in zip(ys,vals):a.text(v+.015,y,f'{100*v:.1f}',fontsize=8.3,va='center')
            a.set_yticks(ys,[LABEL[k] for k in ARMS] if j==0 else [])
            a.invert_yaxis()
            a.set_xlim(0,max(1.13 if j!=2 else .87,1.15*max(float(row[m]) for row in summary)))
            a.xaxis.set_major_formatter(PercentFormatter(1))
            a.xaxis.set_major_locator(MaxNLocator(5))
            a.grid(axis='x',lw=.4,alpha=.4,zorder=0)
            if j==0:a.set_ylabel(t,weight='bold',labelpad=9)
            if i==0:a.set_title(title,pad=9,fontsize=10.5)
    fig.subplots_adjust(hspace=.23,wspace=.09,left=.17,right=.982,top=.94,bottom=.06)
    save(fig,'scores')
def sections(t):
    code,xyz,amp=OBJ[t]
    with np.load(D/'materials.npz') as z:
        mats={a:z[code+'_'+a] for a in ['ref',*ARMS]}
        refs=[z[code+f'_slice{axis}'] for axis in range(3)]
        outlines=[z[code+f'_outline{axis}'] for axis in range(3)]
    n=24;h=160/n
    edge=np.linspace(-80,80,n+1);coords=np.stack(np.meshgrid(edge,edge,edge,indexing='ij'))
    axis=.5*(edge[1:]+edge[:-1])
    cmap=mpl.colormaps['viridis']
    norm=Normalize(1,4,clip=True)
    fig=plt.figure(figsize=(9.25,15.1))
    gs=fig.add_gridspec(8,4,left=.167,right=.982,top=.955,bottom=.068,hspace=.13,wspace=.10)
    for r,(a,x) in enumerate(mats.items()):
        for j,(name,coord) in enumerate(zip(['x','y','z'],xyz)):
            ax=fig.add_subplot(gs[r,j]); k=int(np.floor((coord+80)/h))
            arr=refs[j].T if a=='ref' else np.take(x,k,axis=j).T; ref=outlines[j].T
            ax.imshow(1+arr,extent=(-80,80,-80,80),origin='lower',interpolation='none',norm=norm,cmap=cmap)
            if ref.max()>.5:ax.contour(ref,[.5],extent=(-80,80,-80,80),origin='lower',linewidths=.58,linestyles='--',colors='white')
            if r==0:ax.set_title(f'{name} = {coord:g} mm',pad=8,fontsize=10)
            if j==0:ax.set_ylabel(LABEL[a],rotation=0,ha='right',va='center',labelpad=7,fontsize=9.5)
            ax.set_xticks([-60,0,60],[-60,0,60] if r==7 else [])
            ax.set_yticks([-60,0,60],[-60,0,60] if j==0 else [])
            ax.tick_params(length=1.5,pad=2,labelsize=7.3)
            if r==7:ax.set_xlabel(['y (mm)','x (mm)','x (mm)'][j],labelpad=2,fontsize=8)
            for s in ax.spines.values():s.set_visible(False)
        ax=fig.add_subplot(gs[r,3],projection='3d')
        ax.set_proj_type('ortho');ax.view_init(elev=22,azim=37)
        ax.set_box_aspect((1,1,1),zoom=1.24)
        ax.voxels(*coords,x>=.5,facecolors=cmap(norm(1+x)),edgecolor='#213142',linewidth=.16,shade=False)
        z0=50 if code=='target-01' else 16
        ax.set(xlim=(-40,40),ylim=(-40,40),zlim=(z0-40,z0+40))
        ax.set_axis_off()
        if r==0:ax.set_title('χ ≥ 0.5',pad=4,fontsize=10)
    fig.text(.045,.981,t,ha='left',va='top',weight='bold',fontsize=13)
    cax=fig.add_axes([.296,.027,.57,.011])
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',extend='max')
    cb.set_label('Real relative permittivity',fontsize=9,labelpad=3)
    cb.ax.tick_params(labelsize=8)
    save(fig,t)
def endpoint():
    fig,axs=plt.subplots(2,2,figsize=(10,6.6))
    methods={'Born':('#465565','Born'),'CIE':('#bc5c22','CIE, β = 0.5'),'CIE6':('#185393','CIE, β = 6'),'DR':('#007263','Cayley-DR')}
    for row,t in enumerate(OBJ):
        for col,ref in enumerate(['open','loaded']):
            a=axs[row,col];code=OBJ[t][0]
            archive=data(code+'_'+ref+'_trajectory')
            for k,(color,name) in methods.items():
                g=[r for r in archive if r['arm']==k]
                a.semilogy([int(r['step']) for r in g],[float(r['original']) for r in g],
                    lw=1.65,color=color,label=name)
            a.set_xlim(0,160);a.set_ylim(2e-10,1e10)
            a.axhline(1e-8,ls=':',color='#697986',lw=.85)
            a.axvline(8,ls=':',color='#697986',lw=.85)
            a.grid(axis='y',alpha=.32,lw=.4)
            a.set_yticks([1e-8,1e-4,1.,1e4,1e8])
            a.set_xticks([0,40,80,120,160])
            label(a,'abcd'[row*2+col],t+'   •   '+('open reference' if col==0 else 'virtual reference'))
            if not col:a.set_ylabel('Original VIE residual')
            if row:a.set_xlabel('Inner update')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.002),ncol=4,frameon=False)
    fig.subplots_adjust(left=.088,right=.98,wspace=.20,hspace=.36,top=.94,bottom=.155)
    save(fig,'endpoint')
if __name__=='__main__':
    dynamics();scores();endpoint()
    for t in OBJ:sections(t)
