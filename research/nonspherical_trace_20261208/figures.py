"""Render the matched wave, material, and resolution results for the research report."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from chart_front import ChartConfig, material_at
from design import OUT
from score_nonspherical import HELD, true_material


HERE=Path(__file__).resolve().parent
LABELS={'repeat_full':'Repeat, two surfaces','high_full':'Same aperture, two surfaces',
        'oblique_full':'Oblique, two surfaces','design_tied':'Oblique, tied walls',
        'high_enriched':'Same aperture, expanded','oblique_enriched':'Oblique, expanded'}
COLORS=['#8a8188','#24797f','#2855a0','#c76738','#138759','#882c8a']
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                     'axes.titlesize':11,'axes.labelsize':10,'figure.dpi':110,'savefig.dpi':200})


def save(figure,path):
    figure.savefig(path,bbox_inches='tight',facecolor='white')
    plt.close(figure)


def performance(records,out):
    cases=[x for x in records if x['qualified']]
    keys=[key for key in LABELS if key in cases[0]['arms']]
    rows=np.arange(len(cases))
    f,a=plt.subplots(3,1,figsize=(10,8.15),layout='constrained',sharex=True)
    for i,key in enumerate(keys):
        groups=[v['arms'][key] for v in cases]
        pos=rows+(i-.5*(len(keys)-1))*.11
        amp=[v['hold_port_sigma'] for v in groups]
        freq=[v['hold_freq_sigma'] for v in groups]
        material=[100*v['material_rel'] for v in groups]
        for idx,values in enumerate((amp,freq,material)):
            a[idx].scatter(pos,values,color=COLORS[i],s=34,label=LABELS[key],marker='o' if i<4 else 'D',zorder=4)
    for ax,tag in zip(a,('Unseen port directions (σ)','Unseen frequency (σ)','Continuous contrast error (%)')):
        ax.set_ylabel(tag)
        ax.grid(axis='y',alpha=.2)
        if ax is not a[2]:
            ax.axhline(1.253,color='#666666',linestyle=':',lw=1.)
            ax.set_yscale('log')
    a[0].legend(ncol=2,frameon=False,fontsize=8,loc='upper left',bbox_to_anchor=(0,1.38))
    a[2].set_xticks(rows,[v['id'].split('_')[-1] for v in cases]);a[2].set_xlabel('Independent nonspherical specimen')
    save(f,out/'blind_waves.png')


def resolution(design,witness,out):
    f,a=plt.subplots(1,2,figsize=(10,3.65),layout='constrained')
    t=np.array([v['thickness'] for v in design['planar']['rows']])
    y=np.array([[v['te_pair'],v['normal_pair']] for v in design['planar']['rows']])
    for j,label in enumerate(('TE, equal $t(\\epsilon-1)$','TE–TM normal combination')):
        a[0].loglog(t,y[:,j],'-o',color=COLORS[j+1],ms=4,label=label)
    a[0].set(xlabel='Film thickness / $\\lambda_0$',ylabel='Two-body response difference',title='Equal tangential surface polarization')
    a[0].legend(frameon=False,fontsize=8)
    x=np.array([2,5,10,15.])
    for k,(group,label) in enumerate(zip(('old','high','oblique'),('Repeat','Same-aperture high band','Oblique high band'))):
        for i,anchor in enumerate(witness['anchors']):
            y=[anchor[str(j/100)]['pools'][group]['white_distance'] for j in x]
            a[1].plot(x,y,'-o' if i==0 else '--s',ms=4,color=COLORS[k],label=label if i==0 else None)
    a[1].axhline(1.,lw=1,color='#888888',ls=':')
    a[1].set(xlabel='Nominal change in wall gap (%)',ylabel='Whitened two-body distance',title='Finite curved shells at equal scan budget',yscale='log')
    a[1].legend(frameon=False,fontsize=8,loc='upper left')
    for ax in a:ax.grid(alpha=.2)
    save(f,out/'resolution_witness.png')


def cuts(records,fits,out):
    uv=np.linspace(-.24,.24,120)
    p,q=np.meshgrid(uv,uv,indexing='xy')
    for record in records:
        if not record['qualified']:
            continue
        t=record['truth']
        raw=json.loads((fits/(record['id']+'.json')).read_text())
        f,a=plt.subplots(3,4,figsize=(10,7.65),layout='constrained',sharex=True,sharey=True)
        arm_order=('design_tied','oblique_full','oblique_enriched')
        for k,perpendicular in enumerate((2,1,0)):
            along=[i for i in range(3) if i!=perpendicular]
            xyz=np.tile(t['center'],(p.size,1))
            xyz[:,along]=np.column_stack((p.ravel(),q.ravel()))+np.array(t['center'])[along]
            true=true_material(xyz,t).real.reshape(p.shape)
            matrices=[true]
            for arm in arm_order:
                j=raw['arms'][arm]
                matrices.append(material_at(np.asarray(j['x']),ChartConfig(**j['cfg']),xyz).real.reshape(p.shape))
            for l,value in enumerate(matrices):
                ax=a[k,l]
                h=ax.imshow(value,vmin=1,vmax=12,cmap='viridis',origin='lower',extent=(uv[0],uv[-1],uv[0],uv[-1]))
                if l:
                    ax.contour(uv,uv,true,levels=[3.5],colors='white',linewidths=.7,alpha=.72)
                if k==0:
                    ax.set_title(('Truth','Tied-wall control','Separate walls','Expanded chart')[l])
                if l==0:
                    ax.set_ylabel(('XY','XZ','YZ')[k]+' / $\\lambda_0$')
                if k==2:ax.set_xlabel('Position / $\\lambda_0$')
        f.colorbar(h,ax=a,shrink=.72,label='Re relative permittivity')
        save(f,out/(record['id'][-3:]+'_cuts.png'))


def costs(records,out):
    shells=[r for r in records if r['qualified'] and len(r['truth']['surfaces'])==2 and r['curves']]
    if not shells:
        return
    f,a=plt.subplots(1,len(shells),figsize=(4.1*len(shells),3.3),layout='constrained',squeeze=False)
    for ax,r in zip(a[0],shells):
        for arm in ('high_full','oblique_full','high_enriched','oblique_enriched'):
            c=[v for v in r['curves'] if v['arm']==arm]
            if not c:
                continue
            color=COLORS[list(LABELS).index(arm)]
            ax.plot([v['time_s'] for v in c],[max(v[key+'_sigma'] for key in HELD) for v in c],
                    '-o',ms=3,color=color,label=LABELS[arm]);ax.set_yscale('log')
        ax.axhline(1.253,ls=':',color='#888888')
        ax.set(xlabel='CPU wall seconds incl. initialization',title=r['id'][-3:]);ax.grid(alpha=.2)
    a[0,0].set_ylabel('Worse of the held-out RMS (σ)');a[0,-1].legend(frameon=False,fontsize=7)
    save(f,out/'accuracy_cost.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=OUT/'score/results.json');p.add_argument('--fits',type=Path,default=OUT/'enriched4')
    p.add_argument('--design',type=Path,default=OUT/'design.json');p.add_argument('--witness',type=Path,default=OUT/'ambiguity_inbox.json')
    p.add_argument('--out',type=Path,default=HERE/'figures')
    v=p.parse_args()
    v.out.mkdir(parents=True,exist_ok=True)
    r=json.loads(v.results.read_text())
    performance(r,v.out);resolution(json.loads(v.design.read_text()),json.loads(v.witness.read_text()),v.out)
    cuts(r,v.fits,v.out);costs(r,v.out)
