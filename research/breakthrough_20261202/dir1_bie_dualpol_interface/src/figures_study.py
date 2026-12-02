"""Draw agreed common-scale maps and specimen-level paired effects."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from compare_results import all_data, value
from prepare_observations import TASK, load


NAMES = {'shell':'Closed shell', 'gaussian':'Graded Gaussian', 'sparse':'Separated bodies',
         'ellipse':'Step ellipse', 'corner_gap':'Corners + gap', 'closed_shell':'Closed shells',
         'open_cavity':'Open cavities','angular':'Angular bodies','separated':'Separated bodies'}
ARMS=(('bie','dual','Dual BIE'),('bie','tm','TM BIE'),
      ('soft_cie','dual','Dual Soft-CIE'),('nie','dual','Dual NIE'),('dbim','dual','Dual DBIM'))


def material_axes(ax, path, key='reconstructed_epsilon'):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal',adjustable='box')
    if not path.is_file():
        ax.text(.5,.5,'Incomplete',ha='center',va='center',transform=ax.transAxes,color='.35',size=8)
        return None
    arrays=load(path)
    if key not in arrays:
        return None
    x,y=arrays['x'],arrays['y']
    ex,ey=(x[1]-x[0])/2,(y[1]-y[0])/2
    limits=(x[0]-ex,x[-1]+ex,y[0]-ey,y[-1]+ey)
    return ax.imshow(arrays[key],origin='lower',extent=limits,vmin=1.,vmax=8.,
                     interpolation='nearest',cmap='viridis')


def score_path(root, alias, arm, mode):
    return root/'scored'/alias/f'{arm}_{mode}'/'arrays.npz'


def map_grid(root, aliases, labels, destination, *, truth=True, measured=False):
    count=len(aliases)
    columns=len(ARMS)+int(truth)
    fig,axes=plt.subplots(count,columns,figsize=(2.0*columns+1.0,1.62*count+1.0),squeeze=False)
    fig.subplots_adjust(left=.16,right=.90,top=.95,bottom=.04,hspace=.15,wspace=.085)
    table=all_data(root)
    mappable=None
    for i,(alias,label) in enumerate(zip(aliases,labels,strict=True)):
        if measured and alias.startswith('F01'):
            arms=[('bie','tm',''),('bie','dual',''),('soft_cie','tm',''),('nie','tm',''),('dbim','tm','')]
        else:
            arms=ARMS
        axes[i,0].set_ylabel(label,rotation=0,va='center',ha='right',fontsize=8)
        if truth:
            truth_source=next((p for method,mode,_ in arms
                               if (p:=score_path(root,alias,method,mode)).is_file()),None)
            if truth_source:
                image=material_axes(axes[i,0],truth_source,'truth_epsilon')
                mappable=image if image is not None else mappable
            if i==0:
                axes[i,0].set_title('Reference',fontsize=9)
        for j,(method,mode,name) in enumerate(arms):
            ax=axes[i,j+int(truth)]
            image=material_axes(ax,score_path(root,alias,method,mode))
            mappable=image if image is not None else mappable
            if measured and alias.startswith('F01') and j==1:
                ax.clear()
                ax.axis('off')
                ax.text(.5,.5,'TM only',ha='center',va='center',transform=ax.transAxes,color='.35',size=8)
            if i==0:
                title=ARMS[j][2] if not measured else (('BIE (available pol.)','TM BIE control','Soft-CIE','NIE','DBIM')[j])
                ax.set_title(title,fontsize=9)
            held=value(table,alias,method,mode,'double')
            if held is not None:
                ax.text(.94,.06,f'{100*held:.0f}%',ha='right',va='bottom',color='white',
                        fontsize=7,weight='bold',transform=ax.transAxes,
                        bbox=dict(facecolor='#25202a',alpha=.5,pad=1,edgecolor='none'))
    if mappable is not None:
        colorbar=fig.colorbar(mappable,ax=axes.ravel().tolist(),location='right',fraction=.025,pad=.012)
        colorbar.set_label(r'Relative permittivity $\epsilon_r$',fontsize=8)
    fig.savefig(destination,dpi=155)
    plt.close(fig)


def spectra(root,destination):
    source=root/'spectra'/'historic'/'index.json'
    if not source.exists():
        return
    records=json.loads(source.read_text())
    fig,axes=plt.subplots(2,2,figsize=(10,6.8))
    for ax,r in zip(axes.ravel(),records,strict=True):
        plot_name={'H01':'Closed shell','H03':'Separated bodies','H04':'Step ellipse','H05':'Corners + gap'}
        for n,title,color in [('tm','TM only','#182b44'),('te','TE only','#65807a'),
                              ('fold_a','Mixed A','#bc481b'),('fold_b','Mixed B','#f09c3d')]:
            y=r['sensitivity'][n]['spectrum']
            ax.semilogy(np.arange(1,len(y)+1),np.maximum(y,1e-9),
                        '-',color=color,marker='o',markersize=2.1,label=title)
        ax.axhline(1,ls=':',color='#7f868e')
        ax.set_title(plot_name[r['id']],loc='left',fontsize=11)
        ax.set_xlabel('Shape mode, ordered by singular value')
        ax.set_ylabel('Noise-normalized response')
        ax.grid(True,which='major',alpha=.12)
    axes.ravel()[0].legend(frameon=False,ncol=2,fontsize=8)
    fig.tight_layout(pad=1.4)
    fig.savefig(destination,dpi=170)
    plt.close(fig)


def effects(root,destination):
    input_file=root/'scored'/'comparisons.json'
    if not input_file.is_file():
        return
    result=json.loads(input_file.read_text())
    if 'cohort' not in result:
        return
    cohort=result['cohort']
    fig,axes=plt.subplots(1,2,figsize=(10,5.25),sharey=True)
    entries=cohort['specimen_pairs']
    colors={'closed_shell':'#36698c','open_cavity':'#b26232','angular':'#78528e','separated':'#348475'}
    for ax,metric,title in zip(axes,['material','double'],['Continuous material error','Doubly unseen complex field']):
        for j,r in enumerate(entries):
            effect=r['comparisons']['pixel_envelope'][metric]['difference']
            if effect is not None:
                ax.plot([0,100*effect],[j,j],color=colors[r['family']],lw=1.5,alpha=.8)
                ax.plot(100*effect,j,'o',color=colors[r['family']],ms=4)
        ax.axvline(0,color='#30384a',lw=.8)
        stat=cohort['summaries']['pixel_envelope'][metric]['absolute']
        if stat and stat['low'] is not None:
            mid=100*stat['median']
            ax.errorbar(mid,-1.45,xerr=[[100*(stat['median']-stat['low'])],
                                       [100*(stat['high']-stat['median'])]],fmt='s',color='#0e1c2e',capsize=3)
        ax.set_title(title,loc='left',fontsize=11)
        ax.set_xlabel('Best matched pixel error minus dual BIE\n(percentage points)')
    axes[0].set_yticks([-1.45]+list(range(len(entries))),
                       ['Median (95% interval)']+[f"{r['id']}  {NAMES[r['family']]}" for r in entries],
                       fontsize=8)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(destination,dpi=170)
    plt.close(fig)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',type=Path,default=TASK/'run')
    cli.add_argument('--out',type=Path,default=TASK/'figures')
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    root=args.run
    for file,report,filename in [('historical','H','historic-blind.png'),('fresnel','F','fresnel.png')]:
        manifest=root/'sealed'/f'{file}.json'
        if not manifest.is_file():
            continue
        rows=json.loads(manifest.read_text())
        labels=([NAMES[r['shape']] for r in rows] if report=='H'
                else ['Single cylinder','Two cylinders','Foam + inner','Foam + outer','Foam + twin'])
        map_grid(root,[r['id'] for r in rows],labels,args.out/filename,
                 truth=report=='H',measured=report=='F')
    manifest=root/'sealed'/'cohort.json'
    if manifest.is_file():
        rows=json.loads(manifest.read_text())
        for family in ('closed_shell','open_cavity','angular','separated'):
            chosen=[r for r in rows if r['geometry']['family']==family]
            map_grid(root,[f"{r['id']}_f05" for r in chosen],
                     [f"{r['id']}  {r['geometry']['diameter_waves']:.1f} λ" for r in chosen],
                     args.out/f'fresh-{family}.png')
    spectra(root,args.out/'matched-ports-spectra.png')
    effects(root,args.out/'fresh-paired-effects.png')


if __name__=='__main__':
    main()
