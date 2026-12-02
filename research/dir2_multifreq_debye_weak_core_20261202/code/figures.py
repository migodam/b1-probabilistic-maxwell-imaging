"""Generate fixed-color material atlas and independent-host figures after scoring."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from contract import ARMS, SCORE_F, VIEW_NAMES

ALT = ['Ind.', 'Hop', 'Joint flat', 'Debye-1', 'Debye-2', 'Low→Debye-2']
PALETTE = ['#636b74','#486581','#315274','#9c5f7d','#163b9b','#c66a32']
EXTENT = [-90,90,-90,90]


def dataset_row(rows, label, view, arm):
    return next(r for r in rows if r['id']==label and r['view']==view and r['arm']==arm)


def atlas_page(name, page, groups, rows, reference, prediction, output):
    part = groups[page*11:(page+1)*11]
    fig, ax = plt.subplots(len(part),7,figsize=(12.0, len(part)*1.22),
                           sharex=True,sharey=True)
    for j,row in enumerate(part):
        label = row['id']
        with np.load(reference/f'{label}_material.npz',allow_pickle=False) as p:
            truth, shell, core = p['contrast'][SCORE_F], p['shell'], p['core']
        snapshots = [(truth,None)]
        for arm in ARMS:
            with np.load(prediction/f'{label}_{name}_{arm}.npz',allow_pickle=False) as p:
                gated = int(dataset_row(rows,label,name,arm)['detected'])
                snapshots.append((p['contrast'][SCORE_F],p['candidate_mask'] if gated else None))
        for i,(field,mask) in enumerate(snapshots):
            image = ax[j,i].imshow(field.real,vmin=0,vmax=6.5,origin='lower',
                                   extent=EXTENT,cmap='magma',interpolation='nearest')
            if np.max(shell)>.5:
                ax[j,i].contour(shell, [.5], colors='white', linewidths=.35, extent=EXTENT, origin='lower')
            if np.max(core)>.5:
                ax[j,i].contour(core, [.5], colors='#25efe7',linewidths=.6,extent=EXTENT,origin='lower')
            if mask is not None and mask.any():
                ax[j,i].contour(mask.astype(float), [.5], colors='#ffe22e', linewidths=.55,
                                extent=EXTENT,origin='lower')
            ax[j,i].set_xticks([])
            ax[j,i].set_yticks([])
        ax[j,0].set_ylabel(f"H{row['host_index']+1:02d} {'+' if row['positive'] else '−'}",
                           rotation=0,ha='right',va='center',fontsize=8)
    for i,title in enumerate(['Reference']+ALT):
        ax[0,i].set_title(title,fontsize=9)
    fig.subplots_adjust(left=.085,right=.92,bottom=.03,top=.945,hspace=.10,wspace=.06)
    cax=fig.add_axes([.93,.13,.016,.74])
    fig.colorbar(image,cax=cax,label='Re(relative permittivity contrast)')
    fig.suptitle(f'{name} · 1.18 GHz · cyan reference core, yellow alarm footprint',fontsize=12)
    temporary=output/f'atlas_{name}_{page+1}.pending.png'
    fig.savefig(temporary,dpi=138,facecolor='white')
    plt.close(fig)
    temporary.replace(output/f'atlas_{name}_{page+1}.png')
    return f'{name}-{page+1}'

def atlas(groups, rows, reference, prediction, output, workers):
    def complete(name,page):
        path=output/f'atlas_{name}_{page+1}.png'
        if not path.exists():
            return False
        try:
            plt.imread(path)
            return True
        except (OSError, ValueError):
            return False
    tasks=[(name,page,groups,rows,reference,prediction,output)
           for name in VIEW_NAMES for page in range(2) if not complete(name,page)]
    if workers==1:
        for t in tasks:
            print(atlas_page(*t),flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as p:
        pending=[p.submit(atlas_page,*t) for t in tasks]
        for task in as_completed(pending):
            print(task.result(),flush=True)


def channel_figures(groups, rows, reference, prediction, output):
    positives = [r for r in rows if int(r['positive']) and r['view']=='full05' and r['arm']=='dual']
    best = max(positives,key=lambda r:(float(r['iou_gated']),-float(r['physical_contrast_relative_error'])))
    hardest = max([r for r in positives if int(r['hard'])],key=lambda r:float(r['physical_contrast_relative_error']))
    false_alarm = max([r for r in rows if not int(r['positive']) and r['arm']=='dual'],
                      key=lambda r:float(r['score'])-float(r['threshold']))
    exhibit = {}
    arm_indices = {a:i for i,a in enumerate(ARMS)}
    for key, row in [('best_observed_overlap',best),('hard_spectral_case',hardest),('paired_negative',false_alarm)]:
        tag, view, cluster = row['id'], row['view'], int(row['cluster'])
        exhibit[key] = {'id':tag,'view':view,'cluster':cluster}
        with np.load(reference/f'{tag}_material.npz') as p:
            acquired = p['parameters']; shell=p['shell']; core=p['core']
        fields = [acquired]
        arms = ['single','dual','dual_staged']
        for a in arms:
            with np.load(prediction/f'{tag}_{view}_{a}.npz') as p:
                fields.append(p['params'])
        bounds = [(3,9), (0,6), (0,.7)]
        labels = [r'$\epsilon_\infty$',r'$\sum\Delta\epsilon$',r'$\sigma$ (S/m)']
        fig, axes = plt.subplots(3,4,figsize=(10.5,7.5),sharex=True,sharey=True,layout='constrained')
        for j in range(3):
            for i,z in enumerate(fields):
                display = z[j]+(3 if j==0 else 0)
                canvas = axes[j,i].imshow(display,extent=EXTENT,origin='lower',
                                          vmin=bounds[j][0],vmax=bounds[j][1],cmap=('magma','viridis','cividis')[j])
                axes[j,i].contour(shell,[.5],colors='white',linewidths=.45,extent=EXTENT,origin='lower')
                if core.max()>.5:
                    axes[j,i].contour(core,[.5],colors='#25efe7',linewidths=.7,extent=EXTENT,origin='lower')
                axes[j,i].set_xticks([])
                axes[j,i].set_yticks([])
            fig.colorbar(canvas,ax=list(axes[j]),fraction=.035,pad=.012,label=labels[j])
        for ax,title in zip(axes[0],['Reference']+[ALT[arm_indices[k]] for k in arms]):
            ax.set_title(title)
        fig.suptitle(f'H{cluster+1:02d} · {view} · {key.replace("_"," ")}')
        fig.savefig(output/f'channels_{key}.png',dpi=155,facecolor='white')
        plt.close(fig)
    return exhibit


def roc_plot(rows, summary, output):
    fig,axes = plt.subplots(2,2,figsize=(9.8,8),layout='constrained')
    for ax, view in zip(axes.ravel(),VIEW_NAMES,strict=True):
        ax.axline((0,0),(1,1),color='#bbbbbb',lw=.9,ls='--')
        for i,a in enumerate(ARMS):
            group = [r for r in rows if r['arm']==a and r['view']==view]
            y = np.array([int(r['positive']) for r in group],bool)
            scores = np.array([float(r['score']) for r in group])
            cut = np.r_[np.inf,np.sort(np.unique(scores))[::-1],-np.inf]
            fpr = (scores[~y,None] >= cut).mean(axis=0)
            tpr = (scores[y,None] >= cut).mean(axis=0)
            ax.plot(fpr,tpr,color=PALETTE[i],lw=1.4,label=f'{ALT[i]}  {summary["by_view"][view][a]["roc_auc"]:.2f}')
            r = summary['by_view'][view][a]
            ax.scatter(r['fpr'],r['tpr'],s=18,color=PALETTE[i],edgecolor='white',linewidth=.3,zorder=4)
        ax.set(xlabel='False positive rate (6 negative hosts)',ylabel='True positive rate (16 positive hosts)',
               title=view,xlim=(-.025,1.025),ylim=(-.025,1.045))
        ax.legend(fontsize=7,loc='lower right',frameon=False)
    fig.suptitle('ROC by acquisition condition · dots mark the frozen DEV threshold')
    fig.savefig(output/'roc_by_view.png',dpi=165,facecolor='white')
    plt.close(fig)


def interval_plot(summary, output):
    selection = ('roc_auc','physical_contrast_relative_error','iou_gated','field_held_clean')
    panel_names = ('ROC-AUC','Magnitude of complex contrast error / reference',
                   'Detection-gated IoU','Cross-held weighted complex field NRMSE')
    title = 'One point per arm · independent-host 95% bootstrap intervals · four paired views'
    data = summary['four_view_equal_weight']
    fig,axes = plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
    for key, label, ax in zip(selection,panel_names,axes.ravel(),strict=True):
        for i,a in enumerate(ARMS):
            point = data[a][key]['mean']
            L,H = data[a][key]['ci_95']
            ax.scatter(point,i,color=PALETTE[i],s=23)
            ax.hlines(i,L,H,color=PALETTE[i],lw=2)
        ax.set_yticks(range(len(ARMS)),ALT)
        ax.invert_yaxis()
        ax.set_title(label,fontsize=9)
        ax.grid(axis='x',alpha=.18)
    fig.suptitle(title,fontsize=12)
    fig.savefig(output/'independent_host_intervals.png',dpi=165,facecolor='white')
    plt.close(fig)


def dev_mechanism(physics, output):
    if not physics.exists():
        return
    data = json.loads(physics.read_text())
    f, axes = plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    names = ('frequency_free','flat','single','dual')
    wide = .19
    for i,name in enumerate(names):
        modes = [case['view']['full05']['whole_band_and_individual'][name] for case in data]
        x = np.arange(len(data))+(i-1.5)*wide
        axes[0].bar(x,[m['min_angle_deg'] for m in modes],wide,label=name)
        axes[1].bar(x,[m['fine_exact_core_projected_d'] for m in modes],wide,label=name)
    for ax in axes:
        ax.set_xticks(np.arange(len(data)),['DEV-1','DEV-2','DEV-4'])
    axes[0].set(ylabel='Minimum principal angle (degrees)')
    axes[1].axhline(2.486,color='black',lw=1,ls=':',label='Pre-set known-direction d=2.486')
    axes[1].set(ylabel='Projected exact weak-core distance (whitened)')
    axes[1].legend(frameon=False,fontsize=7)
    f.suptitle('Local material and geometry nuisance audit · 5% full ring')
    f.savefig(output/'development_weak_subspace.png',dpi=165,facecolor='white')
    plt.close(f)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('reference','prediction','scores','dev','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--atlas-only',action='store_true')
    p.add_argument('--workers',type=int,default=3)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    groups = sorted(json.loads((a.reference/'labels.json').read_text()),
                    key=lambda r:(r['host_index'],not r['positive']))
    rows = list(csv.DictReader((a.scores/'signed_scores.csv').open()))
    summary = json.loads((a.scores/'summary.json').read_text())
    if not a.atlas_only:
        interval_plot(summary,a.output)
        roc_plot(rows,summary,a.output)
        dev_mechanism(a.dev,a.output)
        samples = channel_figures(groups,rows,a.reference,a.prediction,a.output)
        (a.output/'exhibits.json').write_text(json.dumps(samples,indent=2)+'\n')
    atlas(groups,rows,a.reference,a.prediction,a.output,a.workers)
