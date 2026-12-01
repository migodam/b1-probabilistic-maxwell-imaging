"""Render same-scale material and paired independent-unit confidence intervals."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_track import numeric, records
from part1_io import read_json, write_json
from run_track import output_paths
from score_track import _reference, eligible, read_sealed


DISPLAY = {'hard_cie':'Hard-CIE', 'nie':'NIE', 'soft_cie':'Soft-CIE', 'vl_soft_cie':'VL-Soft-CIE',
           'som':'SOM', 'dbim':'DBIM', 'carve':'Carve', 'carve_air':'Carve · air'}
VMAX = 6.5


def _display_id(key):
    if key.startswith('fresnel_'):
        parts = key.split('_', 2)
        return f'{parts[0]}_{parts[1]}\n' + parts[2].replace('__', '\n')
    return key.replace('__','\n') if len(key) > 29 else key


def _material(run, row):
    path, _ = output_paths(run,row['id'],row['arm'])
    with np.load(path,allow_pickle=False) as data:
        return data['candidate_chi'][int(row['candidate_index'])]


def chosen_cases(scores):
    by = {(r['id'],r['arm']):r for r in scores}

    def delta(group, family=None, compare='dbim', worst=False):
        candidates = [r for r in scores if r['arm']=='carve' and r['group']==group and
            (family is None or r.get('shape_family') == family) and
            numeric(r,'rel_l2') is not None and (r['id'],compare) in by and
            numeric(by[r['id'],compare],'rel_l2') is not None]
        if not candidates:
            return None
        return (max if worst else min)(candidates,key=lambda r: numeric(r,'rel_l2')-
                    numeric(by[r['id'],compare],'rel_l2'))['id']

    strong_best = delta('strong_replay')
    strong_worst = delta('strong_replay', worst=True)
    fresh_best = delta('fresh','closed_single_annulus')
    sparse_worst = delta('fresh','sparse_separated_bodies',compare='carve_air',worst=True)
    order = ('strong_best', 'strong_worst', 'fresh_closed_best', 'fresh_sparse_worst_vs_air',
             'austria_eps7', 'large_archived_ring', 'fresnel_2001', 'fresnel_2005')
    ids = (strong_best,strong_worst,fresh_best,sparse_worst,'austria_eps7_400MHz',
           'part2_main_0000__6l__single6lambda_n96', 'fresnel_2001_twodielTM_8f_2GHz__continuous',
           'fresnel_2005_FoamTwinDielTM_8GHz__interleaved')
    return {name:key for name,key in zip(order,ids,strict=True) if key and (key,'carve') in by}


def _axes(ax, material, title, *, cmap='viridis', vmin=0., vmax=VMAX):
    side = round(np.sqrt(material.size))
    grid = material.reshape(side,side)
    artist = ax.imshow(grid,origin='lower',interpolation='nearest',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title,fontsize=8, pad=4)
    clipped = (grid > vmax) | (grid < vmin)
    if np.any(clipped):
        percentage = 100*np.mean(clipped)
        digits = 2 if percentage < .1 else 1
        label = f'|Δχ| > {vmax:g}' if vmin < 0 else f'> {vmax:g}'
        ax.text(.98,.025,f'{label}: {percentage:.{digits}f}%',ha='right',va='bottom',fontsize=6,
                color='white',transform=ax.transAxes,bbox=dict(facecolor='black',alpha=.55,pad=1,edgecolor='none'))
    return artist


def comparison(run, scores, cases, choices, output):
    by = {(r['id'],r['arm']):r for r in scores if r['status']=='SCORED'}
    arms = tuple(arm for arm in DISPLAY if any(r['arm']==arm for r in scores))
    fig, axs = plt.subplots(len(choices), len(arms)+1, figsize=(15.,1.85*len(choices)+.5), squeeze=False,
                           layout='constrained')
    image = None
    for index, (_, key) in enumerate(choices.items()):
        row = cases[key]
        gt, _, _ = _reference(row)
        if gt is not None:
            image = _axes(axs[index,0], gt, 'Synthetic truth')
        else:
            axs[index,0].text(.5,.5,'Chamber data',ha='center',va='center',transform=axs[index,0].transAxes,
                              fontsize=8)
            axs[index,0].set_axis_off()
        axs[index,0].set_xlabel(_display_id(key),fontsize=7)
        if gt is None:
            axs[index,0].text(.5, .22, _display_id(key),ha='center',fontsize=6,transform=axs[index,0].transAxes)
        for col, arm in enumerate(arms,1):
            match = by.get((key,arm))
            if match is None:
                axs[index,col].set_axis_off()
                axs[index,col].set_title(DISPLAY[arm]+' · unavailable',fontsize=7)
                continue
            if gt is not None:
                caption = f'{DISPLAY[arm]}\nL2 {numeric(match,"rel_l2"):.2f} · IoU {numeric(match,"iou"):.2f}'
            else:
                source = numeric(match,'held_source_primary')
                receiver = numeric(match,'held_receiver_res')
                values = [f'{v:.2f}' if v is not None else 'NA' for v in (source,receiver)]
                caption = f'{DISPLAY[arm]}\nTx {values[0]} · Rx {values[1]}'
            image = _axes(axs[index,col], _material(run,match), caption)
    if image is not None:
        fig.colorbar(image, ax=axs, location='right', shrink=.34,label='Electric contrast χ')
    fig.savefig(output / 'materials_same_scale.png', dpi=180)
    plt.close(fig)


def evolution(run, cases, choices, output):
    fig, axs = plt.subplots(len(choices), 7, figsize=(13.5,2.*len(choices)+.45), squeeze=False,
                           layout='constrained')
    image, signed_image = None, None
    for row_index, (_, key) in enumerate(choices.items()):
        _, rec = output_paths(run,key,'carve')
        record = read_json(rec)
        with np.load(rec.with_suffix('.npz'),allow_pickle=False) as arrays:
            raw = arrays['candidate_chi']
        gt, _, _ = _reference(cases[key])
        if gt is not None:
            image = _axes(axs[row_index,0],gt,'Synthetic truth')
        else:
            axs[row_index,0].axis('off')
            axs[row_index,0].text(.5,.52,_display_id(key),ha='center',fontsize=7,transform=axs[row_index,0].transAxes)
        axs[row_index,0].set_xlabel(_display_id(key),fontsize=7)
        selection = next((v for v in record['events'] if v['kind']=='stone_selection'),{})
        stone = selection.get('winner',0)
        image = _axes(axs[row_index,1],raw[stone],selection.get('family','air').replace('_',' ').title())
        candidate_audits = record['audits']
        all_qualified = [r for r in candidate_audits if eligible(r)]
        for stage in range(3):
            subset = [r for r in all_qualified if r['stage'] == stage and r.get('proposal')=='carving']
            ax = axs[row_index,stage+2]
            if subset:
                chosen = min(subset,key=lambda r:r['phi'])
                active = raw[chosen['candidate_index']]
                image = _axes(ax,active,f'Layer {stage+1} · step {chosen.get("auxiliary_step",chosen["step"])}')
            else:
                ax.set_axis_off()
                ax.set_title(f'Layer {stage+1} · no audit',fontsize=8)
        if record['best_index'] is None:
            axs[row_index,5].set_axis_off()
            axs[row_index,6].set_axis_off()
            continue
        valid = raw[record['best_index']]
        image = _axes(axs[row_index,5],valid,f'Selected · Φ {record["phi"]:.3g}')
        signed_image = _axes(axs[row_index,6],valid-raw[stone],'Selected − stone',
                             cmap='RdBu_r',vmin=-VMAX,vmax=VMAX)
    fig.colorbar(image, ax=axs[:,:6],location='right',shrink=.33,label='Electric contrast χ')
    if signed_image is not None:
        fig.colorbar(signed_image,ax=axs[:,6],location='right',shrink=.33,label='Signed change Δχ')
    fig.savefig(output / 'carving_layers.png', dpi=180)
    plt.close(fig)


def interval_chart(stats, output):
    subplots = [('strong_replay','rel_l2','Strong multi-scattering'),
        ('fresh/closed_single_annulus','rel_l2','Fresh single annuli'),
        ('fresh/sparse_separated_bodies','rel_l2','Fresh separated objects'),
        ('large','rel_l2','6λ single-frequency'),
        ('fresnel','held_source_primary','Fresnel · unseen Tx'),
        ('fresnel','held_receiver_res','Fresnel · unseen Rx')]
    fig, axs = plt.subplots(2,3, figsize=(13,6.5),layout='constrained')
    for ax,(group,metric,title) in zip(axs.ravel(),subplots,strict=True):
        subset = {r['baseline']:r for r in stats if r['mode']=='allocated' and r['metric']==metric and r['group']==group}
        arms = [a for a in DISPLAY if a in subset]
        for pos, arm in enumerate(arms):
            row = subset[arm]
            mean = row['difference_mean']
            interval = row.get('mean_ci95')
            if interval:
                ax.hlines(pos,*interval,color='#267189' if mean <= 0 else '#a04828',linewidth=2)
            ax.plot(mean,pos,'o',color='#267189' if mean <=0 else '#a04828',markersize=4)
        ax.axvline(0.,linestyle=':',color='#66777c')
        ax.set_yticks(range(len(arms)),[DISPLAY[a] for a in arms],fontsize=8)
        ax.set_title(title,loc='left',fontsize=10)
        ax.set_xlabel('Carve minus comparator',fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.15)
    fig.savefig(output / 'paired_intervals.png',dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('scores',type=Path)
    parser.add_argument('summary',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    _, roster, _ = read_sealed(args.run)
    scores = [r for r in records(args.scores/'SCORES.csv') if r['mode']=='allocated']
    args.out.mkdir(parents=True,exist_ok=True)
    choices = chosen_cases(scores)
    cases = {r['id']:r for r in roster}
    write_json(args.out/'SELECTION.json',choices)
    comparison(args.run,scores,cases,choices,args.out)
    evolution(args.run,cases,choices,args.out)
    interval_chart(read_json(args.summary/'SUMMARY.json')['pairs'],args.out)


if __name__=='__main__':
    main()
