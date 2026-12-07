"""Offline evidence aggregation and same-scale figures from sealed scores."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from geometry import CASES, specimens
from rig import SIGMA, wave_blocks

HERE=Path(__file__).resolve().parent
LABELS={'te':'完整 TE','te_drop':'TE−L','tm':'TM'}
EN={'te':'Full TE','te_drop':'TE−L','tm':'TM'}
COLORS=['#056e89','#bb522d','#7468ae']
BUDGETS=(30,90,180)


def rows():
    loaded={}
    grid=json.loads((HERE/'grid_gate.json').read_text())
    parity=json.loads((HERE/'fixed_material_audit.json').read_text())
    qualified=json.loads((HERE/'qualification.json').read_text())['object']
    for case in CASES:
        for arm in LABELS:
            for budget in BUDGETS:
                path=HERE/'results'/f'{case}_{arm}_{budget}.json'
                if not path.exists():
                    continue
                score=json.loads(path.read_text())
                meta=json.loads((HERE/'sealed'/f'{case}_{arm}.json').read_text())
                seal=np.load(HERE/'sealed'/f'{case}_{arm}.npz')
                n=max(int(key.split('_')[0][4:]) for key in score if key.startswith('grid'))
                mat=score['material']
                h=score[f'grid{n}_te']['aggregate']
                tm=score[f'grid{n}_tm']['aggregate']
                kind=arm.split('_')[0]
                ar_par=parity[f'{case}_{kind}'].values()
                parity_limit=max((max(x['fine_vie_minus_fvm_sigma'],x['vie_last_step_sigma']) for x in ar_par),
                                 default=float('inf'))
                loaded[(case,arm,budget)]={
                    'case':case,'arm':arm,'budget_s':budget,'family':specimens()[case][0],
                    **mat,
                    'train_sigma':float(seal['train_sigma'][BUDGETS.index(budget)]),
                    'train_replay_sigma':score['online_training_replay_sigma'],
                    'snapshot_s':float(seal['actual_snapshot_s'][BUDGETS.index(budget)]),
                    'completed_optimizer_iterations':int(seal['completed_updates'][BUDGETS.index(budget)]),
                    'total_fit_s':meta['total_wall_s'],'cpu_fit_s':meta['process_cpu_s'],
                    'fit_wave_evaluations':meta['wave_evaluations'],'fit_stop':meta['stop'],
                    'fit_peak_bytes':meta['peak_bytes'],
                    'wait_and_scoring_s':score['wall_s'],'cpu_scoring_s':score['cpu_s'],
                    'scoring_peak_bytes':score['peak_bytes'],
                    'h1_TE_cross':h['h1_cross']['sigma'],'h2_TE_cross':h['h2_cross']['sigma'],
                    'h1_TE_cross_absolute_rms':h['h1_cross']['sigma']*SIGMA,
                    'h2_TE_cross_absolute_rms':h['h2_cross']['sigma']*SIGMA,
                    'h1_TE_cross_error_over_signal':h['h1_cross']['noiseless_error_over_signal'],
                    'h2_TE_cross_error_over_signal':h['h2_cross']['noiseless_error_over_signal'],
                    'h1_TE_cross_pass':h['h1_cross']['pass'],'h2_TE_cross_pass':h['h2_cross']['pass'],
                    'empty_h1_TE_cross':score['empty_te']['aggregate']['h1_cross']['sigma'],
                    'empty_h2_TE_cross':score['empty_te']['aggregate']['h2_cross']['sigma'],
                    'h1_TM_mode_mix':tm['h1_cross']['sigma'],'h2_TM_mode_mix':tm['h2_cross']['sigma'],
                    'h1_TM_mode_mix_pass':tm['h1_cross']['pass'],'h2_TM_mode_mix_pass':tm['h2_cross']['pass'],
                    'reference_grid_max_sigma':grid['last_step_max'][f'{case}_{kind}'],
                    'native_parity_status':qualified[case][kind]['status'],
                    'paired_reference_qualified':qualified[case]['paired_qualified'],
                    'parity_and_vie_max_sigma':parity_limit,
                    'candidate_TE_refine_max_sigma':max(score['te_refine_sigma'].values()),
                    'candidate_TM_refine_max_sigma':max(score['tm_refine_sigma'].values()),
                    'D_n_L2':score['interface_reconstructed_common_TE']['D_n_in_relative_l2'],
                    'charge_L2':score['interface_reconstructed_common_TE']['charge_relative_l2'],
                }
    return loaded


def write_summary(loaded):
    fieldnames=list(dict.fromkeys(k for row in loaded.values() for k in row))
    with (HERE/'scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(loaded.values())
    comparative={}
    for budget in BUDGETS:
        comparative[budget]={}
        for arm in LABELS:
            group=[x for x in loaded.values() if x['arm']==arm and x['budget_s']==budget]
            if not group:
                continue
            q=[x for x in group if x['native_parity_status']=='qualified']
            keys=('relative_l2','train_sigma','iou','internal_rms_error','background_false_positive_rms',
                  'background_false_positive_fraction','h1_TE_cross','h2_TE_cross',
                  'h1_TE_cross_error_over_signal','h2_TE_cross_error_over_signal','h1_TM_mode_mix','h2_TM_mode_mix',
                  'D_n_L2','charge_L2','snapshot_s','completed_optimizer_iterations',
                  'total_fit_s','cpu_fit_s','fit_wave_evaluations','wait_and_scoring_s','cpu_scoring_s')
            comparative[budget][arm]={'available':len(group),'grid_qualified':len(q),
                'median':{k:float(np.median([x[k] for x in group])) for k in keys},
                'candidate_TE_grid_qualified':sum(x['candidate_TE_refine_max_sigma']<=.25 for x in q),
                'candidate_TM_grid_qualified':sum(x['candidate_TM_refine_max_sigma']<=.25 for x in q),
                'candidate_TE_refine_max_sigma':max(x['candidate_TE_refine_max_sigma'] for x in group),
                'candidate_TM_refine_max_sigma':max(x['candidate_TM_refine_max_sigma'] for x in group),
                'h1_h2_TE_cross_pass_all':int(sum(x['h1_TE_cross_pass'] and x['h2_TE_cross_pass'] for x in group)),
                'h1_h2_TE_cross_pass_grid_qualified':int(sum(x['h1_TE_cross_pass'] and x['h2_TE_cross_pass']
                                                            and x['candidate_TE_refine_max_sigma']<=.25 for x in q))}

    rng=np.random.default_rng(52644)
    pairing={}
    for budget in BUDGETS:
        pairing[budget]={}
        for other in ('te_drop','tm'):
            matched=[(loaded[case,'te',budget],loaded[case,other,budget])
                     for case in CASES if (case,'te',budget) in loaded and (case,other,budget) in loaded]
            if not matched:
                continue
            eligible=[
                (a,b) for a,b in matched
                if a['native_parity_status']==b['native_parity_status']=='qualified'
                and max(a['candidate_TE_refine_max_sigma'],b['candidate_TE_refine_max_sigma'])<=.25
            ]
            metrics={}
            for label,items in (('all_diagnostic',matched),('qualified_primary',eligible)):
                values={}
                for k in ('relative_l2','iou','h1_TE_cross','h2_TE_cross','D_n_L2','charge_L2'):
                    difference=np.array([b[k]-a[k] for a,b in items])
                    if difference.size==0:
                        continue
                    bootstrap=np.median(rng.choice(difference,(18000,len(difference)),replace=True),axis=1)
                    values[k]={'TE_comparator_difference':float(np.median(difference)),
                               'ci95':np.quantile(bootstrap,[.025,.975]).tolist(),
                               'TE_preferred_count':int(np.count_nonzero(difference<0 if k=='iou' else difference>0))}
                metrics[label]={'count':len(items),'metrics':values}
            pairing[budget][other]=metrics
    (HERE/'score_summary.json').write_text(json.dumps({'arm_medians':comparative,'paired_comparisons':pairing},indent=2)+'\n')


def image_panels(loaded,budget=180):
    selected=[case for case in CASES if any((case,arm,budget) in loaded for arm in LABELS)]
    fig,axes=plt.subplots(len(selected),7,figsize=(13,1.73*len(selected)),layout='constrained',squeeze=False)
    for i,case in enumerate(selected):
        first=True
        for j,arm in enumerate(LABELS):
            if (case,arm,budget) not in loaded:
                continue
            z=np.load(HERE/'results'/f'{case}_{arm}_{budget}.npz')
            if first:
                a=axes[i,0]
                im=a.imshow(z['truth'],origin='lower',vmin=0,vmax=7,cmap='viridis')
                a.set_ylabel(f'{case}\n{specimens()[case][0]}',rotation=0,labelpad=42,va='center')
                first=False
            axes[i,1+j].imshow(z['material'],origin='lower',vmin=0,vmax=7,cmap='viridis')
            diff=axes[i,4+j].imshow(z['material']-z['truth'],origin='lower',vmin=-5,vmax=5,cmap='RdBu_r')
        for a in axes[i]:
            a.set_xticks([]);a.set_yticks([])
    for a,t in zip(axes[0],('CAD',*EN.values(),*(f'{k} − CAD' for k in EN.values())),strict=True):
        a.set_title(t)
    fig.colorbar(im,ax=axes[:,:4],shrink=.35,location='bottom',label='Real contrast')
    fig.colorbar(diff,ax=axes[:,4:],shrink=.35,location='bottom',label='Contrast error')
    fig.savefig(HERE/'materials_same_scale.png',dpi=165)
    plt.close(fig)


def holdout_panels(loaded,budget=180):
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.5),layout='constrained')
    for name,ax,label in zip(('relative_l2','h1_TE_cross','h2_TE_cross'),axes,
                             ('Material relative L²','H1 TE cross-port RMS / σ','H2 TE cross-port RMS / σ'),strict=True):
        for (arm,lab),color in zip(EN.items(),COLORS,strict=True):
            x=[i for i,case in enumerate(CASES) if (case,arm,budget) in loaded]
            values=[loaded[CASES[i],arm,budget][name] for i in x]
            ax.plot(x,values,'o-',color=color,label=lab,lw=1.2)
        ax.set_xticks(range(9),[c[-2:] for c in CASES])
        ax.set(xlabel='Specimen',ylabel=label)
        if 'cross' in name:
            value=[(i,loaded[case,'te',budget]['empty_'+name]) for i,case in enumerate(CASES)
                   if (case,'te',budget) in loaded]
            if value:
                ax.plot(*np.array(value).T,linestyle=':',color='.35',marker='.',label='Empty baseline')
            if name.startswith('h1'):
                ax.legend(frameon=False,fontsize=8)
            n=12 if name.startswith('h1') else 36
            from scipy.stats import chi2
            ax.axhline(np.sqrt(chi2.ppf(.975,2*n)/(2*n)),color='.5',ls='--',lw=1)
            ax.set_yscale('log')
    axes[0].legend(frameon=False)
    fig.savefig(HERE/'held_cross_port.png',dpi=180)
    plt.close(fig)


def interface_panel(loaded,budget=180):
    fig,axs=plt.subplots(3,4,figsize=(12.5,8),layout='constrained')
    for row,case in enumerate(('TEWB01','TEWB04','TEWB07')):
        for (arm,name),color in zip(EN.items(),COLORS,strict=True):
            if (case,arm,budget) not in loaded:
                continue
            z=np.load(HERE/'results'/f'{case}_{arm}_{budget}.npz')
            s=z['interface_ds'].cumsum()
            for key,col in zip(('E_n_in','D_n_in','E_t_in','charge'),range(4),strict=True):
                a=axs[row,col]
                if key=='charge':
                    true=z['interface_truth_P_n_in']-z['interface_truth_P_n_out']
                    recon=z['interface_recon_P_n_in']-z['interface_recon_P_n_out']
                else:
                    true=z[f'interface_truth_{key}'];recon=z[f'interface_recon_{key}']
                if arm=='te':
                    a.plot(s,true.real,color='#25262b',lw=1.3,label='CAD')
                a.plot(s,recon.real,color=color,lw=1.,alpha=.8,label=name)
        axs[row,0].set_ylabel(case)
    for a,t in zip(axs[0],('Re E normal','Re D normal','Re E tangential','Re bound charge'),strict=True):
        a.set_title(t)
    for a in axs[-1]:
        a.set_xlabel('Contour arc l / λ₀')
    axs[0,0].legend(frameon=False,fontsize=8)
    fig.savefig(HERE/'interface_traces.png',dpi=180)
    plt.close(fig)


def phase_panels(loaded,budget=180):
    fig,axs=plt.subplots(3,3,figsize=(9.4,8.5),sharex=True,sharey=True,layout='constrained')
    base=np.load(HERE/'legal'/'te_reference.npz')['empty'][-1]
    blank=wave_blocks(base,1.18)['h2_cross']
    for row,case in enumerate(('TEWB01','TEWB04','TEWB07')):
        for col,((arm,name),color) in enumerate(zip(EN.items(),COLORS,strict=True)):
            ax=axs[row,col]
            if (case,arm,budget) not in loaded:
                continue
            z=np.load(HERE/'results'/f'{case}_{arm}_{budget}.npz')
            n=max(int(k.split('_')[0][4:]) for k in z.files if k.startswith('grid'))
            target=(z['te_target_f1.18_h2_cross']-blank)/SIGMA
            clean=(z['te_target_clean_f1.18_h2_cross']-blank)/SIGMA
            pred=(z[f'grid{n}_te_f1.18_h2_cross']-blank)/SIGMA
            ax.plot(np.stack((clean.real,pred.real)),np.stack((clean.imag,pred.imag)),
                    color=color,lw=.7,alpha=.28)
            ax.scatter(target.real,target.imag,facecolors='none',edgecolors='.5',s=14,label='Noisy H2')
            ax.scatter(clean.real,clean.imag,c='#303134',alpha=.68,s=9,label='Independent clean')
            ax.scatter(pred.real,pred.imag,c=color,s=11,marker='x',label='Predicted')
            ax.axhline(0,color='.86',lw=.6,zorder=0)
            ax.axvline(0,color='.86',lw=.6,zorder=0)
            ax.set_aspect('equal',adjustable='box')
            if col==0:
                ax.set_ylabel(f'{case}  ·  Im / σ')
            if row==0:
                ax.set_title(name)
            if row==2:
                ax.set_xlabel('Re / σ')
    axs[0,0].legend(frameon=False,fontsize=7,loc='lower left')
    fig.suptitle('H2 cross-polarized wave after subtracting the independently measured empty field')
    fig.savefig(HERE/'h2_cross_complex_plane.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    loaded=rows()
    if loaded:
        write_summary(loaded)
        image_panels(loaded)
        holdout_panels(loaded)
        interface_panel(loaded)
        phase_panels(loaded)
