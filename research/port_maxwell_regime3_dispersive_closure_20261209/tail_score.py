"""Leave one complete RLC device out. Repeats share a device and a weight."""
import csv
import json
from pathlib import Path
import numpy as np
from tail_run import CAPS, F, HERE, REPS, WORK, iq_input, resistor_fixture

FEATURES=('raw_hold','third_arm','slope_fF','passivity_S','combined')
TABLE=HERE/'evidence'
EPS=np.finfo(float).eps


def save_csv(name,rows):
    with (TABLE/name).open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def roc(neg,pos):
    # Pairwise AUC includes half-credit for ties, including all-zero detectors.
    delta=pos[:,None]-neg[None,:]
    area=float(np.mean((delta>0)+.5*(delta==0)))
    points=[]
    for level in np.r_[np.inf,np.unique(np.r_[neg,pos])[::-1],-np.inf]:
        points.append((float(level),float(np.mean(neg>level)),float(np.mean(pos>level))))
    return area,points


def main():
    case_scores={};raw_rows=[];max_equal=0.
    for n in (2,4):
        for j in range(3):
            case=f'n{n}_dut{j+1}'
            path=WORK/f'tail_{case}.npz'
            with np.load(path) as z:
                scores=z['scores'];labs=z['labels'];diagnostics=z['audits']
                max_equal=max(max_equal,float(abs(z['equal_observation_max']).max()))
                true=resistor_fixture(F,n,j,True)
                bg=resistor_fixture(F,n,j,False)
                vals={}
                for v,(rep,c,mode),audit in zip(scores,labs,diagnostics):
                    scenario='state_dependent' if mode else ('common' if c else 'normal')
                    vals[scenario,int(c),int(rep)]=v
                    cu=0 if mode else c
                    estimate=z[f'target_est_r{rep}_c{cu}'];est_bg=z[f'bg_est_r{rep}']
                    # fit_delta includes only observable baseline estimate. Truth is used here for scoring.
                    fit_delta=estimate-est_bg
                    norm=lambda w:np.linalg.norm(w,axis=(1,2))
                    def diff(true_delta):
                        return float(np.max(norm(fit_delta-true_delta)/norm(true_delta)))
                    raw_rows.append(dict(device=case,ports=n,rep=rep,tail_ff=c,scenario=scenario,
                             **dict(zip(FEATURES[:4],v)),
                             worst_bare_difference_relative=diff(true-bg),
                             worst_effective_difference_relative=diff(true+iq_input(n,cu)-bg),
                             bg_competing=int(audit[0]),target_competing=int(audit[3]),
                             bg_fit_unsuccessful=int(audit[2]),target_fit_unsuccessful=int(audit[5])))
                case_scores[case]=vals
    save_csv('tail_scores.csv',raw_rows)
    folded={};thresholds=[]
    for case,vals in case_scores.items():
        train=np.stack([other['normal',0,r] for oid,other in case_scores.items() if oid!=case for r in range(REPS)])
        med=np.median(train,axis=0)
        mad=1.4826*np.median(abs(train-med),axis=0)
        scale=np.maximum(mad,1e-12*np.maximum(1.,abs(med)))
        def feat(x):
            z=(x-med)/scale
            return np.concatenate((z,np.max(z,axis=-1,keepdims=True)),axis=-1)
        levels=np.quantile(feat(train),.95,axis=0,method='higher')
        for k,feature in enumerate(FEATURES):
            thresholds.append(dict(held_device=case,train_devices=5,train_noise_repeats=REPS,
                        metric=feature,train_null_median='' if k==4 else med[k],
                        train_robust_scale='' if k==4 else scale[k],train_standardized_threshold=levels[k],
                        train_alarm_fraction=float(np.mean(feat(train)[:,k]>levels[k]))))
        for key,v in vals.items():
            folded[case,*key]=feat(v)-levels
    save_csv('tail_thresholds.csv',thresholds)
    folds=list(case_scores);summary=[];points=[];held=[]
    for (case,scenario,c,rep),v in folded.items():
        held.append(dict(device=case,scenario=scenario,tail_ff=c,rep=rep,**dict(zip(FEATURES,v))))
    save_csv('tail_fold_scores.csv',held)
    for scenario in ('common','state_dependent','equal_passive_material'):
        for c in CAPS[1:]:
            for k,name in enumerate(FEATURES):
                if scenario=='equal_passive_material':
                    positive='common';neg_scenario,neg_c='common',c
                else:
                    positive=scenario;neg_scenario,neg_c='normal',0
                pos=np.array([[folded[o,positive,c,r][k] for r in range(REPS)] for o in folds])
                neg=np.array([[folded[o,neg_scenario,neg_c,r][k] for r in range(REPS)] for o in folds])
                auc,curve=roc(neg.ravel(),pos.ravel())
                fpr=np.mean(neg>0,axis=1);tpr=np.mean(pos>0,axis=1)
                row=dict(scenario=scenario,tail_ff=c,metric=name,auc=auc,fpr=float(fpr.mean()),
                         tpr=float(tpr.mean()),false_alarms=int((neg>0).sum()),hits=int((pos>0).sum()),
                         negative_devices=6,positive_devices=6,sessions_per_device=REPS,
                         negative_devices_majority_alarm=int(np.sum(fpr>.5)),
                         positive_devices_majority_alarm=int(np.sum(tpr>.5)),
                         neg_device_alarm_fractions='|'.join(map(str,fpr)),
                         pos_device_alarm_fractions='|'.join(map(str,tpr)))
                summary.append(row)
                for l,fp,tp in curve:
                    points.append(dict(scenario=scenario,tail_ff=c,metric=name,
                                  operating_offset=l,fpr=fp,tpr=tp))
    save_csv('tail_roc_summary.csv',summary)
    save_csv('tail_roc_points.csv',points)
    (TABLE/'tail_run.json').write_text(json.dumps(dict(independent_devices=6,frequencies=len(F),
                          receiver_noise_directions=REPS,unique_scenarios_per_noise=9,
                          max_passive_equal_pair_raw_wave_gap=max_equal,
                          input_complex_diag_rms=1e-4,input_complex_offdiag_rms=1e-4/np.sqrt(2),
                          scoring='unseen device; >training null 95%-higher quantile; AUC pairwise with ties',
                          raw_state_archives=str(Path('.artifacts')/HERE.name/'tail')),
                          indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.0),layout='constrained')
    for ax,sc,title in zip(axes,('common','state_dependent','equal_passive_material'),
                        ('Same-plane tail, fixed RLC library','Third-arm-only fault','Same-plane tail vs passive material twin')):
        for name,color,label in zip(FEATURES,['#2e6f9b','#c46926','#3e8663','#777774','#723b83'],
                                    ['Held waves','Third arm','Admittance slope','Passivity','Combined']):
            curr=[p for p in points if p['scenario']==sc and p['tail_ff']==100 and p['metric']==name]
            ax.plot([c['fpr'] for c in curr],[c['tpr'] for c in curr],color=color,lw=1.6,label=label)
            operating=next(r for r in summary if r['scenario']==sc and r['tail_ff']==100 and r['metric']==name)
            marker=dict(zip(FEATURES,('o','s','^','x','D')))[name]
            style={'color':color} if marker=='x' else {'facecolor':'white','edgecolor':color}
            ax.scatter(operating['fpr'],operating['tpr'],marker=marker,s=32,linewidth=1.4,zorder=5,**style)
        ax.plot([0,1],[0,1],'--',color='#666666',lw=.8)
        ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),aspect='equal',title=title,xlabel='False-alarm rate')
    axes[0].set_ylabel('Detection rate')
    fig.suptitle('100 fF shunt | Six held-out RLC devices, four noise repeats per device',fontsize=14)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncol=5,frameon=False)
    fig.savefig(TABLE/'tail_roc_100ff.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    main()
