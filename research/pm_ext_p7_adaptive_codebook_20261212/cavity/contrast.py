"""Post-seal paired checks using the main protocol. Each object contributes one independent sign."""
from core import *
import csv
from itertools import product
from score_window import save_csv

def summarize(output):
    rows=[]
    for file in ('objects.csv','empty_pad.csv'):
        with (output/file).open() as src:
            rows+=list(csv.DictReader(src))
    by={(p['target'],int(p['snr']),int(p['k']),int(p['budget_s']),p['arm']):p for p in rows}
    names=sorted({r['target'] for r in rows})
    assert len(names)==6
    stats=[];pairs=[]
    metrics=('rel_l2','iou_30','h1_noisy_contrast_relative','h2_noisy_contrast_relative',
             'fine_rel_l2','inside_rel_l2_30','bg_rms_30','h1_clean_contrast_relative',
             'h2_clean_contrast_relative','logdet_truth')
    for k,budget in SLOTS:
        for other,ko,to in [('empty',24,12),('random',24,12),('empty_pad',k,budget)]+(
                                     [('empty',k,budget),('random',k,budget)] if k!=24 else []):
            delta=[]
            pass_both={eps:[] for eps in (0,.05,.10)}
            win=0
            effects=[]
            for target in names:
                diffs=[];joint={eps:[] for eps in pass_both}
                for snr in SNRS:
                    c=by[target,snr,k,budget,'cl']
                    ref=by[target,snr,ko,to,other]
                    valid=c['acquisition_ok']==ref['acquisition_ok']=='True' and c['fit_late']==ref['fit_late']=='False'
                    logratios=np.array([(float(ref[m])-float(c[m])) if m=='iou_30' else np.log(float(c[m])/float(ref[m])) for m in metrics])
                    diffs.append(logratios)
                    one=dict(target=target,snr=snr,k=k,budget_s=budget,ref_arm=other,ref_k=ko,ref_s=to,
                             on_time=valid,iou_loss=logratios[1])
                    one.update({m+'_ratio':np.exp(logratios[i]) for i,m in enumerate(metrics) if m!='iou_30'})
                    for eps in pass_both:
                        # Vary the three error ceilings. Retain 0.02 IoU slack at 10%, 0 for strict.
                        ok=bool(valid and max(logratios[[0,2,3]])<=np.log1p(eps) and logratios[1]<=(.02 if eps else 0))
                        joint[eps].append(ok)
                        one[f'pass_{int(100*eps)}']=ok
                    pairs.append(one)
                    effects.append(logratios)
                for eps in pass_both:
                    pass_both[eps].append(all(joint[eps]))
                delta.append(np.mean(diffs,axis=0))
            delta=np.array(delta)
            signs=np.array(list(product((-1,1),repeat=6)))
            pooled=delta.mean(axis=0)
            effects=np.array(effects)
            exact=np.mean((signs@delta[:,0])/6<=pooled[0]+1e-14)
            leave=np.array([np.delete(delta,i,axis=0).mean(axis=0) for i in range(6)])
            stats.append(dict(k=k,budget_s=budget,ref_arm=other,ref_k=ko,ref_s=to,
                              l2_wins6=int((delta[:,0]<0).sum()),l2_wins12=int((effects[:,0]<0).sum()),
                              exact_lower_tail=exact,loo_min=np.exp(leave[:,0].min()),loo_max=np.exp(leave[:,0].max()),
                              iou_loss=pooled[1],**{m+'_ratio':np.exp(pooled[i]) for i,m in enumerate(metrics) if m!='iou_30'},
                              **{f'pass_both_{int(100*eps)}':sum(v) for eps,v in pass_both.items()}))
    save_csv(output/'cavity_contrasts.csv',stats)
    save_csv(output/'cavity_pairs.csv',pairs)
if __name__=='__main__':
    summarize(HERE if len(sys.argv)==1 else Path(sys.argv[1]))
