"""Condition-wise tables; the independent unit is always the material."""
import itertools, json
import numpy as np
from settings import EV,HERE
from io_utils import read,save
from collections import defaultdict
H1='h1_noisy_contrast_relative'
H2='h2_noisy_contrast_relative'
METRICS=['rel_l2',H1,H2,'iou_30','fine_rel_l2','target_interior_rel_l2','background_rms','volume_ratio_30',
         'h1_clean_contrast_relative','h2_clean_contrast_relative','h1_noisy_over_sigma','h2_noisy_over_sigma',
         'h1_clean_over_sigma','h2_clean_over_sigma','h1_noisy_relative','h2_noisy_relative',
         'logdet_truth','logdet_truth_static_sigma','logdet_empty','trace_truth','grid_mismatch_sigma',
         'tol_mismatch_sigma','decision_s','fit_s','end_to_end_s','nfev','rel_l2_at8']

def panels():
    yield 'open',read(EV/'objects.csv')
    yield 'long',read(EV/'long.csv')+read(EV/'additional.csv')
    yield 'cavity',read(HERE/'cavity/objects.csv')+read(HERE/'cavity/empty_pad.csv')

def grouped(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[int(r['k']),int(r['budget_s']),r['arm'],int(r['snr'])].append(r)
    return groups

def summarize(rows,panel):
    groups=grouped(rows)
    stat=[]
    for (k,t,a,s),g in groups.items():
        assert len(g)==len(set(r['target'] for r in g))==6
        record=dict(panel=panel,k=k,budget_s=t,arm=a,snr=s,n=len(g),on_time=sum(r['acquisition_ok'] for r in g))
        for col in METRICS:
            if col in g[0]:record[col]=np.median([r[col] for r in g])
        stat.append(record)
    return stat

def pair(rows,panel):
    by={(r['target'],r['snr'],r['arm'],r['k'],r['budget_s']):r for r in rows}
    targets=sorted({r['target'] for r in rows})
    stats=[];individual=[];loo=[]
    sels=sorted({(int(r['k']),int(r['budget_s']),r['arm']) for r in rows})
    t0=max(r[1] for r in sels)
    # Each comparison uses one set of signs across SNR and multiple paired responses.
    signs=np.array(list(itertools.product((-1.,1.),repeat=len(targets))))
    for k,t,a in sels:
        if a not in ('cl','roi','oracle','empty_pad','empty','archive'):continue
        for kr,tr,b in sels:
            if b not in ('random','empty','empty_pad','archive','oracle'):continue
            if (kr,tr)!=(k,t) and (kr,tr)!=(24,t0):continue
            if a==b and k==kr and t==tr:continue
            if a not in ('cl','roi') and not (b=='empty' and tr==t0 and kr==24):continue
            if b=='empty_pad' and (kr,tr)!=(k,t):continue
            if b=='oracle' and (kr,tr)!=(k,t):continue
            ident=dict(panel=panel,k=k,budget_s=t,arm=a,ref_k=kr,ref_s=tr,ref_arm=b)
            idx=METRICS[:6]+['h1_clean_contrast_relative','h2_clean_contrast_relative',
                  'logdet_truth','logdet_truth_static_sigma','trace_truth']
            if panel!='cavity':idx+=['rel_l2_at8']
            logs=[];ok=[];all_valid=True
            for target in targets:
                pairs=[];flags=[]
                for snr in (70,80):
                    new=by[target,snr,a,k,t];ref=by[target,snr,b,kr,tr]
                    valid=all(r['acquisition_ok'] and not r['fit_late'] for r in (new,ref))
                    all_valid=all_valid and valid
                    z=np.array([ref[m]-new[m] if m=='iou_30' else np.log(new[m]/ref[m]) for m in idx])
                    assert np.isfinite(z).all()
                    pairs.append(z)
                    passes=[bool(valid and max(z[:3])<=np.log1p(eps) and z[3]<=(.02 if eps else 0))
                            for eps in (0,.05,.10)]
                    flags.append(passes)
                    individual.append(dict(**ident,target=target,snr=snr,valid=valid,
                        **{m+'_ratio':np.exp(z[i]) for i,m in enumerate(idx) if m!='iou_30'},
                        iou_loss=z[3],pass0=passes[0],pass5=passes[1],pass10=passes[2]))
                logs.append(pairs);ok.append(flags)
            logs=np.array(logs);both=np.all(ok,axis=1)
            d=logs.mean(axis=1)
            mu=d.mean(axis=0)
            p=np.mean(signs@d/len(targets)<=mu+1.e-14,axis=0)
            del1=np.stack([np.delete(d,i,axis=0).mean(0) for i in range(len(targets))])
            ratios={m+'_ratio':np.exp(mu[i]) for i,m in enumerate(idx) if m!='iou_30'}
            for i,target in enumerate(targets):
                loo.append(dict(**ident,omitted=target,l2_ratio=np.exp(del1[i,0]),
                    h1_ratio=np.exp(del1[i,1]),h2_ratio=np.exp(del1[i,2]),iou_loss=del1[i,3]))
            stats.append(dict(**ident,all_valid=all_valid,**ratios,iou_loss=mu[3],exact_p=p[0],
                wins6=(d[:,0]<0).sum(),wins12=(logs[:,:,0]<0).sum(),
                h1_wins6=(d[:,1]<0).sum(),h2_wins6=(d[:,2]<0).sum(),
                loo_min=np.exp(del1[:,0].min()),loo_max=np.exp(del1[:,0].max()),
                pass0=both[:,0].sum(),pass5=both[:,1].sum(),pass10=both[:,2].sum(),
                pass5_70=sum(o[0][1] for o in ok),pass5_80=sum(o[1][1] for o in ok),
                pass5_material=(logs[:,:,0].max(axis=1)<=np.log(1.05)).sum(),
                pass5_h1=(logs[:,:,1].max(axis=1)<=np.log(1.05)).sum(),
                pass5_h2=(logs[:,:,2].max(axis=1)<=np.log(1.05)).sum(),
                pass5_iou=(logs[:,:,3].max(axis=1)<=.02).sum()))
    return stats,individual,loo

def main():
    stats=[]; pairs=[];loo=[];summary=[]
    for panel,rows in panels():
        summary+=summarize(rows,panel)
        s,p,l=pair(rows,panel)
        stats+=s;pairs+=p;loo+=l
        for r in s:
            if r['arm']=='cl' and r['ref_k']==24 and r['ref_arm'] in ('empty','random','empty_pad','archive'):
                print(panel,r['k'],r['budget_s'],r['ref_arm'],
                      *[round(r[k],4) for k in ('rel_l2_ratio',H1+'_ratio',H2+'_ratio','iou_loss','exact_p',
                         'loo_min','loo_max','wins6','pass5')])
    save(EV/'summary.csv',summary)
    save(EV/'paired.csv',stats)
    save(EV/'paired_individual.csv',pairs)
    save(EV/'leave_one_out.csv',loo)
if __name__=='__main__':main()
