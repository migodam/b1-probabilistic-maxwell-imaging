"""One independent sign per object, exact enumeration and joint two-SNR tests."""
from common import *
from itertools import product
import csv
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def index(data):
    return {(r['target'],int(r['snr']),int(r['k']),r['arm']):r for r in data}
def f(r,n):return float(r[n])
def gmean(z):return np.exp(np.mean(np.log(z)))
def comparisons():
    for k in KS:
        for arm in ('serial','async','oracle'):
            for refarm in ('empty','fi','random'):
                yield arm,k,refarm,k
                if k!=24 and arm!='oracle':yield arm,k,refarm,24
    for a,b in (('serial','exploit'),('serial_bias','serial'),('exploit_bias','exploit'),
                ('serial_bias','exploit_bias'),('async','serial')):
        yield a,24,b,24
PRIMARY=('rel_l2','h1_noisy_contrast_relative','h2_noisy_contrast_relative')
RATIO=(*PRIMARY,'h1_clean_contrast_relative','h2_clean_contrast_relative','fine_rel_l2',
       'inside_rel_l2_30','bg_rms_30','core_ratio','core_relative_l2','centroid_error',
       'peak_error','local_fisher','local_snr','matched_wave_snr','roi_fisher_trace',
       'roi_trace_snr','electric_share','field_roi','logdet_truth','roi_var','translation_rms_bound_steps')
DIFF=('iou_30','fpr','fdp','n_missed','core_abs_error')
def summarize(lookup,planned=None):
    summary=[];paired=[]
    for arm,k,refarm,rk in (comparisons() if planned is None else planned):
        d=[];p=[];deltas=[]
        for name in NAMES:
            z=[];ok=[];w=[]
            for snr in SNRS:
                a=lookup[name,snr,k,arm]
                b=lookup[name,snr,rk,refarm]
                valid=all(r[key]=='True' for key in ('acquisition_ok','converged') for r in (a,b))
                ratios=np.array([f(a,m)/f(b,m) for m in RATIO])
                diffs=np.array([f(a,m)-f(b,m) for m in DIFF])
                gate=np.array([valid and max(ratios[:3])<=1+eps and diffs[0]>=(-.02 if eps else 0)
                               for eps in (0,.05,.10)])
                z.append(ratios);w.append(diffs);ok.append(gate)
                data=dict(arm=arm,k=k,ref_arm=refarm,ref_k=rk,target=name,snr=snr,valid=valid,
                          pass_both0=gate[0],pass_both5=gate[1],pass_both10=gate[2],
                          notable=(max(ratios[:3])>1.10 or diffs[0]<-.05),
                          severe=max(ratios[:3])>1.50)
                data.update({m+'_ratio':v for m,v in zip(RATIO,ratios)})
                data.update({m+'_diff':v for m,v in zip(DIFF,diffs)})
                paired.append(data)
            d.append(np.log(z).mean(axis=0));p.append(np.all(ok,axis=0));deltas.append(np.mean(w,axis=0))
        d=np.asarray(d);delta=d.mean(0);D=np.mean(deltas,axis=0)
        G=np.exp(delta)
        signs=np.array(list(product((-1,1),repeat=len(NAMES))))
        exact=np.mean(signs@d[:,0]/len(NAMES)<=delta[0]+1e-14)
        loo=np.exp(np.array([np.delete(d,i,axis=0).mean(0) for i in range(len(NAMES))]))
        batch=paired[-20:]
        row=dict(arm=arm,k=k,ref_arm=refarm,ref_k=rk,l2_wins=int(sum(d[:,0]<0)),p_lower=exact,
                 loo_low=loo[:,0].min(),loo_high=loo[:,0].max(),
                 pass0=int(np.sum(p,axis=0)[0]),pass5=int(np.sum(p,axis=0)[1]),pass10=int(np.sum(p,axis=0)[2]),
                 n_ineligible=sum(not t['valid'] for t in batch),notable=sum(t['notable'] for t in batch),
                 severe=sum(t['severe'] for t in batch),
                 l2_holds=bool(exact<=.05 and G[1]<=1 and G[2]<=1 and D[0]>=0))
        row.update({m+'_ratio':v for m,v in zip(RATIO,G)})
        row.update({m+'_diff':v for m,v in zip(DIFF,D)})
        summary.append(row)
    return summary,paired
def envelope_summary(data):
    summary=[]
    for k in KS:
        for arm in ('empty','fi','random','serial','async','oracle'):
            g=[r for r in data if int(r['k'])==k and r['arm']==arm]
            for bound in ('pool','eligible','full'):
                for field in ('amp','wave'):
                    v=[f(r,f'{bound}_{field}_headroom') for r in g]
                    summary.append(dict(k=k,arm=arm,domain=bound,metric=field,lower=min(v),median=np.median(v),
                                        gmean=gmean(v),upper=max(v),n_ge2=sum(x>=2 for x in v),
                                        max_target=g[int(np.argmax(v))]['target'],max_snr=g[int(np.argmax(v))]['snr']))
    return summary
def run(out):
    data=rows(out/'objects.csv')
    by=index(data)
    assert len(by)==540
    report,paired=summarize(by)
    save_csv(out/'contrasts.csv',report)
    save_csv(out/'pairs.csv',paired)
    save_csv(out/'hardware_upper.csv',envelope_summary(data))
    if (out/'objects_roundoff.csv').exists():
        extra=rows(out/'objects_roundoff.csv')
        alt={**by,**index(extra)}
        other,_=summarize(alt)
        save_csv(out/'contrasts_roundoff.csv',other)
        changed=[]
        for name,a in index(extra).items():
            b=by[name]
            for m in ('kkt','replay_kkt',*PRIMARY,'iou_30','core_ratio','fpr','fdp','centroid_error'):
                changed.append(dict(observation_id=b['observation_id'],metric=m,original=f(b,m),integrated=f(a,m),
                                    change=f(a,m)-f(b,m)))
        save_csv(out/'roundoff_delta.csv',changed)
    med=[]
    for k in KS:
        for arm in (*MAIN,'oracle',*(EXTRA if k==24 else ())):
            for snr in SNRS:
                g=[r for r in data if (int(r['k']),r['arm'],int(r['snr']))==(k,arm,snr)]
                assert len(g)==10
                z=dict(k=k,arm=arm,snr=snr,n=10,converged=sum(r['converged']=='True' for r in g),
                       all_detected=sum(r['all_detected']=='True' for r in g),missed=sum(int(r['n_missed']) for r in g))
                for m in (*RATIO,*DIFF,'fine_iou_30','volume_ratio_30','core_mean','core_truth',
                          'grid_mismatch_sigma','tol_mismatch_sigma','decision_s','exposed_s','fit_s',
                          'h1_sigma','h2_sigma','h1_clean_sigma','h2_clean_sigma',
                          'h1_noisy_relative','h2_noisy_relative','h1_clean_relative','h2_clean_relative',
                          'matched_distance','integration_s','nfev','kkt'):
                    z[m]=np.nanmedian([f(r,m) for r in g])
                med.append(z)
    save_csv(out/'summary.csv',med)
    timing=rows(out/'rounds.csv')
    logs=[]
    for arm in ['all','serial','async',*EXTRA]:
        group=[r for r in timing if arm=='all' or r['arm']==arm]
        report=dict(arm=arm,n=len(group),n_hidden=sum(r['hidden']=='True' for r in group))
        for m in ('decision_s','cpu_s','posterior_s','rank_s','exposed_s','available_s'):
            for tag,val in zip(('median','p95','p99','max'),np.percentile([f(r,m)*1e3 for r in group],[50,95,99,100])):
                report[m[:-2]+'_ms_'+tag]=val
        report['over10_rank']=sum(f(r,'rank_s')>=.010 for r in group)
        report['over15_decision']=sum(f(r,'decision_s')>=.015 for r in group)
        report['over27_7_decision']=sum(f(r,'decision_s')>=.0277 for r in group)
        logs.append(report)
    save_csv(out/'latency.csv',logs)
if __name__=='__main__':run(HERE if len(sys.argv)==1 else Path(sys.argv[1]))
