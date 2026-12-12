"""Post-seal paired diagnostics. Separate construction strata from realized illumination."""
from common import *
from paired import index,rows,gmean,f
from itertools import combinations
def report(work,out):
    data=rows(out/'objects.csv');by=index(data);rounds=rows(out/'rounds.csv')
    criteria={
        'all':lambda r:True,'single':lambda r:r['n_components']=='1','double':lambda r:r['n_components']=='2',
        'weak_stratum':lambda r:r['is_weak']=='True','uniform_stratum':lambda r:r['is_weak']=='False',
        'weak_realized':lambda r:f(r,'empty_center_percentile')<=.25,
        'fine_mask_le8pct':lambda r:f(r,'fine_support_fraction')<=.08,
        'coarse_mask_le8pct':lambda r:f(r,'support_fraction')<=.08}
    grouped=[]
    for key0,test in criteria.items():
        for arm in ('serial','async','oracle'):
            selected=[r for r in data if r['arm']==arm and test(r) and int(r['k'])==24]
            baseline=[by[r['target'],int(r['snr']),24,'empty'] for r in selected]
            z=dict(group=key0,arm=arm,objects=len(selected)//2)
            for m in ('rel_l2','fine_rel_l2','inside_rel_l2_30','bg_rms_30','centroid_error','core_ratio','logdet_truth',
                      'roi_var','local_snr','matched_wave_snr','field_roi','electric_share','h1_contrast_relative',
                      'h2_contrast_relative','translation_rms_bound_steps','roi_trace_snr','grid_mismatch_sigma',
                      'tol_mismatch_sigma'):
                ratio=np.array([f(a,m)/f(b,m) for a,b in zip(selected,baseline)])
                z[m+'_ratio']=gmean(ratio)
                z[m+'_n_increase']=np.sum(ratio>1)
            for m in ('iou_30','fpr','fdp','n_missed'):
                z[m+'_diff']=np.mean([f(a,m)-f(b,m) for a,b in zip(selected,baseline)])
            grouped.append(z)
    save_csv(out/'subgroups.csv',grouped)
    coverage=[]
    for arm,bias in (('serial','serial_bias'),('exploit','exploit_bias')):
        for snr in SNRS:
            def codes(t,a=arm):return np.fromstring(by[t,snr,24,a]['code_ids'],sep=' ',dtype=int)[4:]
            for name in NAMES:
                seq=codes(name)
                b=codes(name,bias)
                q=[r for r in rounds if r['arm']==arm and int(r['k'])==24 and int(r['snr'])==snr and r['target']==name]
                localsel=seq.reshape(5,4)[:,1:].ravel() if arm=='serial' else seq
                def focus(t):
                    v=codes(t)
                    return v.reshape(5,4)[:,1:].ravel() if arm=='serial' else v
                overlap=np.mean([len(set(localsel)&set(focus(t)))/len(localsel) for t in NAMES if t!=name])
                coverage.append(dict(arm=arm,target=name,snr=snr,mirror_same_slots=(seq==b).sum(),mirror_common_codes=len(set(seq)&set(b)),
                                     mean_other_object_focus_overlap=overlap,
                                     first_peak_error=f(q[0],'peak_error'),last_peak_error=f(q[-1],'peak_error'),
                                     first_roi_boost=f(q[0],'roi_boost'),last_roi_boost=f(q[-1],'roi_boost'),
                                     initial_anchor_L2=f(q[0],'initial_rel_l2'),last_anchor_L2=f(q[-1],'initial_rel_l2')))
    save_csv(out/'overlap.csv',coverage)
    ranks=[]
    for name in NAMES:
        info=read(work/'diagnostics'/(name+'.npz'))
        for metric,scalar in (('amp','all_fisher'),('wave','all_signature')):
            for domain in ('pool','eligible','full'):
                rank=info[f'{domain}_{metric}_rank']
                for k in KS:
                    r=dict(target=name,metric=metric,domain=domain,k=k,top_index=int(rank[0]),
                           highest_power=info[scalar][rank[0]],topk_power=info[f'{domain}_{metric}_cumulative'][k-1],
                           code_indices=' '.join(map(str,rank[:k])))
                    for snr in SNRS:
                        r[f'snr_upper_{snr}']=np.sqrt(r['topk_power'])/thermal(snr,t0(k))
                    ranks.append(r)
    save_csv(out/'top_codes.csv',ranks)
    checks=json.loads((work/'field_check.json').read_text())['objects']
    table=[dict(target=n,**z) for n,z in checks.items()]
    save_csv(out/'field_checks.csv',table)
    for filename in ('poles.json','scan.json','fit.json','oracle_fit.json','roundoff_seal.json','design.json'):
        (out/filename).write_bytes((work/filename).read_bytes())
if __name__=='__main__':report(WORK if len(sys.argv)<2 else Path(sys.argv[1]),HERE if len(sys.argv)<3 else Path(sys.argv[2]))
