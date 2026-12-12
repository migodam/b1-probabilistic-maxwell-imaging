"""Amortization, dispatch overhead, per-arm cost and slope of speedup vs number of uses."""
from offline import *
import re
def f(row,k):return float(row[k])
def sumkey(arr,k):return sum(f(r,k) for r in arr)
def main():
    check()
    prod=json.loads((U/'data/summary.json').read_text())['groups']
    train=getcsv(E/'learning.csv')
    model,=[m for m in train if m['name']=='final200']
    logs=getcsv(E/'ledger.csv')
    pairs=getcsv(E/'paired.csv')
    scores=getcsv(E/'scores.csv')
    costs=[]
    prior=prod['train']['sum_wall_s']+prod['val']['sum_wall_s']+f(model,'wall_s')
    rows=[r for r in scores if r['arm']=='A' and r['stage']=='fine']
    assert len(rows)==12
    def median(g,k):return float(np.median([f(r,k) for r in g]))
    for db in ('70','80'):
        group=[r for r in rows if r['snr']==db]
        ref=[r for r in pairs if r['snr']==db and r['stage']=='fine' and r['baseline']=='PM']
        am=median(group,'charged_s')
        # For an equally weighted draw from these six paired conditions, costs add in expectation.
        a=sumkey(group,'charged_s')/6
        pm=a-sumkey(ref,'charged_s')/6
        for n in [1,6,12,50,100,500,1000,None]:
            fixed=prior/n if n is not None else 0.
            costs.append(dict(snr=db,reuses=n or 'infinite',fixed_per_use_s=fixed,
                             median_a=am,mean_a=a,mean_pm=pm,mean_a_with_share=a+fixed,
                             historical_mean_ratio=pm/(a+fixed),
                             break_even_vs_history=int(np.floor(prior/(pm-a)))+1 if pm>a else None))
    write_csv(E/'amortization.csv',costs)
    dispatch=J/'cloud/remote_primary.log'
    if dispatch.is_file():
        run='ood';records=[]
        for line in dispatch.read_text().splitlines():
            if line.startswith('begin ') and not line.startswith('begin ood'):run='panel'
            m=re.fullmatch(r'process_s (\d+) (\d+) (\w+) ([\d.]+)',line)
            if m:
                num=int(m[1]);name=TARGETS[num] if run=='panel' else f'ood{num:04d}'
                out=J/'panel' if run=='panel' else J/'ood/pressure'
                r=json.loads((out/(f'{name}_{m[2]}_{m[3]}.json')).read_text())
                charged=r['endpoints']['fine']['charged_s']
                records.append(dict(split=run,target=name,snr=m[2],arm=m[3],cold_process_s=float(m[4]),
                  job_s=r['job_s'],fine_charged_s=charged,cold_process_minus_primary_s=float(m[4])-charged))
        supplement=J/'cloud/remote_supplement.log'
        if supplement.is_file():
            for line in supplement.read_text().splitlines():
                m=re.fullmatch(r'process_s (\d+) (\d+) (\w+) ([\d.]+)',line)
                if m:
                    name=TARGETS[int(m[1])]
                    r=json.loads((J/'hardware_cuda'/(f'{name}_{m[2]}_{m[3]}.json')).read_text())
                    charged=r['endpoints']['fine']['charged_s']
                    records.append(dict(split='supplement',target=name,snr=m[2],arm=m[3],cold_process_s=float(m[4]),
                        job_s=r['job_s'],fine_charged_s=charged,cold_process_minus_primary_s=float(m[4])-charged))
        write_csv(E/'dispatch.csv',records)
    detail=[]
    for snr in ('70','80'):
        for arm in ['C','INIT','A','CAL','RAW']:
            g=[r for r in logs if r['arm']==arm and r['snr']==snr]
            assert len(g)==6
            v=dict(snr=snr,arm=arm)
            for k in ('input_and_load','initial_and_unroll','bps_net','prox','coarse_tail','fine',
              'closing_readout','other','charged','full_job','job_cpu','subproblems','tangent','physics',
              'state_bands','green_rhs','lu_bands','cpu_fallback_columns','held_rhs'):
                v[k]=median(g,k);v[k+'_sum']=sumkey(g,k)
            detail.append(v)
    write_csv(E/'costs.csv',detail)
    hw=getcsv(E/'hardware.csv') if (E/'hardware.csv').is_file() else []
    manifest=dict(offline_data_s=prior-f(model,'wall_s'),final_fit_s=f(model,'wall_s'),one_time_s=prior,
                 all_fits_s=sumkey(train,'wall_s'),development_A_s=sumkey([r for r in getcsv(E/'development.csv') if r['stage']=='fine'],'charged_s'),
                 pressure_data_s=prod['ood']['sum_wall_s'],pressure_A_s=sumkey([r for r in getcsv(E/'pressure.csv') if r['stage']=='fine'],'charged_s'),
                 online_A_charged_s=sumkey(rows,'charged_s'),all_arms_all_readouts_s=sumkey(logs,'full_job'),
                 all_arms_job_cpu_s=sumkey(logs,'job_cpu'),
                 preallocation_mps_job_s=sumkey([r for r in hw if r['stage']=='fine'],'secondary_job'),
                 q_total=int(sumkey(logs,'q_total')),q_kkt=int(sumkey(logs,'q_at_kkt')),q_deferred=int(sumkey(logs,'q_deferred')),
                 n_accepted=int(sumkey(logs,'accepted')),n_trials=int(sumkey(logs,'attempts')),
                 n_rejected=int(sumkey(logs,'attempts_rejected')),worst_pde=max(f(r,'pde') for r in logs),
                 worst_pde_hold=max(f(r,'readout_error') for r in getcsv(E/'forecasts.csv')))
    if (E/'additional_jobs.csv').is_file():
        ex=getcsv(E/'additional_jobs.csv')
        manifest['additional_L4_job_s']=sumkey([g for g in ex if g['backend']=='cuda'],'job_s')
    if (E/'dispatch.csv').is_file():
        warm=getcsv(E/'dispatch.csv')
        manifest['cuda_process_count']=len(warm)
        manifest['cuda_process_s']=sumkey(warm,'cold_process_s')
    write_json(E/'total.json',manifest)
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
