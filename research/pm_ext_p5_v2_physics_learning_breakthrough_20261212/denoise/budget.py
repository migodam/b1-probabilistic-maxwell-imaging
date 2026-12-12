"""Independent clocks and numerical audits. Do not add nested timers together."""
from seal_predictions import *
from offline import getcsv
import math
def records(n,**q):
    return [r for r in getcsv(E4/(n+'.csv')) if all(r[k]==v for k,v in q.items())]
def sumkey(rows,k):return sum(float(r[k]) for r in rows)
def med(rows,k):return float(np.median([float(r[k]) for r in rows]))
def main():
    batch,plan=verify()
    old=read(xdir.parent/'refinement/evidence/account.json')
    launches={}
    for group,label in [('old','oldvolume'),('new','oldblind'),('stress','stressover'),('offset','freshvolume'),('shift','firstshift')]:
        p=store5/'logs'/(label+'.log')
        info=next(s for s in p.read_text().splitlines() if s.startswith('BPS_precompute_s'))
        launches[group]=float(info.split()[-1])
    waves=getcsv(E/'scores.csv')
    past=[r for r in waves if r['arm']=='PM' and r['stage']=='full']
    terms='offline_waves_trainval_s train_primary_s cell_total_s cell_gradient_s fixed_s previous_all_fits_s'.split()
    total={k:old[k] for k in terms}
    dev=[read(p) for p in sorted((store5/'dev').glob('val*.json'))]
    assert len(dev)==28 and len(past)==12
    extra=read(J/'visible_prior/clock.json')
    total['previous_fixed_s']=total['fixed_s']
    total['additional_s']=extra['air_s']+extra['corrupt_s']+extra['physics']['total_s']
    total['fixed_s']+=total['additional_s']
    total['visible_prior']=extra
    total['previous_native_development_s']=read(U/'native/evidence/account.json')['development_s']
    devcost=dict(validation_main_s=sum(v['job_s'] for v in dev),weights_once_s=dev[0]['load_s'])
    jobs=records('jobs');fore=records('forecasts');tr=records('native_steps')
    prefix=records('prefix_steps');inner=records('quadratics')
    assert len(jobs)==125 and len(tr)==plan['selection']['step']*(len(fore)-2*len(jobs))
    mz=lambda t,k:max(float(r[k]) for r in t)
    total.update(bps_setup=launches,**devcost,development_s=sum(v['job_s'] for v in dev),development_peak_pde=mz(dev,'pde'),
        previous_development_s=old['development_runs_s'],new_training_s=extra['physics']['train_s'],
        acquisition=read(U/'shift_panel/summary.json'),
        processes=len(jobs),endpoints=len(fore),full_s=sumkey(jobs,'gross_s'),dispatch_s=sumkey(jobs,'dispatch_s'),
        dispatch_cpu_s=sumkey(jobs,'dispatch_cpu_s'),arm_time_s=sumkey([v for v in fore if v['stage']=='U'],'charged_s'),
        max_pde=mz(jobs,'pde'),max_singular=mz(jobs,'max_s'),
        prefix_trials=len(prefix),prefix_accepted=sum(t['accept']=='True' for t in prefix),prefix_inner=len(inner),
        prefix_kkt=sum(t['inner_stop']=='kkt' for t in inner),prefix_inner_skipped=sum(t['skipped']=='True' for t in inner),
        nonlinear_trials=len(tr),nonlinear_accepted=sum(t['accept']=='True' for t in tr),
        n_first_probe=sum(t['trial']=='1' for t in tr),n_rejected=sum(t['accept']=='False' for t in tr),
        n_not_dual_converged=sum(float(t['dual'])>=5e-8 for t in tr),
        n_accepted_not_dual_converged=sum(float(t['dual'])>=5e-8 and t['accept']=='True' for t in tr),
        n_steps_at_cap=sum(t['newton']=='11' for t in tr),minimum_gap=min(float(t['relative_gap']) for t in tr),
        maxima={k:mz(tr,k) for k in 'qr probe norm_error mass relative_gap proj_kkt newton dual'.split()})
    details=[]
    for ids,path in batch:
        meta=read(path.with_suffix('.json'))
        for method,br in meta['branches'].items():
            for event in br['trials']:
                if 'repair' in event:
                    details.append(dict(**ids,stage=method,trial=event['trial'],rescued=event['accept'],
                         prior=event['provisional'],then=event['corrected'],**event['repair']))
    if details:write_csv(E4/'repairs.csv',details)
    total.update(repairs=len(details),rescued=sum(h['rescued'] for h in details),
          max_repair_gap=max([h['relative_gap'] for h in details],default=None),
          repair_unfinished=sum(h['dual']>=5.e-8 for h in details),
          anchor_diagnostic_s=sumkey(getcsv(E4/'raw.csv'),'extra_forward_s'))
    for hw in sorted(set(r['hardware'] for r in jobs)):
        v=[t for t in jobs if t['hardware']==hw]
        total[hw]=dict(count=len(v),groups=sorted(set(t['group'] for t in v)),
             charged_process_s=sumkey(v,'dispatch_s'),sum_cpu_s=sumkey(v,'dispatch_cpu_s'))
    time=[];amount=[];it=[]
    for g,arms in plan['arms'].items():
        for arm in arms:
            for db in (['70'] if g=='stress' else ['70','80']):
                q=records('forecasts',group=g,arm=arm,snr=db,stage='U')
                assert len(q)==(5 if g=='stress' else 6)
                a=records('transport',group=g,arm=arm,snr=db)
                b=records('native_steps',group=g,arm=arm,snr=db,stage='U')
                row=dict(group=g,snr=db,arm=arm,n=len(q),hardware='/'.join(sorted(set(r['hardware'] for r in q))),
                    fit12=med(a,'fit12'),fit24=med(a,'fit24'),transport_up=sumkey(a,'rise'),
                    accepted=sum(t['accept']=='True' for t in b),trials=len(b),zero_updates=sum(t['accepted']=='0' for t in q))
                keys=('input_s weights_s bps_net_s prox_s layer_s refine_s coarse_s block_s native_s fine_s physics_s '
                      'coarse_physics_s coarse_linear_s linear_s mapping_s prior_s qp_s coarse_qp_s dual_s calibration_s '
                      'online_s forecast_s charged_s primary_with_diagnostics_s gross_s dispatch_s coarse_rhs '
                      'block_rhs native_rhs forecast_rhs').split()
                for k in keys:row[k]=med(q,k);row[k+'_sum']=sumkey(q,k)
                time.append(row)
                if arm=='A' and g=='old':
                    for r in q:
                        pm=next(a for a in past if a['snr']==db and a['target']==r['target'])
                        for boundary in ('charged_s','primary_with_diagnostics_s','dispatch_s'):
                            dt=float(r[boundary]);tpm=float(pm['charged_s'])
                            info=dict(target=r['target'],snr=db,boundary=boundary,pm_s=tpm,online_s=dt,ratio=tpm/dt)
                            for l in (1,3,5):
                                info[f'payback_{l}']=math.ceil(total['fixed_s']/(tpm/l-dt)) if dt<tpm/l else 'unreachable'
                            for n in (1,10,100,1000):
                                info[f'amortized_s_{n}']=dt+total['fixed_s']/n
                                info[f'net_ratio_{n}']=tpm/info[f'amortized_s_{n}']
                            amount.append(info)
    for g in ('old','new','offset','shift','stress'):
        for k in ('U','I','L','G'):
            a=records('native_steps',group=g,arm='A',stage=k)
            if not a:continue
            for t in map(str,range(1,plan['selection']['step']+1)):
                q=[r for r in a if r['trial']==t]
                lin=lambda r:2.*float(r['slope'])+float(r['d2'])
                it.append(dict(group=g,stage=k,trial=t,n=len(q),accepted=sum(r['accept']=='True' for r in q),
                    stalls=sum(float(r['step_norm'])<=1.e-8 for r in q),
                    negative_prediction_but_rejected=sum(lin(r)<0 and r['accept']=='False' for r in q),
                    median_linear=float(np.median([lin(r) for r in q])),
                    median_actual=float(np.median([float(r['after'])-float(r['before']) for r in q])),
                    max_gap=mz(q,'relative_gap'),not_converged=sum(float(r['dual'])>=5e-8 for r in q)))
    write_json(E4/'account.json',total)
    write_csv(E4/'budget.csv',time);write_csv(E4/'amortized.csv',amount);write_csv(E4/'acceptance.csv',it)
    print('processes',len(batch),'charged',total['arm_time_s'],'with diagnostics',total['dispatch_s'])
if __name__=='__main__':main()
