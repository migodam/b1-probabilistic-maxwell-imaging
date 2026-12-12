"""Independent material counts, training amortization, acceptance and deployment clocks."""
from grade import verify,Z
from prefix import *
from offline import getcsv
import math
def items(key):return getcsv(Z/(key+'.csv'))
def value(d,k):return sum(float(r[k]) for r in d)
def med(d,k):return float(np.median([float(r[k]) for r in d]))
def main():
    cases,plan=verify()
    tag=plan['primary']
    results=[r for r in items('scores') if r['stage']==tag]
    past=[r for r in getcsv(E/'scores.csv') if r['arm']=='PM' and r['stage']=='full']
    pres=json.loads((E/'total.json').read_text())
    add=json.loads((U/'cell/clock.json').read_text())
    one_time=pres['one_time_s']+add['total_s']
    tr=items('trajectory')
    within=items('inner')
    jobs=items('jobs')
    ui=items('forecasts')
    countdev=0.;per={}
    for d in (K/'dev').rglob('*.json'):
        v=json.loads(d.read_text())
        dt=v['job_s'] if d.parent.name=='prefix' else v['seconds']
        key=v['backend'] if d.parent.name=='prefix' else v['machine']['backend']
        countdev+=dt
        per[key]=per.get(key,0.)+dt
    cost=dict(offline_waves_trainval_s=pres['offline_data_s'],train_primary_s=pres['final_fit_s'],
      cell_total_s=add['total_s'],cell_gradient_s=add['train_s'],fixed_s=one_time,previous_all_fits_s=pres['all_fits_s'],
      development_runs_s=countdev,development_by_backend_s=per,
      conditional_diagnostic_s=json.loads((U/'cell/wave_clock.json').read_text())['wall_s'],
      fresh_data_s=json.loads((U/'confirmation/summary.json').read_text())['worker_wall_s'],
      operations=len(jobs),gross_s=value(jobs,'gross_s'),dispatch_s=value(jobs,'dispatch_s'),cpu_s=value(jobs,'cpu_s'),
      primary_all_arms_s=value([r for r in ui if r['stage']==tag],'charged_s'),
      trials=len(tr),n_accepted=sum(r['accept']=='True' for r in tr),
      n_rejected=sum(r['accept']=='False' for r in tr),n_qp=len(within),n_qp_kkt=sum(r['inner_stop']=='kkt' for r in within),
      n_qp_skipped=sum(r.get('skipped')=='True' for r in within),
      n_accepted_non_kkt=sum(r['accept']=='True' and r.get('inner_stop')=='cap_or_cycle' for r in tr),
      max_pde=max(float(r['pde']) for r in jobs+ui),max_mass=max(float(r['mass']) for r in jobs),
      max_sigma=max(float(r['sigma_max']) for r in jobs))
    for group in plan['arms']:
        for grid in ('12','24'):
            q=[t for t in tr if t['group']==group and t['grid']==grid]
            cost[f'{group}_{grid}']=dict(trials=len(q),accepted=sum(r['accept']=='True' for r in q),
                         peak_pde=max(float(r['pde']) for r in q))
    funds=[];ret=[]
    for db in ('70','80'):
        for g in ('old','new'):
            arms=plan['arms'][g]
            for arm in arms:
                m=[r for r in results if r['arm']==arm and r['snr']==db and r['group']==g]
                q=[r for r in items('transport') if r['arm']==arm and r['snr']==db and r['group']==g]
                assert len(m)==len(q)==6
                f=dict(group=g,snr=db,arm=arm,job_count=len(m),hardware='/'.join(sorted({r['hardware'] for r in m})),
                       transport_rise=int(value(q,'rise')),fit12=med(q,'fit12'),fit24=med(q,'fit24'))
                for k in ('input_s weights_s bps_net_s prox_s coarse_s layer_s refine_s fine_s physics_s linear_s '
                          'mapping_s qp_s coarse_qp_s forecast_s charged_s gross_s dispatch_s cpu_s calibration_s').split():
                    f[k]=med(m,k);f[k+'_sum']=value(m,k)
                f['max_dispatch']=max(float(r['dispatch_s']) for r in m)
                funds.append(f)
            a=[r for r in results if r['arm']=='A' and r['snr']==db and r['group']==g]
            c=[r for r in results if r['arm']=='C' and r['snr']==db and r['group']==g]
            base=value([r for r in past if r['snr']==db],'charged_s')/6 if g=='old' else None
            for reuse in [1,6,12,24,50,100,250,1000]:
                mean=value(a,'charged_s')/6
                ref=value(c,'charged_s')/6
                d=dict(group=g,snr=db,reuse=reuse,fixed_per_use_s=one_time/reuse,mean_total_s=mean+one_time/reuse,
                       mean_a_s=mean,mean_c_s=ref,mean_ratio_c=ref/mean,
                       min_uses_c=(math.floor(one_time/(ref-mean))+1 if ref>mean else None))
                if base is not None:
                    d.update(mean_pm_s=base,mean_history_ratio=base/mean,including_fixed_ratio=base/d['mean_total_s'],
                             min_uses_pm=(math.floor(one_time/(base-mean))+1 if base>mean else None))
                ret.append(d)
    write_csv(Z/'amortization.csv',ret)
    write_csv(Z/'timing.csv',funds)
    write_json(Z/'account.json',cost)
    print('total fixed training and data time',one_time,'s, dispatch time',cost['dispatch_s'])
if __name__=='__main__':main()
