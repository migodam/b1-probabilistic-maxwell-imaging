"""Open held measurements only after the complete two-grid reconstruction seal."""
from pathlib import Path
import csv,json,os
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from a_metric import WORK,HERE,PARENT,store,setup,FREQ
from a_fit import ARMS,METHOD,paths,prefix,TARGETS
from score import material_reference,material_metrics,wave_metrics
from contract import acquisition_times
OUT=Path(os.environ.get('PM_A_RESULTS',HERE/'results')).resolve()
FAMILY={16:'pm_highres3d_mps16_20261211',12:'pm_highres3d_20261211'}
KEYS=('rel_l2','fine_rel_l2','target_interior_rel_l2','background_rms','iou_30','volume_ratio',
      'h1_sigma','h2_sigma','h1_clean_sigma','h2_clean_sigma','train_rms','total_s','extra_s','extra_cpu_s','extra_mvp')
GATE=('rel_l2','h1_sigma','h2_sigma')
def write(file,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/file).open('w',newline='') as handle:
        w=csv.DictWriter(handle,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read(file):return list(csv.DictReader(Path(file).open()))
def verify():
    data=json.loads((WORK/'a'/'seal.json').read_text())
    expected={f'{prefix(n,t,v)}_{u}.npz' for n,t,v in paths() for u in ARMS}
    if not (data['complete'] and set(data['files'])==expected and data['count']==len(expected)
            and all((WORK/'a'/name).is_file() for name in expected)):
        raise RuntimeError('Incomplete A seal')
    for n in (16,12):
        meta=json.loads((store(n)/'sealed_predictions.json').read_text())
        assert meta['complete']
        assert all(f'predictions/{t}_70_{m}.npz' in meta['files'] for m in METHOD.values() for t in TARGETS)
def evaluate(x,H,truth):
    fine=truth['x_fine'];coarse=truth['x_projected']
    d=material_metrics(x,coarse,fine,material_reference(coarse,fine))
    for h in ('h1','h2'):
        d.update(wave_metrics(h,H[h],truth[h+'_70'],truth[h+'_clean'],truth[h+'_blank'],float(truth[h+'_sigma_70'])))
    r=x-coarse
    d['roughness']=sum(float(np.linalg.norm(np.diff(x,axis=i))**2) for i in range(3))
    d['rough_error']=sum(float(np.linalg.norm(np.diff(r,axis=i))**2) for i in range(3))
    d['box_fraction']=np.mean((x<1.e-3)|(x>5.499))
    return d
def med(rows,key):return float(np.median([r[key] for r in rows]))
def group(rows,n,v,u):return [z for z in rows if z['n']==n and z['view']==v and z['arm']==u]
def run():
    verify()
    rows=[];bias=[];observed=[];observations=[];profile=[]
    for n in (16,12):
        study=PARENT/('mps_16x32' if n==16 else '')/'evidence'
        original=read(study/'highres_3d_scores.csv')
        grid=read(study/'grid_floor.csv')
        for t in TARGETS:
            with np.load(store(n)/'vault'/f'{t}.npz') as z:truth=dict(z)
            for v in (*METHOD,'h1','h2'):
                observations.append(dict(parent=FAMILY[n],target=t,view=v,observation_id=f'{FAMILY[n]}_{t}_70_{v}',
                    file=('legal' if v in METHOD else 'vault')+f'/{t}.npz#{v}_70',grid=n))
            for v,m in METHOD.items():
                tag=prefix(n,t,v)
                sub=dict(n=n,target=t,view=v,observation_id=f'{FAMILY[n]}_{t}_70_{v}')
                with np.load(store(n)/'predictions'/f'{t}_70_{m}.npz') as p:
                    for i,b in enumerate(('fast','full')):
                        met=evaluate(p['x'][i],{h:p[h][i] for h in ('h1','h2')},truth)
                        ref=next(r for r in original if (r['target'],r['method'],r['snr_db'],r['budget'])==(t,m,'70',b))
                        for key in GATE+('fine_rel_l2','iou_30','background_rms','target_interior_rel_l2'):
                            np.testing.assert_allclose(met[key],float(ref[key]),rtol=1e-9,atol=1e-12)
                        rows.append(dict(**sub,arm='v8_'+b,**met,train_rms=float(p['training_wave_sigma'][i]),
                            total_s=float(p['charged_seconds'][i]),extra_s=0.,extra_cpu_s=0.,extra_mvp=0,
                            nfev=int(p['nfev'][i]),stop=str(p['stop'][i]),orig_solve_s=float(p['seconds'][i])))
                    base_s=float(p['seconds'][-1])
                base=rows[-1]
                for arm in ARMS:
                    with np.load(WORK/'a'/f'{tag}_{arm}.npz') as p:
                        meta={k:p[k].item() for k in p if p[k].ndim==0}
                        assert p['nfev']<=6 and p['initial']>=p['final']-1.e-10
                        ms=evaluate(p['x'],p,truth)
                        ms.update(meta)
                        ms.update(observation_id=sub['observation_id'],total_s=base_s+meta['extra_s'],orig_solve_s=base_s)
                        rows.append(ms)
                pred=json.loads((WORK/'a'/f'{tag}_forecast.json').read_text())
                g=[r for r in grid if r['target']==t and r['snr_db']=='70' and r['view']==('training' if v=='coded' else 'ideal_train')]
                assert [float(r['frequency_ghz']) for r in g]==list(FREQ)
                pp=pred.pop('grid_pred');sp=pred.pop('switch_pred')
                gg=[];ss=[]
                for i,z in enumerate(g):
                    signal=float(z['material_signal_sigma'])
                    gt=signal*float(z['grid_only_relative_wave_error'])
                    sw=signal*float(z['switch_only_relative_wave_error'])
                    observed.append(dict(**sub,frequency_ghz=FREQ[i],grid_pred=pp[i],grid_actual=gt,
                             combined_actual=float(z['projected_truth_noise_units']),switch_pred=sp[i],switch_actual=sw))
                    gg.append(gt);ss.append(sw)
                rms=lambda a:float(np.sqrt(np.mean(np.square(a))))
                bias.append({**pred,'actual_rel_l2':base['rel_l2'],'grid_pred':rms(pp),'grid_actual':rms(gg),
                    'switch_pred':rms(sp),'switch_actual':rms(ss),'local_ratio':pred['local_total']/base['rel_l2']})
    summary=[];paired=[];diag=[];physical=[]
    for n in (16,12):
        for v in METHOD:
            for arm in ('v8_fast','v8_full',*ARMS):
                g=group(rows,n,v,arm)
                assert len(g)==6 and [r['target'] for r in g]==list(TARGETS)
                stats={k:med(g,k) for k in (*KEYS,'roughness','rough_error','box_fraction','nfev')}
                summary.append(dict(n=n,view=v,arm=arm,**stats,
                    stops='|'.join(f'{k}={c}' for k,c in Counter(r['stop'] for r in g).items())))
            for ref,trial in [('v8_fast','v8_full'),('v8_full','BAE'),('v8_full','scalar'),('L2','BAE'),('scalar','BAE')]:
                a,b=group(rows,n,v,ref),group(rows,n,v,trial)
                delta=np.array([[y[k]-x[k] for k in GATE] for x,y in zip(a,b)])
                flags=delta<0
                nwin=int(flags[:,0].sum());nt=int(np.count_nonzero(delta[:,0]))
                paired.append(dict(n=n,view=v,baseline=ref,method=trial,
                    joint_case_pass=int(((delta[:,0]<0)&(delta[:,1:]<=0).all(1)).sum()),
                    joint_median_pass=int(med(b,'rel_l2')<med(a,'rel_l2') and all(med(b,k)<=med(a,k) for k in GATE[1:])),
                    material_wins=nwin,material_sign_p=binomtest(nwin,nt).pvalue if nt else 1.,
                    h1_wins=int(flags[:,1].sum()),h2_wins=int(flags[:,2].sum()),
                    **{f'{k}_paired_median_delta':float(np.median(delta[:,i])) for i,k in enumerate(GATE)},
                    paired_rel_l2_gain=float(np.median([(x['rel_l2']-y['rel_l2'])/x['rel_l2'] for x,y in zip(a,b)]))))
            d=[r for r in bias if (r['n'],r['view'])==(n,v)]
            f=[r for r in observed if (r['n'],r['view'])==(n,v)]
            budget=acquisition_times(70)[v]
            unit=budget['thermal_sigma']*np.sqrt(2)
            assert all(np.isclose(r['thermal_sigma'],budget['thermal_sigma']) for r in d)
            physical.append(dict(n=n,view=v,per_drive_s=budget['dwell_s'],thermal_rms=unit,
                bias_sigma_pooled=med(f,'combined_actual'),raw_bias_pooled=med(f,'combined_actual')*unit,
                grid_only_raw=med(f,'grid_actual')*unit,switch_only_raw=med(f,'switch_actual')*unit,
                prior_scalar_over_heat=med(d,'prior_rms_scale'),median_free=med(d,'directions'),
                pilot_median=med(d,'pilot_rms'),original_full_RelL2=med(d,'actual_rel_l2'),
                local_prediction=med(d,'local_total'),pred_MAE=np.mean([abs(u['local_total']-u['actual_rel_l2']) for u in d])))
            diag.append(dict(n=n,view=v,**{k:med(d,k) for k in ['grid_pred','grid_actual','switch_pred','switch_actual',
                'local_disc_rms','local_total','local_clean','local_thermal','local_switch','actual_rel_l2','local_ratio']},
                **{k+'_pooled':med(f,k) for k in ('grid_pred','grid_actual','combined_actual')},
                grid_MAE=np.mean([abs(u['grid_pred']-u['grid_actual']) for u in d])))
    for file,data in [('a_endpoints',rows),('a_summary',summary),('a_pairs',paired),('a_transfer',bias),
                      ('a_transfer_summary',diag),('a_frequencies',observed),('a_observations',observations),('a_scales',physical)]:
        write(file+'.csv',data)
    assert len(rows)==120
    print('replayed 48 parent plus 72 newly sealed endpoints')
    for r in summary:print(r['n'],r['view'],r['arm'],*(f'{r[k]:.5g}' for k in GATE),r['stops'])
if __name__=='__main__':run()
