"""Offline scoring only. Open truth and measured waves after the prediction manifest."""
import csv
from engine import (ROOT,HERE,OUT,DATA,ARMS,IDS,KEY,ACTIVE,read_json,write_json,
                   clock,cpu,np,save_csv,threadpool_limits,rms,upper,as_json,epoch)
from design import HOLDOUT_SIGMA
from evaluate import material_metrics,holdout_metrics
from scipy.stats import chi2

def score():
    start,p0=clock(),cpu()
    receipt=read_json(OUT/'seal.json')
    assert receipt['prediction_seal'] and receipt['complete']
    assert receipt['at_epoch_s']<=receipt['bare_at_epoch_s']<=receipt['forecast_at_epoch_s'] and len(receipt['rows'])==18
    with np.load(OUT/'predictions.npz',allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    assert list(a['ids'])==IDS and tuple(a['arms'])==ARMS
    for k,shape in [('x',(6,3,6,6,6)),('h1',(6,3,2,4)),('h2',(6,3,8,4,4))]:
        assert a[k].shape==shape and np.isfinite(a[k]).all()
    with np.load(DATA/'sealed.npz',allow_pickle=False) as vault:
        ref={k:vault[k] for k in ['truth','truth_fine','names','h1_raw','h1_clean','h1_empty',
                     'h2_raw','h2_clean','h2_empty','z_h1_empty','z_h2_empty','h2_gamma','h1_obs_indices','h2_active']}
    assert ref['truth_fine'].shape==(6,12,12,12)
    np.testing.assert_array_equal(ACTIVE[4],ref['h2_active'])
    np.testing.assert_array_equal(np.stack(np.broadcast_arrays(np.array([12,13])[:,None],ACTIVE[4])),ref['h1_obs_indices'])
    offset={k:float(np.max(np.abs(a[k]-ref[k]))) for k in ('z_h1_empty','z_h2_empty')}
    offset['h2_gamma']=float(np.max(np.abs(a['gamma']-ref['h2_gamma'])))
    assert max(offset.values())<1e-12,offset
    with np.load(OUT/'materials.npz',allow_pickle=False) as materials:
        cell_volume=float(np.prod(np.diff(materials['axes'],axis=1)[:,0]))
        np.testing.assert_array_equal(a['x'].reshape(6,3,-1),materials['x'])
    rows=[]
    for rec in receipt['rows']:
        i,j=IDS.index(rec['object_id']),ARMS.index(rec['arm'])
        row=dict(**rec,name=ref['names'][i],observation_id=IDS[i]+'/closed_modal/'+KEY)
        row['pair_cost_s']=rec['fit_s']+rec['readout_s']+receipt['readout_setup_s']
        row['shared_setup_per_endpoint_s']=(receipt['fit_setup_s']+receipt['readout_setup_s'])/18
        row['cost_with_allocated_setup_s']=row['shared_setup_per_endpoint_s']+rec['online_ex_setup_s']+rec['readout_s']
        x=a['x'][i,j]
        row.update(material_metrics(x,ref['truth'][i],cell_volume))
        fine=np.repeat(np.repeat(np.repeat(x,2,0),2,1),2,2)
        metrics=material_metrics(fine,ref['truth_fine'][i],cell_volume/8.)
        row.update({'fine_'+k:v for k,v in metrics.items()})
        for label in ('h1','h2'):
            wave=a[label][i,j]
            row.update(holdout_metrics(label,wave,ref,i,triangle=label=='h2'))
            unpack=upper if label=='h2' else np.asarray
            diff=unpack(ref[label+'_raw'][i]-ref[label+'_empty'])
            m=diff.size
            scale=np.sqrt(2.)*HOLDOUT_SIGMA
            for mode in ('clean','noisy'):
                row[f'{label}_{mode}_rms_over_sigma']=row[f'{label}_{mode}_rms']/scale
            row[f'{label}_blank_rms_over_sigma']=rms(diff)/scale
            row[f'{label}_relative_to_noisy_increment']=row[f'{label}_noisy_rms']/rms(diff)
            row[f'{label}_n']=m
            row[f'{label}_limit']=float(np.sqrt(chi2.ppf(.995,2*m)/(2*m)))
            row[f'{label}_pass']=bool(row[f'{label}_noisy_rms_over_sigma']<=row[f'{label}_limit'])
        row['both_pass']=row['h1_pass'] and row['h2_pass']
        rows.append(row)
    save_csv(HERE/'scores.csv',rows)
    comparisons=[]
    keys=['rel_l2','fine_rel_l2','iou','fine_iou','inside_rel_l2','bg_rms','volume_ratio',
          'h1_noisy_rms_over_sigma','h2_noisy_rms_over_sigma','fit_s','readout_s','fit_rms']

    for newer,orig in (('B','C'),('D','C'),('B','D')):
        for obj in IDS:
            b,c=[next(r for r in rows if r['object_id']==obj and r['arm']==arm) for arm in (newer,orig)]
            delta={k:float(b[k]-c[k]) for k in keys}
            waves=all(delta[f'h{k}_noisy_rms_over_sigma']<=0 for k in (1,2))
            joint=delta['rel_l2']<=0 and delta['iou']>=0 and waves
            comparisons.append(dict(object_id=obj,contrast=newer+'-'+orig,dual_wave=waves,four=joint,**delta))
    save_csv(HERE/'deltas.csv',comparisons)
    history=[]
    source=ROOT/'research/port_maxwell_vvna_strong_controls_20261210/evidence/scores.csv'
    with source.open() as handle:
        for row in csv.DictReader(handle):
            if row['geometry']=='closed_modal' and row['condition']==KEY and row['variant']=='default' and row['method'] in ('pm_one_stage','vvna_passive_cov'):
                history.append({k:row[k] for k in ('object_id','method','observation_id','seconds','fit_stop','fit_nfev',
                      'rel_l2','iou','inside_rel_l2','bg_rms','volume_ratio','h1_noisy_rms_over_sigma','h2_noisy_rms_over_sigma')})
    assert len(history)==12
    with (ROOT/'research/pm_ext_p5_physics_learning_20261212/cavity/scores.csv').open() as handle:
        for row in csv.DictReader(handle):
            assert row['object_id'] in IDS and row['observation_id'].endswith(KEY)
            old={k:row[k] for k in history[0].keys() if k in row}
            history.append(dict(**old,method='P5_'+row['arm'],fit_stop=row['stop'],fit_nfev=row['fit_states'],seconds=row['fit_s']))
    assert len(history)==24
    save_csv(HERE/'historical.csv',history)
    summary={k:v for k,v in receipt.items() if k!='rows'}
    summary.update(empty_and_code_max_abs=offset,max_state=max(max(r[k] for k in ('max_fit_res','h1_state','h2_state')) for r in rows),
        max_kkt_rel=max(r['max_kkt_rel'] for r in rows),max_kkt_abs=max(r['max_kkt_abs'] for r in rows),
        max_sv=max(max(r[k] for k in ('max_sv','h1_sv','h2_sv')) for r in rows),
        h1_limit=rows[0]['h1_limit'],h2_limit=rows[0]['h2_limit'],score_wall_s=clock()-start,score_cpu_s=cpu()-p0)
    counts={}
    for arm in ARMS:
        sub=[r for r in rows if r['arm']==arm]
        counts[arm]={k:sum(r[k] for r in sub) for k in ('h1_pass','h2_pass','both_pass','accepted','rejected','late',
                   'physics_evals','inr_calls','qp_calls','used_inr','used_edge')}
    summaries={}
    extra=['h1_relative_to_noisy_increment','h2_relative_to_noisy_increment','h1_clean_rms_over_sigma',
           'h2_clean_rms_over_sigma','fit_cpu_s','readout_cpu_s','pair_cost_s','online_ex_setup_s',
           'cost_with_allocated_setup_s','inr_s','inr_setup_s','physical_s','qp_s','fit_sse']
    for arm in ARMS:
        sub=[r for r in rows if r['arm']==arm]
        summaries[arm]={k:float(np.median([r[k] for r in sub])) for k in keys+extra}
    for contrast in ('B-C','D-C','B-D'):
        sub=[r for r in comparisons if r['contrast']==contrast]
        counts[contrast]={k:sum(r[k] for r in sub) for k in ('dual_wave','four')}
        counts[contrast].update({k+'_wins':sum(r[k]>0 if 'iou' in k else r[k]<0 for r in sub) for k in keys if k!='volume_ratio'})
        summaries[contrast]={k:float(np.median([r[k] for r in sub])) for k in keys}
    for arm in ('pm_one_stage','vvna_passive_cov','P5_C','P5_B'):
        sample=[r for r in history if r['method']==arm]
        summaries[arm]={k:float(np.median([float(r[k]) for r in sample])) for k in ('seconds','rel_l2','iou','inside_rel_l2','bg_rms','h1_noisy_rms_over_sigma','h2_noisy_rms_over_sigma')}
    summary.update(medians=summaries,counts=counts,score_at_epoch_s=epoch())
    write_json(HERE/'summary.json',as_json(summary))
    print(counts,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):score()
