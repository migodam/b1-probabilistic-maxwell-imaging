"""Offline scoring for all sealed endpoints, including the old published C for context."""
from common import *
from evaluate import material_metrics,holdout_metrics
from design import HOLDOUT_SIGMA
from scipy.stats import chi2

def read(path):
    with np.load(path,allow_pickle=False) as x:return {k:x[k] for k in x.files}
def csvrows(path):
    with path.open() as f:return list(csv.DictReader(f))

def difference(a,b,scale):
    return float(rms(a-b)/scale)
def realdot(a,b):
    return float(np.vdot(a,b).real/a.size)
def scores():
    t,p0=clock(),cpu()
    seal=read_json(OUT/'seal.json')
    assert seal['complete'] and seal['prediction_seal'] and len(seal['rows'])==NPOINTS
    assert seal['forecast_at_epoch_s']>=seal['bare_at_epoch_s']>=seal['at_epoch_s']
    assert tuple(seal['arms'])==ARMS and seal['ids']==IDS
    pred=read(OUT/'predictions.npz')
    assert tuple(pred['arms'])==ARMS and list(pred['ids'])==IDS
    for key,shape in [('x',(6,NA,6,6,6)),('u',(6,NA,12,12,12)),('h1',(6,NA,2,4)),('h2',(6,NA,8,4,4))]:
        assert pred[key].shape==shape and np.isfinite(pred[key]).all()
    with np.load(DATA/'sealed.npz',allow_pickle=False) as f:
        keys='names truth truth_fine h1_raw h1_clean h1_empty h2_raw h2_clean h2_empty h2_code h2_gamma h1_obs_indices h2_active z_h1_empty z_h2_empty'
        ref={k:f[k] for k in keys.split()}
    np.testing.assert_array_equal(pred['h2_code'],ref['h2_code'])
    np.testing.assert_array_equal(ACTIVE[4],ref['h2_active'])
    np.testing.assert_array_equal(np.stack(np.broadcast_arrays(np.array([12,13])[:,None],ACTIVE[4])),ref['h1_obs_indices'])
    offset={k:float(np.max(np.abs(pred[k]-ref[k]))) for k in ('z_h1_empty','z_h2_empty')}
    offset['gamma']=float(np.max(abs(pred['gamma']-ref['h2_gamma'])))
    assert offset['gamma']<1e-12
    for k in ('z_h1_empty','z_h2_empty'):
        offset[k+'_rel']=float(np.linalg.norm(pred[k]-ref[k])/np.linalg.norm(ref[k]))
        assert offset[k+'_rel']<1e-10
    material=read(OUT/'materials.npz')
    vol=float(np.prod(np.diff(material['axes'],axis=1)[:,0]))
    scale=float(2.**.5*HOLDOUT_SIGMA)
    rows=[]
    for receipt in seal['rows']:
        obj,arm=receipt['object_id'],receipt['arm']
        i,j=IDS.index(obj),ARMS.index(arm)
        x=pred['x'][i,j]
        u=pred['u'][i,j]
        assert np.array_equal(x.ravel(),material['x'][i,j])
        assert np.array_equal(u.ravel(),material['u'][i,j])
        r=dict(**receipt,observation_id=obj+'/closed_modal/'+KEY,name=ref['names'][i])
        r.update(material_metrics(x,ref['truth'][i],vol))
        r.update({'fine_'+k:v for k,v in material_metrics(u,ref['truth_fine'][i],vol/8).items()})
        for group in ('h1','h2'):
            whole=pred[group][i,j]
            r.update(holdout_metrics(group,whole,ref,i,triangle=group=='h2'))
            idx=upper if group=='h2' else np.asarray
            r[group+'_noisy_rms_over_sigma']=r[group+'_noisy_rms']/scale
            r[group+'_clean_rms_over_sigma']=r[group+'_clean_rms']/scale
            r[group+'_noisy_relative']=r[group+'_noisy_rms']/rms(idx(ref[group+'_raw'][i]-ref[group+'_empty']))
            size=idx(whole).size
            assert size==(8 if group=='h1' else 80)
            r[group+'_limit']=float(np.sqrt(chi2.ppf(.995,2*size)/(2*size)))
            r[group+'_pass']=bool(r[group+'_noisy_rms_over_sigma']<=r[group+'_limit'])
        r['thermal_pass']=r['h1_pass'] and r['h2_pass']
        rows.append(r)
    save_csv(HERE/'scores.csv',rows)
    metrics='rel_l2 iou inside_rel_l2 bg_rms volume_ratio fine_rel_l2 fine_iou fine_inside_rel_l2 fine_bg_rms fine_volume_ratio h1_noisy_rms_over_sigma h2_noisy_rms_over_sigma h1_clean_rms_over_sigma h2_clean_rms_over_sigma'.split()
    old=csvrows(HERE.parent/'cavity'/'scores.csv')
    history=[r for r in old if r['arm']=='C']
    assert len(history)==6
    save_csv(HERE/'historical_C.csv',history)
    def row(obj,arm):
        return next(r for r in (history if arm=='oldC' else rows) if r['object_id']==obj and (r['arm']==arm or arm=='oldC'))
    pairs=[];signed=[];detail=[]
    methods=(('B','C'),('D','C'),('B','D'),('C','oldC'),('B','oldC'))
    if NA==4:methods+=(('B','C0'),('D','C0'),('C','C0'))
    for newer,base in methods:
        for i,obj in enumerate(IDS):
            a,b=row(obj,newer),row(obj,base)
            delta={k:float(a[k])-float(b[k]) for k in metrics}
            eligible=bool(a['eligible'] and (base=='oldC' or b['eligible']))
            j=ARMS.index(newer)
            if base!='oldC':
                l=ARMS.index(base)
                fine_delta=pred['u'][i,j]-pred['u'][i,l]
                nontrivial=bool(np.linalg.norm(fine_delta)>1e-10)
                if base!='C0':assert np.array_equal(pred['x'][i,j],pred['x'][i,l])
                for group in ('h1','h2'):
                    extract=upper if group=='h2' else np.asarray
                    vnew=extract(pred[group][i,j])/scale
                    vorig=extract(pred[group][i,l])/scale
                    clean=extract(ref[group+'_clean'][i])/scale
                    measured=extract(ref[group+'_raw'][i])/scale
                    d=vnew-vorig
                    a2=realdot(d,d)
                    gain=2*realdot(d,vorig-clean)
                    extra=2*realdot(d,clean-measured)
                    raw_delta=rms(vnew-measured)**2-rms(vorig-measured)**2
                    err=float(raw_delta-a2-gain-extra)
                    assert abs(err)<1e-9
                    signed.append(dict(object_id=obj,group=group,contrast=newer+'-'+base,
                              prediction_shift=rms(d),shift_square=a2,clean_cross=gain,noise_cross=extra,
                              raw_square_delta=raw_delta,closure=err,raw_score_delta=delta[group+'_noisy_rms_over_sigma']))
                true=ref['truth_fine'][i].reshape(-1)
                x=pred['x'][i,j].ravel()
                fine_a=pred['u'][i,j].ravel();fine_b=pred['u'][i,l].ravel()
                W=true-np.kron(ref['truth'][i],np.ones((2,2,2))).ravel()
                q=fine_a-fine_b
                sq=np.linalg.norm(true-fine_a)**2-np.linalg.norm(true-fine_b)**2
                energy=q@(fine_a+fine_b-2*np.kron(pred['x'][i,j],np.ones((2,2,2))).ravel())
                overlap=-2*q@W
                if base=='C0':
                    energy=q@(fine_a+fine_b)
                    overlap=-2*q@true
                assert abs(sq-energy-overlap)<1e-7
                detail.append(dict(object_id=obj,contrast=newer+'-'+base,detail_distance=np.linalg.norm(q),same_means=base!='C0',
                           energy=energy,overlap=overlap,squared_error_delta=sq,closure=sq-energy-overlap))
            else:nontrivial=True
            dual=eligible and nontrivial and all(delta[g+'_noisy_rms_over_sigma']<=0 for g in ('h1','h2'))
            pairs.append(dict(object_id=obj,contrast=newer+'-'+base,eligible=eligible,nontrivial=nontrivial,
                      dual_wave=dual,dual_plus_iou=dual and delta['iou']>=0,
                      dual_plus_both_iou=dual and delta['iou']>=0 and delta['fine_iou']>=0,
                      all_fine=dual and delta['fine_iou']>=0 and delta['fine_rel_l2']<=0,**delta))
    save_csv(HERE/'deltas.csv',pairs);save_csv(HERE/'signed.csv',signed);save_csv(HERE/'details.csv',detail)
    summary={k:v for k,v in seal.items() if k!='rows'}
    extra='fit_s charged_s charged_cpu amortized_s fit_solver_s anchor_s inference_s neural_s detail_qp_s physics_s qp_s readout_s fit_sse initial_fit_sse h1_noisy_relative h2_noisy_relative'.split()
    medians={};results={}
    for arm in tuple(ARMS)+('oldC',):
        records=[row(obj,arm) for obj in IDS]
        medians[arm]={k:float(np.median([float(r[k]) for r in records])) for k in metrics+([] if arm=='oldC' else extra)}
        if arm!='oldC':
            results[arm]={k:sum(r[k] for r in records) for k in ('eligible','late_trials','h1_pass','h2_pass','thermal_pass','fit_states','fit_coarse_states','fit_fine_states','accepted_detail_steps')}
    for a,b in methods:
        label=a+'-'+b
        records=[r for r in pairs if r['contrast']==label]
        medians[label]={k:float(np.median([r[k] for r in records])) for k in metrics}
        results[label]={k:sum(r[k] for r in records) for k in ('eligible','nontrivial','dual_wave','dual_plus_iou','dual_plus_both_iou','all_fine')}
        for k in ('rel_l2','iou','fine_rel_l2','fine_iou','h1_noisy_rms_over_sigma','h2_noisy_rms_over_sigma'):
            results[label][k+'_wins']=sum(r[k]>0 if 'iou' in k else r[k]<0 for r in records)
    summary.update(medians=medians,counts=results,empty_and_code_max_abs=offset,score_at_epoch_s=epoch(),
                   score_s=clock()-t,score_cpu=cpu()-p0,max_state=max(max(r[k] for k in ('max_fit_state','h1_state','h2_state')) for r in rows),
                   max_time=max(r['charged_s'] for r in rows),max_mass_error=max(r['max_mass_error'] for r in rows),
                   max_mean_kkt=max(r['max_coarse_kkt'] for r in rows),max_detail_kkt=max(r['max_detail_kkt'] for r in rows),
                   max_signed_error=max(abs(r['closure']) for r in signed),max_energy_error=max(abs(r['closure']) for r in detail))
    write_json(HERE/'summary.json',as_json(summary));print(results,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):scores()
