"""Score once all legal fits and both unseen predictions have been sealed."""
from runtime import *
from evaluate import material_metrics,holdout_metrics
from scipy.stats import chi2
from collections import Counter

def sealed():
    meta=read_json(OUTPUT/'seal.json')
    lock=spec()
    arms=meta['arms']
    assert meta['lock']==lock and meta['complete'] and meta['prediction_seal']
    assert lock['created_utc_s']<meta['at_epoch_s']<=meta['bare_at_epoch_s']<=meta['forecast_at_epoch_s']
    assert meta['ids']==OBJECTS and arms==lock['arms'] and len(meta['rows'])==ND*len(arms)
    assert [(r['object_id'],r['arm']) for r in meta['rows']]==[(o,a) for o,s in zip(OBJECTS,lock['schedule']) for a in s]
    data=read_npz(OUTPUT/'predictions.npz')
    mat=read_npz(OUTPUT/'materials.npz')
    for x in (data,mat):
        assert list(x['ids'])==OBJECTS and list(x['arms'])==arms
    for field,shape in [('x',(6,6,6)),('u',(12,12,12)),('h1',(2,4)),('h2',(8,4,4))]:
        assert data[field].shape==(ND,len(arms),*shape) and np.isfinite(data[field]).all()
        if field in ('x','u'):assert np.array_equal(data[field].reshape(ND,len(arms),-1),mat[field])
    return meta,data,mat

def protected():
    keys='names truth truth_fine h1_raw h1_clean h1_empty h2_raw h2_clean h2_empty h2_code h2_gamma h1_obs_indices h2_active z_h1_empty z_h2_empty'
    assert read_json(OUTPUT/'seal.json')['prediction_seal']
    old=read_npz(DATA/'sealed.npz',keys.split())
    new=read_npz(OUTPUT/'confirmation'/'sealed.npz',keys.split()+['objects','seeds'])
    assert list(new['objects'])==NEW and list(new['seeds'])==list(SEEDS)
    merged={}
    for key in keys.split():
        if key in ('h2_code','h2_gamma','h2_empty'):
            merged[key]=np.concatenate((np.broadcast_to(old[key],(6,*old[key].shape)),new[key]))
        elif key in ('h1_empty','h1_obs_indices','h2_active','z_h1_empty','z_h2_empty'):
            assert np.allclose(old[key],new[key],atol=1e-10,rtol=1e-10)
            merged[key]=old[key]
        else:merged[key]=np.concatenate((old[key],new[key]))
    return merged

def inner(a,b):
    return float(np.vdot(a,b).real/a.size)

def score():
    start,c=clock(),cpu()
    meta,p,a=sealed()
    arms=meta['arms']
    ref=protected()
    np.testing.assert_array_equal(p['h2_code'],ref['h2_code'])
    np.testing.assert_array_equal(ACTIVE[4],ref['h2_active'])
    np.testing.assert_array_equal(np.stack(np.broadcast_arrays(np.array([12,13])[:,None],ACTIVE[4])),ref['h1_obs_indices'])
    offset={k:float(np.linalg.norm(p[k]-ref[k])/np.linalg.norm(ref[k])) for k in ('z_h1_empty','z_h2_empty')}
    offset['gamma']=float(abs(p['gamma']-ref['h2_gamma']).max())
    assert max(offset.values())<1e-10
    scale=np.sqrt(2.)*HOLDOUT_SIGMA
    volume=float(np.prod(np.diff(a['axes'],axis=1)[:,0]))
    rows=[]
    for receipt in meta['rows']:
        obj,arm=receipt['object_id'],receipt['arm']
        i,j=OBJECTS.index(obj),arms.index(arm)
        x=p['x'][i,j]
        u=p['u'][i,j]
        r=dict(**receipt,observation_id=obj+('/closed_modal/' if i<6 else '/confirmation/')+KEY,name=ref['names'][i])
        r.update(material_metrics(x,ref['truth'][i],volume))
        r.update({'fine_'+k:v for k,v in material_metrics(u,ref['truth_fine'][i],volume/8).items()})
        truth=ref['truth_fine'][i].ravel()
        ground=avg(truth)
        den=np.linalg.norm(truth)**2
        r['mean_error_energy']=8.*np.linalg.norm(x.ravel()-ground)**2/den
        r['detail_error_energy']=np.linalg.norm(u.ravel()-full(x)-truth+full(ground))**2/den
        r['zero_detail_energy']=np.linalg.norm(truth-full(ground))**2/den
        r['resolved_fraction']=1.-r['detail_error_energy']/r['zero_detail_energy']
        r['mean_label_gap']=np.linalg.norm(ground-ref['truth'][i].ravel())/np.linalg.norm(ref['truth'][i])
        assert abs(r['fine_rel_l2']**2-r['mean_error_energy']-r['detail_error_energy'])<1e-9
        truth_mask=truth>=THRESHOLD
        mask=u.ravel()>=THRESHOLD
        r['tp']=int((mask&truth_mask).sum())
        r['fp']=int((mask&~truth_mask).sum())
        r['fn']=int((~mask&truth_mask).sum())
        slot={**ref,'h2_empty':ref['h2_empty'][i]}
        for g in ('h1','h2'):
            wave=p[g][i,j]
            r.update(holdout_metrics(g,wave,slot,i,triangle=g=='h2'))
            select=upper if g=='h2' else np.asarray
            r[g]=r[g+'_noisy_rms']/scale
            r[g+'_clean']=r[g+'_clean_rms']/scale
            r[g+'_relative']=r[g+'_noisy_rms']/rms(select(ref[g+'_raw'][i]-slot[g+'_empty']))
            size=select(wave).size
            assert size==(8 if g=='h1' else 80)
            r[g+'_limit']=float(np.sqrt(chi2.ppf(.995,2*size)/(2*size)))
            r[g+'_pass']=bool(r[g]<=r[g+'_limit'])
        r['thermal_pass']=r['h1_pass'] and r['h2_pass']
        rows.append(r)
    save_csv(BASE/'scores.csv',rows)
    fields='rel_l2 iou inside_rel_l2 bg_rms volume_ratio fine_rel_l2 fine_iou fine_inside_rel_l2 fine_bg_rms fine_volume_ratio h1 h2 h1_clean h2_clean mean_error_energy detail_error_energy resolved_fraction original_sse charged_s'.split()
    extra='whitening_s guide_s filter_s neural_s detail_s anchor_s fit_solver_s fit_s readout_s charged_cpu amortized_s physics_s qp_s h1_relative h2_relative mean_change within_change from_c0_norm'.split()
    lookup={(r['object_id'],r['arm']):r for r in rows}
    methods=[(u,'C0') for u in arms if u!='C0']+[('B',v) for v in arms if v not in ('C0','B')]+[('D','Z')]
    methods.extend([('N','P'),('N','D')])
    pairs=[];signed=[]
    for u,v in methods:
        j,k=arms.index(u),arms.index(v)
        for i,obj in enumerate(OBJECTS):
            left=lookup[obj,u];right=lookup[obj,v]
            delta={f:left[f]-right[f] for f in fields}
            norm=np.linalg.norm(p['u'][i,j]-p['u'][i,k])
            good=left['eligible'] and right['eligible'] and norm>1.e-10
            dual=good and delta['h1']<0. and delta['h2']<0.
            fine=delta['fine_rel_l2']<=0. and delta['fine_iou']>=0.
            coarse=delta['rel_l2']<=0. and delta['iou']>=0.
            r=dict(object_id=obj,panel=group(i),contrast=u+'-'+v,material_distance=norm,distinct_eligible=bool(good),
                    dual=bool(dual),fine=bool(fine),coarse=bool(coarse),dual_fine=bool(dual and fine),
                    all_six=bool(dual and fine and coarse),**delta)
            pairs.append(r)
            for g in ('h1','h2'):
                select=upper if g=='h2' else np.asarray
                a0=select(p[g][i,k])/scale
                b0=select(p[g][i,j])/scale
                clean=select(ref[g+'_clean'][i])/scale
                noisy=select(ref[g+'_raw'][i])/scale
                diff=b0-a0
                energy=inner(diff,diff)
                align=2*inner(diff,a0-clean)
                noise=2*inner(diff,clean-noisy)
                total=float(rms(b0-noisy)**2-rms(a0-noisy)**2)
                gap=total-energy-align-noise
                assert abs(gap)<1.e-9
                signed.append(dict(object_id=obj,panel=group(i),contrast=u+'-'+v,group=g,prediction_move=rms(diff),
                      shift_sq=energy,clean_cross=align,noise_cross=noise,total_sq=total,
                      net=delta[g],clean_net=delta[g+'_clean'],closure=gap))
    save_csv(BASE/'deltas.csv',pairs)
    save_csv(BASE/'signed.csv',signed)
    stats={k:v for k,v in meta.items() if k!='rows'}
    med={};count={}
    def medians(part,keys):return {f:float(np.median([r[f] for r in part])) for f in keys}
    for cohort in ('replay','new'):
        m=med[cohort]={};n=count[cohort]={}
        for arm in arms:
            part=[r for r in rows if r['arm']==arm and r['panel']==cohort]
            assert len(part)==6
            m[arm]=medians(part,fields+extra)
            n[arm]={k:sum(r[k] for r in part) for k in 'eligible h1_pass h2_pass thermal_pass probes late_trials accepted_detail detail_attempts'.split()}
            n[arm]['stops']=dict(Counter(r['stop'] for r in part))
        for left,right in methods:
            tag=left+'-'+right
            part=[r for r in pairs if r['contrast']==tag and r['panel']==cohort]
            assert len(part)==6
            m[tag]=medians(part,fields)
            n[tag]={k:sum(r[k] for r in part) for k in 'distinct_eligible dual fine coarse dual_fine all_six'.split()}
            for k in ('rel_l2','iou','fine_rel_l2','fine_iou','h1','h2','h1_clean','h2_clean','original_sse'):
                n[tag][k+'_wins']=sum(int(r[k]>0 if 'iou' in k else r[k]<0) for r in part)
                n[tag][k+'_ties']=sum(int(r[k]==0) for r in part)
            n[tag]['pass_ids']=[r['object_id'] for r in part if r['all_six']]
    stats.update(medians=med,counts=count,empty_relative=offset,score_epoch_s=epoch(),score_s=clock()-start,score_cpu=cpu()-c,
               max_state=max(max(r[k] for k in ('max_vie','h1_state','h2_state')) for r in rows),max_time=max(r['charged_s'] for r in rows),
               max_kkt_mean=max(r['kkt_mean'] for r in rows),max_kkt_detail=max(r['kkt_detail'] for r in rows),
               max_constraint=max(r['mean_error'] for r in rows),max_signed=max(abs(r['closure']) for r in signed))
    write_json(BASE/'summary.json',as_json(stats))
    for panel in count:
        for k in ('B-C0','B-N','B-P','B-D','B-Z'):print(panel,k,count[panel][k])
if __name__=='__main__':
    with threadpool_limits(limits=1):score()
