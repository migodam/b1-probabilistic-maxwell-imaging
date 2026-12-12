"""Full held-out scoring and independent replay of the final physical equations."""
from common import *
from polish import completed_seal,final_path
from local_metrics import rel
from scipy.ndimage import maximum_filter,label
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from evaluate import material_metrics
from score import pair_metrics,extra_material,ld
from collections import Counter

def accuracy_volume(x,ref):
    n=ref.shape[0];volume=(WIDTH/n)**3
    a=x.ravel();b=ref.ravel()
    hit=a>=.30;truth=b>=.30
    pos=int(hit.sum());fp=int(np.sum(hit&~truth));fn=int(np.sum(~hit&truth))
    vals=material_metrics(a,b,volume)
    vals.update(extra_material(a,b,volume))
    vals.update(fpr=fp/(~truth).sum(),fdp=fp/max(pos,1),fp=fp,fn=fn,n_positive=pos,
                support_fraction=truth.mean(),estimated_fraction=hit.mean(),empty_prediction=pos==0,
                recall=1-fn/truth.sum(),mass_ratio=a.sum()/b.sum())
    return vals
def localization(x,ref):
    centers=ref['centers']
    m=len(centers)
    n=6
    g=center_grid(n)
    y=x.reshape(n,n,n)
    threshold=y>=.30
    peak=(maximum_filter(y,size=3,mode='constant')==y)&threshold
    lab,count=label(peak,structure=np.ones((3,3,3)))
    modes=np.array([g[lab==i].mean(0) for i in range(1,count+1)]).reshape(-1,3)
    D=cdist(centers,modes)*n
    cost=np.where(D<=1.5,D,1e4)
    ii,jj=linear_sum_assignment(cost)
    dist=np.full(m,np.nan)
    for i,j in zip(ii,jj):
        if D[i,j]<=1.5:dist[i]=D[i,j]
    matches=np.isfinite(dist)
    centroid=(g*y[...,None]).sum((0,1,2))/max(y.sum(),1e-30)
    truecenter=np.average(centers,axis=0,weights=ref['volume']*ref['level'])
    top=g.reshape(-1,3)[np.argmax(y)]
    result=dict(centroid_error=float(np.linalg.norm(centroid-truecenter)*n),
                peak_error=np.linalg.norm(centers-top,axis=1).min()*n,
                n_local_peaks=count,n_components=m,n_matched=matches.sum(),n_missed=m-matches.sum(),
                peak_false_detections=count-int(matches.sum()),all_detected=matches.all(),
                matched_distance=(np.nanmean(dist) if matches.any() else np.nan),
                penalized_distance=np.nan_to_num(dist,nan=1.5).mean(),peak_height=y.max())
    for i,v in enumerate(dist,start=1):result[f'component_{i}_distance']=v
    return result
def materials(x,ref):
    xf=x.reshape(6,6,6).repeat(2,axis=0).repeat(2,axis=1).repeat(2,axis=2)
    metrics=accuracy_volume(x,ref['x'])
    metrics.update({'fine_'+k:v for k,v in accuracy_volume(xf,ref['fine_x']).items()})
    metrics.update(localization(x,ref))
    cores=ref['fine_core']
    truth=ref['fine_x']
    ratios=[]
    for j,mask in enumerate(cores,start=1):
        est=xf[mask].mean()
        target=truth[mask].mean()
        metrics[f'component_{j}_core_mean']=est
        metrics[f'component_{j}_core_truth']=target
        metrics[f'component_{j}_platform']=ref['level'][j-1]
        ratios.append(est/target)
    core=cores.any(0)
    metrics.update(core_mean=xf[core].mean(),core_truth=truth[core].mean(),
                   core_ratio=np.mean(ratios),core_abs_error=np.mean(np.abs(np.array(ratios)-1)),
                   core_relative_l2=rel(xf[core],truth[core]),
                   volume_fraction=float(ref['volume'].sum()),sampled_fraction=float(ref['fine_fraction'].sum(0).mean()),
                   is_weak=bool(ref['weak']),empty_center_percentile=float(ref['empty_fi_percentile']))
    return metrics
def fisher(pub,truth,info,J,ids,thermal_sigma,sg,k,snr,meta):
    sig0=thermal(snr,t0(k))
    amp=info['direction_FI']
    signature=info['all_signature'][info['pool_to_all']]
    mask=truth['x'].ravel()>=.30
    M=J[ids].reshape(-1,216)/np.repeat(sg,20)[:,None]
    P=pub['prior']
    H=P+M.T@M
    variance=cho_solve(cho_factor(H,lower=True,check_finite=False),np.eye(216),check_finite=False).diagonal()
    v=(t0(k)-np.zeros(k))
    reporting=dict(logdet_truth=ld(H)-ld(P),trace_truth=variance.sum(),trace_roi=variance[mask].sum(),
                   roi_var=variance[mask].mean())
    for field,values in (('amp',amp),('wave',signature)):
        paid=np.sum(values[ids]/thermal_sigma**2)
        full=values[ids].sum()/sig0**2
        reporting[field+'_FI']=paid
        reporting[field+'_snr']=np.sqrt(paid)
        reporting[field+'_snr_no_delay']=np.sqrt(full)
        reporting[field+'_snr_loss']=1-np.sqrt(paid/full)
        for space in ('pool','eligible','full'):
            upper_snr=np.sqrt(info[f'{space}_{field}_cumulative'][k-1])/sig0
            reporting[f'{space}_{field}_upper_snr']=upper_snr
            reporting[f'{space}_{field}_upper_fi']=upper_snr**2
            reporting[f'{space}_{field}_headroom']=upper_snr/np.sqrt(paid)
            assert upper_snr>=np.sqrt(paid)*(1-1e-10)
        if meta['arm'] in ('serial','async'):
            fixed=pub[f'empty_{snr}_{k}']
            nn=4 if meta['arm']=='serial' else 8
            delta=values[ids].sum()-values[fixed].sum()
            # Constant *exposed* latency per active batch, holding the purchased path fixed.
            den=values[ids[nn:]].sum()
            reporting[field+'_lifetime_ms']=16000*t0(k)*delta/den if den>0 else np.nan
    reporting['local_fisher']=reporting['amp_FI']
    reporting['local_snr']=reporting['amp_snr']
    reporting['matched_wave_snr']=reporting['wave_snr']
    reporting['roi_fisher_trace']=np.sum(info['roi_trace_FI'][ids]/thermal_sigma**2)
    reporting['roi_trace_snr']=np.sqrt(reporting['roi_fisher_trace'])
    reporting['roi_trace_upper_snr']=np.sqrt(np.sort(info['roi_trace_FI'])[-k:].sum())/sig0
    B=(info['component_jac'][ids]/thermal_sigma[:,None,None]).reshape(k*20,-1)
    T=(info['translation_jac'][ids]/thermal_sigma[:,None,None]).reshape(k*20,3)
    U=T-B@np.linalg.lstsq(B,T,rcond=None)[0]
    translation=U.T@U
    reporting['translation_rms_bound_steps']=np.sqrt(np.trace(np.linalg.inv(translation)))
    for j,b in enumerate(B.T,start=1):reporting[f'component_{j}_snr']=np.linalg.norm(b)
    if B.shape[1]>1:reporting['component_correlation']=float(np.corrcoef(B,rowvar=False)[0,1])
    weights=1/thermal_sigma**2
    for name in ('field_mean','field_roi','electric_roi','electric_total'):
        reporting[name]=np.average(info[name][ids],weights=weights)
    reporting['field_focus']=reporting['field_roi']/reporting['field_mean']
    reporting['electric_share']=reporting['electric_roi']/reporting['electric_total']
    return reporting

def independent_fit(pub,fit,scan,model,held):
    x=fit['x']
    m=model.model
    z,dz=m.forward(x,jac=True,audit=True)
    s,ds=z_to_s(z+model.offset,dz)
    train,jac=load(s,ACTIVE4,pub['gamma'][scan['code_ids']],ds)
    h1,h2=held.waves(x.tobytes())
    J=upper_jac(jac)/scan['sigma'][:,None,None]
    R=upper(train-scan['train'])/scan['sigma'][:,None]
    g=np.einsum('kmq,km->q',J.conj(),R).real+pub['prior']@x
    objective=.5*(np.linalg.norm(R)**2+x@pub['prior']@x)
    receipt=json.loads(str(fit['receipt']))
    checks=dict(replay_S_max=float(abs(s-fit['S']).max()),replay_train_max=float(abs(train-fit['pred']).max()),
                replay_h1_max=float(abs(h1-fit['h1']).max()),replay_h2_max=float(abs(h2-fit['h2']).max()),
                replay_gradient_max=float(abs(g-fit['gradient']).max()),
                replay_residual=m.last_audit['relative_state_residual'],
                replay_cost_error=abs(objective-receipt['objective'])/objective)
    assert max(checks.values())<1e-7,checks
    checks['replay_kkt']=np.max(abs(x-np.clip(x-g,0.,4.)))
    checks['converged']=bool(receipt['fit_success'] and checks['replay_kkt']<=1e-4)
    return checks

def audit_scan(pub,inv,empty,scan,info,meta,ref,name):
    ids=scan['code_ids']
    k=meta['k'];snr=meta['snr'];arm=meta['arm']
    assert len(np.unique(ids))==len(ids)==k
    assert np.array_equal(scan['codes'],pub['codes'][ids])
    gamma=hardware_loads(scan['codes'],ron=2,loss=1,tolerance=inv['tol'])
    clean=load(inv['S'],ACTIVE4,gamma)[0]
    blank=load(pub['s0'],ACTIVE4,gamma)[0]
    expected=clean+thermal(snr,scan['dwell'])[:,None,None]*inv['thermal_unit'][:k]
    diff=abs(expected-scan['train']).max()
    assert diff<1e-12
    np.testing.assert_allclose(scan['sigma'],predict_sigma(snr,scan['dwell']),rtol=1e-13,atol=1e-14)
    fixed=pub[f'empty_{snr}_{k}']
    nstart=8 if arm=='async' else 4
    if arm in ('serial','async',*EXTRA):
        np.testing.assert_array_equal(ids[:nstart],fixed[:nstart])
        np.testing.assert_array_equal(scan['train'][:nstart],empty['train'][:nstart])
    else:
        target={'empty':fixed,'fi':pub[f'fi_{snr}_{k}'],'random':np.arange(k),
                'oracle':np.argsort(-info['direction_FI'],kind='stable')[:k]}[arm]
        np.testing.assert_array_equal(ids,target)
    decisions=json.loads(str(scan['decisions']))
    assert len(decisions)==((k-nstart)//4 if arm in ('serial','async',*EXTRA) else 0)
    rounds=[]
    for j,step in enumerate(decisions):
        n=step['observed'];s=step['scheduled']
        assert n==4+j*4 and s==n+4*int(arm=='async')
        assert step['start_s']>=scan['observed'][n//4-1,2]-1e-10
        if arm=='async':
            assert np.isclose(step['start_s'],scan['observed'][n//4,1])
        assert abs(step['ready_s']-step['start_s']-step['decision_s'])<1e-10
        assert step['ready_s']<=scan['observed'][s//4,1]+1e-10
        assert np.array_equal(ids[s:s+4],list(map(int,step['next_codes'].split())))
        exposed=max(0.,step['decision_s']-(.012*(s-n)+4*scan['dwell'][n:s].sum()))
        assert abs(exposed-step['exposed_s'])<1e-10
        assert abs(scan['dwell'][s]-max(1e-9,t0(k)-exposed/16))<1e-10
        anchor=np.maximum(scan['means'][j],0.)
        variance=scan['variance'][j]
        focus=scan['weight'][j]
        batch=ids[s:s+4]
        alt=fixed[s:s+4]
        mask=ref['x'].ravel()>=.30
        d=localization(focus,ref)
        witness=dict(observation_id=name,target=meta['target'],snr=snr,k=k,budget_s=k/2,arm=arm,step=j+1,
                     initial_rel_l2=rel(anchor,ref['x'].ravel()),peak_error=d['peak_error'],
                     centroid_error=d['centroid_error'],posterior_total_variance=variance.sum(),
                     posterior_roi_variance=variance[mask].mean(),roi_weight=focus[mask].sum(),
                     roi_fraction=mask.mean(),roi_boost=focus[mask].sum()/mask.mean(),
                     roi_power=info['field_roi'][batch].mean(),
                     empty_roi_power=info['field_roi'][alt].mean(),
                     batch_true_fi=np.sum(info['direction_FI'][batch]/scan['thermal'][s:s+4]**2),
                     fixed_batch_true_fi=np.sum(info['direction_FI'][alt])/thermal(snr,t0(k))**2,
                     **step)
        rounds.append(witness)
    integration=4*scan['dwell'].sum()
    elapsed=1.032+.012*k+integration+sum(v['exposed_s'] for v in decisions)
    assert abs(elapsed-meta['charged_s'])<1e-9
    assert not meta['acquisition_ok'] or abs(elapsed-k/2)<1e-9
    return clean,blank,diff,rounds
def score(work,out):
    out.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    online=completed_seal(work,False)
    sealed=completed_seal(work)
    from roundoff import verify_extra
    extra=verify_extra(work)
    replacement=[]
    reading=now()
    inputs=json.loads((work/'input_receipt.json').read_text())
    for p,h in inputs['files'].items():assert hashfile(work/p)==h
    pub=read(work/'public.npz')
    predgeo=read(work/'prediction_geometry.npz')
    assert not set(map(tuple,predgeo['h2_code']))&set(map(tuple,pub['codes']))
    model=build_model(CONFIG,pub)
    hold=Holdouts(CONFIG,predgeo)
    rows=[];rounds=[];gallery=[];prior_scores=[]
    for target in NAMES:
        truth=read(work/'vault'/(target+'.npz'))
        inv=read(work/'instrument'/(target+'.npz'))
        info=read(work/'diagnostics'/(target+'.npz'))
        actual=hardware_loads(pub['codes'],ron=2,loss=1,tolerance=inv['tol'])
        J=transfer_jac(inv['S'],info['dS_piecewise'],actual)
        coarse=z_to_s(model.forward(truth['x'])[0])[0]
        metadata=dict(target=target,weak=bool(truth['weak']),components=len(truth['centers']),
                      continuous_fraction=float(truth['volume'].sum()),fine_mean_fraction=truth['fine_fraction'].sum(0).mean(),
                      coarse_mask_fraction=(truth['x']>=.3).mean(),fine_mask_fraction=(truth['fine_x']>=.3).mean(),
                      center_percentile=float(truth['empty_fi_percentile']),empty_q25=float(truth['q25']),
                      empty_fi=float(truth['local_empty_fi']),gap=float(truth['gap']))
        for j,(center,level) in enumerate(zip(truth['centers'],truth['level']),1):
            metadata.update({f'{ax}_{j}':v for ax,v in zip('xyz',center)})
            metadata[f'level_{j}']=level
        gallery.append(metadata)
        for spec in [s for s in all_jobs() if s[0]==target]:
            _,snr,k,arm=spec
            name=key(*spec)
            scan=read(work/'scans'/(name+'.npz'))
            fitted=read(final_path(work,name))
            receipt=json.loads(str(fitted['receipt']))
            row=dict(target=target,arm=arm,k=k,snr=snr,budget_s=k/2,**receipt)
            row.update(json.loads(str(scan['receipt'])))
            assert row['observation_id']==name
            empty=read(work/'scans'/(key(target,snr,k,'empty')+'.npz'))
            clean,blank,diff,decisions=audit_scan(pub,inv,empty,scan,info,row,truth,name)
            rounds.extend(decisions)
            row['acquisition_replay_max']=diff
            row.update(independent_fit(pub,fitted,scan,model,hold))
            ids=scan['code_ids']
            row.update(materials(fitted['x'],truth))
            row.update(fisher(pub,truth,info,J,ids,scan['thermal'],scan['sigma'],k,snr,row))
            row.update(continued='continuation_nfev' in row,thermal_sigma_rms=rms(scan['thermal']),
                       end_to_end_s=row['charged_s']+row['fit_s']+row['predict_s'],
                       h1_count=8,h2_count=80,code_ids=' '.join(map(str,ids)))
            thermal_complex=np.sqrt(2)*row['thermal_sigma_rms']
            pair_metrics(row,'train',upper(fitted['pred']),upper(scan['train']),upper(clean),upper(blank),thermal_complex)
            mismatch=upper(load(coarse,ACTIVE4,pub['gamma'][ids])[0]-load(inv['S'],ACTIVE4,pub['gamma'][ids])[0])
            row['grid_mismatch_sigma']=rms(mismatch)/thermal_complex
            row['tol_mismatch_sigma']=rms(upper(clean-load(inv['S'],ACTIVE4,pub['gamma'][ids])[0]))/thermal_complex
            row['grid_mismatch_contrast']=rms(mismatch)/rms(upper(clean-blank))
            for field in ('h1','h2'):
                f=upper if field=='h2' else np.asarray
                pair_metrics(row,field,f(fitted[field]),f(truth[field+'_raw']),f(truth[field+'_clean']),
                            f(truth[field+'_empty']),np.sqrt(2)*HOLDOUT_SIGMA)
                row[field+'_contrast_relative']=row[field+'_noisy_contrast_relative']
                row[field+'_sigma']=row[field+'_noisy_over_sigma']
                row[field+'_clean_sigma']=row[field+'_clean_over_sigma']
                row[field+'_sigma_real_component']=HOLDOUT_SIGMA
                assert f(fitted[field]).size==row[field+'_count']
            if row['continued']:
                before=read(work/'predictions'/(name+'.npz'))
                prior=dict(target=target,k=k,snr=snr,arm=arm,before_kkt=row['before_continuation_kkt'],
                           final_kkt=row['kkt'],final_success=row['converged'],hessian_fd=row['hessian_FD_rel'],
                           cost_s=row['continuation_s'],n_eval=row['continuation_nfev'])
                before_mat=materials(before['x'],truth)
                for field in ('rel_l2','iou_30'):
                    prior['before_'+field]=before_mat[field]
                    prior['final_'+field]=row[field]
                for field in ('h1','h2'):
                    f=upper if field=='h2' else np.asarray
                    prior['before_'+field]=rms(f(before[field]-truth[field+'_raw']))/rms(f(truth[field+'_raw']-truth[field+'_empty']))
                    prior['final_'+field]=row[field+'_contrast_relative']
                prior_scores.append(prior)
            if name in extra['files']:
                other=read(work/'roundoff'/(name+'.npz'))
                alt=row.copy()
                alt.update(json.loads(str(other['receipt'])))
                alt.update(independent_fit(pub,other,scan,model,hold))
                alt.update(materials(other['x'],truth))
                alt['end_to_end_s']=alt['charged_s']+alt['fit_s']+alt['predict_s']
                pair_metrics(alt,'train',upper(other['pred']),upper(scan['train']),upper(clean),upper(blank),thermal_complex)
                for field in ('h1','h2'):
                    f=upper if field=='h2' else np.asarray
                    pair_metrics(alt,field,f(other[field]),f(truth[field+'_raw']),f(truth[field+'_clean']),
                                f(truth[field+'_empty']),np.sqrt(2)*HOLDOUT_SIGMA)
                    alt[field+'_contrast_relative']=alt[field+'_noisy_contrast_relative']
                    alt[field+'_sigma']=alt[field+'_noisy_over_sigma']
                    alt[field+'_clean_sigma']=alt[field+'_clean_over_sigma']
                assert alt['converged']
                replacement.append(alt)
            rows.append(row)
        progress('replayed '+target)
    assert len(rows)==540 and len(rounds)==660
    save_csv(out/'objects.csv',rows)
    if replacement:save_csv(out/'objects_roundoff.csv',replacement)
    save_csv(out/'rounds.csv',rounds)
    save_csv(out/'targets.csv',gallery)
    if prior_scores:save_csv(out/'continuation.csv',prior_scores)
    group=Counter(r['stop'] for r in rows)
    audit=dict(first_seal=online['time'],final_seal=sealed['time'],roundoff_seal=extra['time'],n_roundoff=len(replacement),score_open=reading,stop_counts=dict(group),
               replay_count=len(rows),n_rounds=len(rounds),online_count=online['jobs'].__len__(),
               n_pass=sum(r['converged'] for r in rows),n_before_fail=len(prior_scores),
               n_ontime=sum(r['acquisition_ok'] for r in rows),
               h1_complex=8*len(rows),h2_complex=80*len(rows),seconds=perf_counter()-start)
    for metric in ('replay_S_max','replay_train_max','replay_h1_max','replay_h2_max',
                   'replay_gradient_max','replay_residual','replay_cost_error','replay_kkt','acquisition_replay_max',
                   'max_residual','max_reciprocity','max_sv','kkt'):
        audit['max_'+metric]=float(max(r[metric] for r in rows))
    write_json(out/'score_checks.json',audit)
    progress(audit)
if __name__=='__main__':score(WORK if len(sys.argv)==1 else Path(sys.argv[1]),HERE if len(sys.argv)<3 else Path(sys.argv[2]))
