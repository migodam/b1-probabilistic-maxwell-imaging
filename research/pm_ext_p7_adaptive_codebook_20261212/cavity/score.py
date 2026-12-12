"""Recompute the registered scores only after all material and wave predictions are sealed."""
from core import *
from evaluate import material_metrics, holdout_metrics
from score_window import save_csv, centered_modulation
from acquire import rms
from collections import Counter
from design import HOLDOUT_SIGMA
from datetime import datetime, timezone

def pair_metrics(out, label, predicted, raw, clean, blank, noise_complex):
    for kind, target in (('noisy',raw),('clean',clean)):
        prefix = f'{label}_{kind}'
        residual = rms(predicted-target)
        out[prefix+'_rms'] = residual
        out[prefix+'_over_sigma'] = residual / noise_complex
        out[prefix+'_relative'] = residual / max(rms(target),1e-30)
        out[prefix+'_contrast_relative'] = residual / max(rms(target-blank),1e-30)
        out[prefix+'_contrast_rms'] = rms(target-blank)
    out[label+'_observed_noise_rms'] = rms(raw-clean)


def extra_material(x, truth, volume):
    a = x>=.3
    b = truth>=.3
    return dict(iou_30=int(np.sum(a & b))/max(int(np.sum(a | b)),1),
                inside_rel_l2_30=float(np.linalg.norm(x[b]-truth[b])/np.linalg.norm(truth[b])),
                bg_rms_30=rms(x[~b]),bg_error_rms_30=rms(x[~b]-truth[~b]),
                volume_30=float(np.sum(a)*volume),true_volume_30=float(np.sum(b)*volume),
                volume_ratio_30=float(np.sum(a)/np.sum(b)))


def ld(A):
    return 2*np.log(cholesky(A,lower=True,check_finite=False).diagonal()).sum()


def dscore(J, P, sigma):
    JJ = J.reshape(-1,216) / sigma
    return ld(P + JJ.T @ JJ) - ld(P)


def d_bound(J, P, sigma, ids):
    # For any K-subset of this finite pool on a fixed chart, by submodularity.
    z=J/sigma
    use=z[ids].reshape(-1,216)
    Q=P+use.T@use
    L=cholesky(Q, lower=True, check_finite=False)
    h=solve_triangular(L,z.reshape(-1,216).T,lower=True,check_finite=False).T.reshape(z.shape)
    G=h@h.transpose(0,2,1)+np.eye(20)
    gain=2*np.log(np.linalg.cholesky(G).diagonal(axis1=1,axis2=2)).sum(1)
    gain[ids]=0.
    k=len(ids)
    total=ld(Q)-ld(P)
    return min(total+np.sort(gain)[-k:].sum(),total/(1-(1-1/k)**k))


def score(work, output):
    tic=perf_counter()
    output.mkdir(exist_ok=True,parents=True)
    legal=read(work/'public.npz')
    planned=list(jobs(legal['objects']))
    seal=json.loads((work/'seal.json').read_text())
    assert seal['n']==300 and seal['files']==[key(*p[1:]) for p in planned]
    truthpack=read(work/'scoring.npz')
    simulator=read(work/'instrument.npz')
    cfg=json.loads((work/'config.json').read_text())
    held=read(work/'prediction_geometry.npz')
    assert not set(map(tuple,legal['codes'])) & set(map(tuple,held['h2_code']))
    model=build_model(cfg,legal)
    P=prior(model)
    gamma=legal['gamma']
    z_blank=legal['z_empty_fine']
    s_blank=z_to_s(z_blank)[0]
    s0,ds0=z_to_s(*model.forward(np.zeros(216),jac=True))
    empty_j=transfer_jac(s0,ds0,gamma)
    audit={'replay_max_abs':0.,'prediction_max_abs':0.,'first8_equivalent':0,'n_dual_predictions':0,
           'candidates':len(gamma),'sealed_at':seal['utc'],'score_opened_at':datetime.now(timezone.utc).isoformat()}
    metrics=[]
    rounds=[]
    volume=float(np.prod(np.diff(legal['axes'],axis=1)[:,0]))
    active=None
    times={}
    for prefix in ('empty','oracle'):
        costs=json.loads((work/(prefix+'_cost.json')).read_text())
        times[prefix] = dict(setup_s=sum(c['setup_s'] for c in costs),overall_s=sum(c['overall_s'] for c in costs),
                           design_s=sum(d['total_s'] for c in costs for d in c['designs'].values()),
                           design_cpu_s=sum(d['cpu_s'] for c in costs for d in c['designs'].values()))
    for i,target,snr,k,budget,arm in planned:
        name=key(target,snr,k,budget,arm)
        data=read(work/'predictions'/(name+'.npz'))
        row=json.loads(str(data['receipt']))
        assert row['observation_id']==name
        row['shape']=str(truthpack['names'][i])
        row.update(cap=45,key=name,overrun_s=max(0,row['charged_s']-budget),
                   hold_s=row['decision_reserved_s'],predict_s=row['prediction_s'],
                   predict_cpu_s=row['prediction_cpu_s'], max_resid=row['max_residual'],
                   accepted=int(data['trace'][:,3].sum()),objective=float(np.min(data['trace'][:,1])))
        if len(data['trace'])>=10:
            row['objective_last10_fraction']=1-row['objective']/float(np.min(data['trace'][:-9,1]))
        x=data['x']
        ideal=truthpack['truth'][i].ravel()
        truefine=truthpack['truth_fine'][i].ravel()
        xf=x.reshape(6,6,6).repeat(2,0).repeat(2,1).repeat(2,2).ravel()
        row.update(material_metrics(x,ideal,volume))
        row.update(extra_material(x,ideal,volume))
        occupancy=(truefine>0).reshape(6,2,6,2,6,2)
        inside=occupancy.all(axis=(1,3,5)).ravel()
        bg=~occupancy.any(axis=(1,3,5)).ravel()
        row.update(interior_voxels=int(inside.sum()),background_voxels=int(bg.sum()),
                   target_interior_rel_l2=(rms(x[inside]-ideal[inside])/rms(ideal[inside]) if inside.any() else np.nan),
                   target_support_rel_l2=rms(x[~bg]-ideal[~bg])/rms(ideal[~bg]),
                   background_rms=rms(x[bg]-ideal[bg]),
                   volume_30_cm3=row['volume_30']*(100*299792458/3.e9)**3,
                   reference_volume_30_cm3=row['true_volume_30']*(100*299792458/3.e9)**3)
        if i==2:
            core=truefine>=2.9
            shell=(truefine>=1.6)&(truefine<=1.9)
            row.update(core_mean_contrast=float(xf[core].mean()),shell_mean_contrast=float(xf[shell].mean()))
        row.update({'fine_'+key0:value for key0,value in
                    {**material_metrics(xf,truefine,volume/8),**extra_material(xf,truefine,volume/8)}.items()})
        code_ids=data['code_ids']
        np.testing.assert_array_equal(data['codes'],legal['codes'][code_ids])
        assert len(set(code_ids))==k
        true_gamma=hardware_loads(data['codes'],ron=2,loss=1,tolerance=simulator['tol'][i])
        clean=load(simulator['S'][i],ACTIVE4,true_gamma)[0]
        y=clean+row['thermal_sigma']*simulator['noise'][i,:k]
        blank=load(s_blank,ACTIVE4,true_gamma)[0]
        pred=load(data['S'],ACTIVE4,gamma[code_ids])[0]
        audit['replay_max_abs']=max(audit['replay_max_abs'],float(np.max(abs(y-data['train']))))
        audit['prediction_max_abs']=max(audit['prediction_max_abs'],float(np.max(abs(pred-data['pred']))))
        np.testing.assert_allclose(y,data['train'],atol=1e-13,rtol=1e-13)
        np.testing.assert_allclose(pred,data['pred'],atol=1e-13,rtol=1e-13)
        row['replay_max_abs']=float(np.max(abs(y-data['train'])))
        row['train_remap_error']=float(np.max(abs(pred-data['pred'])))
        pair_metrics(row,'train',upper(pred),upper(y),upper(clean),upper(blank),np.sqrt(2)*row['thermal_sigma'])
        for label in ('h1','h2'):
            triangle=(label=='h2')
            base=holdout_metrics(label,data[label],truthpack,i,triangle=triangle)
            row.update(base)
            f=upper if triangle else np.asarray
            pair_metrics(row,label,f(data[label]),f(truthpack[label+'_raw'][i]),f(truthpack[label+'_clean'][i]),
                         f(truthpack[label+'_empty']),np.sqrt(2)*HOLDOUT_SIGMA)
            row[label+'_sigma']=row[label+'_noisy_over_sigma']
            row[label+'_clean_sigma']=row[label+'_clean_over_sigma']
            row[label+'_blank_sigma']=row[label+'_noisy_contrast_rms']/(np.sqrt(2)*HOLDOUT_SIGMA)
            row[label+'_noise_realization_sigma']=row[label+'_observed_noise_rms']/(np.sqrt(2)*HOLDOUT_SIGMA)
            row[label+'_contrast_relative']=row[label+'_noisy_contrast_relative']
            row[label+'_count']=int(f(data[label]).size)
            row[label+'_sigma_real_component']=float(HOLDOUT_SIGMA)
            for field in ('clean_rms','noisy_rms'):
                assert abs(base[label+'_'+field]-row[label+'_'+field])<1e-14
        audit['n_dual_predictions']+=1
        delta=truthpack['h2_clean'][i]-truthpack['h2_empty']
        row['h2_modulated_rel_l2']=rms(upper(centered_modulation(data['h2']-truthpack['h2_clean'][i]))) / rms(upper(centered_modulation(delta)))
        if active!=i:
            active=i
            s,ds=z_to_s(*model.forward(ideal,jac=True))
            target_j=transfer_jac(s,ds,gamma)
        matched_sigma=schedule(k,budget,snr,'empty',legal['floor'])['sigma']
        row['logdet_truth']=dscore(target_j[code_ids],P,row['sigma'])
        row['logdet_truth_static_sigma']=dscore(target_j[code_ids],P,matched_sigma)
        row['logdet_empty']=dscore(empty_j[code_ids],P,row['sigma'])
        Z=target_j[code_ids].reshape(-1,216)/row['sigma']
        row['trace_truth']=np.trace(np.linalg.inv(P+Z.T@Z))
        if arm=='random':
            oracle=read(work/'predictions'/(key(target,snr,k,budget,'oracle')+'.npz'))
            upper_bound=d_bound(target_j,P,matched_sigma,oracle['code_ids'])
        row['truth_D_upper_static_sigma']=upper_bound
        assert row['logdet_truth_static_sigma']<=upper_bound+1e-7
        # Compare the held projection and coarse material mismatch, never used to select.
        matched_clean=load(s,ACTIVE4,gamma[code_ids])[0]
        fine_nominal=load(simulator['S'][i],ACTIVE4,gamma[code_ids])[0]
        row['tol_mismatch_sigma']=rms(upper(clean-fine_nominal))/(np.sqrt(2)*row['thermal_sigma'])
        row['grid_mismatch_sigma']=rms(upper(matched_clean-fine_nominal))/(np.sqrt(2)*row['thermal_sigma'])
        if arm=='cl':
            padded=read(work/'predictions'/(key(target,snr,k,budget,'empty_pad')+'.npz'))
            np.testing.assert_array_equal(data['train'][:8],padded['train'][:8])
            np.testing.assert_array_equal(data['code_ids'][:8],padded['code_ids'][:8])
            audit['first8_equivalent']+=1
            row['overlap_later_pad']=len(set(data['code_ids'][8:]) & set(padded['code_ids'][8:]))
            details=json.loads(str(data['decisions']))
            assert len(details)==len(data['trajectory'])==(k-8)//4
            for j,(step_row,estimate) in enumerate(zip(details,data['trajectory'])):
                obs=step_row['obs']
                assert obs==8+j*4 and [int(a) for a in step_row['next_codes'].split()]==list(code_ids[obs:obs+4])
                step_row.update(target=target,snr=snr,k=k,budget_s=budget,observation_id=name,
                                step=j+1,initial_rel_l2=float(np.linalg.norm(estimate-ideal)/np.linalg.norm(ideal)))
                actual_delta=dscore(target_j[code_ids[:obs+4]],P,row['sigma'])-dscore(target_j[code_ids[:obs]],P,row['sigma'])
                reference_delta=dscore(target_j[np.r_[code_ids[:obs],padded['code_ids'][obs:obs+4]]],P,row['sigma'])-dscore(target_j[code_ids[:obs]],P,row['sigma'])
                step_row['truth_gain']=actual_delta
                step_row['fixed_next_gain_given_cl_past']=reference_delta
                step_row['fixed_next_overlaps_past']=len(set(code_ids[:obs])&set(padded['code_ids'][obs:obs+4]))
                rounds.append(step_row)
        metrics.append(row)
    assert len(metrics)==300 and len(rounds)==120
    main=[r for r in metrics if r['arm']!='empty_pad']
    pad=[r for r in metrics if r['arm']=='empty_pad']
    save_csv(output/'objects.csv',main)
    save_csv(output/'empty_pad.csv',pad)
    save_csv(output/'rounds.csv',rounds)
    cols=['rel_l2','iou_30','inside_rel_l2_30','bg_rms_30','volume_ratio_30','fine_rel_l2','fine_iou_30',
          'h1_noisy_contrast_relative','h2_noisy_contrast_relative','h1_clean_contrast_relative','h2_clean_contrast_relative',
          'h1_clean_over_sigma','h2_clean_over_sigma','h1_noisy_over_sigma','h2_noisy_over_sigma','thermal_sigma',
          'logdet_truth','logdet_truth_static_sigma','logdet_empty','decision_s','decision_reserved_s','fit_s','nfev',
          'grid_mismatch_sigma','tol_mismatch_sigma','end_to_end_s']
    summary=[]
    for k,budget in SLOTS:
        for snr in SNRS:
            for arm in (*ARMS,'empty_pad'):
                group=[r for r in metrics if (r['k'],r['budget_s'],r['snr'],r['arm'])==(k,budget,snr,arm)]
                assert len(group)==6
                summary.append(dict(k=k,budget_s=budget,snr=snr,arm=arm,n=len(group),
                               on_time=sum(r['acquisition_ok'] for r in group),
                               **{k0:float(np.median([r[k0] for r in group])) for k0 in cols}))
    save_csv(output/'summary.csv',summary)
    audit.update(n=len(metrics),h1_total=sum(r['h1_count'] for r in metrics),h2_total=sum(r['h2_count'] for r in metrics),
                 round_count=len(rounds),late_rounds=sum(r['late'] for r in rounds),
                 late_scans=sum(r['decision_late'] for r in metrics),late_fits=sum(r['fit_late'] for r in metrics),
                 max_decision_s=max(r['decision_s'] for r in rounds),max_sv=max(r['max_sv'] for r in metrics),
                 stop_counts=dict(Counter(r['stop'] for r in metrics)),
                 max_state_residual=max(r['max_residual'] for r in metrics+rounds),
                 max_state_reciprocity=max(r['max_reciprocity'] for r in metrics+rounds),
                 setup_and_design=times,score_and_audit_s=perf_counter()-tic)
    write_json(output/'score_checks.json',audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    score(WORK if len(sys.argv)==1 else Path(sys.argv[1]),HERE if len(sys.argv)<3 else Path(sys.argv[2]))
