"""Post-release mechanism audit, with independent brute-force decisions on all 6553 codes."""
from common import *
import scoring,paired,local_metrics,polish,roundoff
from expanded_run import conditions,extra544,verify_expanded
from score import pair_metrics
def precompute(work,pub,model):
    all_ids=set()
    for spec in conditions():
        with np.load(work/'expanded/scans'/(key(*spec)+'.npz')) as f:
            all_ids.update(f['code_ids'])
    all_ids=np.asarray(sorted(all_ids))
    s,ds=z_to_s(*model.forward(np.zeros(216),jac=True))
    FI=[]
    for i in range(0,len(pub['gamma']),128):
        gamma=pub['gamma'][i:i+128]
        J=transfer_jac(s,ds,gamma)
        FI.append((J*J).sum(1))
    return np.concatenate(FI),all_ids,transfer_jac(s,ds,pub['gamma'][all_ids])
def brute(pub,scan,meta,pre):
    FI,global_ids,J=pre
    steps=json.loads(str(scan['decisions']))
    details=[]
    snr=meta['snr']
    for j,log in enumerate(steps):
        n=log['observed'];s=log['scheduled']
        order=scan['code_ids'][:s]
        sg=predict_sigma(snr,scan['dwell'][:s])
        Z=(J[np.searchsorted(global_ids,order)]/sg[:,None,None]).reshape(-1,216)
        A=Z[:n*20]
        y=((realwave(scan['train'][:n])-pub['wave0'][order[:n]])/sg[:n,None]).ravel()
        m=np.linalg.solve(pub['prior']+A.T@A,A.T@y)
        var=np.linalg.inv(pub['prior']+Z.T@Z).diagonal()
        r=np.maximum(m,0)**2
        w=.75*(r/r.sum() if r.sum()>0 else np.full(216,1/216))+.25/216
        nominal=predict_sigma(snr,t0(24))**2
        prec=1/var
        used=list(order)
        gain=0.
        gap=[]
        for z in range(4):
            scores=np.log1p(FI/(nominal*prec))@w
            scores[used]=-np.inf
            if z==0:
                i=next(int(v) for v in pub[f'empty_{snr}_24'] if v not in used)
            else:
                i=int(np.argmax(scores))
                gap.append(scores[i]-np.partition(scores,-2)[-2])
            gain+=scores[i]
            used.append(i);prec+=FI[i]/nominal
        assert np.array_equal(used[-4:],scan['code_ids'][s:s+4])
        errors=dict(absolute_mean_error=np.max(abs(m-scan['means'][j])),
                    absolute_var_error=np.max(abs(var-scan['variance'][j])),
                    absolute_gain_error=abs(gain-log['gain']))
        assert max(errors.values())<1e-6
        details.append(dict(**errors,min_selection_gap=min(gap),n_verified=4))
    return details
def selected_info(v,truth,inv,source,full,ids):
    truegamma=hardware_loads(full['codes'][ids],ron=2,loss=1,tolerance=inv['tol'])
    parts=truth['fine_fraction']*truth['level'][:,None,None,None]
    p=local_metrics.one(v,truth['fine_x'],parts,truegamma,inv['S'])
    codes=full['global_ids'][ids]
    assert local_metrics.rel(p['direction_FI'],source['all_fisher'][codes])<1e-9
    p.update(pool_to_all=codes,all_signature=source['all_signature'])
    for field in ('amp','wave'):
        for name in ('full','eligible','pool'):
            p[f'{name}_{field}_cumulative']=source[f'{"eligible" if name=="pool" else name}_{field}_cumulative']
    return p,truegamma
def score_expanded(work,out,main):
    start=perf_counter()
    out.mkdir(exist_ok=True)
    dirs=[work/'expanded',work/'fast544']
    for root in dirs:
        verify_expanded(root);roundoff.verify_extra(root)
    audit=dict(time=now())
    pubs=[read(root/'public.npz') for root in dirs]
    full=pubs[0]
    assert len(full['gamma'])==6553
    model=build_model(CONFIG,full)
    hold=Holdouts(CONFIG,read(dirs[0]/'prediction_geometry.npz'))
    pre=precompute(work,full,model)
    src=read(work/'public.npz')
    smallpre=(src['FI'],np.arange(544),src['J'])
    v=make_model('closed_modal',1.,fine=12,geometry_config=CONFIG['geometry_config'])
    rows=[];rounds=[];proved=[]
    for target in NAMES:
        truth=read(work/'vault'/(target+'.npz'));inv=read(work/'instrument'/(target+'.npz'))
        source=read(work/'diagnostics'/(target+'.npz'))
        global_ids=np.unique(np.concatenate([read(dirs[0]/'scans'/(key(*spec)+'.npz'))['code_ids']
                                            for spec in conditions() if spec[0]==target]))
        info,truegamma=selected_info(v,truth,inv,source,full,global_ids)
        J=transfer_jac(inv['S'],info['dS_piecewise'],truegamma)
        large=dict(direction_FI=source['all_fisher'][full['global_ids']],field_roi=np.zeros(6553))
        large['field_roi'][global_ids]=info['field_roi']
        J0=transfer_jac(inv['S'],source['dS_piecewise'],hardware_loads(src['codes'],ron=2,loss=1,tolerance=inv['tol']))
        coarse=z_to_s(model.forward(truth['x'])[0])[0]
        for small,plan in enumerate((conditions(),extra544())):
            pub=pubs[small]
            root=dirs[small]
            for spec in [s for s in plan if s[0]==target]:
                _,snr,k,arm=spec
                name=key(*spec)
                scan=read(root/'scans'/(name+'.npz'))
                extra=root/'roundoff'/(name+'.npz')
                fitted=read(extra if extra.exists() else polish.final_path(root,name))
                row=dict(target=target,arm=arm,snr=snr,k=k,budget_s=k/2,pool=len(pub['codes']),
                         integrated_check=extra.exists(),**json.loads(str(fitted['receipt'])))
                row.update(json.loads(str(scan['receipt'])))
                empty=read((work if small else root)/'scans'/(key(target,snr,k,'empty')+'.npz'))
                clean,blank,diff,times=scoring.audit_scan(pub,inv,empty,scan,source if small else large,row,truth,name)
                checks=brute(pub,scan,row,smallpre if small else pre)
                assert len(times)==len(checks)
                for tr,check in zip(times,checks):
                    rounds.append(dict(pool=row['pool'],**tr,**check))
                row.update(acquisition_replay_max=diff)
                row.update(scoring.independent_fit(pub,fitted,scan,model,hold))
                row.update(scoring.materials(fitted['x'],truth))
                ids=scan['code_ids']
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
                fixed=f'empty_{snr}_24'
                specpub=pub if small else dict(pub,**{fixed:np.searchsorted(global_ids,pub[fixed])})
                local_ids=ids if small else np.searchsorted(global_ids,ids)
                row.update(scoring.fisher(specpub,truth,source if small else info,J0 if small else J,
                                           local_ids,scan['thermal'],scan['sigma'],k,snr,row))
                # A direction and wave upper bound exists for every code. The full spatial trace
                # was computed only on purchased codes in this expanded-pool audit.
                if not small:row['roi_trace_upper_snr']=np.nan
                rows.append(row)
        progress(f'expanded audit {target}')
    assert len(rows)==100 and len(rounds)==280
    save_csv(out/'objects.csv',[r for r in rows if r['pool']==6553])
    save_csv(out/'fast544.csv',[r for r in rows if r['pool']==544])
    save_csv(out/'rounds.csv',rounds)
    audit.update(n=len(rows),n_full=80,n_extra=20,checks=len(rounds),accepted=sum(r['converged'] for r in rows),
                 n_pass=sum(r['acquisition_ok'] for r in rows),elapsed_s=perf_counter()-start)
    for source,fields in ((rows,('max_residual','max_reciprocity','replay_kkt','replay_train_max','replay_h1_max',
                                  'replay_h2_max','acquisition_replay_max')),
                          (rounds,('absolute_mean_error','absolute_var_error','absolute_gain_error'))):
        for field in fields:audit['max_'+field]=float(max(r[field] for r in source))
    audit['min_decision_gap']=float(min(r['min_selection_gap'] for r in rounds))
    write_json(out/'audit.json',audit)
    compare(out,main)
    progress(audit)

def compare(out,main):
    old=paired.rows(main/'objects.csv')
    if (main/'objects_roundoff.csv').exists():old.extend(paired.rows(main/'objects_roundoff.csv'))
    big=paired.rows(out/'objects.csv')
    fast=paired.rows(out/'fast544.csv')
    lookup=paired.index(big)
    for r in old:
        if int(r['k'])==24:
            lookup[r['target'],int(r['snr']),24,r['arm']+'_544']=r
    for r in fast:lookup[r['target'],int(r['snr']),24,'fast544']=r
    pairs=[(arm,24,ref,24) for arm in ('serial','async') for ref in ('empty','fi','empty_544','fi_544')]
    pairs += [(arm,24,arm+'_544',24) for arm in ('serial','async','empty','fi')]
    pairs += [('serial',24,'fast544',24),('fast544',24,'serial_544',24),('fast544',24,'empty_544',24)]
    contrasts,individual=paired.summarize(lookup,pairs)
    save_csv(out/'contrasts.csv',contrasts)
    save_csv(out/'pairs.csv',individual)
    times=paired.rows(out/'rounds.csv');measure=[]
    for pool,arm in ((6553,'serial'),(6553,'async'),(544,'serial')):
        batch=[r for r in times if int(r['pool'])==pool and r['arm']==arm]
        row=dict(pool=pool,arm=arm,n=len(batch),over_15ms=sum(float(r['decision_s'])>=.015 for r in batch),
                 hidden=sum(r['hidden']=='True' for r in batch),max_verified_gain=max(float(r['absolute_gain_error']) for r in batch))
        for met in ('decision_s','cpu_s','rank_s','n_exact','exposed_s'):
            row.update({met+'_'+a:b for a,b in zip(('median','p95','p99','max'),np.percentile([float(r[met]) for r in batch],[50,95,99,100]))})
        measure.append(row)
    save_csv(out/'latency.csv',measure)
    envelope=[]
    for arm in ('empty','fi','serial','async'):
        g=[r for r in big if r['arm']==arm]
        for metric in ('amp','wave'):
            a=np.array([float(r[f'eligible_{metric}_headroom']) for r in g])
            envelope.append(dict(arm=arm,metric=metric,median=np.median(a),gmean=paired.gmean(a),upper=max(a),
                                 n_ge2=(a>=2).sum(),max_target=g[np.argmax(a)]['target']))
    save_csv(out/'upper.csv',envelope)
if __name__=='__main__':
    work=WORK if len(sys.argv)<2 else Path(sys.argv[1])
    out=HERE if len(sys.argv)<3 else Path(sys.argv[2])
    score_expanded(work,out/'expanded',out)
