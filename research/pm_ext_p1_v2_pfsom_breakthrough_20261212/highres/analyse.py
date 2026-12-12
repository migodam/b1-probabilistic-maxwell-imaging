"""One offline evaluation. No information is returned to a reconstruction."""
from collections import Counter,defaultdict
import json
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

from common import (BUDGETS,HERE,OUT,NORMAL_DATA,HIGH_DATA,TRAIN,np,prediction,applicable)
from seal import both_sealed,cases
from contract import NC,UPPER,coded,take_upper,load_states
from device import fixtures
from reconstruct import regularizer
from score import (THRESHOLDS, material_reference, material_metrics, wave_metrics,
                   rel_l2, upper_triangle, write_csv)
from scipy.linalg import svd

EVIDENCE = HERE/'evidence'
WAVE = ('contrast_relative','raw_relative','sigma','clean_contrast_relative',
        'raw_clean_relative','clean_sigma')
QUALITY = ('rel_l2','fine_rel_l2','target_interior_rel_l2','target_support_rel_l2',
           'background_rms',*(f'iou_{round(100*t):02d}' for t in THRESHOLDS),'volume_ratio',
           *(f'{g}_{m}' for g in ('h1','h2') for m in WAVE),
           'x_detectable_square','x_weak_square','x_numerical_null_square',
           'x_detectable_over_truth','x_weak_over_truth','x_numerical_null_over_truth',
           'x_weak_share','train_sigma','original_train_sigma','replayed_raw_objective',
           'prior_reduction','regularizer_share')
EXPENSE = ('seconds','cpu_seconds','mvp','prediction_seconds','charged_seconds','wall_total',
           'cpu_total','realized_wall','total_mvp','first_seconds','eval','iteration')
METRICS = QUALITY + EXPENSE


def source(q):
    return HIGH_DATA if q['high'] else NORMAL_DATA


def group(q):
    return ('HC'+q['target'][-2:]) if q['high'] else f"N{q['snr']}"


def truth_basis(q,model,truth):
    """P1 split. Exact support reduction of the original VIE at a sparse x*."""
    tic = perf_counter()
    x = truth['x_projected'].ravel()
    with np.load(source(q)/'legal'/'design.npz', allow_pickle=False) as z:
        codes=z['codes']
    K, maxgap, maxrho = [], 0., 0.
    for i,f in enumerate(model):
        # No positive reference voxel is truncated. This dense restriction
        # avoids slow Krylov tails at the projected high-contrast reference.
        E,rho = f.direct_support(x,f._B)
        impulse = f.alpha*x*E.reshape(16,3,-1)
        Z = f._Z0 + f.port_factor*(f._B128_t @ impulse.reshape(16,-1).T)
        cache = dict(fixture=f,x=x,fields=E,residuals=rho,impedance=Z)
        S,dS,_,err=f.evaluate(x,jac=True,cache=cache)
        maxrho=max(maxrho,float(err))
        _,H=coded(S,load_states(codes,f.freq,truth['tolerance']),derivative=True)
        _,R=np.linalg.qr(H,mode='reduced')
        d=R @ dS[UPPER]
        test=np.cos(np.arange(len(x)))
        maxgap=max(maxgap,abs(np.linalg.norm(H @ (dS[UPPER] @ test))/np.linalg.norm(d @ test)-1))
        K.extend([d.real,d.imag])
    K=np.vstack(K)
    assert K.shape==(1088,1728) and maxgap < 1.e-9 and maxrho<=1.e-5
    _,s,Vh=svd(K,full_matrices=False,check_finite=False)
    details=dict(truth_operator_s=perf_counter()-tic, original=maxrho, qr_gap=maxgap)
    return s,Vh,details


def split(x_path,truth,s,Vh,sigma):
    x = truth['x_projected'].ravel()
    r = int(np.sum(s>s[0]*1.e-10))
    k = int(np.sum(.1*np.sqrt(x.size)*s>=sigma))
    assert 0 < k <= r <= len(x)
    e = (x_path-x).T
    coeff=Vh[:r]@e
    total=np.sum(e**2,axis=0)
    parts=[np.sum(a**2,axis=0) for a in (coeff[:k],coeff[k:r],e-Vh[:r].T@coeff)]
    gap=abs(sum(parts)/total-1)
    assert max(gap)<1.e-9
    result = []
    for j in range(len(x_path)):
        row=dict(rel_l2=np.sqrt(total[j]/(x@x)),energy_closure=gap[j])
        for name,value in zip(('detectable','weak','numerical_null'),parts):
            row[f'x_{name}_square']=value[j]
            row[f'x_{name}_over_truth']=value[j]/(x@x)
            row[f'x_{name}_share']=value[j]/total[j]
        result.append(row)
    rank=dict(detectable=k,weak=r-k,numerical_null=x.size-r,real_sigma=sigma,
              s_max=s[0],truth_square=x@x)
    return result,rank


def forecast_metrics(q,truth,x,h1,h2,s_fit,waves,gamma,sigma,D):
    snr=q['snr']
    coarse,fine=truth['x_projected'],truth['x_fine']
    row=material_metrics(x,coarse,fine,material_reference(coarse,fine))
    for key,pred in (('h1',h1),('h2',h2)):
        noisy=truth[f'{key}_{snr}']
        clean,blank=truth[f'{key}_clean'],truth[f'{key}_blank']
        noise=float(truth[f'{key}_sigma_{snr}'])
        row.update(wave_metrics(key,pred,noisy,clean,blank,noise))
        if key=='h2':
            pred,noisy,clean=map(upper_triangle,(pred,noisy,clean))
        row[f'{key}_raw_relative']=rel_l2(pred,noisy)
        row[f'{key}_raw_clean_relative']=rel_l2(pred,clean)
    predicted=np.array([coded(s,gamma[i]) for i,s in enumerate(s_fit)])
    res=take_upper(predicted-waves)/sigma
    prior=D@x.ravel()
    row.update(original_train_sigma=np.linalg.norm(res)/np.sqrt(NC),
               replayed_raw_objective=(np.vdot(res,res).real+prior@prior)/(2*NC))
    return row


def observed(rows,k):
    values=np.array([r[k] for r in rows if k in r and np.isfinite(r[k])],float)
    if not len(values):
        return np.nan,np.nan
    return np.median(values),np.mean(values)


def summaries(rows, methods, stem=''):
    baseline=methods[0]
    main=[row for row in rows if row['initial']==.025]
    paired,tables,agg=[],[],[]
    for g in dict.fromkeys(r['group'] for r in main):
        for budget in dict.fromkeys(r['budget'] for r in main):
            group=[r for r in main if r['group']==g and r['budget']==budget]
            cases=list(dict.fromkeys(r['case'] for r in group))
            reference={(r['case'],r['method']):r for r in group}
            for method in methods:
                column=[r for r in group if r['method']==method]
                result=dict(group=g,method=method,budget=budget,n=len(column),
                            eligible=sum(r['eligible'] for r in column),
                            converged_by_budget=sum(r['converged_by_budget'] for r in column),
                            full_converged=sum(r['status']>0 for r in column))
                for k in METRICS:
                    result[k],result[k+'_mean']=observed(column,k)
                tables.append(result)
                if method==baseline:
                    continue
                differences=[]
                for case in cases:
                    a,b=reference[case,baseline],reference[case,method]
                    valid=a['eligible'] and b['eligible']
                    out=dict(group=g,case=case,budget=budget,method=method,against=baseline,paired=valid)
                    if valid:
                        out.update({k:b[k]-a[k] for k in METRICS})
                        out['volume_abs_bias']=abs(b['volume_ratio']-1.)-abs(a['volume_ratio']-1.)
                        out['joint_win']=all(out[k]<0 for k in ('rel_l2','x_weak_square',
                                            'h1_contrast_relative','h2_contrast_relative'))
                        out['joint_clean_win']=all(out[k]<0 for k in ('rel_l2','x_weak_square',
                                            'h1_clean_contrast_relative','h2_clean_contrast_relative'))
                        differences.append(out)
                    paired.append(out)
                rank=dict(group=g,budget=budget,method=method,against=baseline,n=len(cases),paired=len(differences),
                          joint_win=sum(r['joint_win'] for r in differences),
                          joint_clean_win=sum(r['joint_clean_win'] for r in differences))
                for key in METRICS:
                    rank[key+'_median'],rank[key+'_mean']=observed(differences,key)
                    direction='volume_abs_bias' if key=='volume_ratio' else key
                    valid=[r[direction] for r in differences if np.isfinite(r[direction])]
                    rank[key+'_valid']=len(valid)
                    if key in ('prior_reduction','regularizer_share'):
                        continue
                    rank[key+'_better']=sum(v>0 if key.startswith('iou_') else v<0 for v in valid)
                    rank[key+'_equal']=sum(v==0. for v in valid)
                agg.append(rank)
    output = ([('paired',paired),('summary',tables),('paired_summary',agg)] if baseline=='dbim'
              else [('solver_pairs',paired),('solver_summary',agg)])
    for slug,items in output:
        write_csv(EVIDENCE/(stem+slug+'.csv'),items)


def score_extra(base, q, method, old, s, Vh, truth, sigma, waves, gamma, D, declared):
    """A separate 300 s sensitivity analysis. Main scores remain untouched."""
    case = q['case']
    rel = f'extend/{case}_{method}.npz'
    row = dict(base)
    row.update(budget='extended', extended=rel in declared, original_s=old['seconds'],
               old_status=old['status'], old_stop=old['stop'], added_s=0., extension_steps=0,
               old_selected_s=base.get('seconds'), old_objective=base.get('objective'),
               original_full_mvp=old['mvp'], overrun_s=max(0.,old['seconds']-300.))
    if rel not in declared:
        return row,[]
    with np.load(OUT/rel,allow_pickle=False) as z:
        pred=dict(z)
    m=json.loads(str(pred['meta']))
    selected=int(m['selected'])
    points=m['points']
    x_path=pred['x_path']
    parts,_=split(x_path,truth,s,Vh,sigma)
    metric=forecast_metrics(q,truth,pred['x'].reshape(12,12,12),
                            pred['h1'],pred['h2'],pred['s_fit'],waves,gamma,sigma,D)
    diag=[]
    priors=np.sum((D@x_path.T)**2,axis=0)
    for i,(pt,e) in enumerate(zip(points,parts)):
        norm2=NC*(2*pt['objective']-pt['train_sigma']**2)
        item=dict(**pt,**e,raw_prior_square=priors[i],penalty_square=norm2,
                  prior_reduction=1.-norm2/priors[i] if priors[i]>1.e-12 else np.nan,
                  regularizer_share=norm2/(2*NC*pt['objective']) if pt['objective']>0 else np.nan)
        if i:
            item.update(iteration=points[0]['iteration']+i, eval=len(old['trials'])+pt['eval'])
        diag.append(item)
    row.update(diag[selected])
    row.update(metric)
    row.update(wall_total=m['seconds'],cpu_total=m['cpu_seconds'],realized_wall=min(300.,m['seconds']),
               overrun_s=max(0.,m['seconds']-300.), status=m['status'],full_stop=m['stop'], stop=m['stop'],
               converged_by_budget=m['status']>0 and m['seconds']<=300., eligible=True,
               final_mvp=m['mvp'],final_direct=m['direct_solves'],total_trials=len(old['trials'])+m['last_eval'],
               points=len(old['points'])+m['accepted'], selected_index=len(old['points'])-1+selected,
               final_objective=m['objective'], final_prior_reduction=diag[selected]['prior_reduction'],
               max_state=max([base['max_state']]+[pt['state'] for pt in m['trials']]),
               prediction_origin='extended_readout',prediction_seconds=m['prediction_seconds'],
               prediction_cpu=m['prediction_cpu_seconds'],
               prediction_mvp=m['prediction_mvp'],prediction_state=m['prediction_state'],
               max_forecast_state=max(base['max_forecast_state'],m['prediction_state']),
               max_replay_sigma_gap=max(base['max_replay_sigma_gap'],abs(m['prediction_sigma']-m['train_sigma'])),
               charged_seconds=min(300.,m['seconds'])+m['prediction_seconds'],
               total_mvp=m['prediction_mvp']+points[selected]['mvp'],added_s=m['added_s'],
               extension_steps=m['accepted'],extension_selected=selected,extension_setup_s=m['setup_seconds'],
               extension_last_eval=m['last_eval'],resume_seconds=m['restore_before_state']['seconds']-m['original_s'])
    for key in ('rel_l2','x_weak_square','x_weak_over_truth',
                'h1_clean_contrast_relative','h2_clean_contrast_relative','objective'):
        row[key+'_change_from_cap']=row[key]-base[key]
    trace=[dict(case=case,method=method,step=j,selected=(j==selected),**item) for j,item in enumerate(diag)]
    return row,trace


def analyse():
    receipt,supplement=both_sealed()
    declared=set(supplement['files'])
    wall,wall_trace=[],[]
    EVIDENCE.mkdir(exist_ok=True)
    methods=receipt['methods']
    D=regularizer(12)
    model=fixtures('cpu')
    with np.load(TRAIN/'design.npz',allow_pickle=False) as z:
        gamma=z['gamma']
    rows,trace,timing,stages,ranks,proposals=[],[],[],[],[],[]
    spectrum={}
    grouped=defaultdict(list)
    for q,case,initial in cases():
        grouped[q['target']].append((q,case,initial))
    for target,pack in grouped.items():
        base=source(pack[0][0])
        with np.load(base/'vault'/f'{target}.npz',allow_pickle=False) as v:
            truth=dict(v)
        s,Vh,details = truth_basis(pack[0][0],model,truth)
        spectrum[target]=s
        print(target, '实材料切线 SVD',round(details['truth_operator_s'],2),'s',flush=True)
        for q,case,initial in pack:
            with np.load(TRAIN/(q['case']+'.npz'),allow_pickle=False) as z:
                waves,sigma=z['wave'],float(z['sigma'])
            ident=dict(case=case,group=group(q),target=target,snr_db=q['snr'],initial=initial,
                       coded_id=q['observation_id'],
                       h1_id=q['observation_id'].removesuffix('coded')+'h1',
                       h2_id=q['observation_id'].removesuffix('coded')+'h2')
            for method in applicable(methods,initial):
                with np.load(prediction(case,method),allow_pickle=False) as z:
                    data=dict(z)
                meta=json.loads(str(data['meta']))
                prior=meta['diag']
                prefix=dict(**ident,method=method)
                x_path=data['x_path']
                parts,rank=split(x_path,truth,s,Vh,sigma)
                if method=='dbim' and initial==.025:
                    ranks.append(dict(**ident,**details,**rank))
                trajectory=[dict(**prefix,**point,**e) for point,e in zip(meta['points'],parts)]
                # The already charged objective and training mismatch separate
                # the nonlinear prior exactly. No held waves feed the metric.
                first_cost=prior.get('entry_penalized',meta['points'][0])['objective']
                objective=[first_cost]+[pt['objective'] for pt in meta['points'][1:]]
                prior0=np.sum((D@x_path.T)**2,axis=0)
                for j,item in enumerate(trajectory):
                    penalty=NC*(2*objective[j]-item['train_sigma']**2)
                    item.update(raw_prior_square=prior0[j],penalty_square=penalty,
                                prior_reduction=1.-penalty/prior0[j] if prior0[j]>1.e-12 else np.nan,
                                regularizer_share=penalty/(2*NC*objective[j]) if objective[j]>0 else np.nan)
                trace.extend(trajectory)
                setup=meta['device']
                clock=dict(**prefix,first_seconds=meta['points'][0]['seconds'],
                           wall_total=meta['seconds'],cpu_total=meta['cpu_seconds'],
                           final_mvp=meta['mvp'],final_direct=meta['direct_solves'],
                           setup_s=meta['bootstrap_s'],host=setup['hostname'],
                           device=setup.get('gpu',setup['device']),
                           shared_prefix_restored=meta['restored_prefix'],
                           clock_fixed=bool(meta.get('corrected_indices',False)),
                           metric_seconds=prior.get('penalty_build_seconds',0.),
                           total_trials=len(meta['trials']),points=len(trajectory),
                           status=meta['status'],full_stop=meta['stop'],
                           max_state=max(r['state'] for r in meta['trials']),
                           max_forecast_state=max(r['original'] for r in meta['forecasts']),
                           max_replay_sigma_gap=max(abs(r['sigma_gap']) for r in meta['forecasts']))
                for stage in meta['stages']:
                    item=dict(stage)
                    attempts=item.pop('profile_steps',[])
                    if attempts:
                        proposals.extend(dict(**prefix,proposal_index=j+1,**step)
                                         for j,step in enumerate(attempts))
                        clock.update(proposal_seconds=sum(a['proposal_s'] for a in attempts),
                                     proposals=len(attempts),
                                     qp_iterations=sum(a['qp_iters'] for a in attempts),
                                     qp_inexact=sum(not a['kkt'] for a in attempts),
                                     qp_inexact_accepted=sum(not a['kkt'] and a['accepted'] for a in attempts))
                    stages.append(dict(**prefix,**item))
                clock.update(entry_penalized=first_cost, final_objective=objective[-1],
                             entry_prior_reduction=trajectory[0]['prior_reduction'],
                             final_prior_reduction=trajectory[-1]['prior_reduction'],
                             max_rise=max([0.]+np.diff(objective).tolist()))
                if prior.get('precision_quantiles'):
                    clock.update(dict(zip(('g_min','g05','g50','g95','g_max'),prior['precision_quantiles'])))
                timing.append(clock)
                for (label,cap),idx in zip(BUDGETS.items(),data['indices']):
                    settled=meta['seconds']<=cap
                    row=dict(**clock,budget=label,eligible=bool(idx>=0),selected_index=idx,
                             realized_wall=min(meta['seconds'],cap),
                             converged_by_budget=bool(settled and meta['status']>0),
                             stop=meta['stop'] if settled else 'wall_limit',acquisition_seconds=48.)
                    if idx >= 0:
                        k=np.flatnonzero(data['unique']==idx).item()
                        pred=meta['forecasts'][k]
                        row.update(trajectory[idx])
                        x=x_path[idx].reshape(12,12,12)
                        quality=forecast_metrics(q,truth,x,data['h1'][k],data['h2'][k],
                                                 data['s_fit'][k],waves,gamma,sigma,D)
                        row.update(quality)
                        row.update(prediction_origin='replayed_budget' if clock['clock_fixed'] and idx<len(trajectory)-1
                                   else 'original_endpoint',
                                   prediction_seconds=pred['seconds'],prediction_cpu=pred['cpu_seconds'],
                                   prediction_state=pred['original'],prediction_mvp=pred['mvp'],
                                   charged_seconds=row['realized_wall']+pred['seconds'],
                                   total_mvp=row['mvp']+pred['mvp'])
                    rows.append(row)
                    if label=='long' and initial==.025:
                        extended,more=score_extra(row,q,method,meta,s,Vh,truth,sigma,waves,gamma,D,declared)
                        wall.append(extended)
                        wall_trace.extend(more)
    for name,items in [('metrics',rows),('timing',timing),('trajectory',trace),
                       ('stages',stages),('ranks',ranks)]:
        write_csv(EVIDENCE/(name+'.csv'),items)
    np.savez_compressed(EVIDENCE/'singular_values.npz',**spectrum)
    summaries(rows,methods)
    extra=[]
    if 'actroot' in methods:
        summaries(rows,['root','actroot'])
        write_csv(EVIDENCE/'active_steps.csv',proposals)
        extra=['solver_pairs','solver_summary','active_steps']
    assert len(wall)==54 and sum(item['extended'] for item in wall)==len(declared)
    write_csv(EVIDENCE/'wall_metrics.csv',wall)
    write_csv(EVIDENCE/'wall_trajectory.csv',wall_trace)
    summaries(wall,methods,'wall_')
    summaries(wall,['root','actroot'],'wall_')
    extra+=['wall_'+slug for slug in ('metrics','trajectory','paired','summary','paired_summary',
                                     'solver_pairs','solver_summary')]
    with ZipFile(OUT/'scores.zip','w',compression=ZIP_DEFLATED) as z:
        for stem in ('metrics','timing','trajectory','stages','ranks','paired','summary','paired_summary','singular_values',*extra):
            p=EVIDENCE/(stem+('.npz' if stem=='singular_values' else '.csv'))
            z.write(p,p.relative_to(HERE.parents[2]))
    print('端点计分',len(rows),'，未入池',sum(not r['eligible'] for r in rows),
          '，接受点',len(trace),'，实际停机',Counter(t['full_stop'] for t in timing))


if __name__=='__main__':
    analyse()
