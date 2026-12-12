"""Read sealed predictions and an isolated vault. Produce load-level paired tables."""
from freq_paths import OBS, OUT, SAMPLES, METHODS, BANDS, PARENT, BASE, table, SUMMARY
import numpy as np
import json
import csv
from collections import Counter
from itertools import product

F = np.linspace(.5,4.,141)
def norm(x):
    return np.linalg.norm(x,axis=(-2,-1))

def score():
    receipt = json.loads((OUT/'closed.json').read_text())
    assert receipt['closed'] == len(OBS)*(len(SAMPLES)*len(METHODS)+2+len(BANDS))
    source = PARENT/'evidence'/'b_independent_objects.csv'
    with source.open() as f:
        baseline = {(r['observation_id'],r['method']):r for r in csv.DictReader(f)}
    manifest = json.loads((OUT/'vault'/'manifest.json').read_text())
    table('sources.csv',manifest)
    rows = []
    checks,curves = [],{}
    for i,obs in enumerate(OBS):
        with np.load(OUT/'vault'/f'{i}.npz',allow_pickle=False) as z:
            true,bg,hx,jumped = [z[k] for k in ('q','bg','x','jumped')]
        for j,condition in enumerate(SAMPLES):
            jump = jumped[:j] if j in (1,2) else []
            with np.load(OUT/'pred'/f'{i}_{j}.npz',allow_pickle=False) as z:
                pred = dict(z)
            roots = pred['roots']
            valid = pred['valid']
            multi = valid.sum(axis=1)>1
            idx = np.where(valid,norm(roots-true[:,None]),np.inf).argmin(axis=1)
            labels = [f'local_{m}' for m in METHODS]
            if not j:
                labels += [f'band_{m}' for m in BANDS]+['parent_local','parent_band']
            for key in labels:
                mode,m = key.split('_',1)
                q,x = pred[key+'_q'],pred[key+'_held']
                err = 100*norm(q-true)/norm(true-bg)
                xe = 100*norm(x-hx)/norm(hx)
                floor = np.linalg.eigvalsh((q+q.conj().swapaxes(-1,-2))*.5)[:,0]
                pick = pred[key+'_pick']
                near = np.where(valid,norm(roots-q[:,None]),np.inf).argmin(axis=1)
                time,extra,pre = (pred[key+'_time'],pred[key+'_extra'],pred['pre'])
                if mode == 'parent':
                    old = baseline[obs,f'third_arm_{m}_gls']
                    qe = float(abs(float(old['q_delta_worst_pct'])-err.max()))
                    he = float(abs(float(old['x_held_worst_pct'])-xe.max()))
                    check = dict(i=i,observation_id=obs,mode=m,q_worst_diff_pp=qe,x_worst_diff_pp=he,
                                 common_q_max_abs=float(np.max(abs(pred[m+'_GLS_q']-q))))
                    path = BASE/obs/'matched.npz'
                    if path.exists():
                        with np.load(path,allow_pickle=False) as ref:
                            check['q_max_abs'] = float(np.max(abs(ref[f'third_arm_{m}_gls_q']-q)))
                            check['x_max_abs'] = float(np.max(abs(ref[f'third_arm_{m}_gls_heldout_x_prediction']-x)))
                    checks.append(check)
                    status = str(pred['parent_band_stop']) if m=='band' else 'parent Local.refined (max_nfev=45)'
                    steps = int(pred['parent_band_steps']) if m=='band' else None
                else:
                    counts = Counter(pred[key+'_status'].tolist())
                    status = ' '.join(f'{k}={counts[h]}' for h,k in enumerate(['cap','tol','reject']))
                    steps = int(pred[key+'_steps'].max())
                result = dict(i=i,source_id=obs,observation_id=obs+'__p4cf_'+condition,condition=condition,
                              mode=mode,method=m,ports=true.shape[-1],q_worst_pct=float(err.max()),
                              q_worst_GHz=float(F[err.argmax()]),q_rms_pct=float(np.sqrt(np.mean(err**2))),
                              q_global_pct=100*float(np.linalg.norm(q-true)/np.linalg.norm(true-bg)),
                              q_gt_5_bins=int((err>5).sum()),q_pass=int(err.max()<=5),x_worst_pct=float(xe.max()),
                              x1_pct=float(xe[0].max()),x2_pct=float(xe[1].max()),x3_pct=float(xe[2].max()),
                              x_rms_pct=float(np.sqrt(np.mean(xe**2))),multi=int(multi.sum()),
                              selected_wrong=int(np.sum((pick!=idx)&multi)),nearest_wrong=int(np.sum((near!=idx)&multi)),
                              min_eigenvalue=float(floor.min()),n_nonpassive=int((floor<=0).sum()),
                              chart_failures=int(pred['failed'].sum()),shift=int(pred[key+'_shift']),
                              status=status,max_steps=steps,pre_wall=pre[0],pre_cpu=pre[1],fit_wall=time[0],fit_cpu=time[1],
                              held_wall=extra[0],held_cpu=extra[1],total_wall=float(pre[0]+time[0]+extra[0]),
                              total_cpu=float(pre[1]+time[1]+extra[1]))
                if len(jump):
                    result.update(jump_q_pct=float(err[jump].max()),jump_x_pct=float(xe[:,jump].max()),
                                  intact_q_pct=float(np.delete(err,jump).max()))
                    if m=='Phase':
                        result['phase_fit_deg'] = np.rad2deg(pred['phi'][jump]).tolist()
                    if mode=='local':
                        result['jump_c_weight'] = float(pred[key+'_weights'][jump,1].mean())
                if j==0:
                    curves[f'obj{i}_{key}'] = err
                rows.append(result)
    assert len(rows)==receipt['closed']
    table('paired.csv',rows)
    table('parent_check.csv',checks)
    np.savez_compressed(SUMMARY/'clean_curves.npz',frequency_ghz=F,**curves)
    table('derivatives.csv',json.loads((OUT/'model_check.json').read_text()))
    stats = []
    for mode,m,name in dict.fromkeys((r['mode'],r['method'],r['condition']) for r in rows):
        group = [r for r in rows if (r['mode'],r['method'],r['condition'])==(mode,m,name)]
        assert len(group)==len(OBS)
        def values(key):
            return [r[key] for r in group]
        stats.append(dict(mode=mode,method=m,condition=name,n=len(group),passed=sum(values('q_pass')),
                          q_worst_median_pct=np.median(values('q_worst_pct')),q_worst_max_pct=max(values('q_worst_pct')),
                          q_rms_median_pct=np.median(values('q_rms_pct')),x_worst_median_pct=np.median(values('x_worst_pct')),
                          x_worst_max_pct=max(values('x_worst_pct')),bad_bins=sum(values('q_gt_5_bins')),
                          selected_wrong=sum(values('selected_wrong')),nearest_wrong=sum(values('nearest_wrong')),
                          nonpassive=sum(values('n_nonpassive')),fit_median_wall=np.median(values('fit_wall')),
                          charged_median_wall=np.median(values('total_wall')),charged_median_cpu=np.median(values('total_cpu'))))
    table('summary.csv',stats)
    lookup = {(r['i'],r['condition'],r['method']):r for r in rows if r['mode']=='local'}
    eff = []
    for i,m in product(range(len(OBS)),METHODS):
        def risk(method,metric):
            return np.mean([lookup[i,s,method][metric]**2 for s in ['clean','thermal1','thermal2','thermal3']])
        k = next((j for j,name in enumerate(SAMPLES[:3]) if lookup[i,name,m]['q_pass']==0),'>2')
        row = dict(i=i,source_id=OBS[i],method=m,first_exceed_5=k)
        for field,metric in [('q','q_rms_pct'),('x','x_rms_pct')]:
            row[field+'_mse_pct2'] = risk(m,metric)
            row[field+'_risk_ratio_gls'] = risk(m,metric)/risk('GLS',metric)
            row[field+'_risk_ratio_thermal'] = risk(m,metric)/risk('thermal',metric)
        eff.append(row)
    table('efficiency.csv',eff)
    totals = []
    for m in METHODS:
        group = [row for row in eff if row['method']==m]
        thresholds = Counter(row['first_exceed_5'] for row in group)
        tot = dict(method=m,n=len(group),at_0=thresholds[0],at_1=thresholds[1],at_2=thresholds[2],after_2=thresholds['>2'])
        for field in ['q','x']:
            for base in ['gls','thermal']:
                name = field+'_risk_ratio_'+base
                tot[name] = np.median([row[name] for row in group])
        totals.append(tot)
    table('efficiency_summary.csv',totals)
    print('Closed estimators',len(rows),'max parent score differences',
          max(c['q_worst_diff_pp'] for c in checks),max(c['x_worst_diff_pp'] for c in checks))
    print('Failures, nonpassivity',sum(r['chart_failures'] for r in rows),sum(r['n_nonpassive'] for r in rows))

if __name__=='__main__':
    score()
