"""Only this module opens the detector labels to score a complete sealed batch."""
from paths import (np, OUT, HERE, N, json, coded, writer, upper, write_json, FIT_FREQS,
                   load_states, TARGETS)
from scipy.special import logsumexp
from scipy.stats import rankdata


def auc(y,score):
    labels = np.asarray(y,dtype=bool)
    n = int(sum(labels))
    denom = n*(len(labels)-n)
    if not denom:
        return ''
    return (rankdata(score)[labels].sum()-n*(n+1)/2)/denom


def empirical_roc(labels,scores):
    labels,scores = np.asarray(labels,dtype=bool),np.array(scores)
    return [dict(threshold=float(h),TPR=float(np.mean(scores[labels]>=h)),
                 FPR=float(np.mean(scores[~labels]>=h))) for h in
            [scores.max()+1.,*np.unique(scores)[::-1]]]


def rms(z):
    return np.linalg.norm(z)/np.sqrt(z.size)


def check():
    seal = json.loads((OUT/'sealed.json').read_text())
    assert seal['files']==[f'{i:03d}.npz' for i in range(N)]
    for f in seal['files']:
        with np.load(OUT/'pred'/f) as d:
            assert d['held'].shape==(3,4,24,4,4) and np.isfinite(d['held']).all()
            assert d['network'].shape==(3,4,16,16) and np.isfinite(d['network']).all()
    return seal


def main():
    seal = check()
    tags = json.loads((OUT/'offline'/'labels.json').read_text())
    assert sorted(t['i'] for t in tags)==list(range(N))
    with np.load(OUT/'legal'/'design.npz') as d:
        design = dict(d)
    codes = design['codes']
    masks, costs, reports, events, obs = [], [], [], [], []
    noisy = {}
    noise_diff, wave_diff = [], []
    for t in tags:
        name=f"{t['i']:03d}.npz"
        key = {col:t[col] for col in ('i','target','mode','k')}
        with np.load(OUT/'legal'/name) as d:
            y,sigma = d['y'],float(d['sigma'])
        with np.load(OUT/'offline'/name) as d:
            real,s,clean,held,delta,order = [d[k] for k in ('code','s','held','measured','delta','order')]
        with np.load(OUT/'pred'/name) as d:
            p = dict(d)
        with np.load(OUT/'pilot'/name) as d:
            cached = dict(d)
        if t['mode']=='parent':
            noisy.setdefault(t['target'],y-delta)
            noise_diff.append(float(np.max(abs(y-delta-noisy[t['target']]))))
        truth = np.any(real!=codes,axis=1)
        assert int(truth.sum())==t['k']
        decision = np.any(p['code']!=codes,axis=1)
        good = np.all(real==p['code'],axis=1)
        first = p['initial_decision']
        score = p['score']
        assert np.array_equal(decision,score>seal['decision_threshold'])
        assert np.array_equal(decision,p['decision'])
        assert np.array_equal(p['weights'],np.ones((4,24)))
        assert np.array_equal(p['gamma'],np.array([load_states(p['code'],f) for f in FIT_FREQS]))
        for j in range(24):
            allowed = codes[j,:,None]!=np.arange(3)[None,:]
            assert np.isclose(score[j],logsumexp(p['scores'][j][allowed])-np.log(24))
            if decision[j]:
                assert np.count_nonzero(p['code'][j]!=codes[j])==1
                pos = np.flatnonzero(p['code'][j]!=codes[j])[0]
                assert p['scores'][j,pos,p['code'][j,pos]]==p['scores'][j][allowed].max()
            masks.append(dict(**key,c=j,fault=int(truth[j]),hit=int(decision[j]),
                              exact=int(good[j]),score=score[j],initial_score=p['initial_score'][j]))
        obs.append({**t,'path':f'legal/{name}','prediction':f'pred/{name}'})
        for pos,j in enumerate(order):
            h = np.flatnonzero(real[j]!=codes[j])[0]
            alt = real[j,h]
            events.append(dict(**key,prefix_position=pos+1,c=j,hidden=h,
                home_state=codes[j,h],true_state=alt,decision_state=p['code'][j,h],
                event_sigma=rms(upper(delta[:,j]))/(sigma*np.sqrt(2)),hit=int(decision[j]),
                exact=int(good[j]),score=score[j],initial_score=p['initial_score'][j],
                logbf_true=p['scores'][j,h,alt]))
        row = dict(**key,TP=int(sum(decision&truth)),FP=int(sum(decision&~truth)),
                   FN=int(sum(~decision&truth)),TN=int(sum(~decision&~truth)),
                   exact_fault=int(sum(good&truth)),exact_table=int(good.all()),
                   initial_TP=int(sum(first&truth)),initial_FP=int(sum(first&~truth)),
                   rounds=int(p['rounds']),auc=auc(truth,score),max_score=float(score.max()))
        for idx,method in enumerate(seal['methods']):
            m = p['network'][idx]
            recomputed = np.array([coded(ss,gg) for ss,gg in zip(m,design['new_gamma'])])
            wave_diff.append(float(np.max(abs(recomputed-p['held'][idx]))))
            row[f'{method}_clean_sigma'] = rms(upper(recomputed-clean))/(np.sqrt(2)*sigma)
            row[f'{method}_noisy_sigma'] = rms(upper(recomputed-held))/(np.sqrt(2)*sigma)
            row[f'{method}_S_relative'] = rms(m-s)/rms(s)
            smax = np.linalg.svd(m,compute_uv=False)[:,0]
            row[f'{method}_nonpassive'] = int(sum(smax>1+1e-10))
        if not decision.any():
            assert np.array_equal(p['network'][0],p['network'][2])
        row.update(efficiency=(row['L2_clean_sigma']/row['adaptive_clean_sigma'])**2,
                   detector_seconds=float(p['detector_seconds']),
                   detector_cpu=float(p['detector_cpu']),
                   student_seconds=float(p['pilot_seconds'][1]),
                   L2_seconds=float(p['pilot_seconds'][0]),
                   frontend_seconds=float(p['detector_seconds']+p['pilot_seconds'][1]),
                   full_seconds=float(p['additional_seconds']+p['pilot_seconds'][1]+
                        (0. if decision.any() else p['pilot_seconds'][0])))
        reports.append(row)
        for stage,data in [('L2',0),('Student',1),('refine','refine'),('corrected','corrected')]:
            if isinstance(data,str) and data+'_stop' not in p:
                continue
            for j,f in enumerate(FIT_FREQS):
                stat = dict(**key,stage=stage,freq_GHz=f)
                for label in ('warm_nfev','nfev','stop','seconds','cpu'):
                    stat[label] = p[data+'_'+label][j] if isinstance(data,str) else cached[label][j,data]
                costs.append(stat)
    assert max(noise_diff)<1e-12 and max(wave_diff)<1e-12
    summary=[]
    for mode,k in [('parent',k) for k in range(5)]+[('thermal',0)]:
        group = [r for r in reports if r['mode']==mode and r['k']==k]
        assert set(r['target'] for r in group)==set(TARGETS)
        record = dict(mode=mode,k=k)
        for key in ('TP','FP','TN','FN','exact_fault','exact_table','initial_TP','initial_FP',
                    'L2_nonpassive','Student_nonpassive','adaptive_nonpassive'):
            record[key] = sum(r[key] for r in group)
        for key in ('efficiency','detector_seconds','detector_cpu','student_seconds',
                    'L2_seconds','frontend_seconds','full_seconds'):
            record[key] = np.median([r[key] for r in group])
        for m in seal['methods']:
            for q in ('clean_sigma','noisy_sigma','S_relative'):
                record[f'{m}_{q}']=np.median([r[f'{m}_{q}'] for r in group])
            if m!='adaptive':
                d=np.array([r[f'{m}_clean_sigma']-r['adaptive_clean_sigma'] for r in group])
                record[f'win_{m}']=int(sum(d>1e-12))
                record[f'tie_{m}']=int(sum(abs(d)<=1e-12))
                record[f'loss_{m}']=int(sum(d< -1e-12))
        record['median_auc']=np.median([r['auc'] for r in group]) if k else ''
        summary.append(record)
    metrics, curves = [],[]
    for target in TARGETS:
        subset = [r for r in masks if r['target']==target and r['mode']=='parent']
        y = [r['fault'] for r in subset]
        score = [r['score'] for r in subset]
        tp = sum(r['fault']*r['hit'] for r in subset)
        fp = sum((1-r['fault'])*r['hit'] for r in subset)
        curves.extend(dict(target=target,**r) for r in empirical_roc(y,score))
        metrics.append(dict(target=target,auc=auc(y,score),TP=tp,FP=fp,FN=sum(y)-tp,
                TN=len(y)-sum(y)-fp,TPR=tp/sum(y),FPR=fp/(len(y)-sum(y)),
                initial_auc=auc(y,[r['initial_score'] for r in subset])))
    report=dict(threshold=seal['decision_threshold'], max_wave_delta=max(wave_diff),
                max_noisy_parent_delta=max(noise_diff),
                median_auc=float(np.median([r['auc'] for r in metrics])),
                mean_auc=float(np.mean([r['auc'] for r in metrics])),
                median_frontend_seconds=float(np.median([r['frontend_seconds'] for r in reports])),
                median_detection_seconds=float(np.median([r['detector_seconds'] for r in reports])),
                detector_seconds_total=sum(r['detector_seconds'] for r in reports),
                detector_cpu_total=sum(r['detector_cpu'] for r in reports),
                fit_records=len(costs),fit_cap=sum(r['stop']=='limit' for r in costs))
    for filename,data in [('observations',obs),('per_object',reports),('positions',masks),
                          ('events',events),('costs',costs),('summary',summary),('roc',curves),
                          ('roc_per_object',metrics)]:
        writer(HERE/(filename+'.csv'),data)
    write_json(HERE/'audit.json',report)
    print(report)


if __name__=='__main__':
    main()
