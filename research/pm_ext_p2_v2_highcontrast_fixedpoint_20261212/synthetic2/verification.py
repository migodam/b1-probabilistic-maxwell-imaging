"""Summarize raw anchor steps, independent solver differences and separate timing boundaries."""
from compare import *
from collections import Counter
from hashlib import sha256

def doc(path):
    return json.loads(path.read_text())

def stats(x):
    return dict(min=float(np.min(x)),median=float(np.median(x)),max=float(np.max(x)))

def collect():
    root=ART/'formal'
    receipt=doc(root/'sealed.json')
    assert receipt['complete']
    assert all(sha256((root/p).read_bytes()).hexdigest()==h for p,h in receipt['files'].items())
    source=doc(ART/'formal_mapping.json')['inputs']
    check=doc(root/'assurance.json')
    redo=doc(root/'replay.json')
    assert [r['ident'] for r in redo]==receipt['cases'][::3]
    assert [r['ident'] for r in check['anchors']]==receipt['cases']
    assert sorted(x['family'] for x in check['derivative'])==['box','pair','shell']
    for k,rows in [('anchors',check['anchors']),('replay',redo)]:
        write(FORMAL/(k+'.csv'),[dict(target=source[q['ident']]['target'],**q) for q in rows])
    write(FORMAL/'derivative.csv',check['derivative'])
    def maxima(rows,keys):
        return {k:max(r[k] for r in rows) for k in keys}
    runs=read(HERE/'costs.csv')
    assert len(runs)==36
    budget=read(FORMAL/'audit.csv')
    arms={}
    for m in M:
        trials=[r for r in runs if r['method']==m]
        arms[m]={k:stats([float(r[k]) for r in trials if r[k]]) for k in ('paid_s','selected_s','rank_time','prediction_s','dropped5')}
        arms[m].update(stop=Counter(r['stop'] for r in trials),
               n_late=sum(float(r['paid_s'])>180 for r in trials),
               paid_s_total=sum(float(r['paid_s']) for r in trials))
    common=sum(float(r['shared_s']) for r in runs)/len(M)
    jobs=sum(float(r['arm_s']) for r in runs)+common
    distinct=[]
    for k in receipt['files']:
        if k.startswith('predictions/'):
            with np.load(root/k) as p:distinct.append(float(p['seconds']))
    total=receipt['overall']
    accounted=sum(distinct)+jobs+receipt['assembly']+receipt['warmup']
    assert total>=accounted
    data=dict(experiment_sha256=sha256((root/'sealed.json').read_bytes()).hexdigest(),
        total_s=total,assembly_s=receipt['assembly'],warmup_s=receipt['warmup'],training_s=jobs,shared_once_s=common,
        n_distinct_forecasts=len(distinct),prediction_s=sum(distinct),remaining_s=total-accounted,
        prefix_eligible=sum(r['status']=='ok' and r['budget']=='wall180' for r in budget)+sum(float(r['paid_s'])<=180 for r in runs),
        n_fine_states=sum(int(q['finest_trials']) for q in runs),
        max_residual={k:max(float(r[k]) for r in budget if r['status']=='ok') for k in ('max_relative','replay_excess','train_max','auxiliary_max','prediction_max','network_replay')},
        arms=arms,derivative_max=max(r['derivative_relative'] for r in check['derivative']),
        anchors={k:stats([r[k] for r in check['anchors']]) for k in ('delta_mesh','delta_wave','delta_port','relative_mismatch','min_rank_weight','HV_error')},
        anchor_s=check['elapsed'],double_max=maxima(redo,('state','S','H1','H2')),
        double_s=sum(r['seconds'] for r in redo))
    costs=[]
    for g in (12,16,24,32):
        for h in ('h1','h2'):
            d=doc(root/'readout'/f'{h}_{g}.json')
            assert d['script']==sha256((HERE/'regrid.py').read_bytes()).hexdigest()
            assert set(d['cases'])==set(receipt['cases'])
            assert all(sha256((root/'readout'/p).read_bytes()).hexdigest()==a for p,a in d['files'].items())
            costs.append(dict(grid=g,kind=h,**{k:d[k] for k in ('seconds','setup','solve_s')}))
    write(HERE/'readout_cost.csv',costs)
    data['readout_s']=sum(r['seconds'] for r in costs)
    if (HERE.parent/'resonance'/'evidence'/'common_prediction.csv').exists():
        independent=[q for q in read(HERE.parent/'resonance'/'evidence'/'common_prediction.csv') if q['cohort']=='open']
        lookup={(r['target'],r['group']):r for r in read(HERE/'common_floor.csv')}
        assert len(independent)==36 and len(lookup)==18
        errors=[]
        for r in independent:
            group,variant=r['field'].lower().split('_')
            gap=float(lookup[r['case'],group][variant+'_lower'])-float(r['minimax'])
            errors.append(abs(gap))
        data['certificate_max_abs']=max(errors)
        assert max(errors)<1e-10
    (FORMAL/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))

if __name__=='__main__':collect()
