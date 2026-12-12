"""Post-seal independent replay of accepted candidate selection and raw metrics."""
from engine import (ROOT,HERE,OUT,DATA,IDS,ARMS,SCHEDULE,KEY,ACTIVE,read_json,write_json,
                    epoch,clock,cpu,np,as_json,csv,json,threadpool_limits)
from design import HOLDOUT_SIGMA


def run():
    t,c=clock(),cpu()
    summary=read_json(HERE/'summary.json')
    seal=read_json(OUT/'seal.json')
    assert summary['score_at_epoch_s']>=seal['forecast_at_epoch_s']>=seal['bare_at_epoch_s']>=seal['at_epoch_s']
    with (HERE/'scores.csv').open() as handle:
        scores=list(csv.DictReader(handle))
    assert [(r['object_id'],r['arm']) for r in scores]==[(o,a) for i,o in enumerate(IDS) for a in SCHEDULE[i]]
    assert len(set(SCHEDULE))==len(IDS)
    def take(path,keys):
        with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in keys.split()}
    m=take(OUT/'materials.npz','x fit')
    a=take(OUT/'predictions.npz','x h1 h2 gamma')
    b=take(OUT/'bare.npz','s1 s2 x')
    l=take(DATA/'legal.npz',KEY+'_raw')
    y=take(DATA/'sealed.npz','truth h1_raw h2_raw truth_fine')
    assert np.array_equal(m['x'],a['x'].reshape(6,3,216)) and np.array_equal(m['x'],b['x'])
    def triu(z):
        i,j=np.triu_indices(4)
        return z[...,i,j].reshape(-1)
    def rms(z):return np.linalg.norm(z)/np.sqrt(z.size)
    deviations={}
    def match(k,num):
        dev=float(abs(num-float(rec[k])))
        deviations[k]=max(dev,deviations.get(k,0.))
        assert np.isclose(num,float(rec[k]),rtol=1e-11,atol=1e-12),(k,num,rec[k])
    examined=quads=ninr=moved=nlate=0
    z_min,z_max=4.,0.
    max_elig=0.
    edge_checks=[]
    for rec in scores:
        obj,arm=rec['object_id'],rec['arm']
        i,j=IDS.index(obj),ARMS.index(arm)
        chk=take(OUT/f'{obj}_{arm}.npz','trace_json x probes guides fit')
        trace,qq,net,receipt=json.loads(str(chk['trace_json']))
        assert len(trace)==len(chk['probes'])==receipt['physics_evals']
        assert len(qq)==receipt['qp_calls'] and len(net)==len(chk['guides'])==receipt['inr_calls']
        assert all(q['kkt_rel']<=1e-8 and q['box_violation']<=1e-12 for q in qq)
        assert all(n['parameters']==3745 and n['steps']==64 and n['seed']==5121264 for n in net)
        for q in qq:
            if q['kind']=='edge':
                assert q['violation']<=1e-8*max(q['total_energy'],1.)
                edge_checks.append(q['violation'])
        quads+=len(qq)
        ninr+=len(net)
        z_min=min(z_min,float(chk['probes'].min()))
        z_max=max(z_max,float(chk['probes'].max()))
        assert z_min>=0 and z_max<=4.
        selected=0
        for k,r in enumerate(trace):
            examined+=1
            assert r['state']<=1e-5 and r['sv']<=1+1e-8
            assert r['late']==(r['seconds']>210.)
            nlate+=int(r['late'])
            if k==0:
                assert r['accepted'] and not r['late']
                continue
            assert trace[selected]['sse']==r['base_sse']
            assert np.max(np.abs(chk['probes'][k]-chk['probes'][selected]))<=.8+1e-12
            eligible=not r['late'] and r['sse']<r['base_sse'] and r['merit']<r['base_merit']
            assert r['accepted']==eligible
            if eligible:
                selected=k
                moved+=1
                max_elig=max(max_elig,r['seconds'])
        assert trace[selected]['sse']==min(r['sse'] for r in trace if r['accepted'])
        assert trace[selected]['seconds']<=210.
        assert np.array_equal(chk['x'],chk['probes'][selected]) and np.array_equal(chk['x'],m['x'][i,j])
        assert np.array_equal(chk['fit'],m['fit'][i,j])
        fit_err=triu(chk['fit']-l[KEY+'_raw'][i])
        match('fit_sse',np.linalg.norm(fit_err)**2/float(rec['fit_combined_sigma'])**2)
        match('fit_rms',rms(fit_err))
        for fine in (False,True):
            x=a['x'][i,j]
            if fine:x=np.kron(x,np.ones((2,2,2)))
            truth=y['truth_fine' if fine else 'truth'][i]
            prefix='fine_' if fine else ''
            mask=truth>=.35
            pred=x>=.35
            match(prefix+'rel_l2',np.linalg.norm(x-truth)/np.linalg.norm(truth))
            match(prefix+'iou',np.sum(mask&pred)/np.sum(mask|pred))
            match(prefix+'inside_rel_l2',np.linalg.norm((x-truth)[mask])/np.linalg.norm(truth[mask]))
            match(prefix+'bg_rms',rms(x[~mask]))
            match(prefix+'volume_ratio',np.sum(pred)/np.sum(mask))
        # Reproduce the loaded scattering via the opposite resolvent identity.
        active=ACTIVE[4]
        passive=np.setdiff1d(np.arange(12),active)
        s=b['s2'][i,j]
        AA,AP,PA,PP=[s[np.ix_(p,q)] for p,q in [(active,active),(active,passive),(passive,active),(passive,passive)]]
        h2=np.stack([AA+(AP*g)@np.linalg.solve(np.eye(8)-PP*g,PA) for g in a['gamma']])
        np.testing.assert_allclose(h2,a['h2'][i,j],rtol=1e-11,atol=1e-12)
        h1=b['s1'][i,j][np.ix_([12,13],active)]
        np.testing.assert_array_equal(h1,a['h1'][i,j])
        for key,wave in [('h1',h1),('h2',h2)]:
            residual=wave-y[key+'_raw'][i]
            if key=='h2':residual=triu(residual)
            assert residual.size==(8 if key=='h1' else 80)
            match(key+'_noisy_rms_over_sigma',rms(residual)/(np.sqrt(2.)*HOLDOUT_SIGMA))
    record=as_json(dict(endpoints=len(scores),audited_states=examined,accepted_steps=moved,
            edge_bound_checks=len(edge_checks),max_signed_violation=max(edge_checks),
            quadratic_subproblems=quads,networks=ninr,late_evaluations=nlate,latest_accepted_s=max_elig,
            minimum_contrast=z_min,maximum_contrast=z_max,metric_max_abs=deviations,
            wall_s=clock()-t,cpu_s=cpu()-c,checked_at=epoch()))
    write_json(HERE/'verification.json',record)
    print(record)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
