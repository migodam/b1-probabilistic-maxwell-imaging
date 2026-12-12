"""Inventory, audit and seal a complete panel before any of its offline scoring."""
from measure import identity,regime
from prefix import *
from datetime import datetime,timezone
Z=here/'evidence'
def lock():
    plan=json.loads((Z/'decision.json').read_text())
    assert plan['prefix']==asdict(policy())
    assert set(plan['arms'])=={'old','new','stress'}
    return plan
def expected(plan):
    assert len(TARGETS)==6
    for g,arms in plan['arms'].items():
        assert len(set(arms))==len(arms)
        for i in range(5 if g=='stress' else 6):
            name=identity(g,i)
            for db in ((70,) if g=='stress' else (70,80)):
                for a in arms:
                    yield dict(group=g,idx=i,target=name,snr=db,arm=a),K/'results'/g/f'{name}_{db}_{a}.npz'
def stages(plan):
    v=plan['plan']
    return ['coarse']+[f'n{k}' for k in sorted(set(v['points']+[v['trials']]))]
def clock_items(d,tag):
    p=d['prefix']['endpoints']['coarse']
    costs=dict(layer_s=p['layer_s'],refine_s=p['refine_s'],bps_net_s=p['bps_net_s'],prox_s=p['prox_s'],
         coarse_s=p['online_s'],coarse_qp_s=p['qp_s'],coarse_physics_s=p['forward_s'],coarse_jac_s=p['schur_jac_s'],
         input_s=d['input_s'],weights_s=d['weights_s'],cpu_s=d['job_cpu_s'],gross_s=d['gross_s'],dispatch_s=d['dispatch_s'],
         device=d['machine']['backend'],hardware=d['machine']['hardware'],grid=12 if tag=='coarse' else 24,
         calibration_s=d['prefix']['frontend']['calibration_s'])
    if tag=='coarse':
        costs.update(fit_sigma=p['fit_sigma'],charged_s=p['charged_s']+d['weights_s']+d['input_s'],
            forecast_s=p['forecast_s'],pde=p['readout_error'],accepted=p['accepted'],alert=int(p['alert']))
    else:
        q=d['endpoints'][tag]
        assert abs(q['charged_s']-(d['weights_s']+d['input_s']+p['online_s']+d['setup_s']+q['raw_s']+q['forecast_s']))<1e-5
        costs.update(fit_sigma=q['fit'],charged_s=q['charged_s'],forecast_s=q['forecast_s'],pde=q['readout_error'],
             accepted=q['accepted'],alert=q['alert'],fine_s=q['raw_s']+d['setup_s'],physics_s=q['physics_s'],
             linear_s=q['linear_s'],mapping_s=q['mapping_s'],qp_s=q['qp_s'],rhs=q['solver_rhs'],forecast_rhs=q['forecast_rhs'])
    costs.update(online_s=costs['charged_s']-costs['forecast_s'])
    assert 0<costs['charged_s']<=d['gross_s']+1e-6 and d['gross_s']<=d['dispatch_s']+1e-6
    return costs
def compare(p,q,ids,tag,front):
    row=dict(**ids,stage=tag,**front)
    keys=['input','coarse_history']+([] if tag=='coarse' else ['fine_history'])+[tag+'_'+key for key in ['x','material','fit','h1','h2']]
    for k in keys:
        a,b=p[k],q[k]
        label=k[len(tag)+1:] if k.startswith(tag+'_') and not k.endswith('history') else k
        limit=int(tag[1:])+1 if k=='fine_history' else None
        if limit:a,b=a[:limit],b[:limit]
        row[label+'_rel']=rel(a,b)
        row[label+'_bit']=int(a.dtype==b.dtype and a.tobytes()==b.tobytes())
        if k.endswith('history'):
            vals=[rel(v,w) for v,w in zip(a,b)]
            row[label+'_worst']=max(vals)
    row['all_bits']=int(all(v for k,v in row.items() if k.endswith('_bit')))
    return row
def audit():
    plan=lock()
    records=list(expected(plan))
    names=[p.relative_to(K).as_posix() for _,p in records]
    assert len(names)==len(set(names))
    trials=[];runs=[];front=[];fc=[];inner=[];prefix=[];transport=[];hw={}
    for ids,p in records:
        d=json.loads(p.with_suffix('.json').read_text())
        assert d['lock']==plan and all(d[k]==v for k,v in ids.items())
        pr=d['prefix']
        assert pr['policy']==plan['prefix'] and pr['arm']==regime(d['arm'])
        group=d['group'];snr=d['snr'];arm=d['arm']
        sysinfo=d['machine']
        s=(group,ids['target'],snr)
        typ=tuple(sysinfo[k] for k in ('backend','platform','hardware','torch','numpy'))
        assert hw.setdefault(s,typ)==typ and pr['backend']==sysinfo['backend']
        steps=plan['plan']['trials']
        assert set(d['endpoints'])==set(stages(plan)[1:])
        assert len(d['states'])==steps+1 and len(d['steps'])==steps
        assert d['mode']==plan['plan']['mode'] and d['model_mix']==(0 if arm in ('C','P') else plan['plan']['fraction'])
        assert len(pr['audit'])==1 and all(r['nb']==4 for r in pr['audit'][0])
        pde=max(max(r['pde'] for r in pr['audit'][0]),max(r['error'] for r in d['states']))
        assert pde<=1.e-5
        assert max(r['mass'] for r in d['states'])<=1e-11
        assert max(r['singular'] for r in d['states'])<=1+1.e-6
        assert all(r['loss']<r['before'] for r in pr['steps'] if r['accept'])
        for r in pr['steps']:trials.append(dict(**ids,grid=12,**r))
        for r in pr['quadratics']:inner.append(dict(**ids,grid=12,**r))
        start=d['states'][0]['loss'];last=start
        transport.append(dict(**ids,fit12=pr['endpoints']['coarse']['fit_sigma'],
                          fit24=np.sqrt(start/NC)*S70/d['sigma'],rise=int(start>pr['endpoints']['coarse']['fit_sigma']**2*NC*(d['sigma']/S70)**2)))
        with np.load(p,allow_pickle=False) as pack:
            assert all(np.isfinite(pack[k]).all() for k in pack.files)
            assert pack['input'].shape==(4,24,4,4) and pack['coarse_history'].shape==(8,NV)
            history=pack['fine_history']
            assert history.shape==(steps+1,NV) and np.array_equal(history[0],pack['coarse_history'][-1])
            assert np.array_equal(history[0],pack['coarse_x'].ravel()) and 0<=history.min() and history.max()<=5.5
            for k,r in enumerate(d['steps'],1):
                assert k==r['trial'] and r['bands']==4 and r['before']==last and r['loss']==d['states'][k]['loss']
                assert r['accept']==(r['loss']<(1.-1.e-11)*last)
                if r['accept']:last=r['loss']
                else:assert np.array_equal(history[k],history[k-1])
                trials.append(dict(**ids,grid=24,**r))
                inner.append(dict(**ids,grid=24,**r))
            for tag in stages(plan):
                v=clock_items(d,tag)
                assert v['pde']<=1.e-5
                x=pack[tag+'_x'];f=pack[tag+'_material']
                assert x.shape==(12,)*3 and f.shape==(v['grid'],)*3
                assert 0<=x.min() and x.max()<=5.5 and 0<=f.min() and f.max()<=5.5
                if tag=='coarse':assert np.array_equal(x,f)
                else:
                    assert np.max(abs(x-mean12(f)))<1.e-11 and np.array_equal(x.ravel(),history[int(tag[1:])])
                assert pack[tag+'_h1'].shape==(4,24,2,4) and pack[tag+'_h2'].shape==(24,4,4)
                assert pack[tag+'_fit'].shape==(4,24,4,4)
                recomputed=np.linalg.norm(data_vec(pack[tag+'_fit']-pack['input']))*S70/(d['sigma']*np.sqrt(NC))
                assert abs(v['fit_sigma']-recomputed)<1e-6
                fc.append(dict(**ids,stage=tag,**v))
            if arm in ('CAL','RAW','P','L'):
                with np.load(p.parent/f"{ids['target']}_{snr}_A.npz") as a:
                    if arm in ('P','L'):
                        prefix.append(compare(pack,a,ids,'coarse',{}))
                    else:
                        for tag in stages(plan):front.append(compare(pack,a,ids,tag,pr['frontend']))
        runs.append(dict(**ids,**sysinfo,pde=pde,gross_s=d['gross_s'],cpu_s=d['job_cpu_s'],dispatch_s=d['dispatch_s'],
            dispatch_cpu_s=d['dispatch_cpu_s'],prefix_diagnostics_s=d['prefix_complete_s']-pr['endpoints']['coarse']['online_s'],
            fine_predictions_s=d['candidate_predictions_s'],accepted=d['endpoints'][f'n{steps}']['accepted'],
            mass=max(r['mass'] for r in d['states']),sigma_max=max(r['singular'] for r in d['states'])))
    seal=dict(complete=True,decision=plan,stages=stages(plan),files=names,jobs=len(runs),forecasts=len(fc),
              time_utc=datetime.now(timezone.utc).isoformat())
    for name,rows in [('jobs',runs),('forecasts',fc),('trajectory',trials),('inner',inner),('front',front),('common_start',prefix),('transport',transport)]:
        write_csv(Z/(name+'.csv'),rows)
    target=Z/'seal.json'
    if target.is_file():
        original=json.loads(target.read_text())
        assert all(original[k]==v for k,v in seal.items() if k!='time_utc')
    else:write_json(target,seal)
    print('closed',len(runs),'jobs,',len(fc),'endpoints',flush=True)
if __name__=='__main__':audit()
