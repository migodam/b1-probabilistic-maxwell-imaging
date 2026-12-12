"""Post-cap continuation supplement. This runner never loads references or test data.

After completing run.py, on the original worker with its prefix/ still present:
    python -u extend.py run
Retrieve extend.zip, then run locally after primary sealing:
    python -B extend.py seal
"""
import json
import argparse
from time import perf_counter,process_time
from datetime import datetime,timezone
from common import (np, package, OUT, RECEIPT, HERE, prediction, read_json, write_npz, write_json)
from contract import NC,coded,take_upper
EXTRA=OUT/'extend'
SEALED=OUT/'extend_seal.json'
LIMIT=300.
METHODS=['dbim','root','actroot']
class OutOfTime(RuntimeError):
    pass

def list_jobs():
    manifest=package()
    assert not manifest['missing'] and len(manifest['cases'])==18
    for number,q in enumerate(manifest['cases']):
        shift=number%len(METHODS)
        for method in METHODS[shift:]+METHODS[:shift]:
            p=prediction(q['case'],method)
            with np.load(p,allow_pickle=False) as z:
                meta=json.loads(str(z['meta']))
            assert meta['input']==q and meta['method']==method and meta['initial']==.025
            if meta['status']<=0 and meta['seconds']<LIMIT:
                yield q,method,p,EXTRA/p.name,meta

def resume(model,held,job,info,setup):
    from run import retrieve_prefix,inputs,_serial
    from online import Objective,Timer,_accepted,TOLERANCE,POLISH_CAP
    from material_polish import polish
    from transfer import active_solve,make_penalty
    from reconstruct import estimate
    q,method,source,path,meta=job
    assert meta['device']==info and meta['status']<=0 and not path.exists()
    case=q['case']
    waves,gamma,sigma=inputs(case)
    upper=q['upper']
    begin,cpu0=perf_counter(),process_time()
    with np.load(source,allow_pickle=False) as z:
        base=z['x_path']
    anchor=base[0].copy()
    x=base[-1].copy()
    prior=meta['points'][-1]
    obj=Objective(model,waves,gamma[:4],sigma,info['device'])
    timer=Timer(obj,meta)
    timer.start,timer.cpu=begin,cpu0
    obj.band=4
    t0=meta['seconds']
    if method!='dbim':
        restored,_,_=retrieve_prefix(case,obj,info,.025)
        assert np.array_equal(anchor,restored)
        obj.penalty,diag=make_penalty('root',anchor,obj.tangent(anchor),obj.D.copy(),obj.noise)
        np.testing.assert_allclose(diag['precision_quantiles'],meta['diag']['precision_quantiles'],
                                   rtol=1e-8,atol=1e-9)
    obj.clear()
    obj.attempts=[]
    obj.count=0
    points=[prior.copy()]
    fields=[x.copy()]
    baseline=float(prior['objective'])
    best=0
    stages=[]
    fresh=None
    start_cost=timer.now()
    original=obj.fun
    def check_time():
        if perf_counter()-begin+t0>=LIMIT:raise OutOfTime()
    def bounded_fun(z):
        check_time()
        return original(z)
    obj.fun=bounded_fun
    def accept(z,label):
        nonlocal best
        if np.array_equal(z,fields[-1]):return
        pt=_accepted(obj,z,timer,upper,label,len(fields))
        if pt['seconds']>LIMIT:raise OutOfTime()
        points.append(pt)
        fields.append(z.copy())
        if pt['objective']<points[best]['objective']:
            best=len(points)-1
    status=0
    reason='wall_limit'
    try:
        fresh=_accepted(obj,x,timer,upper,'restore',0)
        while True:
            check_time()
            if method=='actroot':
                x,step=active_solve(obj,x,upper,accept)
                status=int(step['status']);reason=str(step['stop'])
                extra={k:v for k,v in step.items() if k not in ('profile_steps','label')}
            else:
                fit=polish(obj.fun,obj.jac,x,(0.,upper),max_nfev=POLISH_CAP,
                           callback=lambda z,event:accept(z,'polish'),data_rows=NC,**TOLERANCE)
                x=fit.x.copy()
                status=int(fit.status);reason=str(fit.message)
                extra=dict(status=status,stop=reason,nfev=int(fit.nfev))
            assert np.array_equal(x,fields[-1])
            stages.append(dict(**extra,**timer.now()))
            check_time()
            if status>0 or reason!='evaluation_limit':break
            obj.clear()
    except OutOfTime:
        status=0;reason='wall_limit'
    elapsed=timer.now()
    if elapsed['seconds']>LIMIT:
        status=0;reason='wall_limit'
    selected=points[best]
    x=fields[best]
    assert selected['seconds']<=LIMIT and selected['objective']<=baseline
    cpu1=process_time()
    s,h1,h2,err,seconds,mvp=estimate(x,held,gamma)
    read_cpu=process_time()-cpu1
    pred=np.stack([coded(S,gamma[i]) for i,S in enumerate(s)])
    replay=float(np.linalg.norm(take_upper(pred-waves))/(sigma*np.sqrt(NC)))
    result=dict(case=case,method=method,initial=.025,device=info,setup_seconds=setup,
                status=status,stop=reason,old_status=meta['status'],old_stop=meta['stop'],
                old_objective=baseline,original_s=t0,added_s=elapsed['seconds']-t0,
                restore_before_state=start_cost,restored=fresh,accepted=len(points)-1,
                selected=best,selected_s=selected['seconds'],objective=selected['objective'],
                state=selected['state'],train_sigma=selected['train_sigma'],prediction_sigma=replay,
                prediction_state=err,prediction_seconds=seconds,prediction_mvp=mvp,
                prediction_cpu_seconds=read_cpu,points=points,trials=obj.attempts,stages=stages,
                last_eval=obj.count,**elapsed)
    write_npz(path,x=x,x_path=np.stack(fields),s_fit=s,h1=h1,h2=h2,
              meta=json.dumps(result,allow_nan=False,default=_serial,ensure_ascii=False))
    print('paid wall',case,method,round(t0,3),'+',round(result['added_s'],3),reason,
          'selected',best,'of',len(points)-1,'at',round(selected['seconds'],3),flush=True)

def run():
    from run import environment,check,snapshot
    from device import fixtures
    if SEALED.exists():raise FileExistsError(SEALED)
    # No hold-out is opened. Only the original trajectory and its metadata enter resume().
    jobs=list(list_jobs())
    assert jobs and len(list((OUT/'predictions').glob('*.npz')))==62
    info=jobs[0][-1]['device']
    device=info['device'];graph=info['cuda_graph']
    assert all(job[-1]['device']==info for job in jobs)
    assert environment(device,graph)==info
    EXTRA.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    model=fixtures(device,graph=graph)
    held=fixtures(device,held=True,graph=graph)
    checks=check(model,device,jobs[0][0]['case'])
    setup=perf_counter()-start
    print('Wall supplement',len(jobs),'common setup',setup,'checks',checks,flush=True)
    done=[]
    for job in jobs:
        path=job[3]
        if not path.exists():resume(model,held,job,info,setup)
        else:
            with np.load(path,allow_pickle=False) as z:
                prev=json.loads(str(z['meta']))
            assert prev['device']==info and prev['original_s']==job[-1]['seconds']
            assert prev['case']==job[0]['case'] and prev['method']==job[1]
        done.append(path)
        snapshot(OUT/'extend.zip',done)
    print('Extension complete',len(done),perf_counter()-start,flush=True)

def seal():
    assert not SEALED.exists()
    base=read_json(RECEIPT)
    assert base['complete'] and len(base['files'])==62
    files=[]
    for q,method,source,p,meta in list_jobs():
        with np.load(source,allow_pickle=False) as z:
            before=z['x_path'][-1]
        with np.load(p,allow_pickle=False) as z:
            new=json.loads(str(z['meta']))
            x=z['x'];paths=z['x_path']
            assert meta['device']==new['device'] and new['original_s']==meta['seconds']
            assert new['initial']==.025 and new['case']==q['case'] and new['method']==method
            assert np.array_equal(paths[0],before) and np.array_equal(paths[new['selected']],x)
            assert x.shape==(1728,) and x.min()>=0 and x.max()<=q['upper']
            assert new['points'][0]==meta['points'][-1] and len(new['points'])==len(paths)
            assert all(pt['seconds']<=LIMIT and pt['state']<=1e-5 for pt in new['points'])
            assert new['selected']==int(np.argmin([p0['objective'] for p0 in new['points']]))
            assert new['objective']==new['points'][new['selected']]['objective']
            assert new['prediction_state']<=1e-5
            assert abs(new['seconds']-new['added_s']-new['original_s'])<1e-7
            for field,shape in [('h1',(4,24,2,4)),('h2',(24,4,4)),('s_fit',(4,16,16))]:
                assert z[field].shape==shape and np.isfinite(z[field]).all()
        files.append(str(p.relative_to(OUT)))
    assert len(files)==len(list(EXTRA.glob('*.npz')))
    seal=dict(complete=True,wall_s=LIMIT,files=files,primary_files=len(base['files']),
              sealed_utc=datetime.now(timezone.utc).isoformat())
    write_json(SEALED,seal)
    write_json(HERE/'evidence'/SEALED.name,seal)
    print('Sealed',len(files),'continuations')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('run','seal'))
    a=parser.parse_args()
    (seal if a.action=='seal' else run)()
