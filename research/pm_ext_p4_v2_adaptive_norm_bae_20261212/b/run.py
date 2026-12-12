"""Fit isolated legal packets. The token and anonymous table are the only inputs."""
from common import *
from structured import derive,block_diag
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from itertools import product
import argparse,platform

ARMS=('v8','nominal','delay','forced','guard','adaptive')
def legal(token,F):
    assert F in (1,3)
    p=read(OUT/'legal'/f'{token:02d}.npz')
    keys=set(('gamma','active','codes','freq','target_raw','empty_standard_raw','p_loads_declared','p_empty_anchor',
        'off_board_y','target_sigma_real','calibration_sigma_real','model_sigma_real','z_empty_coarse','z_empty_fine'))
    assert set(p)==keys
    p={k:(v if k in ('codes','active') else v[:F]) for k,v in p.items()}
    np.testing.assert_array_equal(p['freq'],FREQ[:F])
    return p
def output(token,F,arm):
    return OUT/'fit'/f'{token:02d}_{F}_{arm}.npz'
def init():
    if sys.platform=='win32':
        import ctypes
        win=ctypes.windll.kernel32
        win.GetCurrentProcess.restype=ctypes.c_void_p
        win.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
        win.GetPriorityClass.argtypes=[ctypes.c_void_p]
        proc=win.GetCurrentProcess()
        if win.GetPriorityClass(proc)!=0x4000:
            if not win.SetPriorityClass(proc,0x4000):raise ctypes.WinError()
        assert win.GetPriorityClass(proc)==0x4000
    global MODELS,SETUP
    t=wall()
    MODELS=[model(f) for f in FREQ]
    SETUP=wall()-t
    print('model initialization',os.getpid(),SETUP,flush=True)
def assemble(p):
    t=wall();c=cpu()
    F=len(p['freq']);a=p['active'];code=p['codes']
    models=[];planes=[];targets=[];cal=[]
    for k,f in enumerate(p['freq']):
        data={j:p[j][k] for j in ('p_loads_declared','p_empty_anchor','off_board_y','calibration_sigma_real')}
        data.update(empty_standard_raw=p['empty_standard_raw'][k:k+1])
        plane,r=bridge._fit_native_plane(data,0)
        cal.append(r['jacobian_condition']);planes.append(plane)
        sigma=float(np.hypot(p['target_sigma_real'][k],p['model_sigma_real'][k]))
        targets.append(inv._Waves(p['target_raw'][k],sigma,4))
        models.append(EmptyCalibratedModel(MODELS[k],p['z_empty_fine'][k]-p['z_empty_coarse'][k]))
    tc=wall()
    mat=inv._material_problem(models[0],.12,(0.,4.),.75,.55)
    A=[];B=[];res=[]
    for k,f in enumerate(p['freq']):
        S,dS=inv._scattering(models[k],mat[0],True)
        g=p['gamma'][k]
        q,dq=load(S,a,g,dS)
        pred,j=planes[k].predict(q,dq)
        A.append(targets[k].jacobian(j))
        B.append(loggamma_jac(S,a,g,code,planes[k],q)/float(targets[k].sigma[0,0]))
        res.append(targets[k].residual(pred))
    tab=states(code,p['gamma'])
    tables,geom,tau,observed=derive(tab,np.vstack(A),block_diag(*B),np.concatenate(res))
    assert tuple(tables)==ARMS
    shared=dict(calibration_wall=tc-t,geom_wall=wall()-tc,shared_wall=wall()-t,shared_cpu=cpu()-c,
                max_chart_condition=max(cal),**geom)
    return dict(models=models,planes=planes,targets=targets,mat=mat,tables=tables,shared=shared,
                tau=tau,wave_tau=observed)
def fit(token,p,settings,arm):
    t=wall();c=cpu()
    F=len(p['freq'])
    g=matrix(settings['tables'][arm],p['codes'])
    planes=settings['planes'];tgt=settings['targets'];models=settings['models']
    x0,lb,ub,mu,R=settings['mat']
    active=p['active'];budget=F*12.
    start=t-settings['shared']['shared_wall']
    calls=0
    def evaluator(x):
        nonlocal calls
        calls+=1
        predictions=[];Sall=[];rs=[];Js=[]
        for k in range(F):
            S,dS=inv._scattering(models[k],x,True)
            q,dq=load(S,active,g[k],dS)
            pred,dw=planes[k].predict(q,dq)
            rs.append(tgt[k].residual(pred));Js.append(tgt[k].jacobian(dw))
            predictions.append(pred);Sall.append(S)
        data=np.concatenate(rs)
        return inv._Evaluation(np.concatenate((data,R@(x-mu))),np.concatenate((*Js,R)),
             np.stack(predictions),np.stack(Sall),float(data@data))
    sol=inv._least_squares(evaluator,x0,start,None,45,(lb,ub),trace_material=N)
    elapsed=wall()-start
    prefix=[r for r in sol.trace if r['elapsed']<=budget and 'x' in r]
    best=min(prefix,key=lambda r:r['objective_sse']) if prefix else None
    arr=sol.evaluation
    assert np.isfinite(sol.value).all() and np.isfinite(arr.prediction).all()
    log=dict(token=token,nfreq=F,arm=arm,worker=os.getpid(),setup_s=SETUP,
             seconds=elapsed,cpu=cpu()-c+settings['shared']['shared_cpu'],body_s=wall()-t,
             **settings['shared'],nfev=sol.nfev,volume_calls=calls*F,calibration_volume_calls=F,stop=sol.stop,
             final_sse=arr.data_sse,success=sol.success,budget_s=budget,
             limit_exceeded=elapsed>budget,prefix_available=bool(prefix),
             prefix_time=best['elapsed'] if best else None,
             prefix_count=sum(r['elapsed']<=budget for r in sol.trace))
    payload=dict(x=sol.value,S=arr.scattering,prediction=arr.prediction,
            gamma=g,tau=settings['tau'],wave_tau=settings['wave_tau'],
            prefix=np.asarray(best['x']) if best else np.empty(0),
            trace=np.asarray([[r['elapsed'],r['objective_sse'],r['data_sse'],int(r['accepted'])] for r in sol.trace]),
            receipt=json.dumps(bridge._py_value(log),allow_nan=False))
    dump(output(token,F,arm),**payload)
    return elapsed,sol.nfev
def block(token,F):
    order=np.random.default_rng(2612129219+4*token+F).permutation(ARMS)
    todo=[str(arm) for arm in order if not output(token,F,arm).is_file()]
    if not todo:return
    p=legal(token,F)
    setup=assemble(p)
    for arm in todo:
        t,n=fit(token,p,setup,arm)
        print('fit',token,F,arm,round(t,3),n,flush=True)
def run(workers):
    t=wall()
    assert not (OUT/'seal.json').exists(),'Use a fresh B2_OUT for a new fit'
    jobs=list(product(range(18),(1,3)))
    np.random.default_rng(2612129219).shuffle(jobs)
    if workers==1:
        init()
        for args in jobs:block(*args)
    else:
        with ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
            items=[pool.submit(block,*job) for job in jobs]
            for item in as_completed(items):item.result()
    results=[]
    for token,F in jobs:
        for arm in ARMS:
            v=read(output(token,F,arm))
            r=json.loads(v['receipt'].item())
            assert v['prediction'].shape==(F,20,4,4) and v['gamma'].shape==(F,20,8)
            assert (r['token'],r['nfreq'],r['arm'])==(token,F,arm)
            assert np.isfinite(v['x']).all() and np.all((v['x']>=0)&(v['x']<=4))
            assert np.max(np.linalg.svd(v['S'],compute_uv=False))<1.+1e-8 and r['nfev']<=45
            results.append(r)
    assert len(results)==216
    write_csv(OUT/'fit/manifest.csv',results)
    write_json(OUT/'seal.json',dict(n=216,tokens=18,nfreq=[1,3],arms=ARMS,workers=workers,wall_s=wall()-t,
          python=sys.version,numpy=np.__version__,scipy=scipy.__version__,machine=platform.processor()))
    print('sealed',len(results),wall()-t)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=3,choices=[1,2,3])
    run(ap.parse_args().workers)
