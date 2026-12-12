"""Post-unsealing K=24 solver sensitivity. Original archive is read-only."""
from core import *
from concurrent.futures import ProcessPoolExecutor
from score_window import Holdouts
from datetime import datetime, timezone


def initialize(work):
    global MODEL,HOLD,PUBLIC,BASEWORK,OUT,COLD
    t=perf_counter()
    BASEWORK=work
    OUT=work/'extended'
    PUBLIC=read(work/'public.npz')
    cfg=json.loads((work/'config.json').read_text())
    MODEL=build_model(cfg,PUBLIC)
    HOLD=Holdouts(cfg,read(work/'prediction_geometry.npz'))
    COLD=perf_counter()-t


def extend(job):
    i,target,snr,k,b,arm=job
    name=key(target,snr,k,b,arm)
    out=OUT/(name+'.npz')
    if out.exists():
        return name,'cached'
    # Only the recorded scan, nominal chart indices, noise scale and old objective trace.
    with np.load(BASEWORK/'predictions'/(name+'.npz'),allow_pickle=False) as src:
        y=src['train']
        ids=src['code_ids']
        old=src['trace']
    timing=schedule(k,b,snr,arm,PUBLIC['floor'])
    sigma=timing['sigma']
    gamma=PUBLIC['gamma'][ids]
    state=Verified(MODEL)
    started=perf_counter()
    cpu=process_time()
    fit=native(state,ACTIVE4,gamma,y,sigma=sigma,x0=.12,bounds=(0.,4.),prior=.75,
               smooth_prior=.55,max_nfev=90,max_seconds=24.)
    wall, cpu=perf_counter()-started,process_time()-cpu
    x,S,pred=fit['x'],fit['S'],fit['prediction']
    if wall>24.:
        prefix=[r for r in fit['trace'] if r['elapsed']<=24. and 'x' in r]
        if not prefix:
            raise ArithmeticError('no physical endpoint')
        x=np.asarray(min(prefix,key=lambda r:r['objective_sse'])['x'])
        S=z_to_s(state.forward(x)[0])[0]
        pred=load(S,ACTIVE4,gamma)[0]
    trace=np.asarray([[r['elapsed'],r['objective_sse'],r['data_sse'],r['accepted']] for r in fit['trace']])
    n=min(45,len(old),len(trace))
    mismatch=np.max(abs(trace[:n,1:3]-old[:n,1:3])/np.maximum(old[:n,1:3],1e-30))
    tick,pc=perf_counter(),process_time()
    h1,h2=HOLD.waves(np.ascontiguousarray(x,dtype=np.float64).tobytes())
    record=dict(observation_id=name,key=name,target=target,observation_index=i,snr=snr,k=k,budget_s=b,arm=arm,
                cap=90,prefix_n=n,prefix_objective_max_rel=float(mismatch),fit_s=wall,
                fit_cpu_s=cpu,fit_late=wall>24.,predict_s=perf_counter()-tick,predict_cpu_s=process_time()-pc,
                stop=fit['stop'],nfev=fit['nfev'],fit_calls=state.calls,fit_success=fit['success'],
                max_residual=state.max_residual,max_reciprocity=state.max_reciprocity,combined_sigma=sigma,
                pid=os.getpid(),setup_s=COLD)
    write_npz(out,x=x,S=S,pred=pred,h1=h1,h2=h2,trace=trace,receipt=json.dumps(record,allow_nan=False))
    return name,(record['nfev'],round(wall,3),mismatch)


def launch(work,workers):
    start=perf_counter()
    out=work/'extended'
    out.mkdir(exist_ok=True)
    first=json.loads((work/'seal.json').read_text())
    assert first['n']==300
    if (out/'extended_seal.json').exists():
        raise FileExistsError('extension already complete')
    schedule90=[p for p in jobs(read(work/'public.npz')['objects']) if p[3]==24]
    assert len(schedule90)==60
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(work,)) as pool:
        for name,status in pool.map(extend,schedule90):
            print(name,status,flush=True)
    files=[]
    for job in schedule90:
        name=key(*job[1:])
        record=read(out/(name+'.npz'))
        for label,shape in [('x',(216,)),('h1',(2,4)),('h2',(8,4,4)),('pred',(24,4,4))]:
            a=record[label]
            assert a.shape==shape and np.isfinite(a).all()
        files.append(name)
    write_json(out/'extended_seal.json',dict(utc=datetime.now(timezone.utc).isoformat(),files=files,
                                             post_unsealing=True,run_s=perf_counter()-start,workers=workers))

if __name__=='__main__':
    launch(WORK if len(sys.argv)==1 else Path(sys.argv[1]),2 if len(sys.argv)<3 else int(sys.argv[2]))
