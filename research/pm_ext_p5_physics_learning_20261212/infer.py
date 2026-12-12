"""Test inference. Only legal packets, fixed weights and nominal geometry are inputs."""
from common import *
import argparse,json,platform
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
from contract import TARGETS
import rf

def load_layers():
    with np.load(EVIDENCE/'weights.npz',allow_pickle=False) as data:
        return [{k[1:]:data[k] for k in data.files if k.startswith(str(t))} for t in range(6)]

def resultpath(name,snr,arm):
    return ART/'predictions'/f'{name}_{snr}_{arm}.npz'

def run(name,snr,arm):
    path=resultpath(name,snr,arm)
    if path.exists() and path.with_suffix('.json').exists(): return
    job0,c0=wall(),cpu()
    gamma,blank=design()
    with np.load(SRC/'legal'/f'{name}.npz') as d:
        base=symmetric(d[f'coded_{snr}'])
        sigma=float(d[f'coded_sigma_{snr}'])
    info={}; fee=0.; y=base
    if arm.startswith('A_'):
        entry=wall()
        b=symmetric(blank)
        standards,wt=rf.acquire(base,b,FIT_FREQS)
        if arm=='A_noise':
            rng=np.random.default_rng(5121206+TARGETS.index(name))
            standards+=sigma*rf._noise(rng,standards.shape)
            wt+=sigma*rf._noise(rng,wt.shape)
        if arm=='A_drift':
            shift=np.exp(2j*np.pi*1e9*np.array(FIT_FREQS)[:,None]*np.sqrt(2.05)*
                         (.1e-3*np.array([.35,-.20,.55,-.40]))/299792458.)
            wt=shift[:,None,:,None]*wt*shift[:,None,None,:]
        inv_start=wall()
        if arm=='A_raw': y=wt
        else:
            y=rf.mirror(rf.recover(standards,wt,b)[0])
            fee=wall()-inv_start
        info=dict(simulate_s=inv_start-entry,calibration_s=fee,rel=float(
            np.linalg.norm(take_upper(y-base))/np.linalg.norm(take_upper(base))))
    loading0=wall()
    layers=load_layers() if arm.startswith('A') else None
    weights_s=wall()-loading0
    setup0=wall()
    model=fixtures(N)
    setup_s=wall()-setup0
    t0,p0=wall(),cpu()
    obj=make_problem(y,sigma)
    before=ledger_sum(model)
    x=start()
    logs=[]; trajectory=[x.copy()]; failures=[]; priors_s=0.
    for t in range(6):
        t1=wall()
        try:
            z,stats=gn(obj,x,t)
        except (ArithmeticError,np.linalg.LinAlgError) as err:
            failures.append(dict(t=t+1,error=str(err))); break
        t2=wall()
        if arm.startswith('A'): new=learned(x,z,layers[t])
        elif arm=='B': new=denoise(z)
        else: new=z
        p_elapsed=wall()-t2
        priors_s+=p_elapsed
        logs.append(dict(**stats,prior_s=p_elapsed,gn_s=t2-t1,
                         correction_norm=float(np.linalg.norm(new-z)),max_x=float(new.max())))
        x=new; trajectory.append(x.copy())
    # Audit at all frequencies, independent of the earlier continuation stages.
    obj.use_bands(4)
    accepted=len(trajectory)-1
    while accepted>=0:
        x=trajectory[accepted]
        try:
            res,_=obj.evaluate(x)
            break
        except (ArithmeticError,np.linalg.LinAlgError) as err:
            failures.append(dict(t=accepted,error=str(err)))
            accepted-=1
    if accepted<0: raise RuntimeError('No admissible training-wave state')
    fit_s=wall()-t0; fit_cpu=cpu()-p0
    cost=.5*float(res@res)
    ticks=original_mvp(model,before)
    evaluated=obj.count
    stop='six_stages' if accepted==6 else 'invalid_state_fallback'
    endpoints=[('six',x.copy(),cost,0.,0.,0,0,0,stop)]
    polish_trace=[]
    if arm in ('A','B','C'):
        tp,cp=wall(),cpu()
        tail=polish(obj.fun,obj.jac,x,MATERIAL_BOUNDS,max_nfev=4,
                    gtol=1e-6,ftol=1e-5,xtol=1e-4,inner_maxiter=80,data_rows=NC)
        endpoints.append(('polish',tail.x.copy(),float(tail.cost),wall()-tp,cpu()-cp,
                          original_mvp(model,before)-ticks,tail.nit,tail.nfev-1,tail.stop))
        polish_trace=tail.history
    t1=wall()
    held=fixtures(N,held=True)
    held_setup_s=wall()-t1
    records=[]; arrays={}
    for budget,v,value,rs,rc,rhs,accepted_extra,trials,why in endpoints:
        bcpu=cpu()
        s,h1,h2,max_err,read_s,mvp=estimate(v,held,gamma)
        read_cpu=cpu()-bcpu
        pred_fit=np.stack([coded(a,g) for a,g in zip(s,gamma)])
        fit_sig=float(np.linalg.norm(take_upper(pred_fit-y))/(sigma*np.sqrt(NC)))
        for key,a in dict(x=v.reshape((N,)*3),h1=h1,h2=h2,fit=pred_fit).items():
            arrays[f'{budget}_{key}']=a
        records.append(dict(target=name,snr=snr,arm=arm,budget=budget,stop=why,
           steps=accepted,full_trials=evaluated,accepted_extra=int(accepted_extra),polish_trials=int(trials),
           objective=value,fit_sigma=fit_sig,cal_s=fee,weights_s=weights_s,setup_s=setup_s,
           inference_s=fit_s,inference_cpu=fit_cpu,prior_s=priors_s,refine_s=rs,refine_cpu=rc,
           fit_green_rhs=ticks,refine_green_rhs=rhs,predict_s=read_s,predict_cpu=read_cpu,
           predict_green_rhs=mvp,held_setup_s=held_setup_s,max_prediction_state=max_err,
           max_fit_state=obj.max_state,failed_trials=obj.failed_state_trials,
           charged_s=fee+weights_s+fit_s+rs+read_s,charged_cpu_excl_loading=fit_cpu+rc+read_cpu,
           acquisition_s=48. if not info else None))
    write_npz(path,**arrays,trajectory=np.stack(trajectory))
    receipt=dict(records=records,frontend=info,layers=logs,failures=failures,polish_trace=polish_trace,
                 job_wall_s=wall()-job0,job_cpu_s=cpu()-c0)
    write_json(path.with_suffix('.json'),receipt)
    print(name,snr,arm,stop,round(receipt['job_wall_s'],2),flush=True)

def all_jobs():
    for i,(snr,name) in enumerate(product(SNRS,TARGETS)):
        for j in range(len(ARMS)):
            yield name,snr,ARMS[(i+j)%len(ARMS)]

def seal():
    files=[]; n=0; records=[]
    for name,snr,arm in all_jobs():
        p=resultpath(name,snr,arm)
        with np.load(p,allow_pickle=False) as packet:
            meta=json.loads(p.with_suffix('.json').read_text())
            assert [r['budget'] for r in meta['records']]==(['six','polish'] if arm in ('A','B','C') else ['six'])
            for row in meta['records']:
                assert (row['target'],row['snr'],row['arm'])==(name,snr,arm)
                assert row['max_prediction_state']<=1e-5 and row['max_fit_state']<=1e-5
                for key,shape in [('x',(12,12,12)),('h1',(4,24,2,4)),('h2',(24,4,4)),('fit',(4,24,4,4))]:
                    value=packet[row['budget']+'_'+key]
                    assert value.shape==shape and np.isfinite(value).all()
                records.append(row)
                n+=1
        files.append(p.name)
    assert n==120 and len(set(files))==84
    write_json(EVIDENCE/'prediction_seal.json',dict(complete=True,endpoints=n,files=files,records=records))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--seal-only',action='store_true')
    args=ap.parse_args()
    if not args.seal_only:
        t0=wall()
        assert (EVIDENCE/'training.json').is_file()
        with ProcessPoolExecutor(args.workers) as pool:
            tasks={pool.submit(run,*job):job for job in all_jobs()}
            for ref in as_completed(tasks):
                ref.result()
        write_json(EVIDENCE/'inference_clock.json',dict(wall_s=wall()-t0,workers=args.workers,host=platform.platform()))
    seal()
