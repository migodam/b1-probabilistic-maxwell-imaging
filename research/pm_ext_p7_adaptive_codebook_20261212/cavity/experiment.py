"""Selectable online / oracle runs. Only the oracle runner opens the truth chart."""
from core import *
from capture import instrument
from score_window import Holdouts
from datetime import datetime, timezone
import platform
import scipy

def online_capture(m, P, gamma, y_read, order, k, sigma):
    order = list(order[:8])
    y = y_read(order)
    states, logs = [], []
    x = .12
    while len(order)<k:
        begin = perf_counter()
        updated, x, timing = step(m, P, gamma, order, y, sigma, x)
        request = updated[len(order):]
        end = perf_counter()
        timing['decision_s'] = end-begin
        timing['wait_s'] = max(0., ROUND_S-timing['decision_s'])
        timing['late'] = bool(timing['decision_s']>ROUND_S)
        states.append(x)
        logs.append(timing)
        order = updated
        y = np.concatenate((y,y_read(request)),axis=0)
    return order, y, np.asarray(states), logs


def invert(m, gamma, y, sigma):
    state = Verified(m)
    start = perf_counter()
    cpu = process_time()
    fit = native(state,ACTIVE4,gamma,y,sigma=sigma,x0=.12,bounds=(0.,4.),prior=.75,
                 smooth_prior=.55,max_nfev=45,max_seconds=12.)
    wall, cpu = perf_counter()-start, process_time()-cpu
    x, s, w = fit['x'],fit['S'],fit['prediction']
    limit = wall>12.
    if limit:
        prefix = [r for r in fit['trace'] if r['elapsed']<=12. and 'x' in r]
        if not prefix:
            raise ArithmeticError("no audited prefix")
        x = np.asarray(min(prefix,key=lambda r:r['objective_sse'])['x'])
        s = z_to_s(state.forward(x)[0])[0]
        w = load(s,ACTIVE4,gamma)[0]
    trace = np.asarray([[r['elapsed'],r['objective_sse'],r['data_sse'],r['accepted']] for r in fit['trace']])
    return x,s,w,trace,dict(fit_s=wall,fit_cpu_s=cpu,fit_late=limit,
                        stop=fit['stop'],nfev=fit['nfev'],fit_calls=state.calls,
                        fit_success=fit['success'],max_residual=state.max_residual,
                        max_reciprocity=state.max_reciprocity,
                        max_sv=float(np.linalg.norm(s,2)))


def run(work,oracle):
    elapsed = perf_counter()
    legal = read(work/'public.npz')
    cfg = json.loads((work/'config.json').read_text())
    model = build_model(cfg,legal)
    P = prior(model)
    create = instrument(work)
    hold = Holdouts(cfg,read(work/'prediction_geometry.npz'))
    gamma = legal['gamma']
    if oracle:
        truths = read(work/'oracle_only.npz')['truth']
        chart = 'oracle'
    else:
        chart = 'empty'
    setup = perf_counter()-elapsed
    cache, designs, tangent_key, J = {}, {}, None, None
    held_dir = work/'predictions'
    held_dir.mkdir(exist_ok=True)
    for i,target,snr,k,budget,arm in jobs(legal['objects']):
        if (arm=='oracle') != oracle:
            continue
        case = key(target,snr,k,budget,arm)
        path = held_dir/(case+'.npz')
        if path.is_file():
            continue
        row = dict(target=target,snr=snr,k=k,budget_s=budget,arm=arm,observation_id=case,
                   observation_index=i)
        timing = schedule(k,budget,snr,arm,legal['floor'])
        row.update(timing)
        sigma = timing['sigma']
        thermal = timing['thermal_sigma']
        y_read = create(i,thermal)
        if arm=='random':
            ordered = list(range(k))
            row['design_key'] = 'fixed_uniform_pool'
        else:
            anchor = target if oracle else chart
            cost_key = f"{anchor}__s{snr}__k{k}__t{budget}__{('padded' if arm in ('cl','empty_pad') else 'ordinary')}"
            row['design_key'] = cost_key
            if cost_key not in cache:
                tc, cpu = perf_counter(),process_time()
                new = (anchor != tangent_key)
                if new:
                    state = Verified(model)
                    x0 = truths[i] if oracle else np.zeros(216)
                    S0, dS0 = z_to_s(*state.forward(x0,jac=True))
                    J = transfer_jac(S0, dS0, gamma)
                    tangent_key = anchor
                tj = perf_counter()
                ordered, gains = greedy(J/sigma, P, [], k)
                cache[cost_key] = ordered
                designs[cost_key] = dict(shared_anchor=anchor, new_tangent=new, tangent_s=tj-tc,
                                         decision_s=perf_counter()-tj,total_s=perf_counter()-tc,
                                         cpu_s=process_time()-cpu, pool_order=ordered,gains=gains,
                                         new_calls=int(new),max_residual=state.max_residual)
            ordered = cache[cost_key]
        if arm=='cl':
            ids,y,states,logs = online_capture(model,P,gamma,y_read,ordered,k,sigma)
        else:
            ids,y,states,logs = ordered,y_read(ordered),np.empty((0,216)),[]
        assert len(set(ids))==k and len(y)==k
        row.update(decision_s=sum(r['decision_s'] for r in logs), decision_cpu_s=sum(r['cpu_s'] for r in logs),
                   decision_calls=sum(r['calls'] for r in logs), decision_late=any(r['late'] for r in logs),
                   wait_s=(timing['decision_reserved_s'] if arm=='empty_pad' else sum(r['wait_s'] for r in logs)))
        row['charged_s'] = row['decision_s']+row['wait_s']+row['integration_s']+row['overhead_s']
        x,S,pred,trace,receipt = invert(model,gamma[ids],y,sigma)
        row.update(receipt)
        tick = perf_counter()
        cpu = process_time()
        h1,h2 = hold.waves(np.ascontiguousarray(x,dtype=np.float64).tobytes())
        row.update(prediction_s=perf_counter()-tick, prediction_cpu_s=process_time()-cpu)
        row['acquisition_ok'] = (not row['decision_late']) and abs(row['charged_s']-budget)<1e-9
        row['end_to_end_s'] = row['charged_s']+row['fit_s']+row['prediction_s']
        write_npz(path,x=x,S=S,h1=h1,h2=h2,code_ids=ids,codes=legal['codes'][ids],
                  train=y,pred=pred,trajectory=states,trace=trace,
                  receipt=json.dumps(row,allow_nan=False),decisions=json.dumps(logs,allow_nan=False))
        print(case,round(row['decision_s'],3),round(row['fit_s'],3),row['nfev'],row['acquisition_ok'],flush=True)
    prev = work/(chart+'_cost.json')
    info = json.loads(prev.read_text()) if prev.exists() else []
    info.append(dict(utc=datetime.now(timezone.utc).isoformat(),setup_s=setup,overall_s=perf_counter()-elapsed,
                    designs=designs,python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
                    platform=platform.platform()))
    write_json(prev,info)


def seal(work):
    targets=read(work/'public.npz')['objects']
    files=[]
    for i,target,snr,k,budget,arm in jobs(targets):
        name=key(target,snr,k,budget,arm)
        item=read(work/'predictions'/(name+'.npz'))
        row=json.loads(str(item['receipt']))
        assert row['observation_id']==name and row['max_residual']<1e-9
        for field,shape in (('x',(216,)),('S',(12,12)),('train',(k,4,4)),('pred',(k,4,4)),
                            ('h1',(2,4)),('h2',(8,4,4)),('codes',(k,8))):
            assert item[field].shape==shape and np.isfinite(item[field]).all()
        files.append(name)
    assert len(files)==300
    write_json(work/'seal.json',dict(n=len(files),files=files,utc=datetime.now(timezone.utc).isoformat()))
    print('Predictions sealed',len(files),flush=True)


if __name__=='__main__':
    work = WORK if len(sys.argv)==1 else Path(sys.argv[1])
    if (work/'seal.json').exists():
        raise FileExistsError('use a new run directory')
    run(work,False)
    run(work,True)
    seal(work)
