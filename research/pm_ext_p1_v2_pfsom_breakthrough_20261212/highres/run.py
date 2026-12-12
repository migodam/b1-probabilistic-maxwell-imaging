"""Isolated paired runner. It sees only a legal training ZIP and source files."""
import argparse
from datetime import datetime, timezone
import importlib
import inspect
import json
import os
import platform
from time import perf_counter, process_time
from zipfile import ZipFile, ZIP_STORED

from common import (BUDGETS, HERE, ROOT, TRAIN, OUT, RESULT, RECEIPT, package, prediction,
                    np, write_npz, applicable)
from device import fixtures
from online import Objective, continue_common, run_arm
from contract import NC, coded, take_upper
from reconstruct import MaterialObjective, estimate
from scipy.optimize import least_squares
import scipy


def _serial(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def now():
    return datetime.now(timezone.utc).isoformat()


def environment(device, graph):
    info = dict(cpu=platform.processor(), system=platform.platform(), hostname=platform.node(),
                device=device, cuda_graph=bool(device=='cuda' and graph), numpy=np.__version__,
                python=platform.python_version(), scipy=scipy.__version__, threads=1)
    if device != 'cpu':
        import torch
        info.update(torch=str(torch.__version__))
        if device == 'cuda':
            props = torch.cuda.get_device_properties(0)
            info.update(cuda=str(torch.version.cuda), gpu=torch.cuda.get_device_name(),
                        gpu_uuid=str(getattr(props, 'uuid', None)), gpu_bytes=props.total_memory)
    return info


def inputs(case):
    with np.load(TRAIN/'design.npz', allow_pickle=False) as z:
        assert set(z.files) == {'gamma'}
        gamma = z['gamma']
    with np.load(TRAIN/(case+'.npz'), allow_pickle=False) as z:
        assert set(z.files) == {'wave','sigma'}
        return z['wave'], gamma, float(z['sigma'])


def check(model, device, case):
    """Numerical parity with the untouched parent at a non-secret material."""
    tic = perf_counter()
    x = .05 + .08*np.sin(np.arange(12**3))**2
    waves, gamma, sigma = inputs(case)
    obj = Objective(model, waves, gamma[:4], sigma, device)
    obj.band = 4
    r, J = obj.fun(x), obj.jac(x)
    direct = MaterialObjective(model, 'pm_one_stage', gamma[:4], waves, sigma, None)
    # Exact comparison at the same certified cache, independent parent dZ chain.
    direct.cache = obj.cache.copy()
    r0, J0 = direct.evaluate(x)
    def discrepancy(a, b):
        return float(np.linalg.norm(a-b)/max(1.,np.linalg.norm(b)))
    steps, adjoints = np.cos(np.arange(x.size)), np.sin(np.arange(r.size))
    errors = dict(residual=discrepancy(r,r0), tangent=discrepancy(J @ steps, J0 @ steps),
                  adjoint=discrepancy(J.T @ adjoints, J0.T @ adjoints))
    assert max(errors.values()) < 1.e-10, errors
    # Independent CPU FFT certification at all four bands.
    from scipy.fft import fftn
    maximum = 0.
    for m,cache in zip(model,obj.cache):
        field = cache['fields'].astype(np.complex128)
        kernel = fftn(m._stencil.astype(np.complex128), axes=(-3,-2,-1))
        err = field-m._B-m._apply_green((m.alpha*x.reshape(m.shape))*field,kernel=kernel)
        maximum = max(maximum,float(np.max(m._norms(err)/m._norms(m._B))))
    assert maximum <= 1.e-5, maximum
    return dict(**errors, original=maximum, seconds=perf_counter()-tic)


def forecast(ref, x_path, receipt, waves, gamma, sigma, upper):
    """Re-solve for every distinct endpoint, including all unseen wave probes."""
    times = np.array([e['seconds'] for e in receipt['points']])
    assert np.isfinite(times).all() and np.all(np.diff(times) >= 0)
    assert x_path.shape == (len(times), 1728)
    assert np.isfinite(x_path).all() and x_path.min() >= 0 and x_path.max() <= upper
    # Budget dictionaries carry labels as keys. Search in real wall seconds.
    limits=np.asarray(list(BUDGETS.values()),dtype=float)
    idx=np.searchsorted(times,limits,side='right')-1
    assert np.array_equal(idx, np.array([np.count_nonzero(times<=t)-1 for t in limits]))
    unique = np.unique(idx[idx>=0])
    outputs, diagnostics = [], []
    for index in unique:
        cpu_start = process_time()
        s,h1,h2,d,seconds,mvp = estimate(x_path[index],ref,gamma)
        cpu = process_time()-cpu_start
        pred = np.stack([coded(S, gamma[i]) for i,S in enumerate(s)])
        val = float(np.linalg.norm(take_upper(pred-waves))/(sigma*np.sqrt(NC)))
        diagnostics.append(dict(index=int(index), original=float(d), seconds=float(seconds),
                                cpu_seconds=cpu, mvp=int(mvp), train_sigma=val,
                                sigma_gap=val-receipt['points'][index]['train_sigma']))
        outputs.append((s,h1,h2))
    return dict(indices=idx, unique=unique, s_fit=np.stack([o[0] for o in outputs]),
                h1=np.stack([o[1] for o in outputs]), h2=np.stack([o[2] for o in outputs])), diagnostics


def cache_file(case):
    return OUT/'prefix'/(case+'.npz')


def store_prefix(case, obj, shared, device, initial):
    """Save the fields only on the same machine, outside the result archive."""
    x, stages, first = shared
    p = cache_file(case)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(stages=stages, point=first, device=device, initial=initial,
                attempts=obj.attempts, count=obj.count)
    tmp = p.with_suffix('.part.npz')
    np.savez(tmp, x=x, meta=json.dumps(meta, default=_serial, allow_nan=False),
             **{k:np.stack([z[k] for z in obj.cache]) for k in ('fields','impedance','residuals')})
    os.replace(tmp,p)


def retrieve_prefix(case, obj, device, initial):
    """Restore an already charged original VIE cache without refitting."""
    with np.load(cache_file(case), allow_pickle=False) as d:
        x, z = d['x'], json.loads(str(d['meta']))
        assert device == z['device'] and initial == z['initial']
        arrays = {k:d[k] for k in ('fields','impedance','residuals')}
    obj.cache = [dict(fixture=f, x=x.copy(), **{k:v[i] for k,v in arrays.items()})
                 for i,f in enumerate(obj.model)]
    obj.band = 4
    r = obj.fun(x)
    obj.jac(x)
    assert np.isclose(.5*(r @ r), z['point']['objective'], rtol=1.e-11, atol=1.e-13)
    obj.count, obj.attempts = z['count'],z['attempts']
    return x,z['stages'],z['point']


def snapshot(output, selected):
    if output is not None:
        tmp = output.with_suffix('.part')
        with ZipFile(tmp, 'w', compression=ZIP_STORED) as z:
            for p in selected:
                z.write(p, p.relative_to(ROOT))
        os.replace(tmp, output)


def execute(args):
    if RECEIPT.exists():
        raise RuntimeError('已有完整签封，禁止覆盖')
    if 'callback' not in inspect.signature(least_squares).parameters:
        raise RuntimeError('请先安装 scipy >= 1.16（least_squares callback）')
    manifest = package()
    jobs = [q for q in manifest['cases'] if not args.cases or q['case'] in args.cases]
    assert jobs and (not args.cases or len(jobs)==len(args.cases))
    jobs = [(q,args.initial) for q in jobs] + [
        (q,initial) for initial in (.5,1.5) for q in jobs
        if args.with_basin and q['target'] in ('shell_e06','shell_e09')]
    assert not args.with_basin or args.initial==.025
    assert len(set(args.methods)) == len(args.methods)
    if not args.check_only:
        assert args.methods[0] == 'dbim'
    info = environment(args.device, not args.eager)
    print('设备', json.dumps(info, ensure_ascii=False), flush=True)
    start = perf_counter()
    model = fixtures(args.device, graph=not args.eager)
    stats = check(model, args.device, jobs[0][0]['case'])
    print('原目标、互易切线、独立 CPU 复核',stats, flush=True)
    if args.check_only:
        return
    ref = fixtures(args.device, held=True, graph=not args.eager)
    bootstrap = perf_counter()-start
    make_penalty = None
    if len(args.methods)>1 and not args.prefix_only:
        make_penalty = importlib.import_module(args.module).make_penalty
    completed = []
    archive = OUT/(args.tag+'.zip') if args.tag else None
    for q,initial in jobs:
        input_id, upper = q['case'], q['upper']
        case = input_id + ('' if initial==.025 else f'_init{int(100*initial):03}')
        planned = applicable(args.methods,initial)
        methods = planned
        if args.from_prefix:
            assert len(methods)>1
            baseline = prediction(case,'dbim')
            with np.load(baseline,allow_pickle=False) as z:
                root = json.loads(str(z['meta']))
                assert root['input']==q and root['initial']==initial and root['device']==info
            completed.append(baseline)
            methods = methods[1:]
        names = [prediction(case,m) for m in methods]
        if any(p.exists() for p in names):
            if not all(p.exists() for p in names):
                raise RuntimeError(f'检测到不完整配对，请保留失败记录后在新目录复算 {case}')
            for p in names:
                with np.load(p,allow_pickle=False) as z:
                    meta = json.loads(str(z['meta']))
                    assert meta['input']==q and meta['initial']==initial
            print('跳过完整配对',case,flush=True)
            completed += names
            continue
        start = perf_counter()
        waves, gamma, sigma = inputs(input_id)
        obj = Objective(model,waves,gamma[:4],sigma,args.device)
        if args.from_prefix:
            shared = retrieve_prefix(case,obj,info,initial)
        else:
            shared = continue_common(obj,upper,initial)
            if args.save_prefix or len(args.methods)==1:
                store_prefix(case,obj,shared,info,initial)
        print(case,'四频入池', round(shared[2]['seconds'],3),'s',flush=True)
        if args.prefix_only:
            print('四频前缀测速', case, json.dumps(shared[1:],default=_serial), flush=True)
            continue
        # Rotate main arm order over cases. The two initialization variants
        # retain the two-arm order and never acquire an active-set endpoint.
        shift=manifest['cases'].index(q)%len(methods)
        methods=methods[shift:]+methods[:shift]
        for method in methods:
            began = now()
            receipt, x_path = run_arm(obj,shared,method,upper,make_penalty)
            result, forecasts = forecast(ref,x_path,receipt,waves,gamma,sigma,upper)
            meta = dict(input=q, method=method, methods=planned, order=methods, device=info,
                        restored_prefix=bool(args.from_prefix),
                        bootstrap_s=bootstrap, checks=stats, initial=initial, run_id=case,
                        budgets=list(BUDGETS), started_utc=began, finished_utc=now(),
                        forecasts=forecasts, **receipt)
            p = prediction(case,method)
            write_npz(p, x_path=x_path, meta=json.dumps(meta, ensure_ascii=False, default=_serial,
                      allow_nan=False), **result)
            completed.append(p)
            print(case,method,'估计',round(meta['seconds'],3),'s','已接受',len(meta['points']),
                  '终止',meta['stop'],'四频重放差',
                  max(abs(f['sigma_gap']) for f in forecasts),flush=True)
        snapshot(archive,completed)
        print('完整配对',case,round(perf_counter()-start,3),'s',flush=True)
    if args.prefix_only:
        return
    snapshot(archive,completed)
    print('完成',len(completed),'份预测包',archive,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device',choices=('cpu','cuda','mps'),default='cuda')
    p.add_argument('--eager',action='store_true',help='关闭 CUDA Graph')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--prefix-only',action='store_true',help='只测共同延拓墙钟，不能作为反演结果')
    p.add_argument('--cases',nargs='+')
    p.add_argument('--methods',nargs='+',default=['dbim','root','actroot'])
    p.add_argument('--with-basin',action='store_true',help='追加两个 shell 的两档额外初值')
    p.add_argument('--save-prefix',action='store_true',help='缓存同机前缀，单跑 dbim 时自动启用')
    p.add_argument('--from-prefix',action='store_true',help='从已有同机 dbim 前缀继续')
    p.add_argument('--initial',type=float,choices=(.025,.5,1.5),default=.025)
    p.add_argument('--module',default='transfer')
    p.add_argument('--tag',default='prediction_bundle')
    execute(p.parse_args())
