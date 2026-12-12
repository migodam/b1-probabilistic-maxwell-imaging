"""Same-machine matched replay; no label or test files are opened here."""
from common import *
import argparse, platform
from concurrent.futures import ProcessPoolExecutor
from time import process_time
from estimators import prepare_stage1,fit_stage2
from inverse import native
from current import current_fit


def run_one(study,case,method):
    m = study.model
    A,gamma,y,sigma,_ = ctl.observation(study,case)
    extra,fields = {},{}
    t0,c0 = perf_counter(),process_time()
    if method=='dbim':
        result = native(m,A,gamma,y,sigma=sigma,**ctl.options())
    elif method=='passive':
        stage = prepare_stage1(m,A,gamma,y,sigma=sigma)
        result = fit_stage2(m,stage,A,gamma,y,sigma=sigma,method='vvna_passive_cov')
        extra.update(fisher=stage['gls_whitener'],gauge_signs=stage['gauge_signs'])
    elif method=='pf-dbim':
        # Charge the PF prefix, including its call overhead. The first native
        # evaluation rechecks the selected material and is charged again.
        first,extra = current_fit(m,A,gamma,y,sigma,'pf',nmax=12)
        warm_time = perf_counter()-t0
        fields.update(warm_nfev=first['nfev'],warm_seconds=warm_time,warm_step=first['step'])
        result = first
        if warm_time<LIMIT:
            opts = ctl.options(material_evals=MAX_N-12)
            opts.update(x0=first['x'],max_seconds=LIMIT-warm_time)
            second = native(m,A,gamma,y,sigma=sigma,**opts)
            for v in second['trace']:
                v['elapsed'] += warm_time
            second['trace'] = first['trace']+second['trace']
            second['nfev'] += first['nfev']
            second['seconds'] += warm_time
            if second['seconds']<=LIMIT:
                result = second
            else:
                good = [w for w in second['trace'][first['nfev']:] if w['elapsed']<=LIMIT and 'x' in w]
                if good:
                    result = second
                else:
                    first.update(seconds=second['seconds'],trace=second['trace'],nfev=second['nfev'],
                                 stop='only PF prefix completed in budget',prefix_fallback=True)
    else:
        result,extra = current_fit(m,A,gamma,y,sigma,method)
    wall,cpu = perf_counter()-t0,process_time()-c0
    pack = ctl.record_result(result,A,gamma,y,sigma,m,study.setup_seconds)
    receipt = json.loads(pack['receipt'].item())
    receipt.update(method=method,geometry=case.geometry,object=str(study.arrays['objects'][case.index]),
                   observation_id=f"{study.arrays['objects'][case.index]}/{case.geometry}/{COND}",
                   acquisition_s=study.contract['conditions'][COND]['time_s'],
                   wall_s=wall,cpu_s=cpu,wall_limit=LIMIT,**fields)
    assert receipt['in_budget'] and receipt['nfev']<=MAX_N
    pack['receipt'] = np.array(json.dumps(receipt,allow_nan=False))
    pack.update(extra)
    save(endpoint(case.geometry,case.index,method),**pack)
    print(case.geometry,case.index,method,round(wall,3),receipt['nfev'],receipt['stop'],
          f"train {receipt['data_sse']:.2f}",flush=True)


def run_geo(geo):
    with threadpool_limits(limits=1):
        study = study_for(geo)
        for idx in range(6):
            case = ctl.Case(geo,COND,idx)
            # Rotate the order by material on a shared one-thread study.
            order = METHODS[idx:]+METHODS[:idx]
            for method in order:
                if endpoint(geo,idx,method).exists():
                    continue
                run_one(study,case,method)
        return {k:v for k,v in dict(geometry=geo,setup_s=study.setup_seconds,threads=threadpool_info()).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    args = parser.parse_args()
    start = perf_counter()
    if args.workers==1:
        receipts = list(map(run_geo,GEOS))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            receipts = list(pool.map(run_geo,GEOS))
    rows = []
    for geo in GEOS:
        for idx in range(6):
            for method in METHODS:
                path = endpoint(geo,idx,method)
                with np.load(path,allow_pickle=False) as z:
                    meta = json.loads(z['receipt'].item())
                    x = z['x'].ravel()
                    assert x.size==216 and np.all(np.isfinite(x)) and x.min()>=0 and x.max()<=4
                    assert meta['in_budget'] and meta['method']==method and meta['geometry']==geo
                    assert meta['object']==f'pmpc09_3d_{idx+1:02}'
                    assert np.isfinite(z['prediction']).all() and z['prediction'].shape==(20,4,4)
                    rows.append(dict(path=path.name,**meta))
    record = dict(rows=rows,run_wall_s=perf_counter()-start,fixture=receipts,workers=args.workers,
                  numpy=np.__version__,scipy=scipy.__version__,python=sys.version,os=platform.platform(),
                  machine=platform.machine())
    (CACHE/'seal.json').write_text(json.dumps(record,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    print('Sealed',len(rows),'endpoints',record['run_wall_s'],flush=True)


if __name__=='__main__':
    main()
