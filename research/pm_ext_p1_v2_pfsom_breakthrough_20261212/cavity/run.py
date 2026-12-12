"""Online fit and seal. Never imports the scorer or reference arrays."""
from common import *
from time import process_time
from concurrent.futures import ProcessPoolExecutor
import argparse, platform
from inverse import native
from physical import fit, native_root
LOOPS={'L5':('dbim','exact','root','trf-root','root-med','root-unit'),'L4':('dbim','exact','root','trf-root','root-air','root-avg','root-med','root-perm','root-diag'),'L3':('dbim','exact','edge','avg','air','root'),'L2':('dbim','exact','split','flip','isotropic','matched'),'L1':('dbim','exact','profile','polar')}

def solve(study,case,method,folder):
    cap=450 if folder=="L5" else MAX_N
    m=study.model
    A,gamma,y,sigma,_=ctl.observation(study,case)
    start,c0=perf_counter(),process_time()
    if method=='dbim':
        res=native(m,A,gamma,y,sigma=sigma,**ctl.options(material_evals=cap))
        extra={}
    elif method=='trf-root':
        res,extra=native_root(m,A,gamma,y,sigma,start,cap)
        ids=[i for i,r in enumerate(res['trace']) if 'x' in r]
        extra.update(trace_indices=np.array(ids),x_trace=np.asarray([res['trace'][i]['x'] for i in ids]))
    else: res,extra=fit(m,A,gamma,y,sigma,method,start,cap)
    wall,cpu=perf_counter()-start,process_time()-c0
    if 'x_trace' not in extra:
        ids=[i for i,r in enumerate(res['trace']) if 'x' in r]
        extra.update(trace_indices=np.array(ids),x_trace=np.asarray([res['trace'][i]['x'] for i in ids]))
    pack=ctl.record_result(res,A,gamma,y,sigma,m,study.setup_seconds,material_evals=cap)
    rec=json.loads(pack['receipt'].item())
    rec.update(method=method,geometry=case.geometry,object=str(study.arrays['objects'][case.index]),
               observation_id=f"{study.arrays['objects'][case.index]}/{case.geometry}/{COND}",
               acquisition_s=study.contract['conditions'][COND]['time_s'],wall_s=wall,cpu_s=cpu,
               wall_limit=LIMIT,data_history=[r['data_sse'] for r in res['trace']])
    assert rec['in_budget'] and rec['nfev']<=cap
    pack.update(receipt=np.array(json.dumps(rec,allow_nan=False)),**extra)
    save(endpoint(case.geometry,case.index,method,folder+'/fits'),**pack)
    print(case.geometry,case.index,method,round(wall,3),rec['nfev'],rec['stop'],round(rec['data_sse'],2),flush=True)

def geo(arg):
    geometry,folder=arg
    methods=LOOPS[folder]
    with threadpool_limits(limits=1):
        study=study_for(geometry)
        for idx in range(6):
            case=ctl.Case(geometry,COND,idx)
            k=(idx+GEOS.index(geometry))%len(methods)
            for method in methods[k:]+methods[:k]:
                if not endpoint(geometry,idx,method,folder+'/fits').exists():
                    solve(study,case,method,folder)
        return dict(geometry=geometry,setup_s=study.setup_seconds,threads=threadpool_info())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--loop',choices=LOOPS,required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    a=p.parse_args(); folder=a.loop
    assert not (CACHE/folder/'seal.json').exists()
    t=perf_counter()
    jobs=[(g,folder) for g in GEOS]
    if a.workers==1: setup=list(map(geo,jobs))
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool: setup=list(pool.map(geo,jobs))
    rows=[]
    for g in GEOS:
        for i in range(6):
            for method in LOOPS[folder]:
                path=endpoint(g,i,method,folder+'/fits')
                with np.load(path,allow_pickle=False) as z:
                    r=json.loads(z['receipt'].item()); x=z['x'].ravel()
                    assert x.size==216 and x.min()>=0 and x.max()<=4
                    assert r['in_budget'] and r['method']==method and r['geometry']==g
                    assert r['object']==f'pmpc09_3d_{i+1:02}'
                    assert np.isfinite(z['prediction']).all() and z['prediction'].shape==(20,4,4)
                    rows.append(dict(path=path.name,**r))
    info=dict(rows=rows,run_wall_s=perf_counter()-t,fixture=setup,workers=a.workers,
              numpy=np.__version__,scipy=scipy.__version__,python=sys.version,os=platform.platform(),
              machine=platform.machine(),loop=folder,methods=LOOPS[folder])
    (CACHE/folder/'seal.json').write_text(json.dumps(info,allow_nan=False,indent=1)+'\n')
    print('Sealed',len(rows),info['run_wall_s'],flush=True)
if __name__=='__main__': main()
