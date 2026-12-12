"""Repair only missing readouts after the training job, without scoring labels.

The original search compared numeric times with budget *names*. This tool
uses the actual accepted x arrays, recomputes the missing held predictions,
and leaves all accepted iterates, solver receipts and time charges intact.
Run 'plan' and 'merge' at the collector, 'run' on a legal-only worker.
"""
import csv,os,sys,json,shutil
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from time import perf_counter,process_time
from common import OUT,RESULT,HERE,ROOT,BUDGETS,RECEIPT,np,write_npz,write_json
from contract import NC,coded,take_upper
PLAN=OUT/'clock_jobs.npz'
ANSWER=OUT/'clock_answers.npz'
BACKUP=OUT/'budget_v0'
def indices(m):
    t=np.array([p['seconds'] for p in m['points']])
    assert np.all(np.diff(t)>=0)
    return np.array([int(np.count_nonzero(t<=cap))-1 for cap in (48.,300.,np.inf)])
def plan():
    assert not RECEIPT.exists()
    jobs=[];xx=[]
    sources=sorted(RESULT.glob('*.npz'))
    assert len(sources)==62
    for p in sources:
        with np.load(p,allow_pickle=False) as z:
            m=json.loads(str(z['meta']))
            idx=indices(m)
            assert np.all(idx>=0)
            for i in sorted(set(idx)-set(z['unique'])):
                jobs.append(dict(path=p.name,index=int(i),case=m['input']['case'],
                                 sigma=m['points'][i]['train_sigma']))
                xx.append(z['x_path'][i])
    if not jobs:
        print('All requested indices were already present.')
        return
    write_npz(PLAN,jobs=json.dumps(jobs),xx=np.stack(xx))
    with ZipFile(OUT/'legal.zip') as z,ZipFile(OUT/'clock_input.zip','w',compression=ZIP_DEFLATED) as w:
        for file in z.namelist():w.writestr(file,z.read(file))
        for f in (PLAN,Path(__file__).resolve()):w.write(f,f.relative_to(ROOT))
    print('Missing forecasts',len(jobs),'in',len({j['path'] for j in jobs}),'trajectories')
def run():
    from run import inputs,environment,_serial
    from device import fixtures
    from reconstruct import estimate
    with np.load(PLAN,allow_pickle=False) as z:
        jobs=json.loads(str(z['jobs']));xx=z['xx']
    start=perf_counter()
    info=environment('cuda',True)
    model=fixtures('cuda',held=True,graph=True)
    init=perf_counter()-start
    forecasts=[];outputs=[]
    for j,x in zip(jobs,xx):
        wave,gamma,sigma=inputs(j['case'])
        tic=process_time()
        s,h1,h2,d,seconds,mvp=estimate(x,model,gamma)
        cpu=process_time()-tic
        pred=np.stack([coded(S,gamma[i]) for i,S in enumerate(s)])
        val=float(np.linalg.norm(take_upper(pred-wave))/(sigma*np.sqrt(NC)))
        assert np.isfinite(val) and d<=1e-5
        forecasts.append(dict(index=j['index'],original=float(d),seconds=seconds,cpu_seconds=cpu,
                              mvp=int(mvp),train_sigma=val,sigma_gap=val-j['sigma']))
        outputs.append((s,h1,h2))
        print(len(outputs),j['path'],j['index'],round(seconds,4),d,flush=True)
    a,b,c=map(np.stack,zip(*outputs))
    receipt=dict(device=info,initialization=init,elapsed=perf_counter()-start,
                 forecasts=forecasts,jobs=jobs)
    write_npz(ANSWER,s_fit=a,h1=b,h2=c,meta=json.dumps(receipt,default=_serial))
    print('Clock readout complete',len(jobs),receipt['elapsed'])
def merge():
    assert not RECEIPT.exists()
    with np.load(PLAN,allow_pickle=False) as z:
        jobs=json.loads(str(z['jobs']));xx=z['xx']
    with np.load(ANSWER,allow_pickle=False) as data:
        receipt=json.loads(str(data['meta']))
        assert receipt['jobs']==jobs
        results={k:data[k] for k in ('s_fit','h1','h2')}
    where={(q['path'],q['index']):i for i,q in enumerate(jobs)}
    logs=[]
    BACKUP.mkdir(exist_ok=True,parents=True)
    for p in sorted(RESULT.glob('*.npz')):
        old=BACKUP/p.name
        with np.load(old if old.exists() else p,allow_pickle=False) as z:
            m=json.loads(str(z['meta']))
            idx=indices(m)
            oldidx=z['indices']
            if np.array_equal(idx,oldidx):continue
            assert idx[2]==oldidx[2]
            if not old.exists():shutil.copy2(p,old)
            xs=z['x_path']
            positions={int(item):i for i,item in enumerate(z['unique'])}
            seq=np.unique(idx)
            out={k:[] for k in results};records=[]
            for j in seq:
                if j in positions:
                    i=positions[j]
                    records.append(m['forecasts'][i])
                    for k in out:out[k].append(z[k][i])
                else:
                    i=where[p.name,j]
                    assert np.array_equal(xs[j],xx[i])
                    records.append(receipt['forecasts'][i])
                    for k in out:out[k].append(results[k][i])
                assert records[-1]['index']==j
            for name,old_id,new_id in zip(BUDGETS,oldidx,idx):
                if old_id==new_id:continue
                i=where[p.name,new_id]
                row=receipt['forecasts'][i]
                logs.append(dict(case=m['run_id'],method=m['method'],budget=name,
                      original_index=old_id,selected_index=new_id,
                      original_selected_s=m['points'][old_id]['seconds'],
                      selected_s=m['points'][new_id]['seconds'],prediction_s=row['seconds'],
                      state=row['original'],train_sigma_delta=row['sigma_gap']))
            m.update(forecasts=records,corrected_indices=True)
            write_npz(p,x_path=xs,meta=json.dumps(m,allow_nan=False,ensure_ascii=False),
                      indices=idx,unique=seq,**{k:np.stack(v) for k,v in out.items()})
    write_json(HERE/'evidence'/'clock_receipt.json',receipt)
    with (HERE/'evidence'/'clock_repair.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(logs[0]),lineterminator='\n')
        w.writeheader();w.writerows(logs)
    print('Corrections',len(logs),'short',sum(x['budget']=='short' for x in logs),
          'long',sum(x['budget']=='long' for x in logs),'forecast seconds',
          sum(x['seconds'] for x in receipt['forecasts']))
if __name__=='__main__':{'plan':plan,'run':run,'merge':merge}[sys.argv[1]]()
