"""Event-driven synthetic timing with real measured decision calls, no wall-clock sleeps."""
from common import *
from control import decide

def gateway(work,pub,name,snr):
    private=read(work/'instrument'/(name+'.npz'))
    cursor=0
    def acquire(ids,dwell):
        nonlocal cursor
        assert len(ids)==len(dwell)==BATCH
        gamma=hardware_loads(pub['codes'][ids],ron=2,loss=1,tolerance=private['tol'])
        clean=load(private['S'],ACTIVE4,gamma)[0]
        data=clean+thermal(snr,dwell)[:,None,None]*private['thermal_unit'][cursor:cursor+BATCH]
        cursor+=BATCH
        return data
    return acquire

def static_order(pub,snr,k,arm,oracle_ids):
    if arm=='random':return np.arange(k)
    if arm=='oracle':
        assert oracle_ids is not None
        return oracle_ids[:k]
    if arm=='fi':return pub[f'fi_{snr}_{k}']
    return pub[f'empty_{snr}_{k}']

def single(acquire,pub,snr,k,arm,oracle_ids=None):
    dynamic=arm not in ('random','empty','fi','oracle')
    pipelined=arm=='async'
    ids=static_order(pub,snr,k,arm,oracle_ids).copy()
    dwell=np.full(k,t0(k))
    data=np.empty((k,4,4),complex)
    batches=[];times=[];means=[];variances=[];weights=[]
    cursor=1.032
    due=0.
    ok=True
    def request(n,scheduled):
        nonlocal ok
        t=perf_counter()
        c=process_time()
        nxt,packet,mean,var,weight,log=decide(pub,ids[:n].copy(),ids[n:scheduled].copy(),data[:n].copy(),
                                            dwell[:scheduled].copy(),snr,k,arm)
        ids[scheduled:scheduled+BATCH]=nxt
        assert len(packet)==8*BATCH
        cpu=process_time()-c
        wall=perf_counter()-t
        current=float(.012*(scheduled-n)+4*dwell[n:scheduled].sum())
        exposed=max(0.,wall-current)
        capacity=16*t0(k)
        if exposed>=capacity:ok=False
        dwell[scheduled:scheduled+BATCH]=max(1e-9,t0(k)-exposed/16)
        log.update(observed=n,scheduled=scheduled,pending=scheduled-n,decision_s=wall,cpu_s=cpu,
                   start_s=cursor,ready_s=cursor+wall,available_s=current,overlap_s=min(wall,current),
                   exposed_s=exposed,hidden=bool(pipelined and exposed==0),under15ms=wall<.015,
                   under10ms=wall<.010,under27_7ms=wall<.0277,late=bool(exposed>=capacity),
                   next_codes=' '.join(map(str,nxt)),packet_hex=packet.hex(),next_dwell_s=dwell[scheduled])
        times.append(log);means.append(mean);variances.append(var);weights.append(weight)
        return exposed
    # In the async case the policy runs *before* the scheduled measurement is fetched.
    # Only its charged overlap, never its future observations, is available to the policy.
    for n in range(0,k,BATCH):
        cursor+=due
        due=0.
        if n>=BATCH and dynamic:
            if pipelined:
                if n+BATCH<k:due=request(n,n+BATCH)
            else:
                cursor+=request(n,n)
        ind=slice(n,n+BATCH)
        assert len(np.unique(ids[:n+BATCH]))==n+BATCH
        start=cursor
        data[ind]=acquire(ids[ind],dwell[ind])
        cursor+=.048+4*dwell[ind].sum()
        batches.append([n,start,cursor])
    exposed=sum(r['exposed_s'] for r in times)
    assert abs(cursor-(1.032+.012*k+4*dwell.sum()+exposed))<1e-10
    assert not ok or abs(cursor-k/2)<1e-9
    row=dict(k=k,snr=snr,budget_s=k/2,arm=arm,decision_s=sum(r['decision_s'] for r in times),
             decision_cpu_s=sum(r['cpu_s'] for r in times),exposed_s=exposed,
             overlap_s=sum(r['overlap_s'] for r in times),integration_s=4*dwell.sum(),
             min_dwell_s=dwell.min(),max_dwell_s=dwell.max(),charged_s=cursor,acquisition_ok=ok,
             n_decisions=len(times),n_hidden=sum(r['hidden'] for r in times),n_late=sum(r['late'] for r in times))
    return dict(code_ids=ids,codes=pub['codes'][ids],train=data,dwell=dwell,sigma=predict_sigma(snr,dwell),
                thermal=thermal(snr,dwell),observed=np.array(batches),receipt=json.dumps(row),
                decisions=json.dumps(times),means=np.array(means),variance=np.array(variances),weight=np.array(weights))

def scan(work,oracle=False):
    t=perf_counter()
    pub=read(work/'public.npz')
    directory=work/'scans'
    directory.mkdir(exist_ok=True)
    if oracle:verify(work,False)
    planned=list(jobs(oracle))
    np.random.default_rng(712122999).shuffle(planned)
    alltimes=[]
    for spec in planned:
        name,snr,k,arm=spec
        out=directory/(key(*spec)+'.npz')
        if out.exists():
            alltimes.extend(json.loads(str(read(out)['decisions'])))
            continue
        acquire=gateway(work,pub,name,snr)
        oracle_ids=None
        if oracle:
            power=read(work/'diagnostics'/(name+'.npz'))['direction_FI']
            oracle_ids=np.argsort(-power,kind='stable')
        result=single(acquire,pub,snr,k,arm,oracle_ids)
        alltimes.extend(json.loads(str(result['decisions'])))
        write_npz(out,**result)
    elapsed=perf_counter()-t
    secs=np.array([r['decision_s'] for r in alltimes])
    report=dict(n_scans=len(planned),n_decisions=len(alltimes),elapsed_s=elapsed,time=now(),
                control_sha=hashfile(HERE/'control.py'),scan_sha=hashfile(Path(__file__)),
                n_late=sum(r['late'] for r in alltimes),n_hidden=sum(r['hidden'] for r in alltimes))
    if len(secs):
        report.update(decision_quantiles_ms=np.quantile(secs*1000,[0,.5,.95,.99,1]).tolist(),
                      over15ms=int((secs>=.015).sum()))
    receipt=work/('oracle_scan.json' if oracle else 'scan.json')
    if not receipt.exists():write_json(receipt,report)
    progress(report)
if __name__=='__main__':scan(WORK if len(sys.argv)==1 else Path(sys.argv[1]),'--oracle' in sys.argv)
