"""Post-hoc work accounting. Never creates candidates or forecasts."""
from engine import HERE,OUT,IDS,ARMS,read_json,save_csv,np,json,threadpool_limits

def matched_work():
    assert read_json(OUT/'seal.json')['prediction_seal']
    assert read_json(HERE/'verification.json')['endpoints']==18
    out=[]
    for obj in IDS:
        trace={}
        for arm in ARMS:
            with np.load(OUT/f'{obj}_{arm}.npz') as f:
                trace[arm]=json.loads(str(f['trace_json']))[0]
        accepted={a:[(k+1,r) for k,r in enumerate(t) if r['accepted']] for a,t in trace.items()}
        steps=min(len(v) for v in accepted.values())-1
        evaluations=min(len(v) for v in trace.values())
        last=min(v[-1][1]['seconds'] for v in accepted.values())
        for arm in ARMS:
            for name,lim,pair in [('common_accepted',steps,accepted[arm][steps]),
                 ('common_evaluations',evaluations,[r for r in accepted[arm] if r[0]<=evaluations][-1]),
                 ('common_clock_s',last,next((r for r in reversed(accepted[arm]) if r[1]['seconds']<=last),None)),
                 ('final',210.,accepted[arm][-1])]:
                if pair is None:
                    out.append(dict(object_id=obj,arm=arm,cutoff=name,limit=lim,accepted=None,at_eval=0))
                    continue
                k,r=pair
                out.append(dict(object_id=obj,arm=arm,cutoff=name,limit=lim,
                    accepted=r['iteration'],at_eval=k,selected_s=r['seconds'],fit_sse=r['sse'],
                    fraction_of_initial_sse=r['sse']/trace[arm][0]['sse']))
    save_csv(HERE/'work.csv',out)

if __name__=='__main__':
    with threadpool_limits(limits=1):matched_work()
