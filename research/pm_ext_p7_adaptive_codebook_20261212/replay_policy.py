"""Causal, label-free rerun using only the purchased prefix, audit every decision.
Timings here are offline; use legal/ files for the actual charged times.
"""
import accelerate
from settings import EV,RUN,POOL,stem,manifest,np,write_json
from oed import Controller,empty_state,prior,gram,greedy
from io_utils import relative,save
from time import perf_counter,process_time
import sys

def rerun():
    tic,pc=perf_counter(),process_time()
    records=[]
    g=gram(empty_state())
    seen={}
    for m in manifest():
        if m[2] not in ('cl','roi'): continue
        key=stem(*m)
        with np.load(RUN/'legal'/(key+'.npz')) as l:
            sn=float(l['sigma'])
            if sn not in seen:seen[sn]=greedy(g,sn,[],8)[0]
            initial=seen[sn]
            np.testing.assert_array_equal(POOL[initial],l['codes'][:8])
            c=Controller(initial,sn,'D' if m[2]=='cl' else 'roi')
            for h,k in enumerate(range(8,m[3],4)):
                # Allocate prefix-only storage to exclude even array views of the next samples.
                result,s=c.decide(l['y'][:,:k].copy())
                np.testing.assert_array_equal(l['codes'][k:k+4],result)
                res=dict(key=key,prefix=k,posterior_rel=relative(s['post_after'],l['post_after'][h]),
                    gain_rel=relative(np.asarray(s['gains']),l['gains'][h]),
                    material_max_abs=np.max(abs(s['x_history']-l['x_history'][h])),
                    residual=s['residual'],decision_s=s['round_s'],equal_codes=True)
                records.append(res)
        print(key,'replayed',len(records),flush=True)
    assert len(records)==168
    save(EV/'causal_replay.csv',records)
    write_json(EV/'causal_check.json',dict(n=len(records),equal_codes=sum(r['equal_codes'] for r in records),
        wall_s=perf_counter()-tic,cpu_s=process_time()-pc,
        **{'max_'+k:max(r[k] for r in records) for k in ('posterior_rel','material_max_abs','gain_rel','residual')}))
if __name__=='__main__':rerun()
