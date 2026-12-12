"""Extended paired 425 MHz diagnostic. Same starting point as primary short run."""
from solve_rf import INPUT,PRED,HERE,conditions,write,predict
from geometry import gn,initialize
import numpy as np
from time import perf_counter,process_time
from score_rf import rel

def run():
    rows=[]
    for path in sorted(INPUT.glob('array_n64_f0.425_dut??.npz')):
        ident,y,w,info=next(conditions(path))
        assert ident['noise_multiplier']==1 and ident['graph']=='ring'
        modes=['eu','sp'][::(-1 if ident['dut']%2 else 1)]
        preds={}
        for mode in modes:
            t=perf_counter();c=process_time()
            seed,_,_=initialize(y,w[:-1])
            M,diag,tr=gn(y,w[:-1],seed,mode,6,100)
            u,h=predict(M,w,y,info)
            row=dict(**ident,method=mode+'_sdp',seconds=perf_counter()-t,cpu_s=process_time()-c,**diag)
            preds.update({mode+'_M':M,mode+'_u':u,mode+'_h':h,mode+'_trace':tr})
            rows.append(row)
        np.savez_compressed(PRED/('long_'+path.name),**preds)
        print(path.name,len(rows),flush=True)
    write(rows,PRED/'long_runs.csv')
    evaluate()


def evaluate():
    import csv
    with (PRED/'long_runs.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==30
    for r in rows:
        with np.load(INPUT/(r['observation_id']+'_truth.npz')) as gt, \
             np.load(PRED/('long_'+r['observation_id']+'.npz')) as p:
            prefix=r['method'][:2]
            r.update(held_pct=rel(p[prefix+'_h'],gt['held']),parameter_pct=rel(p[prefix+'_u'],gt['u']))
    write(rows,HERE/'long_results.csv')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--score-only', action='store_true')
    if parser.parse_args().score_only:
        evaluate()
    else:
        run()
