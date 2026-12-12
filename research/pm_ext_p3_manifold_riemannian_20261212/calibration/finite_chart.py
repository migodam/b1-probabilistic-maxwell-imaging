"""Numerical remediation. No material truth or held-out waves used to trigger reruns."""
from solve_rf import INPUT,PRED,fit,write,conditions
from itertools import groupby
from time import perf_counter, process_time
import numpy as np
import csv


def trigger(r):
    return (r['status']=='ok' and r['method'] in ('svd_gls','native_gls','eu_sdp') and
            (float(r['constraint_defect'])>1.e-8 or float(r['frame_cond'])>1.e8))


def repair(name):
    with (PRED/(name+'_runs.csv')).open() as f: runs=list(csv.DictReader(f))
    records=[]
    for obs,group in groupby(runs,lambda r:r['observation_id']):
        sel=[r for r in group if trigger(r)]
        if not sel: continue
        cases=list(conditions(INPUT/(obs+'.npz')))
        saved={}
        for r in sel:
            _,y,w,info=cases[int(r['idx'])]
            stamp=perf_counter(); cpu=process_time()
            values,diag=fit(r['method'],y,w,info,direct=True)
            elapsed=perf_counter()-stamp
            prefix=f"{r['idx']}_{r['method']}_"
            saved.update({prefix+k:v for k,v in values.items()})
            records.append(dict(observation_id=obs,idx=r['idx'],method=r['method'],
               repeat_s=elapsed,repeat_cpu_s=process_time()-cpu,**diag))
        np.savez_compressed(PRED/('direct_'+obs+'.npz'),**saved)
    if records: write(records,PRED/(name+'_direct.csv'))
    print(name,len(records),'replayed finite charts',flush=True)


if __name__=='__main__':
    import sys
    for name in (sys.argv[1:] or ['array','c2','pmhw09','fault']):
        repair(name)
