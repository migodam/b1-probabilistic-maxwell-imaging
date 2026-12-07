"""Paired, post-score diagnostic of the remaining shell error at 32 transmit modes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from chart_front import ChartConfig
from design import OUT
from enriched import shape_bounds
from nonspherical_inverse import fit, legal_block


def run(job):
    ident,source,out=job
    parent=json.loads((source/(ident+'.json')).read_text())
    r=parent['arms']['high_enriched']
    cfg=ChartConfig(**r['cfg'])
    x=np.asarray(r['x'])
    variants={}
    with (np.load(OUT/'legal'/(ident+'.npz'),allow_pickle=False) as d,threadpool_limits(limits=1)):
        for group in ('repeat','ob2'):
            names=r['blocks']+[group]
            data=[legal_block(d,k) for k in names]
            v,receipt=fit(data,cfg,x,float(d['sigma']),max_nfev=16,reuse=True,interval=shape_bounds(cfg))
            wall=receipt['wall_seconds']
            count={key:receipt[key] for key in ('trace_factorizations','trace_rhs','trace_tangent_rhs')}
            variants['extra_'+group]=dict(x=v.tolist(),cfg=asdict(cfg),fit_sigma=receipt['fit_sigma'],
                                         blocks=names,coarse=receipt,final=receipt,
                                         arm_seconds=r['arm_seconds']+wall,
                                         trace_fits={k:v+r['trace_fits'][k] for k,v in count.items()})
            print(ident,group,'fit',round(receipt['fit_sigma'],3),'incremental seconds',round(wall,1),flush=True)
    parent['arms']=variants
    (out/(ident+'.json')).write_text(json.dumps(parent,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fits',type=Path,default=OUT/'enriched4')
    p.add_argument('--out',type=Path,default=OUT/'extra_scan')
    p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    ids=['ns_trace26_n03','ns_trace26_n04','ns_trace26_n05']
    with ProcessPoolExecutor(a.jobs) as pool:
        list(pool.map(run,[(i,a.fits,a.out) for i in ids]))
