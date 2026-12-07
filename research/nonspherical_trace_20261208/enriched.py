"""Second, pre-scoring continuation triggered by legal fit above the noise."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from chart_front import ChartConfig, embed, layout, rechart
from design import OUT
from nonspherical_inverse import fit, legal_block, physical_bounds


ARMS=('high_full','oblique_full')


def shape_bounds(cfg):
    low,high=physical_bounds(cfg)
    high[layout(cfg).outer]*=1.8
    low[layout(cfg).outer]*=1.8
    if cfg.shell and cfg.wall=='ratio':
        high[layout(cfg).inner]*=1.35
        low[layout(cfg).inner]*=1.35
    return low,high


def extend(row,blocks,sigma,degree,wall):
    old=ChartConfig(**row['cfg'])
    x=np.asarray(row['x'])
    cfg=replace(old,outer_degree=5,thickness_degree=degree if old.shell else 0,wall=wall if old.shell else 'ratio')
    if old.shell and wall=='logratio':
        warm,geometry=rechart(x,old,cfg)
    else:
        warm,geometry=embed(x,old,cfg),None
    x,coarse=fit(blocks,cfg,warm,sigma,max_nfev=35,reuse=True,interval=shape_bounds(cfg))
    cfg=replace(cfg,trace_degree=7)
    x,fine=fit(blocks,cfg,x,sigma,max_nfev=10,reuse=True,interval=shape_bounds(cfg))
    traces={key:coarse[key]+fine[key] for key in ('trace_factorizations','trace_rhs','trace_tangent_rhs')}
    old_bic=row['final']['objective']+len(row['x'])*np.log(2*fine['fit_complex'])
    new_bic=fine['objective']+len(x)*np.log(2*fine['fit_complex'])
    if new_bic<old_bic:
        receipt=dict(blocks=row['blocks'],x=x.tolist(),cfg=asdict(cfg),coarse=coarse,final=fine,
                     arm_seconds=coarse['wall_seconds']+fine['wall_seconds']+row['arm_seconds'],
                     trace_fits={k:v+row['trace_fits'][k] for k,v in traces.items()},fit_sigma=fine['fit_sigma'])
    else:
        receipt={**row,'arm_seconds':row['arm_seconds']+coarse['wall_seconds']+fine['wall_seconds'],
                 'trace_fits':{k:v+row['trace_fits'][k] for k,v in traces.items()}}
    receipt.update(continuation=dict(parent_rms=row['fit_sigma'],parent_bic=float(old_bic),
                                      expanded_bic=float(new_bic),attempted_fit_sigma=fine['fit_sigma'],
                                      accepted=bool(new_bic<old_bic),rechart=geometry,final=fine,coarse=coarse))
    return receipt


def run(job):
    file,legal,out,degree,wall=job
    dest=out/file.name
    if dest.exists():
        return
    prior=json.loads(file.read_text())
    ident=prior['summary']['id']
    trigger=max(prior['arms'][arm]['fit_sigma'] for arm in ARMS)>1.10
    with (np.load(legal/(ident+'.npz'),allow_pickle=False) as data,threadpool_limits(limits=1)):
        for arm in ARMS:
            row=prior['arms'][arm]
            checkpoint=out/'work'/(ident+'_'+arm+'.json')
            if checkpoint.exists():
                result=json.loads(checkpoint.read_text())
            elif trigger:
                blocks=[legal_block(data,name) for name in row['blocks']]
                result=extend(row,blocks,float(data['sigma']),degree,wall)
                r=result['continuation']
                print(ident,arm,round(row['fit_sigma'],3),'→',round(r['attempted_fit_sigma'],3),
                      'BIC',round(r['expanded_bic']-r['parent_bic'],1),'accepted',r['accepted'],flush=True)
            else:
                result={**row,'continuation':dict(accepted=False,triggered=False)}
            temporary=checkpoint.with_suffix('.partial')
            temporary.write_text(json.dumps(result,allow_nan=False)+'\n')
            temporary.replace(checkpoint)
            prior['arms'][arm.replace('_full','_enriched')]=result
    key=dest.with_suffix('.partial')
    key.write_text(json.dumps(prior,indent=2,allow_nan=False)+'\n')
    key.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fits',type=Path,default=OUT/'fits')
    p.add_argument('--legal',type=Path,default=OUT/'legal')
    p.add_argument('--out',type=Path,default=OUT/'enriched')
    p.add_argument('--wall-degree',type=int,default=3)
    p.add_argument('--wall-model',choices=['ratio','logratio'],default='ratio')
    p.add_argument('--id',nargs='+',required=True)
    p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'work').mkdir(exist_ok=True)
    args=[(a.fits/(ident+'.json'),a.legal,a.out,a.wall_degree,a.wall_model) for ident in a.id]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(run,args))
