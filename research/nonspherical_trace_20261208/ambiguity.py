"""Nonlinear finite-thickness two-point resolution witness on public design anchors."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, logit, ndtr
from threadpoolctl import threadpool_limits

from chart_front import layout, predict, surfaces_at
from design import GROUPS, OUT, SIGMA, design_anchors, real_rows
from nonspherical_inverse import ModelFit, physical_bounds, rms


VIEWS = ('base','lo','repeat','hi','ob1','ob2')


def rates(delta):
    distance=float(np.linalg.norm(real_rows(delta)))
    return dict(rms_sigma=rms(delta,SIGMA), white_distance=distance,
                two_point_error=float(ndtr(-distance/2)))


def generate(path):
    cfg, anchors=design_anchors()
    lay=layout(cfg)
    low,high=physical_bounds(cfg)
    free=np.delete(np.arange(lay.size),lay.wall0)
    spec=[]
    for i,a in enumerate(anchors):
        # The finite alternatives and their reference use the same physical box.
        a=np.where(a<low,.90*low,np.where(a>high,.90*high,a))
        exact={v:predict(a,*GROUPS[v],cfg,jac=False)[0] for v in VIEWS}
        packets=[(*GROUPS[v],exact[v]) for v in ('base','lo','repeat')]
        result=ModelFit(packets,cfg,SIGMA,reuse=True)
        derivative=result.jac(a)
        response={}
        for step in (.02,.05,.10,.15,-.10):
            begin=perf_counter()
            fraction=.32+.63*expit(a[lay.wall0])
            new_eta=1-(1-fraction)*(1+step)
            fixed=logit((new_eta-.32)/.63)

            def put(x):
                return np.insert(x,lay.wall0,fixed)

            drift=np.linalg.lstsq(derivative[:,free],-derivative[:,lay.wall0]*(fixed-a[lay.wall0]),rcond=1.e-11)[0]
            centre=np.clip(a[free]+drift,low[free]+1.e-9,high[free]-1.e-9)
            opt=least_squares(lambda x:result.fun(put(x)),centre,jac=lambda x:result.jac(put(x))[:,free],
                              bounds=(low[free],high[free]),x_scale='jac',max_nfev=18,
                              ftol=1.e-6,xtol=1.e-6,gtol=2.e-5)
            y=put(opt.x)
            audit=replace(cfg,trace_degree=7)
            differences={name:predict(y,*GROUPS[name],audit,jac=False)[0] -
                              predict(a,*GROUPS[name],audit,jac=False)[0] for name in VIEWS}
            same=('base','lo','repeat')
            pools={'old':same,'high':('base','lo','hi'),'oblique':('base','lo','ob2')}
            orig=surfaces_at(a,cfg)[0]
            alt=surfaces_at(y,cfg)[0]
            # Radial gap is explicitly reported. The wall response theorem uses normal thickness.
            a_gap=np.mean(orig[0].r-orig[1].r)
            b_gap=np.mean(alt[0].r-alt[1].r)
            value=dict(nominal_gap_fraction=step,mean_radial_gap_a=float(a_gap),mean_radial_gap_b=float(b_gap),
                       starts=a.tolist(),alternate=y.tolist(),per_group={name:rates(z) for name,z in differences.items()},
                       pools={key:rates(np.concatenate([differences[name] for name in names])) for key,names in pools.items()},
                       selected_status=opt.message,seconds=perf_counter()-begin)
            response[str(step)]=value
            print('PUBLIC',i,'delta',step,{k:round(p['white_distance'],3) for k,p in value['pools'].items()},flush=True)
        spec.append(response)
    path.write_text(json.dumps(dict(anchors=spec,scope='open, bounded finite-thickness two-point pairs; profile old data only'),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT/'ambiguity.json')
    args=p.parse_args()
    with threadpool_limits(limits=1):
        generate(args.out)
