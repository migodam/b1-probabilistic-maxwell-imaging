"""Check fourth-order walls and legal recharting on a public nonproportional shell."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from chart_front import ChartConfig,bounds,embed,layout,mode_ids,predict,rechart,surfaces_at,wall_gap_bound
from chart_validation import public_x
from vector_data import POSITIONS,SIGMA
from vector_reference import directions

HERE=Path(__file__).resolve().parent


def run(output):
    old=ChartConfig(outer_degree=4,thickness_degree=2,shell=True)
    ratio=replace(old,thickness_degree=4)
    logarithmic=replace(ratio,wall="logratio")
    original=public_x(old)
    xratio=embed(original,old,ratio)
    a=predict(original,1.13,POSITIONS,old,False)[0]
    b=predict(xratio,1.13,POSITIONS,ratio,False)[0]
    initial=float(np.linalg.norm(a-b))
    xratio[layout(ratio).inner.start+mode_ids(ratio,"inner").index((4,-2))]=.18
    xlog,receipt=rechart(xratio,ratio,logarithmic)
    report=dict(old_zero_extension_absolute_norm=initial,rechart=receipt,fronts=[])
    u=directions(1801)
    for cfg,x in ((ratio,xratio),(logarithmic,xlog)):
        w,j,c=predict(x,1.13,POSITIONS,cfg)
        v=np.random.default_rng(9126).normal(size=len(x))
        v=v/np.linalg.norm(v)
        v[:3]*=.04
        exact=j@v
        errors=[]
        for h in (1e-4,3e-5,1e-5,3e-6,1e-6,3e-7):
            num=(predict(x+h*v,1.13,POSITIONS,cfg,False)[0]-predict(x-h*v,1.13,POSITIONS,cfg,False)[0])/(2*h)
            errors.append(dict(step=h,relative_error=float(np.linalg.norm(num-exact)/np.linalg.norm(exact))))
        shell,_,_=surfaces_at(x,cfg,u)
        physical_gap=float(np.min(shell[0].r-shell[1].r))
        cert=wall_gap_bound(x,cfg)
        assert 0<cert<=physical_gap
        assert min(e["relative_error"] for e in errors)<1e-7, (cfg.wall,errors)
        info=dict(wall=cfg.wall,parameters=len(x),min_sampled_gap=physical_gap,certified_gap=cert,
                  derivatives=errors,state_residual=c["state_residual"])
        if cfg.wall=="ratio":
            wave_ratio=w
        else:
            info["rechart_wave_sigma"]=float(np.sqrt(np.mean(abs(w-wave_ratio)**2))/SIGMA)
            corner=x.copy()
            _,hi=bounds(cfg)
            corner[layout(cfg).inner]=hi[layout(cfg).inner]
            corner[layout(cfg).wall0]=hi[layout(cfg).wall0]
            extreme,_,_=surfaces_at(corner,cfg,u)
            info["upper_corner_gap_bound"]=wall_gap_bound(corner,cfg)
            assert 0<info["upper_corner_gap_bound"]<=min(extreme[0].r-extreme[1].r)
        report["fronts"].append(info)
    output.write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE.parents[1]/".artifacts/nonspherical_trace_20261208/chart_logratio_check.json")
    args=p.parse_args()
    run(args.out)
