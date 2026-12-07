"""Paired wall-clock and numerical check for cached trace assembly."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from chart_front import ChartConfig,K,Transmission,embed,layout,polar_modes,port_map,surfaces_at
from chart_fast import BatchedTransmission
from chart_validation import public_x
from vector_data import POSITIONS,SIGMA


HERE=Path(__file__).resolve().parent


def run(out,trials):
    tide=[]
    for grid_degree, outer_degree, shell in ((5,4,False),(5,4,True),(7,6,True)):
        base=ChartConfig(outer_degree=4,shell=shell,thickness_degree=2 if shell else 0)
        high=replace(base,trace_degree=grid_degree,outer_degree=outer_degree,
                     thickness_degree=(3 if outer_degree==6 else 2) if shell else 0)
        x=embed(public_x(base),base,high)
        from trace_maxwell import trace_grid
        grid=trace_grid(high.trace_degree,high.rule)
        surf,eps,geo=surfaces_at(x,high,jac=True)
        sources,pol=polar_modes(POSITIONS)
        directions=np.eye(len(x))
        de=[directions[4]+1j*directions[5]]
        if shell:
            c=layout(high).cavity.start
            de.append(directions[c]+1j*directions[c+1])
        de=np.asarray(de)

        def attempt(solver):
            t=perf_counter()
            model=solver(surf,eps,grid,K*1.13,x[:3],sources,pol,-sources,pol)
            assembly=perf_counter()-t
            jac=model.jacobian(geo,de,directions[:3])
            tangent=perf_counter()-t-assembly
            w,d=port_map(model.response,jac)
            return w,d,[assembly,tangent],model.residual()

        stats=[]
        for trial in range(trials):
            family=(("old",Transmission),("new",BatchedTransmission))
            values={name:attempt(solver) for name,solver in (family if trial%2==0 else family[::-1])}
            a,b,c,d=values["old"]
            a2,b2,c2,d2=values["new"]
            stats.append(dict(trial=trial,old_seconds=c,new_seconds=c2,state_residual=[d,d2],
                              raw_rms_difference_sigma=float(np.sqrt(np.mean(abs(a-a2)**2))/SIGMA),
                              relative_jacobian_difference=float(np.linalg.norm(b-b2)/np.linalg.norm(b))))
        result=dict(shell=shell,shape_degree=outer_degree,trace_degree=grid_degree,parameter_count=len(x),
                    receipts=stats,paired_total_speedup=median(sum(r["old_seconds"])/sum(r["new_seconds"]) for r in stats),
                    median_seconds={key:[median(r[key][i] for r in stats) for i in (0,1)]
                                    for key in ("old_seconds","new_seconds")})
        tide.append(result)
        out.write_text(json.dumps(tide,indent=2)+"\n")
        print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE.parents[1]/".artifacts/nonspherical_trace_20261208/chart_timing.json")
    parser.add_argument("--trials",type=int,default=3)
    args=parser.parse_args()
    run(args.out,args.trials)
