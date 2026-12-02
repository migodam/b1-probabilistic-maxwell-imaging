"""Independent directional check of the original full material block with its weak prior."""
from __future__ import annotations


import numpy as np
import torch

from routeb_data import load_production_training
from routeb_diagnostics import write_json
from routeb_online import benchmark_case, _tensor
from routeb_operators import HERE
from engine.shared import Budget, PhysicalContext, host
from gpu_solver import material_update, material_value_grad


def penalty(m, shape, width, smooth, tv, epsilon):
    grid=m.reshape(shape)
    delta=np.concatenate([np.diff(grid,axis=a).ravel()/width for a in (0,1)])
    return (smooth*delta**2+tv*(np.sqrt(delta**2+epsilon**2)-epsilon)).mean()


def run(queue,cid):
    case=load_production_training(queue,cid)
    c=PhysicalContext(benchmark_case(case),device="cpu",dtype=torch.complex128,budget=Budget())
    j,_=c._fresh_basis()
    e=c.B+c.green0.apply(j)
    jo,eo=host(j),host(e)
    rng=np.random.default_rng(20261202)
    center=case.lower+(case.upper-case.lower)*(.08+.025*rng.random(case.n))
    direction=rng.normal(size=case.n)
    direction/=np.linalg.norm(direction)
    mt=_tensor(center,c.device,c.real_dtype)
    reg=c.reg
    weights=host(c.ws)
    observed=np.where(case.mask,case.S@jo-case.Y,0)
    wd=1./(abs(case.Y)**2).sum(0)
    data=.5*(abs(observed)**2*wd).sum()
    rows=[]
    for beta in (6.,2.,.5):
        def value(m):
            r=(jo-m[:,None]*eo)/(1+beta*m[:,None])
            return .5*(abs(r)**2*weights).sum()+data+penalty(
                m,case.shape,1./reg.edge_scale,reg.smooth,reg.tv,reg.epsilon)
        audit,gradient=material_value_grad(j,e,mt,beta,c.ws/beta**2,reg)
        eps=1e-5
        expected=np.dot(host(gradient),direction)
        sampled=(value(center+eps*direction)-value(center-eps*direction))/(2*eps)
        new=host(material_update(j,e,mt,beta,c.ws/beta**2,case.lower,case.upper,reg,c.counts))
        before,after=value(center),value(new)
        rows.append(dict(beta=beta,reference_value_gap=abs(before-float(audit)-data)/max(1.,abs(before)),
                         FD_error=abs(expected-sampled)/max(1.,abs(expected)),before=before,after=after,
                         descent=bool(after<=before+1e-12),legal=bool(new.min()>=case.lower and new.max()<=case.upper)))
    return dict(case=cid,rows=rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    result=[run("austria","austria_eps4_400MHz"),
            run("fresnel","fresnel_2005_FoamTwinDielTM_6GHz__interleaved")]
    values=[x for r in result for x in r["rows"]]
    error=max(x["FD_error"] for x in values)
    passed=error<1e-9 and all(x["descent"] and x["legal"] and x["reference_value_gap"]<1e-12 for x in values)
    write_json(HERE/"verification/full_material_prior_audit.json",dict(max_FD=error,passed=passed,cases=result))
    print(passed,error,flush=True)
    if not passed:
        raise SystemExit(1)
