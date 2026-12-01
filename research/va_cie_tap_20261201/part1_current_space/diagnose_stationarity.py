"""Differentiate the genuine reduced objective at sealed diagnostic candidates."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import linalg

from part1_io import HERE, read_json, write_json
from campaign_inputs import load_case
from score_part1 import table, verify_seals


def state_and_gradient(case, m, g0):
    A = np.empty(g0.shape, dtype=np.complex128, order="F")
    np.multiply(g0,-m[:,None],out=A)
    A.flat[::len(m)+1] += 1
    factor = linalg.lu_factor(A,overwrite_a=True,check_finite=False)
    rhs = m[:,None]*case.B
    current = linalg.lu_solve(factor,rhs,check_finite=False)
    field = case.B+g0@current
    state = current-m[:,None]*field
    denom = np.linalg.norm(rhs,axis=0)
    state_rel = float(np.max(np.linalg.norm(state,axis=0)/np.where(denom>0,denom,1)))
    data = np.where(case.mask,case.S@current-case.Y,0.)
    score = np.linalg.norm(data)**2/case.y2
    adj_rhs = case.S.conj().T@data/case.y2
    adj = linalg.lu_solve(factor,adj_rhs,trans=2,check_finite=False)
    adj_defect = adj - g0.conj().T@(m[:,None]*adj) - adj_rhs
    adj_denom = np.linalg.norm(adj_rhs,axis=0)
    adj_rel = float(np.max(np.linalg.norm(adj_defect,axis=0)/np.where(adj_denom>0,adj_denom,1.)))
    if not np.isfinite([state_rel,adj_rel]).all() or max(state_rel,adj_rel)>5e-8:
        raise ValueError(f"Diagnostic adjoint does not satisfy the original equations: {state_rel}, {adj_rel}")
    prior, grad_prior, _ = case.reg.evaluate(m)
    gradient = np.real(np.sum(adj.conj()*field,axis=1))+grad_prior
    projected = m-np.clip(m-gradient,case.lower,case.upper)
    return dict(phi=float(.5*score+prior), train_res=float(np.sqrt(score)),
                state_relative_residual=state_rel, adjoint_relative_residual=adj_rel,
                true_gradient_l2=float(np.linalg.norm(gradient)),
                projected_gradient_l2=float(np.linalg.norm(projected)),
                projected_gradient_infinity=float(np.linalg.norm(projected,ord=np.inf)),
                matrix_LU=1, forward_RHS=case.ns, adjoint_RHS=case.ns)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=HERE/"production")
    p.add_argument("--out",type=Path,default=HERE/"results")
    args=p.parse_args()
    start,cpu=perf_counter(),process_time()
    roster=[r for r in read_json(HERE/"ROSTER.json")["observations"] if r["group"]!="development"]
    verify_seals(args.run,roster)
    roster={r["id"]:r for r in roster}
    diagnostics=read_json(args.out/"DIAGNOSTIC_SELECTION.json")["entries"]
    evidence=[]
    for item in diagnostics:
        key=item["id"]
        case=load_case(key,bundle=HERE/"inputs"/roster[key]["bundle"])
        ny,nx=case.shape
        y,x=np.indices((ny,nx)).reshape(2,-1)
        kernel=case._kernel0
        g0=kernel[(y[:,None]-y[None,:])%kernel.shape[0],(x[:,None]-x[None,:])%kernel.shape[1]]
        for method in (item["control"],item["vl"]):
            path=args.run/"predictions"/f"{key}__{method}.npz"
            rec=read_json(path.with_suffix(".json"))
            with np.load(path,allow_pickle=False) as states:
                steps=states["candidate_step"]
                indices={int(step):i for i,step in enumerate(steps)}
                material=states["candidate_chi"]
            times=sorted({300,600,900,rec["best_step"]})
            for step in times:
                values=state_and_gradient(case,material[indices[step]].astype(float).ravel(),g0)
                evidence.append(dict(id=key,method=method,step=step,
                                     selected=step==rec["best_step"],**values))
    table(args.out/"DIAGNOSTIC_STATIONARITY.csv",evidence)
    write_json(args.out/"DIAGNOSTIC_STATIONARITY_RECEIPT.json",
               dict(rows=len(evidence),wall_s=perf_counter()-start,cpu_s=process_time()-cpu,
                    original_system_max=max((max(r["state_relative_residual"],r["adjoint_relative_residual"])
                                              for r in evidence),default=None)))
    print(f"Recomputed {len(evidence)} original-frequency objective gradients",flush=True)


if __name__=="__main__":
    main()
