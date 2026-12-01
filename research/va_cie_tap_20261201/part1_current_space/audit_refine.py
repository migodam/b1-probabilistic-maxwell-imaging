"""Re-solve the localized FP32 gate discrepancies in independent double precision."""
from __future__ import annotations

from time import perf_counter, process_time

import numpy as np
from scipy import linalg
from part1_io import HERE, read_json, write_json
from campaign_inputs import load_case
from score_part1 import prediction_file


def main():
    begin,cpu=perf_counter(),process_time()
    archive=HERE/"audit/production"
    roster={r["id"]:r for r in read_json(HERE/"ROSTER.json")["observations"]}
    out=[]
    for f in sorted((archive/"objects").glob("*.json")):
        report=read_json(f)
        arms=[s["arm"] for s in report["cases"] if s["residual_gate_differences"]]
        if not arms:
            continue
        key=f.stem
        obs=roster[key]
        case=load_case(key,bundle=HERE/"inputs"/obs["bundle"])
        grid_y,grid_x=np.indices(case.shape).reshape(2,-1)
        lag=case._kernel0
        g=lag[(grid_y[:,None]-grid_y[None,:])%lag.shape[0],
              (grid_x[:,None]-grid_x[None,:])%lag.shape[1]]
        with np.load(f.with_suffix(".npz"),allow_pickle=False) as qa:
            for arm in arms:
                stored=prediction_file(HERE/"production",key,arm)
                live=read_json(stored.with_suffix(".json"))
                admitted=qa[f"{arm}__qualified"]
                border=qa[f"{arm}__strict_qualified"]
                with np.load(stored,allow_pickle=False) as p:
                    material=p["candidate_chi"]
                for i in np.flatnonzero(admitted!=border):
                    m=material[i].astype(float).ravel()
                    A=np.eye(case.n,dtype=complex)-m[:,None]*g
                    rhs=m[:,None]*case.B
                    j=linalg.solve(A,rhs,check_finite=False)
                    denom=np.linalg.norm(rhs,axis=0)
                    source=np.linalg.norm(j-m[:,None]*(g@j)-rhs,axis=0)/np.where(denom>0,denom,1.)
                    data=np.where(case.mask,case.S@j-case.Y,0.)
                    relative=float(np.linalg.norm(data)/np.linalg.norm(case.Y))
                    phi=float(relative**2/2+case.reg.evaluate(m)[0])
                    original=live["audits"][i]
                    strict_before=float(qa[f"{arm}__state_source_relative"][i].max())
                    if source.max()>1e-8:
                        raise RuntimeError(f"Re-solved state failed for {key}/{arm}")
                    out.append(dict(observation=key,arm=arm,step=original["step"],
                        best_original=live["best_step"],online_fp32_state_max=original["max_state_relres"],
                        original_replayed_state_max=strict_before,corrected_fp64_state_max=float(source.max()),
                        original_logged_phi=original["phi"],refined_fp64_phi=phi,
                        absolute_phi_change=abs(original["phi"]-phi),retroactively_available=False))
    result=dict(candidates=len(out),states=out,wall_s=perf_counter()-begin,cpu_s=process_time()-cpu)
    write_json(archive/"REFINED_GATE_CASES.json",result)
    print(f"Refined {len(out)} reported gate discrepancies at fixed candidate material")


if __name__=="__main__":
    main()
