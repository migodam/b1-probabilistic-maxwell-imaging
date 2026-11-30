"""Compare equally sized exposed receive subsets using only archived training data."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace

from run_d1 import ROOT,STAGE,load_case,write
import numpy as np
from scipy import linalg

from repair_dr import source_groups
from unified import dose

KEYS=("fresnel_2001_dielTM_dec8f_2GHz__continuous",
      "fresnel_2005_FoamTwinDielTM_8GHz__continuous")


def mask_subsets(case):
    observed=[np.flatnonzero(case.mask[:,k]) for k in range(case.ns)]
    rx=case.receiver_ids
    period=int(rx.max()+1)
    kept=min(40,min(map(len,observed))//3)
    # Minimize the global wrapping arc over existing allowed receivers. The
    # tie-breaker is receiver index. The measurement values do not enter.
    proposals=[]
    for origin in range(period):
        offsets=(rx-origin)%period
        groups=[idx[np.argsort(offsets[idx],kind="stable")[:kept]] for idx in observed]
        span=max(offsets[idx].max() for idx in groups)
        proposals.append((span,origin,groups))
    _,_,contiguous=min(proposals,key=lambda item:item[:2])
    spread=[]
    for idx in observed:
        sorted_rows=idx[np.argsort(rx[idx],kind="stable")]
        spread.append(sorted_rows[((np.arange(kept)+.5)*len(idx)/kept).astype(int)])
    alternatives={}
    for name,groups in (("concentrated",contiguous),("dispersed",spread)):
        mask=np.zeros_like(case.mask)
        for k,rows in enumerate(groups):
            mask[rows,k]=True
        if np.any(mask & ~case.mask) or mask.sum()!=kept*case.ns:
            raise RuntimeError("the subset changed receive legality or readout count")
        indices=np.sort(np.unique(rx[np.concatenate(groups)]))
        arcs=np.diff(np.r_[indices,indices[0]+period])
        span=360*(1-float(arcs.max())/period)
        alternatives[name]=(mask,span,[[int(i) for i in rx[rows]] for rows in groups])
    return kept,alternatives


def receiver_tail(case):
    power=0.
    samples=0
    for rows,cols in source_groups(case):
        s=case.S[rows]
        eig,vectors=linalg.eigh(s @ s.conj().T,check_finite=False)
        small=eig <= np.sqrt(np.finfo(float).eps)*eig[-1]
        z=vectors[:,small].conj().T @ case.Y[np.ix_(rows,cols)]
        power+=float(np.vdot(z,z).real)
        samples+=z.size
    return (float(np.sqrt(power/samples)),samples) if power>0. and samples else (None,samples)


def compare(key):
    case=load_case(key,bundle=STAGE/"supplement_online")
    original_count=int(case.mask.sum())
    lifted,mask_sets=mask_subsets(case)
    tail_sigma,tail_samples=receiver_tail(case)
    full_floor=.01*np.sqrt(case.y2/original_count)
    baseline=np.hypot(float(case.delta or 0.)/np.sqrt(original_count),full_floor)
    samples={}
    lower_work_floor=[]
    for name,(mask,span,rx_lists) in mask_sets.items():
        m=int(mask.sum())
        y=np.where(mask,case.Y,0.)
        d=None if case.delta is None else float(case.delta)*np.sqrt(m/original_count)
        sub=replace(case,mask=mask,Y=y,delta=d)
        samples[name]=(sub,span,rx_lists)
        lower_work_floor.append(.01*np.sqrt(sub.y2/m))
    noise_estimate=max(tail_sigma if tail_sigma is not None else baseline,max(lower_work_floor))
    answer={}
    for name,(sub,span,rx_lists) in samples.items():
        native,features=dose(sub,Counter())
        systems={}
        for multiplier in (1,2,4):
            sigma=noise_estimate*multiplier
            delta=np.sqrt(max(0.,sigma**2*sub.mask.sum()-.01**2*sub.y2))
            applied,stats=dose(replace(sub,delta=delta),Counter())
            if abs(stats["sigma_work"]/sigma-1)>1e-12:
                raise RuntimeError("work sigma differed between geometry controls")
            systems[str(multiplier)]=dict(alpha_L=applied,**stats)
        answer[name]=dict(training_channels=int(sub.mask.sum()),receiver_arc_deg=span,
                          receiver_ids_per_source=rx_lists,
                          native_work_reference=dict(alpha_L=native,**features),
                          fixed_work_sigma=systems)
    return dict(observation_id=key, original_channels=original_count, common_sources=case.source_ids.tolist(),
                declared_delta=case.delta,receiver_tail_sigma=tail_sigma,
                receiver_tail_coefficients=tail_samples,
                baseline_work_sigma=baseline,minimum_representable_sigma=max(lower_work_floor),
                common_work_sigma=noise_estimate,common_receivers_per_source=lifted,arms=answer)


if __name__=="__main__":
    results=[compare(key) for key in KEYS]
    write(ROOT/"MASK_GEOMETRY_DIAGNOSTIC.json",results)
    for result in results:
        for label,d in result["arms"].items():
            print(result["observation_id"],label,d["training_channels"],d["receiver_arc_deg"],
                  [(q["sigma_work"],q["visibility"],q["born_field_power_ratio"],q["alpha_L"])
                   for q in d["fixed_work_sigma"].values()])
