"""Qualify both dose controls in floating point against the same exact prox."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from run_d1 import load_case,write

import numpy as np
import torch

from campaign_inputs import FRESNEL_2001_IDS,FRESNEL_2005_BALANCED_IDS,FRESNEL_2005_IDS
from physics_avl_cie import PhysicalContext
from repair_dr import source_groups
from repair_physics import attenuate_lags
from unified import ARMS,SCALE,SoftProjection,dose


def sensitivity_weight(case):
    channels=case.mask.sum()
    sigma=np.hypot(float(case.delta or 0.), .01*np.sqrt(case.y2))/np.sqrt(channels)
    return np.sqrt(2*np.linalg.norm(case.B)**2/channels)/sigma


def weight_stress(case):
    # Frobenius upper bound on 1 + largest squared weighted singular value.
    w=sensitivity_weight(case)
    return float(1+max(np.linalg.norm(w*SCALE*case.S[r])**2 for r,_ in source_groups(case)))


def qualifier_keys(bundle):
    f01=tuple(k for k in FRESNEL_2001_IDS if "__continuous" in k)
    f05=tuple(k for k in FRESNEL_2005_BALANCED_IDS if "__continuous" in k)
    levels=[]
    for candidates in (f01,FRESNEL_2005_IDS,f05):
        measured=[load_case(k,bundle=bundle) for k in candidates]
        levels.append(max(measured,key=weight_stress).id)
    return ("r13_fresh_0000",*levels)


def ratio(x,y):
    return float(torch.linalg.norm(x)/torch.linalg.norm(y))


def qualify(case,device):
    t=perf_counter()
    ref=PhysicalContext(case,device=device,dtype=torch.complex128)
    work=PhysicalContext(case,device=device,dtype=torch.complex64)
    depth,features=dose(case,ref.counts)
    weight=sensitivity_weight(case)
    data=[]
    for rows,cols in source_groups(case):
        data.append((torch.as_tensor(cols,device=device),
                     torch.as_tensor(weight*SCALE*case.S[rows],device=device),
                     torch.as_tensor(weight*case.Y[np.ix_(rows,cols)],device=device)))
    rng=np.random.default_rng(2026113007)
    def test_array():
        v=rng.normal(size=case.B.shape)+1j*rng.normal(size=case.B.shape)
        return torch.as_tensor(v,device=device)
    x,q=test_array(),test_array()
    tested=[]
    for arm,multiplier in ARMS.items():
        alpha=multiplier*depth/case.roi_L
        g=attenuate_lags(case,alpha)
        p=SoftProjection(ref,g,features["sigma_work"])
        p32=SoftProjection(work,g,features["sigma_work"])
        j,e=p.affine(x,q)
        j32,e32=p32.affine(x.to(torch.complex64),q.to(torch.complex64))
        j32=j32.to(torch.complex128)
        e32=e32.to(torch.complex128)
        first=ratio(j32-j,j)
        second=ratio(e32-e,e)
        def stationarity(state,field):
            residue=state-x+p.propagation_h@(field-q)
            target=x+p.propagation_h@(q-p.incident)
            for cols,s,y in data:
                residue.index_add_(1,cols,s.mH@(s@state.index_select(1,cols)-y))
                target.index_add_(1,cols,s.mH@y)
            return ratio(residue,target)
        stat64=stationarity(j,e)
        stat32=stationarity(j32,e32)
        limits=(max(first,second)<=1e-4 and stat32<1e-5 and stat64<1e-10)
        tested.append(dict(arm=arm,optical_depth=alpha*case.roi_L,result_fp32_vs_fp64=first,
                           field_fp32_vs_fp64=second,gradient_fp32_relative=stat32,gradient_fp64_relative=stat64,
                           qualifies=limits))
        del p,p32
    return dict(id=case.id,device=device,channels=int(case.mask.sum()),
                receiver_blocks=len(data),weighted_receiver_norm_bound=weight_stress(case),
                tests=tested,wall_s=perf_counter()-t)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    keys=qualifier_keys(args.bundle)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    results=[]
    for key in keys:
        row=qualify(load_case(key,bundle=args.bundle),args.device)
        print(row,flush=True)
        results.append(row)
        write(args.out,results)
    return int(any(not t["qualifies"] for x in results for t in x["tests"]))


if __name__=="__main__":
    raise SystemExit(main())
