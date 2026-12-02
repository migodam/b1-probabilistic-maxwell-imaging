"""Audit cumulative increment ranks for nested, rotating and PDE Fourier schedules."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
import json

import numpy as np
from scipy import linalg

from routeb_data import load_production_training
from routeb_online import StageContract, stage_fourier_bank
from routeb_operators import HERE, build_basis, HelmholtzResponse, fourier, Receiver
from routeb_diagnostics import write_json
from physics_avl_cie import receiver_modes, schedule
from types import SimpleNamespace


def run(case_id,root):
    begin=perf_counter()
    case=load_production_training("austria",case_id)
    settings=StageContract()
    counts=Counter()
    archived_contract_case=SimpleNamespace(shape=case.shape,measured=case.measured,case_id="public_acquisition")
    rank_cap=schedule(archived_contract_case)[2]
    jd, groups=receiver_modes(case,rank_cap,counts)
    bank=fourier(case.side,2*max(settings.ranks)+16)
    groups=[Receiver(columns,case.S[case.mask[:,columns[0]]],v,jd[:,columns]) for columns,v in groups]
    outcomes=[]
    for arm in ("explicit_fourier_hard","rolling_fourier_hard","pde_hard",
                "explicit_fourier_soft","rolling_fourier_soft","pde_soft"):
        location=root/case_id/(arm+".json")
        if not location.is_file():
            continue
        data=np.load(location.with_suffix(".npz"),allow_pickle=False)
        receipt=json.loads(location.read_text())
        made=[[] for _ in groups]
        cumulative=[]
        for stage in receipt["stages"]:
            i=stage["stage"]
            prior=max((r for r in receipt["audits"] if r["step"]<stage["first_step"]),
                      key=lambda r:r["step"])
            if i and prior["step"]!=stage["first_step"]-1:
                raise ValueError("Last paid stage candidate differs from the macro reference")
            m=data["candidate_chi"][prior["candidate_index"]]
            p=HelmholtzResponse(case,m,counts) if "pde" in arm and np.any(m!=0.) else None
            app=p.apply if p is not None else None
            active=stage_fourier_bank(bank,settings,arm,i)
            seed=bank[:,:stage["protected"]]
            for g,agg in zip(groups,made):
                basis=build_basis(g,active,stage["rank"],stage["protected"],counts,response=app,seed=seed)
                agg.append(basis.dark)
            ranks=[int(np.count_nonzero((s:=linalg.svdvals(np.column_stack(t),check_finite=False))>s[0]*1e-9))
                   for t in made]
            cumulative.append(dict(stage=i,dark_ranks=ranks,per_stage_rank=stage["rank"]))
        outcomes.append(dict(arm=arm,train_res=receipt["train_res"],
                             wall_s=receipt["end_to_end_wall_s"],cumulative_rank=cumulative))
    return dict(observation=case_id, outcomes=outcomes, paid_wall_s=perf_counter()-begin,counts=counts)


def main():
    src=HERE/"development/rolling_control"
    conditions=("austria_eps4_400MHz","austria_eps3p5_400MHz_limited180")
    results=[run(c,src) for c in conditions]
    write_json(HERE/"verification/cumulative_increment_ranks.json",dict(rows=results))


if __name__=="__main__":
    main()
