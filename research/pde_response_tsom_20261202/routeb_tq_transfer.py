"""Freeze one public, same-anchor transfer probe for the reviewed T_Q branch."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from time import perf_counter, process_time

import numpy as np
import torch

from routeb_data import _single_early, load_production_training, training_roster
from routeb_diagnostics import physical_packet, write_json
from routeb_online import benchmark_case, _tensor
from routeb_operators import HERE, Disk, ExactResponse, CompatibleResponse, HelmholtzResponse, build_basis, dominant, fourier, relative
from engine.shared import Budget, PhysicalContext, host
from gpu_solver import material_update
from routeb_online import mask_groups
from part1_io import save_npz

CONTRACT = dict(
    seed="complete A_m residual compressed per receiver group",
    training_view="First alphabetical full10 Part1 ID with public >=2.7 lambda and at most 32 squared, "
                  "outside mechanism-exposed 005/011/016/018. If absent use >=2.5 lambda.",
    rank=48, protected=24, common_step=24, audit_steps=[0,8,16,24], beta=2.,
    arms=["fourier","raw_seed","pde9","TQ"],
    selection="Only the public paid lossless data-plus-prior audit; fixed legal common affine early anchor.",
    interpretation="One offline-unopened-in-Route-B-development material, single-frozen-stage transfer; no promotion."
)


def choose():
    d={"va1_hold_005","va1_hold_011","va1_hold_016","va1_hold_018"}
    for floor in (2.7,2.5):
        for cid in sorted(training_roster("part1")):
            if not cid.endswith("__full10") or cid.split("__")[0] in d:
                continue
            case=load_production_training("part1",cid)
            if case.side<=32 and case.kL/(2*np.pi)>=floor-1e-12:
                return case
    raise RuntimeError("Frozen public probe has no eligible training input")


def solve(case, snapshot, start, e0, groups, bank, response, arm):
    began,cpu=perf_counter(),process_time()
    context=PhysicalContext(benchmark_case(case),device="cpu",dtype=torch.complex128,budget=Budget())
    counters=context.counts
    m0=snapshot.material.copy()
    m=_tensor(m0,context.device,torch.float64)
    j=_tensor(start,context.device,context.dtype)
    e=_tensor(e0,context.device,context.dtype)
    residual=m0[:,None]*e0-start
    beta=CONTRACT["beta"]
    matrix=[]
    for group in groups:
        seed,_,_=dominant(residual[:,group.columns],24,np.linalg.norm(residual[:,group.columns]),counters)
        if arm=="fourier":
            action=None
        elif arm=="raw_seed":
            action=lambda x:x
        elif arm=="pde9":
            action=response.apply
        else:
            action=CompatibleResponse(response.apply,group,m0,beta,counters)
        basis=build_basis(group,bank,48,24,counters,response=action,seed=seed)
        matrix.append((_tensor(basis.dark,context.device,context.dtype),
                       _tensor(group.columns,context.device,torch.long),basis.response))
    best=None
    audits=[]
    materials=[]
    starting=perf_counter()
    for i in range(25):
        if i in CONTRACT["audit_steps"]:
            result=context.lossless_audit(m)
            row=dict(step=i,phi=float(result["objective"]),train=float(result["relative_data_residual"]),
                     wall_s=perf_counter()-began)
            audits.append(row)
            materials.append(host(m))
            if best is None or row["phi"]<best["phi"]:
                best=row
        if i==24:
            break
        value=j-m[:,None]*e
        scale=context.ws/(1+beta*m[:,None]).square()
        q=scale*value
        y=context.ports.residual(j)
        gradient=context.ports.adjoint(context.wd*y)+q-context.green0.adjoint(m[:,None]*q)
        direction=torch.empty_like(j)
        for u, columns, _ in matrix:
            direction.index_copy_(1,columns,-u@(u.mH@gradient.index_select(1,columns)))
        dg=context.green0.apply(direction)
        ds=context.ports.apply(direction)
        dz=direction-m[:,None]*dg
        denominator=context.wd*ds.abs().square().sum(0)+(scale*dz.abs().square()).sum(0)
        alpha=-(gradient.conj()*direction).real.sum(0)/denominator.clamp_min(1e-300)
        j=j+alpha*direction
        e=e+alpha*dg
        m=material_update(j,e,m,beta,context.ws/beta**2,case.lower,case.upper,context.reg,counters)
    return dict(arm=arm,best=best,audits=audits,paid_wall=perf_counter()-began,
                paid_CPU=process_time()-cpu,reference_paid_wall=snapshot.paid_wall_s,
                original_setup_wall=starting-began,new_dirs=[u[2] for u in matrix],
                counts=dict(counters)),np.stack(materials)


def main():
    torch.set_num_threads(1)
    case=choose()
    out=HERE/"development/tq_transfer"
    write_json(out/"FROZEN_PROBE.json",CONTRACT|dict(observation=case.id,kL=case.kL,side=case.side))
    snapshot=_single_early(case)
    common_started=perf_counter()
    context=PhysicalContext(benchmark_case(case),device="cpu",dtype=torch.complex128,budget=Budget())
    jd,raw=context._fresh_basis()
    groups=mask_groups(case,jd,raw)
    disk=Disk(case)
    bank=fourier(case.side,80)
    start=physical_packet(disk,case,snapshot.material,host(jd),bank,groups,rank=24)
    e0=case.B+disk.green(start)
    common_anchor_wall=perf_counter()-common_started
    for arm in CONTRACT["arms"]:
        t=perf_counter()
        clock=Counter()
        response=HelmholtzResponse(case,snapshot.material,clock) if arm in ("pde9","TQ") else None
        lu_paid=perf_counter()-t
        result,arr=solve(case,snapshot,start,e0,groups,bank,response,arm)
        result.update(response_LU_paid_wall_s=lu_paid,response_factor_counts=dict(clock),
                      common_anchor_wall_s=common_anchor_wall,
                      complete_paid_wall_s=snapshot.paid_wall_s+common_anchor_wall+lu_paid+result["paid_wall"])
        save_npz(out/(arm+".npz"),candidate_materials=arr,audit_steps=np.asarray(CONTRACT["audit_steps"]))
        write_json(out/(arm+".json"),result)
        print("PAID TQ",case.id,arm,result["best"]["train"],flush=True)
    write_json(out/"PREDICTIONS_SEALED.json",dict(observation=case.id,arms=CONTRACT["arms"]))


def score():
    from routeb_data import load_score_references
    from pcie_score import _material
    from types import SimpleNamespace

    out=HERE/"development/tq_transfer"
    sealed=json.loads((out/"PREDICTIONS_SEALED.json").read_text())
    before=json.loads((out/"FROZEN_PROBE.json").read_text())
    case=load_production_training("part1",sealed["observation"])
    if before["observation"]!=case.id or sealed["arms"]!=CONTRACT["arms"]:
        raise ValueError("The offline calculation needs the exact sealed probe")
    reference=load_score_references(case.id)[0]
    truth=SimpleNamespace(reference_material=reference)
    book=Counter()
    disk=Disk(case,book)
    metrics=[]
    for arm in sealed["arms"]:
        r=json.loads((out/(arm+".json")).read_text())
        with np.load(out/(arm+".npz"),allow_pickle=False) as data:
            slot=np.flatnonzero(data["audit_steps"]==r["best"]["step"])
            if len(slot)!=1:
                raise ValueError("Original paid selected step cannot be reconciled")
            m=data["candidate_materials"][slot[0]]
        exact=ExactResponse(disk,m)
        rhs=m[:,None]*case.B
        j=exact.apply(rhs)
        state=relative(disk.action(j,m)-rhs,rhs)
        p=np.where(case.mask,case.S@j,0.)
        residual=relative(p-case.Y,case.Y)
        gap=abs(residual-r["best"]["train"])
        if state>1e-8 or gap>5e-7:
            raise RuntimeError("Independent physical replay differs")
        metrics.append(dict(arm=arm,selected_step=r["best"]["step"],selected_training=residual,
                            state_residual=state,train_gap=gap,**_material(case,m,truth),
                            paid_wall_s=r["complete_paid_wall_s"]))
    write_json(out/"SCORE.json",dict(observation=case.id,rows=metrics,counts=dict(book)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score",action="store_true")
    args=parser.parse_args()
    score() if args.score else main()
