"""Fit one residual gain on independent shapes and test the full physical cascade."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from cascade_unet import (CascadeResidualNet,POLISH_STEPS,material_proposal,
                          neural_context,neural_physics,physical_features)
from cpu_reference import score_material
from synthetic_forward import _atomic_json,_atomic_npz,geometry_digest,load_generated,make_material


def read_manifest(folder,role):
    manifest=json.loads((folder/"manifest.json").read_text())
    if manifest["role"]!=role or len(manifest["ids"])!=8 or manifest["generation_failures"]:
        raise ValueError(f"Incomplete independent {role} roster")
    return manifest


def verify_geometry(audit,manifests):
    groups=json.loads(audit.read_text())["shape"]["groups"]
    existing={str(n):set() for n in (32,96)}
    for group in groups.values():
        for record in group.values():
            digests=record.get("support_blake2b",{})
            for side in existing:
                if side in digests:
                    existing[side].add(digests[side])
    result={}
    for manifest in manifests:
        role=manifest["role"]
        for key,record in manifest["materials"].items():
            i=record["provenance"]["index"]
            digests={}
            for side,seen in existing.items():
                n=int(side)
                _,support,meta=make_material(role,i,n)
                value=geometry_digest(support.reshape(n,n))
                if value in seen:
                    raise ValueError(f"Duplicate observed-shape support at {key} on {side}²")
                seen.add(value)
                digests[side]=value
            result[key]={"seed":meta["seed"],"support_blake2b":digests}
    return result


def first_stage(case,model,freeze):
    context,routing=neural_context(case,"avl_cie_net",freeze["physics_backbone"],
                                   "cpu",torch.complex64,freeze["gamma"])
    first=neural_physics(context,"avl_cie_net",routing)
    short=first["material"]
    features=physical_features(context,short)
    proposal=material_proposal(model.first,features,context)
    return context,first,proposal


def cascade(context,initial,model,freeze):
    mid=context.run("soft_cie",initial=initial,steps=POLISH_STEPS,polish=True)
    features=physical_features(context,mid["material"],direct_adjoint=freeze["dense_second_features"])
    raw=material_proposal(model.second,features,context)
    result=context.run("soft_cie",initial=raw,steps=POLISH_STEPS,polish=True)
    return mid["material"],raw,result


def data_truth(folder,key):
    with np.load(folder/"truth"/(key+".npz"),allow_pickle=False) as data:
        return data["material"]


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    development=read_manifest(args.development,"gain_development")
    holdout=read_manifest(args.confirmation,"gain_confirmation")
    geometry=verify_geometry(args.audit,(development,holdout))
    freeze=json.loads((args.weights/"WEIGHTS_FROZEN.json").read_text())
    model=CascadeResidualNet().cpu().eval()
    model.load_state_dict(torch.load(args.weights/"avl_cie_net.pt",map_location="cpu",weights_only=True))
    numerator=denominator=0.
    fit_records=[]
    for key in development["ids"]:
        case=load_generated(args.development,key)
        wall,cpu=perf_counter(),process_time()
        context,first,proposal=first_stage(case,model,freeze)
        baseline=first["material"].double().numpy()
        direction=proposal.double().numpy()-baseline
        truth=data_truth(args.development,key)
        normalizer=float(np.vdot(truth,truth).real)
        alignment=float(np.vdot(direction,truth-baseline).real/normalizer)
        energy=float(np.vdot(direction,direction).real/normalizer)
        numerator+=alignment
        denominator+=energy
        fit_records.append(dict(key=key,weighted_alignment=alignment,weighted_energy=energy,
                                first_stage_wall_s=perf_counter()-wall,CPU_s=process_time()-cpu,
                                counts=dict(context.counts)))
    unconstrained=numerator/denominator if denominator else 0.
    gain=float(np.clip(unconstrained,0.,1.))
    args.out.mkdir(parents=True,exist_ok=True)
    _atomic_json(args.out/"GAIN_FROZEN.json",dict(gain=gain,unconstrained_gain=unconstrained,
                 fit_records=fit_records,geometry=geometry,
                 fit_role=development["role"],no_weight_updates=True))
    for key in holdout["ids"]:
        clock,cpu=perf_counter(),process_time()
        case=load_generated(args.confirmation,key)
        context,first,proposal=first_stage(case,model,freeze)
        short=first["material"]
        arrays={"short":short.numpy()}
        paid={"short":dict(phi=first["phi"],wall_s=perf_counter()-clock,CPU_s=process_time()-cpu,
                           updates=first["updates"],counts=dict(context.counts))}
        def record(arm,fun):
            counts=Counter(context.counts)
            wall,cpu=perf_counter(),process_time()
            outcome=fun()
            final=outcome[-1] if isinstance(outcome,tuple) else outcome
            arrays[arm]=final["material"].numpy()
            if isinstance(outcome,tuple):
                arrays[arm+"_middle"]=outcome[0].numpy()
                arrays[arm+"_raw"]=outcome[1].numpy()
            paid[arm]=dict(phi=final["phi"],wall_s=perf_counter()-wall,CPU_s=process_time()-cpu,
                           updates=final["updates"] if not isinstance(outcome,tuple) else 2*POLISH_STEPS[0],
                           counts=dict(Counter(context.counts)-counts))
        record("native",lambda:cascade(context,proposal,model,freeze))
        scaled=(1-gain)*short+gain*proposal
        record("gain",lambda:cascade(context,scaled,model,freeze))
        record("physics_84",lambda:context.run("soft_cie",initial=short,
                                               steps=(2*POLISH_STEPS[0],),polish=True))
        _atomic_npz(args.out/"sealed"/(key+".npz"),**arrays)
        _atomic_json(args.out/"sealed"/(key+".json"),paid)
        print(f"SEALED {key}, frozen gain {gain:.6g}",flush=True)
    rows=[]
    for key in holdout["ids"]:
        truth=data_truth(args.confirmation,key)
        with np.load(args.out/"sealed"/(key+".npz"),allow_pickle=False) as data:
            rows.extend(dict(key=key,arm=arm,**score_material(data[arm],truth,0.)) for arm in data.files)
    _atomic_json(args.out/"scores.json",dict(gain=gain,rows=rows))
    return 0


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("development","confirmation","weights","audit","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    raise SystemExit(run(parser.parse_args()))
