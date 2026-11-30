"""Gated training for equally sized BP, post-CIE and physics-alternating networks."""
from __future__ import annotations

import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(name,"1")

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset

from cascade_unet import (CONTRAST_SCALE,CascadeResidualNet,PHYSICS_STEPS,POLISH_STEPS,
                          bp_features,material_proposal,neural_context,neural_physics,physical_features)
from repair_dr import UNIFIED_ARMS
from synthetic_forward import _atomic_json,_atomic_npz,geometry_digest,load_generated


LEARNED = ("bp_unet","soft_postunet","avl_cie_net")


def material_loss(image,truth,mask):
    difference = image-truth
    base = difference.abs().mean()+difference.square().mean()
    support_count = mask.sum(dim=(1,2,3)).clamp_min(1.)
    interior = ((difference.abs()+difference.square())*mask).sum(dim=(1,2,3))/support_count
    multi = sum(F.l1_loss(F.avg_pool2d(image,k),F.avg_pool2d(truth,k)) for k in (2,4))
    edge = F.l1_loss(difference.diff(dim=-2),torch.zeros_like(difference.diff(dim=-2)))
    edge += F.l1_loss(difference.diff(dim=-1),torch.zeros_like(difference.diff(dim=-1)))
    return base+.8*interior.mean()+.35*multi+.35*edge


def manifest(directory,role):
    raw = json.loads((directory/"manifest.json").read_text())
    if raw["role"] != role or raw["generation_failures"]:
        raise ValueError(f"{directory} is not a complete independent {role} source")
    return raw


def verify_materialized_group(directory,meta,audit,role):
    expected=audit["shape"]["groups"][role]
    if set(meta["materials"]) != set(expected) or len(meta["ids"]) != len(expected):
        raise ValueError(f"Materialized {role} IDs differ from the audited seed roster")
    for key in meta["ids"]:
        object_id=key.split("__",1)[0]
        declared=expected[object_id]
        if meta["materials"][object_id]["provenance"]["seed"] != declared["source"]["seed"]:
            raise ValueError(f"Materialized {role} seed changed: {object_id}")
        with np.load(directory/"truth"/(key+".npz"),allow_pickle=False) as data:
            digest=geometry_digest(data["support"].reshape(32,32))
        if digest != declared["support_blake2b"]["32"]:
            raise ValueError(f"Materialized {role} support changed: {object_id}")


def build_cache(directory, ids, out, arm, gamma, backbone, model=None, *, dense_second=False):
    mode="first" if model is None else ("second_dense" if dense_second else "second")
    counts, wall0, cpu0 = Counter(), perf_counter(), process_time()
    sample_wall_total=sample_cpu_total=0.
    for index,key in enumerate(ids):
        path = out / f"{arm}_{mode}" / (key+".npz")
        paid=path.with_suffix(".json")
        if path.is_file():
            stored=json.loads(paid.read_text())
            counts.update(stored["counts"])
            sample_wall_total+=stored["wall_s"]
            sample_cpu_total+=stored["cpu_s"]
            continue
        sample_wall,sample_cpu=perf_counter(),process_time()
        case = load_generated(directory,key)
        context,routing=neural_context(case,arm,backbone,"cuda",torch.complex64,gamma)
        with torch.no_grad():
            if model is None:
                base=neural_physics(context,arm,routing)
                fn=bp_features if arm=="bp_unet" else physical_features
                features=fn(context,base["material"])
            else:
                first=out/f"{arm}_first"/(key+".npz")
                with np.load(first,allow_pickle=False) as archive:
                    raw=torch.as_tensor(archive["features"],device=context.device).unsqueeze(0)
                material=material_proposal(model.first,raw,context)
                revised=context.run("soft_cie",initial=material,steps=POLISH_STEPS,polish=True)
                features=physical_features(context,revised["material"],direct_adjoint=dense_second)
            data = features[0].float().cpu().numpy()
        with np.load(directory/"truth"/(key+".npz"),allow_pickle=False) as archive:
            truth = archive["material"].reshape(1,*case.shape).astype(np.float32)/CONTRAST_SCALE
            support = archive["support"].reshape(1,*case.shape).astype(np.float32)
        counts.update(context.counts)
        actual_wall=perf_counter()-sample_wall
        actual_cpu=process_time()-sample_cpu
        _atomic_json(paid,dict(counts=dict(context.counts),wall_s=actual_wall,cpu_s=actual_cpu))
        sample_wall_total+=actual_wall
        sample_cpu_total+=actual_cpu
        _atomic_npz(path,features=data,truth=truth,support=support)
        if (index+1)%100==0 or index+1==len(ids):
            print(f"FEATURE {directory.name}/{arm}/{mode} {index+1}/{len(ids)}",flush=True)
    return {"stage":mode,"arm":arm,"counts":dict(counts),
            "wall_s":perf_counter()-wall0,"cpu_s":process_time()-cpu0,
            "paid_sample_wall_s":sample_wall_total,"paid_sample_cpu_s":sample_cpu_total}


def _prepare_features(directory,ids,out,arm,gamma,backbone,checkpoint,dense_second=False):
    torch.set_num_threads(1)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    model=None
    if checkpoint is not None:
        model=CascadeResidualNet().cuda().eval()
        model.load_state_dict(torch.load(checkpoint,map_location="cuda",weights_only=True))
    result=build_cache(directory,ids,out,arm,gamma,backbone,model,dense_second=dense_second)
    result["worker_peak_bytes"]=torch.cuda.max_memory_allocated()
    return result


def prepare_features(inputs,arm,gamma,backbone,checkpoint,workers,*,dense_second=False):
    started=perf_counter()
    if workers==1:
        records=[dict(role=role,**_prepare_features(directory,ids,out,arm,gamma,backbone,checkpoint,dense_second))
                 for role,directory,ids,out in inputs]
    else:
        futures=[]
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            for role,directory,ids,out in inputs:
                for shard in range(workers):
                    if part:=ids[shard::workers]:
                        future=pool.submit(_prepare_features,directory,part,out,arm,gamma,backbone,
                                           checkpoint,dense_second)
                        futures.append((role,shard,future))
            records=[dict(role=role,shard=shard,**future.result()) for role,shard,future in futures]
    return records,{"arm":arm,"phase":"second" if checkpoint else "first",
                    "workers":workers,"elapsed_s":perf_counter()-started}


def make_loader(directory, ids, batch, generator, shuffle):
    arrays = []
    for key in ids:
        with np.load(directory/(key+".npz"),allow_pickle=False) as d:
            arrays.append(tuple(d[s] for s in ("features","truth","support")))
    tensors = [torch.tensor(np.asarray(items)) for items in zip(*arrays)]
    return DataLoader(TensorDataset(*tensors),batch_size=batch,shuffle=shuffle,
                      pin_memory=True,generator=generator)


def train_stage(model, train, val, train_ids, val_ids, batch, epochs, seed, stage):
    generator = torch.Generator().manual_seed(seed)
    loader = make_loader(train, train_ids, batch, generator, True)
    validation = make_loader(val, val_ids, batch, generator, False)
    if stage == "first":
        predictor, params = lambda x:(x[:,0:1]+model.first(x)).clamp(0,1),model.first.parameters()
    elif stage == "second":
        predictor, params = lambda x:(x[:,0:1]+model.second(x)).clamp(0,1),model.second.parameters()
    else:
        predictor, params = model.nonalternating,model.parameters()
    params=list(params)
    optimizer = torch.optim.AdamW(params,lr=2e-4,weight_decay=1e-4)
    history, snapshot, best = [],{},float("inf")
    for epoch in range(epochs):
        model.train()
        train_total = 0.
        for xx,tt,ss in loader:
            x,y,mask = [z.to("cuda",non_blocking=True) for z in (xx,tt,ss)]
            loss = material_loss(predictor(x),y,mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            optimizer.step()
            train_total += float(loss)*len(x)
        model.eval()
        eval_total = 0.
        with torch.no_grad():
            for xx,tt,ss in validation:
                x,y,mask = [z.to("cuda",non_blocking=True) for z in (xx,tt,ss)]
                eval_total += float(material_loss(predictor(x),y,mask))*len(x)
        value = eval_total/len(val_ids)
        history.append({"epoch":epoch+1,"train":train_total/len(train_ids),"validation":value})
        if value < best:
            best = value
            snapshot = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f"{stage} epoch={epoch+1} val={value:.6g}",flush=True)
    model.load_state_dict(snapshot)
    return history


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate",type=Path,required=True)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--validation",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--feature-workers",type=int,default=1)
    parser.add_argument("--dense-second-features",action="store_true")
    parser.add_argument("--gamma",type=float,default=10.)
    args=parser.parse_args()
    if min(args.epochs,args.batch,args.feature_workers)<1:
        parser.error("Training epochs, batch size and feature workers must be positive")
    gate=json.loads(args.gate.read_text(encoding="utf-8"))
    backbone=gate.get("method")
    if not gate.get("authorizes_network_training") or backbone not in UNIFIED_ARMS:
        raise SystemExit("The pure-physics Stage 1 gate has not passed")
    audit=json.loads(args.audit.read_text(encoding="utf-8"))
    seed_tuples=audit.get("shape",{}).get("seed_tuples",{})
    if (audit.get("cross_grid_representation_digest_intersections") != 0 or
            audit.get("source_digest_intersections") != 0 or not seed_tuples or
            seed_tuples["total"] != seed_tuples["unique"]):
        raise SystemExit("Training and validation geometry/source partitions did not qualify")
    train,val=(manifest(args.train,"train"),manifest(args.validation,"validation"))
    if not 1200<=len(train["materials"])<=2000 or not val["materials"]:
        raise ValueError("The declared independent train/validation sizes are incomplete")
    if set(train["materials"]) & set(val["materials"]):
        raise ValueError("Train/validation materials are not independent")
    verify_materialized_group(args.train,train,audit,"train")
    verify_materialized_group(args.validation,val,audit,"validation")
    torch.manual_seed(20261130)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    wall0,cpu0=perf_counter(),process_time()
    records, histories = [], {}
    feature_batches=[]
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/"WEIGHTS_FROZEN.json").exists():
        raise FileExistsError("Frozen weights cannot be overwritten")
    setup=dict(physics_backbone=backbone,gamma=args.gamma,base_updates=sum(PHYSICS_STEPS),
               corrector_updates=POLISH_STEPS[0],per_block_epochs=args.epochs,batch=args.batch,
               train_ids=train["ids"],validation_ids=val["ids"])
    setup_path=args.output/"TRAINING_CONTRACT.json"
    if setup_path.exists() and json.loads(setup_path.read_text())!=setup:
        raise ValueError("The existing feature cache belongs to a different training contract")
    _atomic_json(setup_path,setup)
    for arm in LEARNED:
        net=CascadeResidualNet().cuda()
        if arm == "avl_cie_net":
            stages=("first","second")
        else:
            stages=("post",)
        for phase in stages:
            exact_second=args.dense_second_features and phase=="second"
            record_mode="first" if phase!="second" else ("second_dense" if exact_second else "second")
            cache=args.output/"features"
            phase_dir=args.output/"phases"/arm
            phase_dir.mkdir(parents=True,exist_ok=True)
            inputs=tuple((role,directory,meta["ids"],cache/role) for role,directory,meta in
                         (("train",args.train,train),("validation",args.validation,val)))
            checkpoint=phase_dir/"first.pt" if phase=="second" else None
            phase_records,batch=prepare_features(inputs,arm,args.gamma,backbone,checkpoint,
                args.feature_workers,dense_second=exact_second)
            feature_batches.append(batch)
            records.extend(phase_records)
            train_cache,val_cache=(cache/role/f"{arm}_{record_mode}" for role in ("train","validation"))
            phase_weights=phase_dir/(phase+".pt")
            phase_receipt=phase_dir/(phase+".json")
            if phase_weights.is_file() and phase_receipt.is_file():
                net.load_state_dict(torch.load(phase_weights,map_location="cuda",weights_only=True))
                paid=json.loads(phase_receipt.read_text())
                if phase=="second" and paid.get("dense_second_features",False)!=exact_second:
                    raise ValueError("The second-block checkpoint uses a different feature solve")
            else:
                training_wall,training_cpu=perf_counter(),process_time()
                epochs=args.epochs*(2 if phase=="post" else 1)
                history=train_stage(net,train_cache,val_cache,train["ids"],val["ids"],
                                    args.batch,epochs,20261130,phase)
                torch.cuda.synchronize()
                paid=dict(history=history,wall_s=perf_counter()-training_wall,
                          cpu_s=process_time()-training_cpu,
                          dense_second_features=exact_second,
                          gpu_peak_bytes=torch.cuda.max_memory_allocated())
                temp=phase_weights.with_suffix(".tmp")
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},temp)
                temp.replace(phase_weights)
                _atomic_json(phase_receipt,paid)
            histories[f"{arm}/{phase}"]=paid
        tmp=args.output/(arm+".tmp.pt")
        torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},tmp)
        tmp.replace(args.output/(arm+".pt"))
    torch.cuda.synchronize()
    _atomic_json(args.output/"WEIGHTS_FROZEN.json",{
        "learned_arms":list(LEARNED),"gamma":args.gamma,"train_materials":len(train["materials"]),
        "physics_backbone":backbone,"warm_updates":sum(PHYSICS_STEPS),
        "dense_second_features":args.dense_second_features,
        "lossless_updates_per_corrector":POLISH_STEPS[0],
        "validation_materials":len(val["materials"]),"selected_only_with_independent_validation":True,
        "parameters_per_learned_arm":sum(p.numel() for p in net.parameters()),
        "geometry_replay_matches_audit":{"train":len(train["materials"]),"validation":len(val["materials"])},
        "network_optimizer_wall_s":sum(r["wall_s"] for r in histories.values()),
        "network_optimizer_cpu_s":sum(r["cpu_s"] for r in histories.values()),
        "feature_sample_wall_s":sum(r["paid_sample_wall_s"] for r in records),
        "feature_cache_batches":feature_batches,
        "features_and_training_wall_s":perf_counter()-wall0,"features_and_training_cpu_s":process_time()-cpu0,
        "gpu_peak_bytes":max(torch.cuda.max_memory_allocated(),
                             *(r["gpu_peak_bytes"] for r in histories.values())),
        "physics_feature_ledger":records,
        "history":histories})
    return 0


if __name__=="__main__":
    raise SystemExit(main())
