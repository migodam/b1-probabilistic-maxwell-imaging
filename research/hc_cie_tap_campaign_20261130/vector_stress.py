"""Run source-batched three-component Maxwell forward stress on the SRAP operator."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
import torch


def run(args):
    os.environ["SRAP_DEVICE"] = args.device
    sys.path.insert(0,str(args.reference.resolve()))
    from physics import K, WIDTH, Model, npy, t
    from generate import frac
    dev=torch.device(args.device)
    args.output.mkdir(parents=True,exist_ok=True)
    expected=list((int(side),look,int(case)) for side in args.grids.split(",")
                  for look in args.layouts.split(",") for case in args.objects.split(","))
    rows=[]
    for side,layout,case in expected:
        name=f"{side}_{layout}_{case:02d}"
        receipt=args.output/(name+".json")
        if receipt.exists():
            rows.append(json.loads(receipt.read_text()))
            continue
        if dev.type=="cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        clock,cpu=perf_counter(),process_time()
        model=Model(side,layout)
        setup=perf_counter()-clock
        material=frac(model,case)
        m=t(material).real
        counts=Counter()
        delta={}
        try:
            pred,err=model.physical(m)
            delta=dict(qualified=True,relative_state_residual=float(err),
                       port_norm=float(torch.linalg.vector_norm(pred).item()))
            array_kwargs=dict(material=material.reshape((side,)*3),prediction=npy(pred))
        except (ArithmeticError,RuntimeError) as exc:
            delta=dict(qualified=False,error=str(exc))
            array_kwargs=dict(material=material.reshape((side,)*3))
        if dev.type=="cuda":
            torch.cuda.synchronize()
        counts.update(model.count)
        setup_cost=float(setup)
        array_path=args.output/(name+".npz")
        np.savez_compressed(array_path,**array_kwargs)
        out=dict(side=side,array=layout,object_id=case,electrical_size=K*WIDTH/(2*np.pi),
                 components=3,sources=16,receivers=32,device=args.device,
                 setup_wall_s=setup_cost,wall_s=perf_counter()-clock,CPU_s=process_time()-cpu,
                 FFT_3D=9+6*(counts["G_rhs"]+counts["Gadj_rhs"]),
                 gpu_peak_bytes=torch.cuda.max_memory_allocated() if dev.type=="cuda" else None,
                 cost=dict(counts),**delta)
        tmp=receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
        tmp.replace(receipt)
        rows.append(out)
        print(f"{name} {out['wall_s']:.2f}s qualified={out['qualified']}",flush=True)
        del model, m
        gc.collect()
        if dev.type=="cuda":
            torch.cuda.empty_cache()
    (args.output/"vector_stress.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--grids",default="24,32,48")
    p.add_argument("--layouts",default="plane_grid,hemi")
    p.add_argument("--objects",default="0")
    run(p.parse_args())
