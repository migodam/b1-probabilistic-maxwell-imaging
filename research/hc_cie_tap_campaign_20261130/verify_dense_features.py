"""Compare lossless adjoint feature solves on sealed second-block training states."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cascade_unet import CONTRAST_SCALE,physical_features
from physics_avl_cie import PhysicalContext
from synthetic_forward import load_generated


def measure(case,material,direct,dtype=torch.complex64):
    context=PhysicalContext(case,device="cuda",dtype=dtype)
    state=torch.as_tensor(material,device="cuda",dtype=context.real_dtype)
    torch.cuda.synchronize()
    started=perf_counter()
    value=physical_features(context,state,direct_adjoint=direct)
    torch.cuda.synchronize()
    return value.detach().cpu().numpy(),perf_counter()-started


def run(train,cache):
    torch.set_num_threads(1)
    torch.cuda.init()
    paths=sorted(cache.glob("*.npz"))
    if len(paths)<12:
        raise ValueError("Twelve already prepared training states are required")
    rows=[]
    for position,index in enumerate(np.linspace(0,len(paths)-1,12,dtype=int)):
        path=paths[index]
        case=load_generated(train,path.stem)
        with np.load(path,allow_pickle=False) as archive:
            material=CONTRAST_SCALE*archive["features"][0].reshape(-1)
        methods=(False,True) if position%2==0 else (True,False)
        results={k:measure(case,material,k) for k in methods}
        truth,_=measure(case,material,True,torch.complex128)
        direction=truth[:,1:2]
        scale=max(float(np.linalg.norm(direction)),1e-12)
        error=lambda output:float(np.linalg.norm(output[:,1:2]-direction)/scale)
        rows.append(dict(case=path.stem,iterative_s=results[False][1],dense_s=results[True][1],
                         iterative_feature_error=error(results[False][0]),
                         dense_feature_error=error(results[True][0])))
    report=dict(rows=rows,median_speedup=float(np.median([r["iterative_s"]/r["dense_s"] for r in rows])),
                max_dense_fp64_error=max(r["dense_feature_error"] for r in rows),
                max_iterative_fp64_error=max(r["iterative_feature_error"] for r in rows))
    if report["max_dense_fp64_error"]>5e-4:
        raise AssertionError(report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=run(args.train,args.cache)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}),flush=True)
