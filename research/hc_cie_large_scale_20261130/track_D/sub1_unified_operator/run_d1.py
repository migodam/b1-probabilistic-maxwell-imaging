"""Run sealed D1 predictions from a public bundle only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

for flag in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[flag] = "1"

ROOT = Path(__file__).resolve().parent
STAGE = (ROOT if (ROOT/"campaign_inputs.py").is_file() else
         ROOT.parents[2] / "hc_cie_tap_campaign_20261130")
STAGE = Path(os.getenv("D1_STAGE_CODE", str(STAGE)))
sys.path.insert(0, str(STAGE))

import numpy as np
import torch
from campaign_inputs import load_case

from unified import ARMS, solve


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ids", help="comma-separated physical observation IDs")
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--stride", type=int, default=50)
    p.add_argument("--precision", choices=("fp32","fp64"), default="fp32")
    args = p.parse_args()
    if args.steps<=0 or args.stride<=0:
        p.error("positive steps and stride required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    dtype = torch.complex64 if args.precision == "fp32" else torch.complex128
    manifest=json.loads((args.bundle/"manifest.json").read_text(encoding="utf-8"))
    canonical=tuple(k for k in manifest["ids"] if manifest["observations"][k].get("stored_as",k)==k)
    jobs=tuple(args.ids.split(",")) if args.ids else canonical
    if set(jobs) - set(canonical):
        p.error("restrict solve to known physical observations")
    t0 = time.perf_counter()
    if args.device=="cuda":
        torch.cuda.init()
        torch.cuda.synchronize()
    startup=time.perf_counter()-t0
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    failures=out/"failures"
    failures.mkdir(exist_ok=True)
    counters=dict(completed=0,failed=0,reused=0)
    for index,key in enumerate(jobs):
        load_start=time.perf_counter()
        case=load_case(key,bundle=args.bundle)
        input_wall=time.perf_counter()-load_start
        arms=tuple(ARMS)
        arms=arms[index % len(arms):]+arms[:index % len(arms)]
        for arm in arms:
            name=f"{key}__{arm}"
            data,seal=out/(name+".npz"),out/(name+".json")
            contract=dict(case_id=case.case_id,obs_key=key,arm=arm,steps=args.steps,stride=args.stride,
                          requested_device=args.device,precision=args.precision)
            if data.is_file() and seal.is_file():
                previous=json.loads(seal.read_text(encoding="utf-8"))
                if any(previous[k]!=v for k,v in contract.items()):
                    raise RuntimeError(f"mixed run contracts at {seal}")
                counters["reused"]+=1
                continue
            t= time.perf_counter()
            try:
                arrays,receipt=solve(case,arm,args.device,args.steps,args.stride,dtype=dtype)
                if any(not np.isfinite(a).all() for a in arrays.values()):
                    raise FloatingPointError("nonfinite prediction")
                temp=data.with_suffix(".tmp.npz")
                np.savez_compressed(temp,**arrays)
                temp.replace(data)
                write(seal, receipt | contract | dict(status="SEALED",input_wall_s=input_wall,
                      e2e_wall_s=time.perf_counter()-t,measured=case.measured, channels=int(case.mask.sum())))
                counters["completed"]+=1
                print(index+1,len(jobs),key,arm,"depth",f"{receipt['applied_optical_depth']:.5g}",
                      "phi",f"{receipt['phi']:.5g}","s",f"{receipt['wall_s']:.3f}",flush=True)
            except Exception:
                counters["failed"]+=1
                write(failures/f"{name}_{time.time_ns()}.json", contract | dict(status="FAILED",
                      wall_s=time.perf_counter()-t,error=traceback.format_exc()))
                print(index+1,len(jobs),key,arm,"FAILED",flush=True)
    write(out/"RUN_RECEIPT.json",dict(**counters,observations=len(jobs),worker_count=1,
          device_name=torch.cuda.get_device_name() if args.device=="cuda" else "CPU",
          startup_s=startup,wall_s=time.perf_counter()-t0,torch_version=str(torch.__version__)))
    return int(counters["failed"]>0)


if __name__=="__main__":
    raise SystemExit(main())
