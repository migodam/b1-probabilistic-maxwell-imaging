"""Paid comparison of two matrix-free solvers at three absorption amplitudes."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from campaign_inputs import _kernel
from gpu_solver import TorchGreen,TorchPhysicalAudit,TorchPorts
from krylov_pressure import solve_supported
from physics_avl_cie import optical_depth


def benchmark(directory,out,device,gamma,objects,robust=False):
    from synthetic_forward import load_generated
    manifest=json.loads((directory/"manifest.json").read_text())
    eligible=[key for key in manifest["ids"] if key.endswith(("__00_64","__00_128","__02_64","__02_128"))]
    if objects:
        eligible=[key for key in eligible if int(key.split("__")[0].rsplit("_",1)[-1]) in objects]
    rows=[]
    recorded={}
    if out.is_file():
        rows=json.loads(out.read_text())["rows"]
        recorded={(r["obs_key"],r["depth_label"],r["method"]) for r in rows}
    for key in eligible:
        c=load_generated(directory,key)
        with np.load(directory/"truth"/(key+".npz"),allow_pickle=False) as truth:
            m=truth["material"]
        methods=("helmholtz_gmres",) if robust else ("bicgstab","gmres")
        for label,eta in (("real",0.),("adaptive",optical_depth(c.k0*c.roi_L,gamma)),("fixed_1",1.)):
            for method in methods:
                if (key,label,method) in recorded:
                    continue
                if device=="cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start,cpu0=perf_counter(),process_time()
                counts=Counter()
                alpha=eta/c.roi_L
                kernel=_kernel(c.centers,c.shape,c.radius,c.k0+1j*alpha)
                green=TorchGreen(kernel,c.shape,counts,device=device)
                if robust:
                    ports=TorchPorts(c.S,np.zeros_like(c.Y),c.mask,counts,device=device,dtype=green.dtype)
                    state=TorchPhysicalAudit(green,ports,c.B,counts,rtol=1e-8,restart=32,
                        max_restarts=2,recovery_restarts=6,lu_fallback_max=0,
                        helmholtz_parameters=(c.k0,c.roi_L,c.radius))
                    sol=state.solve(m)
                else:
                    sol=solve_supported(m,c.B,green,rtol=1e-8,bicgstab_maxiter=320 if method=="bicgstab" else 0,
                                        gmres_restart=64,gmres_restarts=0 if method=="bicgstab" else 8)
                if device=="cuda":
                    torch.cuda.synchronize()
                row=dict(obs_key=key,side=c.shape[0],k0L=c.k0*c.roi_L,alpha=alpha,
                         depth_label=label,method=method,device=device,iterations=sol.iterations,
                         solver_path=sol.method,
                         qualified=sol.converged,per_source_state_res=sol.source_relative_residual.detach().cpu().tolist(),
                         max_state_res=float(sol.max_relative_residual),wall_s=perf_counter()-start,
                         CPU_s=process_time()-cpu0,counts=dict(counts),
                         gpu_peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)
                rows.append(row)
                out.parent.mkdir(parents=True,exist_ok=True)
                tmp=out.with_suffix(".tmp")
                tmp.write_text(json.dumps({"rows":rows},indent=2)+"\n")
                tmp.replace(out)
                print(f"{key} {label} {method} {sol.iterations} {row['wall_s']:.2f}s pass={sol.converged}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--gamma",type=float,default=10.)
    parser.add_argument("--objects",type=int,nargs="*")
    parser.add_argument("--robust",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    benchmark(args.directory,args.out,args.device,args.gamma,args.objects,args.robust)
