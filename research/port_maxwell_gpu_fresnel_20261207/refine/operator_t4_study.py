"""Matched T4 state-solver panel with original FP64 VIE audit and resume."""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

for threads in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[threads]="1"


def atomic_json(path, data):
    partial=path.with_name(path.name+".part")
    partial.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False)+"\n",encoding="utf-8")
    partial.replace(path)


def inputs(physical, diameter, shape, eps, loss, n_rx):
    import numpy as np

    r=physical.points/(diameter/2)
    x,y,z=r.T
    high=eps*(1+1j*loss)-1
    low=(1+.60*(eps-1))*(1+1j*loss)-1
    if shape=="double":
        core=(x+.40)**2+(y-.10)**2+(z+.04)**2<=.55**2
        other=(x-.53)**2+(y+.15)**2+(z-.06)**2<=.40**2
        contrast=np.where(core,high,np.where(other,low,0j))
    else:
        outer=x*x+y*y+z*z<=.93**2
        core=(x-.11)**2+(y+.10)**2+(z-.03)**2<=.52**2
        contrast=np.where(outer,np.where(core,high,low),0j)
    ix=np.arange(n_rx)
    z=1-2*(ix+.5)/len(ix)
    phi=ix*np.pi*(3-np.sqrt(5))
    rxy=np.sqrt(1-z*z)
    direction=np.column_stack((np.cos(phi)*rxy,np.sin(phi)*rxy,z))
    pol=np.cross(direction,(0,0,1))
    pol/=np.linalg.norm(pol,axis=1,keepdims=True)
    waves=(np.exp(1j*physical.k*(direction @ physical.points.T))[...,None]*pol[:,None,:]).reshape(n_rx,-1)
    return np.repeat(contrast,3),waves


def main():
    import cupy as cp
    import numpy as np
    from gpu_backend import VectorBackend
    from kernel3 import Kernel3
    from vector_cbs import vector_cbs, real_cie_fixed_state

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("operator_t4_results"))
    parser.add_argument("--tier",choices=("qualification","pilot","core","full","isolated"),default="full")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free",
                                 "--format=csv,noheader,nounits"],text=True).strip()
    name,total,free=map(str.strip,gpu.split(","))
    if "T4" not in name:
        raise RuntimeError("The operator panel requires a T4")
    atomic_json(args.out/"device.json",{"device":name,"total_mib":int(total),"free_mib":int(free),
                                       "cupy_version":cp.__version__})
    print("operator_study",name,args.tier,flush=True)
    common_methods=("plain","jacobi","jacobi_bicgstab","fourier","block","recycle",
                    "jacobi_recycle","fourier_recycle","passive_recycle","vector_cbs","cie_state")
    if args.tier in ("qualification","pilot","core"):
        geometries=[(24,1.5,"double",5,.05),(32,1.5,"shell",8,.05)]
        size,maxsteps=16,240
        methods=common_methods
        if args.tier=="pilot":
            methods=("jacobi_fast","jacobi_bicgstab","jacobi_recycle","passive_recycle")
        if args.tier=="core":
            size,maxsteps=81,384
    elif args.tier=="isolated":
        geometries=[(n,1.5,shape,eps,loss)
                    for n,shape,eps,loss in ((24,"double",5,0.),(24,"double",5,.05),
                                             (32,"shell",8,0.),(32,"shell",8,.05))]
        size,maxsteps=81,384
        methods=("bicgstab","jacobi_long","fourier_adapt","passive_bulk","passive_recycle")
    else:
        geometries=[(n,1.5,shape,eps,.05 if shape=="shell" else 0.) for n,shape,eps in
                    product((24,32),("double","shell"),(5,8))]
        geometries.append((32,2.5,"shell",8,.05))
        size,maxsteps=81,384
        methods=common_methods
    n_per_geom={}
    plans={}
    settings=[]
    for case,(n,d,shape,eps,loss) in enumerate(geometries):
        key=(n,d)
        if key not in n_per_geom:
            begin=perf_counter()
            n_per_geom[key]=Kernel3(n,side=1.08*d)
            settings.append({"n":n,"diameter":d,"build_cpu_seconds":perf_counter()-begin})
        physical=n_per_geom[key]
        contrast, source=inputs(physical,d,shape,eps,loss,size)
        source=source.astype(np.complex64)
        f=cp.asarray(source,dtype=cp.complex64)
        audit_file=args.out/f"fp64_n{n}.json"
        if not audit_file.is_file():
            verify_fp64(physical,f,plans,audit_file)
        if args.tier=="pilot" and n==24:
            cross_material_replay(physical,contrast,f,plans,maxsteps,args.out)
        for method in methods[case%len(methods):]+methods[:case%len(methods)]:
            path=args.out/f"n{n}_{d:g}_{shape}_eps{eps}_loss{loss:g}_{method}.json"
            if path.is_file():
                continue
            metadata={"n":n,"diameter":d,"shape":shape,"peak_eps":eps,"loss_tangent":loss,
                      "sources":size,"arm":method,"max_steps_per_rhs":maxsteps}
            print(json.dumps({"kind":"operator_start",**metadata}),flush=True)
            cp.cuda.get_current_stream().synchronize()
            beginning=perf_counter()
            ref=None
            if method=="vector_cbs":
                res,stats=vector_cbs(physical,contrast,source,max_iterations=maxsteps,plans=plans)
            elif method=="cie_state":
                res,stats=real_cie_fixed_state(physical,contrast,source,max_iterations=maxsteps,plans=plans)
            else:
                solver=VectorBackend(physical,width=16,block_width=4,method=method,plans=plans)
                _,_,res=solver.solve_rows(contrast,f,max_steps=maxsteps)
                stats,ref=solver.stats(),solver.reference
                del solver
            cp.cuda.get_current_stream().synchronize()
            elapsed=perf_counter()-beginning
            used=cp.get_default_memory_pool().used_bytes()/2**20
            row={**metadata,"wall_seconds":elapsed,"live_allocator_mib":used,
                 "same_precision":bool(np.all(np.isfinite(res)) and np.max(res)<=1e-5),
                 "qualified_sources":int(np.sum(np.isfinite(res) & (res<=1e-5))),
                 "residuals":[float(v) if np.isfinite(v) else None for v in res],
                 "reference_contrast":ref,"stats":stats}
            atomic_json(path,row)
            print(json.dumps({"kind":"operator_finished",**row},allow_nan=False),flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    atomic_json(args.out/"common_preparation.json",settings)
    print("operator_panel_finished", datetime.now(timezone.utc).isoformat(), flush=True)


def verify_fp64(physical,fields,plans,out):
    import numpy as np
    from batched_vie import DyadicGPU

    driver=DyadicGPU(physical,plans)
    field=fields[:8].astype(driver.cp.complex128)
    driver.apply(field,audit=True)
    driver.cp.cuda.get_current_stream().synchronize()
    started=perf_counter()
    gpu=driver.apply(field,audit=True).get()
    gpu_seconds=perf_counter()-started
    start=perf_counter()
    cpu=physical.apply(np.ascontiguousarray(field.get().T)).T
    cpu_seconds=perf_counter()-start
    relative=float(np.linalg.norm(cpu-gpu)/np.linalg.norm(cpu))
    row={"kind":"fp64_original_green_admission","n":physical.n,"sources":len(field),
         "cpu_seconds":cpu_seconds,"gpu_seconds":gpu_seconds,"relative_cpu_gpu_gap":relative}
    atomic_json(out,row)
    print(json.dumps(row),flush=True)
    if relative>2e-12:
        raise ArithmeticError("FP64 T4 agrees insufficiently with independent CPU original VIE")


def cross_material_replay(physical,x,fields,plans,maxsteps,out):
    import numpy as np
    from gpu_backend import VectorBackend

    output=out/"cross_material_recycle.json"
    if output.is_file():
        return
    f=fields[:12]
    pairs=[]
    for cache in (False,True):
        solver=VectorBackend(physical,width=16,block_width=4,method="jacobi_recycle",plans=plans,cache_green=cache)
        _,_,first=solver.solve_rows(x,f,max_steps=maxsteps)
        before=solver.stats()
        start=perf_counter()
        j,_,res=solver.solve_rows(.97*x,f,max_steps=maxsteps)
        elapsed=perf_counter()-start
        after=solver.stats()
        change={key:after[key]-before.get(key,0) for key in after}
        pairs.append((j.get(),{"cached_green":cache,"seed_worst":float(np.max(first)),
                              "new_worst":float(np.max(res)),"wall_seconds":elapsed,"stats":change}))
    difference=float(np.linalg.norm(pairs[0][0]-pairs[1][0])/np.linalg.norm(pairs[0][0]))
    receipt={"kind":"cross_material_recycle","n":physical.n,"changed_material_scale":.97,
             "sources":len(f),"relative_current_gap":difference,"arms":[v[1] for v in pairs]}
    atomic_json(output,receipt)
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    if "BUNDLED_SOURCES" not in globals():
        main()
    else:
        with TemporaryDirectory(prefix="port-maxwell-refine-code-") as tmp:
            folder=Path(tmp)
            for name, source in BUNDLED_SOURCES.items():
                (folder/name).write_text(source,encoding="utf-8")
            sys.path.insert(0,str(folder))
            main()

