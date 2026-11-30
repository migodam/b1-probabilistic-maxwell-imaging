"""Isolated, alternated CPU/CUDA pairs with full process and warm request clocks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from eval_all_benchmarks import dump,prediction_paths

DEFAULT_CASES = {
    "r13_fresh_0044":"R13 0044",
    "austria_eps4_400MHz":"Austria 400",
    "austria_eps3p5_600MHz":"Austria 600",
    "FoamDielExtTM_6GHz_6tx":"Fresnel Ext",
    "FoamTwinDielTM_8GHz_6tx":"Fresnel Twin 6 Tx",
}


def pin_windows_performance_cores():
    """Use one logical CPU per highest-performance physical core for both arms."""
    if os.name!="nt":
        return None
    import ctypes as ct
    from ctypes import wintypes as wt
    api=ct.WinDLL("kernel32",use_last_error=True)
    api.GetSystemCpuSetInformation.argtypes=(ct.c_void_p,wt.ULONG,ct.POINTER(wt.ULONG),wt.HANDLE,wt.ULONG)
    api.GetSystemCpuSetInformation.restype=wt.BOOL
    size=wt.ULONG()
    api.GetSystemCpuSetInformation(None,0,ct.byref(size),None,0)
    buffer=ct.create_string_buffer(size.value)
    if not api.GetSystemCpuSetInformation(buffer,size,ct.byref(size),None,0):
        raise ct.WinError(ct.get_last_error())
    classes={}
    offset=0
    while offset<size.value:
        record=buffer[offset:offset+32]
        length=int.from_bytes(record[:4],"little")
        if not length:
            raise ValueError("Malformed Windows CPU set")
        cpu_set=int.from_bytes(record[4:8],"little")==0
        if cpu_set and int.from_bytes(record[12:14],"little")==0:
            classes.setdefault(record[18],{}).setdefault(record[15],record[14])
        offset+=length
    candidates=sorted(classes[max(classes)].values())
    api.GetCurrentProcess.restype=wt.HANDLE
    api.SetProcessAffinityMask.argtypes=(wt.HANDLE,ct.c_size_t)
    api.SetProcessAffinityMask.restype=wt.BOOL
    if not api.SetProcessAffinityMask(api.GetCurrentProcess(),sum(1 << i for i in candidates)):
        raise ct.WinError(ct.get_last_error())
    return candidates


def run_benchmark(bundle,output,steps,stride,repeats,cases,keys,generated=None,cpu_backend="legacy_cpu"):
    output.mkdir(parents=True,exist_ok=True)
    arm="soft_cie"
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             PYTHONDONTWRITEBYTECODE="1")
    backends=(cpu_backend,"cuda_graph")
    summaries=[]
    affinity=pin_windows_performance_cores()
    for index,key in enumerate(cases):
        for repeat in range(repeats):
            run_dir=output/f"p{steps}_{key}_r{repeat:02d}"
            run_dir.mkdir(parents=True,exist_ok=True)
            started={}
            order=backends if (index+repeat)%2==0 else backends[::-1]
            for backend in order:
                label=run_dir/f"{backend}_process.json"
                if label.is_file():
                    previous=json.loads(label.read_text())
                    if previous["exit"] == 0:
                        started[backend]=previous
                        continue
                command=[
                    sys.executable,"-B",str(Path(__file__).with_name("eval_all_benchmarks.py")),
                    "solve","--out",str(run_dir),"--ids",key,
                    "--backend",backend,"--arms",arm,"--steps",str(steps),"--stride",str(stride),
                    "--precision","fp64" if backend=="legacy_cpu" else "fp32","--fail-fast",
                ]
                if bundle is not None:
                    command.extend(("--bundle",str(bundle)))
                if generated is not None:
                    command.extend(("--generated",str(generated)))
                for attempt in range(3):
                    log_path=run_dir/f"{backend}.log"
                    if label.is_file():
                        failure_number=len(list(run_dir.glob(f"{backend}_failed_process_*.json")))
                        label.replace(run_dir/f"{backend}_failed_process_{failure_number:02d}.json")
                        if log_path.is_file():
                            log_path.replace(run_dir/f"{backend}_failed_{failure_number:02d}.log")
                    t0=perf_counter()
                    with log_path.open("w") as log:
                        result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                    started[backend]={"whole_process_s":perf_counter()-t0,"exit":result.returncode}
                    dump(label,started[backend])
                    if not result.returncode:
                        break
                else:
                    raise RuntimeError(f"Timing failed for {key}/{backend}, see {run_dir}")
            cp,cpm=prediction_paths(run_dir,key,arm,cpu_backend)
            gp,gpm=prediction_paths(run_dir,key,arm,"cuda_graph")
            rc,rg=[json.loads(p.read_text(encoding="utf-8")) for p in (cp,gp)]
            with np.load(cpm,allow_pickle=False) as a,np.load(gpm,allow_pickle=False) as b:
                mc,mg=a["material"],b["material"]
            diff=float(np.linalg.norm(mc-mg)/max(1e-12,np.linalg.norm(mc)))
            gpu_peak=rg.get("gpu_peak_bytes")
            row=dict(obs_key=key,label=keys.get(key,key),side=rc["side"],repeat=repeat,
                     cpu_order=list(order),per_stage=steps,cpu_wall_s=rc["wall_s"],logical_performance_cpus=affinity,
                     gpu_wall_s=rg["wall_s"],cpu_CPU_s=rc["CPU_s"],gpu_CPU_s=rg["CPU_s"],
                     cpu_cold_s=started[cpu_backend]["whole_process_s"],cpu_backend=cpu_backend,
                     gpu_cold_s=started["cuda_graph"]["whole_process_s"],
                     gpu_event_interval_s=rg["device_interval_s"],gpu_peak_bytes=gpu_peak,
                     input_s_cpu=rc["input_wall_s"],input_s_gpu=rg["input_wall_s"],
                     CPU_LU=rc["LU"],GPU_LU=rg["LU"],CPU_FFT=rc["FFT_2D"],GPU_FFT=rg["FFT_2D"],
                     material_rel_difference=diff, cpu_phi=rc["phi"],gpu_phi=rg["phi"],
                     gpu_fallbacks=rg["counts"].get("fp64_audit_retries",0),
                     gpu_graph_steps=rg["counts"].get("cuda_graph_replay_steps",0))
            summaries.append(row)
            dump(output/"timing_pairs.json",summaries)
            print(f"{key} warm CPU={rc['wall_s']:.3f}s GPU={rg['wall_s']:.3f}s "
                  f"ratio={rc['wall_s']/rg['wall_s']:.2f} material delta={diff:.4g}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path)
    p.add_argument("--generated",type=Path)
    p.add_argument("--cpu-backend",choices=("legacy_cpu","torch_cpu"),default="legacy_cpu")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=300)
    p.add_argument("--stride",type=int,default=50)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--ids")
    args=p.parse_args()
    cases=args.ids.split(",") if args.ids else tuple(DEFAULT_CASES)
    if args.bundle is None and args.generated is None:
        p.error("Provide a sealed bundle or generated cases")
    if args.generated is not None:
        avail=set(json.loads((args.generated/"manifest.json").read_text())["ids"])
        cases=tuple(k for k in cases if k in avail)
    run_benchmark(args.bundle,args.output,args.steps,args.stride,args.repeats,cases,DEFAULT_CASES,
                  generated=args.generated,cpu_backend=args.cpu_backend)

if __name__=="__main__":
    main()
