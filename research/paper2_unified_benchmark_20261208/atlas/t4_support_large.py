"""Transfer the support-adapted solver to the archived 2.5-wavelength lossy shell."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from kernel3 import Kernel3
from operator_t4_study import atomic_json, inputs, verify_fp64
from support_t4_replay import MAX_STEPS, N_SOURCE, solve_arm


def run(out):
    name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if "T4" not in name:
        raise RuntimeError("The transfer uses the same device class as the archived panel")
    out.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    n, diameter, geometry, epsilon, loss = 32,2.5,"shell",8,.05
    physical = Kernel3(n,side=1.08*diameter)
    contrast, source = inputs(physical,diameter,geometry,epsilon,loss,N_SOURCE)
    source = source.astype(np.complex64)
    build_s = perf_counter()-start
    start = perf_counter()
    verify_fp64(physical,cp.asarray(source),{},out/"fp64_n32.json")
    admission_s = perf_counter()-start
    old = complex(4.479261190144854,.27396305950724037)
    methods = (("gershgorin","historical",None),("support_psd","inverse_mean",None),
               ("gershgorin","historical",6),("support_psd","inverse_mean",6))
    rows = []
    for proxy,reference,keep in methods:
        suffix = "independent" if keep is None else f"keep{keep}"
        arm = f"{proxy}_{reference}_{suffix}"
        target = out/(arm+".json")
        if not target.exists():
            result = solve_arm(physical,contrast,source,proxy,reference,keep,old,reselect=True)
            record = {"n":n,"diameter":diameter,"shape":geometry,"peak_eps":epsilon,"loss_tangent":loss,
                      "arm":arm,"sources":N_SOURCE,"max_steps_per_rhs":MAX_STEPS,"device":name,
                      "common_case_build_seconds":build_s,"common_state_admission_seconds":admission_s,
                      "wall_with_case_build_and_admission_seconds":result["wall_seconds"]+build_s+admission_s,
                      **result}
            atomic_json(target,record)
            print(arm,record["wall_seconds"],record["qualified_sources"],flush=True)
        rows.append(json.loads(target.read_text()))
        cp.get_default_memory_pool().free_all_blocks()
    atomic_json(out/"aggregate.json",{"rows":rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    run(cli.parse_args().out)
