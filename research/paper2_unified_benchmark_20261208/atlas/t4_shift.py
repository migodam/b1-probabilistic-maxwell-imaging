"""Paired scalar-shift GMRES on the archived T4 material and illumination definitions."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

import cupy as cp
import numpy as np

from gpu_backend import VectorBackend
from kernel3 import Kernel3
from operator_t4_study import inputs


CASES = ((24,1.5,"double",5,0.), (32,1.5,"shell",8,.05),
         (32,2.5,"shell",8,.05), (32,1.5,"double",8,0.))


class Shifted(VectorBackend):
    def __init__(self, kernel, shift, plans):
        super().__init__(kernel,width=16,method="plain",plans=plans)
        self.shift = shift

    def _new_operator(self, x, b):
        super()._new_operator(x,b)
        inverse = self.xp.asarray(1/(1+self.shift*x),dtype=self.xp.complex64)
        self.right = lambda v: inverse*v


def run(folder):
    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if "T4" not in device:
        raise RuntimeError("The matched panel was specified on a Colab Tesla T4")
    folder.mkdir(parents=True,exist_ok=True)
    plans = {}
    for n,d,shape,eps,loss in CASES:
        prep = perf_counter()
        physical = Kernel3(n,side=1.08*d)
        contrast, source = inputs(physical,d,shape,eps,loss,81)
        f = cp.asarray(source,dtype=cp.complex64)
        prep = perf_counter()-prep
        tests = [(False, "no_shift", 0j), (False, "real_only", 1/3), (False, "negative_imag", None)]
        if n == 24:
            tests.extend((True, tag, shift) for _,tag,shift in tests.copy())
        for uniform,tag,shift in tests:
            x = np.where(contrast != 0, eps*(1+1j*loss)-1, 0) if uniform else contrast
            maximum = float(np.max(np.abs(x/(1+x/3))))
            shift = 1/3 - .5j/maximum if shift is None else shift
            waves = f[:5] if uniform else f
            path = folder / f"n{n}_{d:g}_{shape}_eps{eps}_loss{loss:g}_{int(uniform)}_{tag}.json"
            if path.exists():
                continue
            start = perf_counter()
            solver = Shifted(physical,shift,plans)
            _,_,res = solver.solve_rows(x,waves,max_steps=384)
            cp.cuda.get_current_stream().synchronize()
            elapsed = perf_counter()-start
            record = {"device":device,"n":n,"diameter":d,"shape":shape,"peak_eps":eps,
                      "loss_tangent":loss,"uniform_active":uniform,"sources":len(waves),"arm":tag,
                      "shift":[complex(shift).real,complex(shift).imag],"max_steps_per_rhs":384,
                      "qualified_sources":int(np.sum(np.isfinite(res)&(res<=1e-5))),
                      "residuals":[float(v) if np.isfinite(v) else None for v in res],
                      "wall_seconds":elapsed,"common_preparation_seconds":prep,"stats":solver.stats()}
            pending = path.with_suffix(".part")
            pending.write_text(json.dumps(record,allow_nan=False)+"\n")
            pending.replace(path)
            print(json.dumps(record,allow_nan=False),flush=True)
            del solver
            cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
