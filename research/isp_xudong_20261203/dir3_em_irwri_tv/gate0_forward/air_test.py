"""Diagnose local differences between the VIE and sparse air Green functions."""
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from run_forward import reference
from pde_air_calibration import banded_mass


def main():
    from pde_open import OpenHelmholtz
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="huygens", choices=("huygens", "direct"))
    parser.add_argument("--radius", default=1, type=int, choices=(1, 2))
    parser.add_argument("--max-nodes", type=int, default=180_000)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--conditions", nargs="+", default=("local",),
                        choices=("far", "self", "local", "local_free"))
    parser.add_argument("--pivot", type=float, default=.01)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.cases:
            d,m,prov,folds,y,*_ = reference(name)
            for condition in args.conditions:
                start = perf_counter(), process_time()
                row = dict(case=name, calibration_scope="air native offsets and analytic central-pixel propagation only",
                           mode=args.mode, radius=args.radius, condition=condition, provenance=prov)
                try:
                    pde = OpenHelmholtz(d, mode=args.mode, max_nodes=args.max_nodes)
                    st = perf_counter(),process_time()
                    pde.mass, info = banded_mass(d,pde,radius=args.radius,condition=condition)
                    spent=dict(wall_s=perf_counter()-st[0],cpu_s=process_time()-st[1])
                    pred,state,cost = pde.forward(m, pivot_threshold=args.pivot)
                    rel = lambda p,t: float(np.linalg.norm(p-t)/np.linalg.norm(t))
                    row.update(**info, status="COMPLETE", relative_all=rel(pred[d["mask"]],y[d["mask"]]),
                               folds={key:rel(pred[mask],y[mask]) for key,mask in folds.items()},
                               setup=pde.setup, calibration_spend=spent, forward=cost)
                    np.savez_compressed(Path(__file__).parent / "raw" / f'{name}__air_{condition}_r{args.radius}__{args.mode}__fullfold.npz',
                                        y_pde=pred, y_vie=y, y_difference=pred-y, y_mask=d["mask"], **folds)
                except (MemoryError, ValueError, RuntimeError) as error:
                    row.update(status="ERROR", error_type=type(error).__name__, error=str(error))
                row.update(wall_s=perf_counter()-start[0],cpu_s=process_time()-start[1])
                print(json.dumps(row),flush=True)
                (Path(__file__).parent / "raw" / f'{name}__air_{condition}_r{args.radius}__{args.mode}__fullfold.json').write_text(
                    json.dumps(row,indent=2) + "\n")



if __name__=='__main__':
    main()
