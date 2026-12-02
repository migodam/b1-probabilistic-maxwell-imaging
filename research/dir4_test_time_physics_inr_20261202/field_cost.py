"""Time the material map separately from its required physical solve."""
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from fields import Field, ParameterMap, Sampling


def main():
    torch.set_num_threads(1)
    rows = []
    for name, q in [("rff",1), ("rff",3), ("siren",1), ("levelset",3)]:
        for n in (24,32,48):
            mapping = ParameterMap(Field(name, 6.5), Sampling.build(n,q))
            vector = mapping.initial.clone().requires_grad_(True)
            weights = torch.ones(n*n, dtype=torch.float64)
            times = []
            for repeat in range(23):
                wall, cpu = perf_counter(), process_time()
                material = mapping.material(vector, (1.,20.,None))
                middle = perf_counter()
                torch.autograd.grad(material, vector, weights)
                if repeat > 2:
                    times.append((1000*(middle-wall), 1000*(perf_counter()-middle), 1000*(process_time()-cpu)))
            times = np.asarray(times)
            rows.append(dict(architecture=name, n=n, q=q, parameters=vector.numel(),
                             wall_median_forward_ms=float(np.median(times[:,0])),
                             wall_median_backward_ms=float(np.median(times[:,1])),
                             wall_p95_roundtrip_ms=float(np.quantile(times[:,:2].sum(axis=1), .95)),
                             cpu_median_roundtrip_ms=float(np.median(times[:,2])),
                             iterations=len(times)))
    path = Path(__file__).resolve().parent/"FIELD_COST.json"
    path.write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
